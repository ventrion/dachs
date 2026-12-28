package awsauth

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha1"
	"encoding/hex"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
)

var (
	services = &http.Client{Timeout: 30 * time.Second}

	// local reaches the addresses that hand out credentials to containers and
	// virtual machines. They answer at once or do not exist, and must not be
	// asked for through a proxy.
	local = &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{
		DialContext:           (&net.Dialer{Timeout: time.Second}).DialContext,
		ResponseHeaderTimeout: 2 * time.Second,
	}}
)

// fromProfile returns the credentials a profile describes, or exactly
// ErrNoCredentials if it does not say anything about them. The profiles that
// have led here are in visited.
func (c *Chain) fromProfile(ctx context.Context, files config, name string, visited []string) (Credentials, error) {
	p := files.profiles[name]
	fail := func(format string, args ...any) (Credentials, error) {
		return Credentials{}, fmt.Errorf("AWS profile %q: %w", name, fmt.Errorf(format, args...))
	}
	keys := Credentials{AccessKeyID: p["aws_access_key_id"], SecretAccessKey: p["aws_secret_access_key"], SessionToken: p["aws_session_token"]}
	hasKeys := keys.AccessKeyID != "" && keys.SecretAccessKey != ""

	if arn := p["role_arn"]; arn != "" {
		envRegion, _ := c.Region()
		r := role{ARN: arn, Session: p["role_session_name"], ExternalID: p["external_id"], Duration: p["duration_seconds"], Region: cmp.Or(p["region"], envRegion)}
		if file := p["web_identity_token_file"]; file != "" {
			return c.webIdentity(ctx, r, file)
		}
		if p["mfa_serial"] != "" {
			return fail("roles that need an MFA code are not supported; use credential_process with \"aws configure export-credentials\"")
		}
		var base Credentials
		var err error
		switch source := p["source_profile"]; {
		case source == name && hasKeys:
			base = keys
		case source == name || slices.Contains(visited, source):
			return fail("source_profile leads back to %q", source)
		case source != "" && files.profiles[source] == nil:
			return fail("source_profile %q does not exist", source)
		case source != "":
			base, err = c.fromProfile(ctx, files, source, append(visited, name))
		case p["credential_source"] == "Environment":
			if base = environment(); base.AccessKeyID == "" {
				err = ErrNoCredentials
			}
		case p["credential_source"] == "EcsContainer":
			base, err = container(ctx)
		case p["credential_source"] == "Ec2InstanceMetadata":
			base, err = instance(ctx)
		default:
			return fail("role_arn needs source_profile, credential_source or web_identity_token_file")
		}
		if err != nil {
			return fail("credentials to assume %s: %w", arn, err)
		}
		return c.assumeRole(ctx, r, base)
	}
	switch {
	case hasKeys:
		return keys, nil
	case p["sso_session"] != "" || p["sso_start_url"] != "":
		creds, err := c.sso(ctx, p, files.sessions[p["sso_session"]])
		if err != nil {
			return fail("%w", err)
		}
		return creds, nil
	case p["credential_process"] != "":
		creds, err := process(ctx, p["credential_process"])
		if err != nil {
			return fail("credential_process: %w", err)
		}
		return creds, nil
	}
	return Credentials{}, ErrNoCredentials
}

// role is an IAM role to assume.
type role struct{ ARN, Session, ExternalID, Duration, Region string }

func (c *Chain) assumeRole(ctx context.Context, r role, base Credentials) (Credentials, error) {
	return c.sts(ctx, r, url.Values{"Action": {"AssumeRole"}}, base)
}

// webIdentity assumes a role with a token from a file, which its issuer replaces regularly.
func (c *Chain) webIdentity(ctx context.Context, r role, file string) (Credentials, error) {
	token, err := os.ReadFile(file)
	if err != nil {
		return Credentials{}, fmt.Errorf("reading the web identity token: %w", err)
	}
	if r.ARN == "" {
		return Credentials{}, errors.New("a web identity token needs a role: set AWS_ROLE_ARN")
	}
	return c.sts(ctx, r, url.Values{"Action": {"AssumeRoleWithWebIdentity"}, "WebIdentityToken": {strings.TrimSpace(string(token))}}, Credentials{})
}

// sts sends form to the Security Token Service, signed if base is set.
func (c *Chain) sts(ctx context.Context, role role, form url.Values, base Credentials) (Credentials, error) {
	form.Set("Version", "2011-06-15")
	form.Set("RoleArn", role.ARN)
	form.Set("RoleSessionName", cmp.Or(role.Session, fmt.Sprintf("dachs-%d", time.Now().Unix())))
	for name, v := range map[string]string{"ExternalId": role.ExternalID, "DurationSeconds": role.Duration} {
		if v != "" {
			form.Set(name, v)
		}
	}
	region := cmp.Or(role.Region, "us-east-1")
	body := []byte(form.Encode())
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, Endpoint("sts", region)+"/", bytes.NewReader(body))
	if err != nil {
		return Credentials{}, err
	}
	r.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	if base.AccessKeyID != "" {
		Sign(r, body, base, region, "sts", time.Now())
	}
	type issued struct {
		AccessKeyID     string    `xml:"AccessKeyId"`
		SecretAccessKey string    `xml:"SecretAccessKey"`
		SessionToken    string    `xml:"SessionToken"`
		Expires         time.Time `xml:"Expiration"`
	}
	var out struct {
		Role    issued `xml:"AssumeRoleResult>Credentials"`
		Web     issued `xml:"AssumeRoleWithWebIdentityResult>Credentials"`
		Code    string `xml:"Error>Code"`
		Message string `xml:"Error>Message"`
	}
	data, err := fetch(cmp.Or(c.HTTP, services), r)
	if parseErr := xml.Unmarshal(data, &out); err == nil {
		err = parseErr
	}
	if out.Code != "" {
		err = fmt.Errorf("%s: %s", out.Code, out.Message)
	}
	if err != nil {
		return Credentials{}, fmt.Errorf("assuming %s: %w", role.ARN, err)
	}
	return complete(Credentials(cmp.Or(out.Role, out.Web)), "STS")
}

// complete checks that credentials from a remote source are all there.
func complete(c Credentials, source string) (Credentials, error) {
	if c.AccessKeyID == "" || c.SecretAccessKey == "" {
		return Credentials{}, fmt.Errorf("%s returned no credentials", source)
	}
	return c, nil
}

// sso exchanges the token that "aws sso login" has stored for credentials.
func (c *Chain) sso(ctx context.Context, p, session section) (Credentials, error) {
	key, region := p["sso_start_url"], p["sso_region"]
	if name := p["sso_session"]; name != "" {
		if session == nil {
			return Credentials{}, fmt.Errorf("the section [sso-session %s] is missing", name)
		}
		key, region = name, session["sso_region"]
	}
	sum := sha1.Sum([]byte(key))
	file := awsFile("sso", "cache", hex.EncodeToString(sum[:])+".json")
	data, err := os.ReadFile(file)
	if err != nil {
		return Credentials{}, fmt.Errorf("not signed in to SSO, run \"aws sso login\": %w", err)
	}
	var token ssoToken
	if err := jsonx.Unmarshal(data, &token); err != nil {
		return Credentials{}, fmt.Errorf("%s: %w", file, err)
	}
	if time.Until(token.ExpiresAt) < time.Minute {
		if token.RefreshToken == "" || time.Until(token.RegistrationExpiresAt) < 0 {
			return Credentials{}, errors.New("the SSO session has expired, run \"aws sso login\"")
		}
		if token, err = c.refresh(ctx, region, token, file, data); err != nil {
			return Credentials{}, fmt.Errorf("refreshing the SSO session, run \"aws sso login\" if this persists: %w", err)
		}
	}
	query := url.Values{"role_name": {p["sso_role_name"]}, "account_id": {p["sso_account_id"]}}
	r, err := http.NewRequestWithContext(ctx, http.MethodGet, Endpoint("portal.sso", region)+"/federation/credentials?"+query.Encode(), nil)
	if err != nil {
		return Credentials{}, err
	}
	r.Header.Set("X-Amz-Sso_bearer_token", token.AccessToken)
	var out struct {
		Role struct {
			AccessKeyID     string `json:"accessKeyId"`
			SecretAccessKey string `json:"secretAccessKey"`
			SessionToken    string `json:"sessionToken"`
			Expiration      int64  `json:"expiration"` // in milliseconds
		} `json:"roleCredentials"`
	}
	if err := fetchJSON(cmp.Or(c.HTTP, services), r, &out); err != nil {
		return Credentials{}, fmt.Errorf("getting credentials from SSO: %w", err)
	}
	return complete(Credentials{out.Role.AccessKeyID, out.Role.SecretAccessKey, out.Role.SessionToken, time.UnixMilli(out.Role.Expiration)}, "SSO")
}

type ssoToken struct {
	AccessToken           string    `json:"accessToken"`
	ExpiresAt             time.Time `json:"expiresAt"`
	RefreshToken          string    `json:"refreshToken"`
	ClientID              string    `json:"clientId"`
	ClientSecret          string    `json:"clientSecret"`
	RegistrationExpiresAt time.Time `json:"registrationExpiresAt"`
}

// refresh gets a new access token and stores it, because the refresh token can
// change too, and the AWS tools share the file.
func (c *Chain) refresh(ctx context.Context, region string, t ssoToken, file string, stored []byte) (ssoToken, error) {
	body := jsonx.MustMarshal(map[string]string{
		"clientId": t.ClientID, "clientSecret": t.ClientSecret, "grantType": "refresh_token", "refreshToken": t.RefreshToken,
	})
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, Endpoint("oidc", region)+"/token", bytes.NewReader(body))
	if err != nil {
		return t, err
	}
	r.Header.Set("Content-Type", "application/json")
	var out struct {
		AccessToken  string `json:"accessToken"`
		RefreshToken string `json:"refreshToken"`
		ExpiresIn    int    `json:"expiresIn"`
	}
	if err := fetchJSON(cmp.Or(c.HTTP, services), r, &out); err != nil {
		return t, err
	}
	if out.AccessToken == "" {
		return t, errors.New("the response has no token")
	}
	t.AccessToken, t.RefreshToken = out.AccessToken, cmp.Or(out.RefreshToken, t.RefreshToken)
	t.ExpiresAt = time.Now().Add(time.Duration(out.ExpiresIn) * time.Second).UTC().Truncate(time.Second)

	var fields map[string]any
	if err := jsonx.Unmarshal(stored, &fields); err != nil {
		return t, err
	}
	fields["accessToken"], fields["refreshToken"], fields["expiresAt"] = t.AccessToken, t.RefreshToken, t.ExpiresAt
	return t, replaceFile(file, jsonx.MustMarshal(fields))
}

// replaceFile writes a file that only its owner can read, in one step.
func replaceFile(name string, data []byte) error {
	tmp, err := os.CreateTemp(filepath.Dir(name), ".tmp-*") // has mode 0600
	if err != nil {
		return err
	}
	_, err = tmp.Write(data)
	if err = cmp.Or(err, tmp.Close()); err == nil {
		err = os.Rename(tmp.Name(), name)
	}
	if err != nil {
		os.Remove(tmp.Name())
	}
	return err
}

// document is the form in which credential processes, containers and
// instances report credentials.
type document struct {
	AccessKeyID     string    `json:"AccessKeyId"`
	SecretAccessKey string    `json:"SecretAccessKey"`
	SessionToken    string    `json:"SessionToken"` // from processes
	Token           string    `json:"Token"`        // from the others
	Expiration      time.Time `json:"Expiration"`
}

func (d document) credentials(source string) (Credentials, error) {
	return complete(Credentials{d.AccessKeyID, d.SecretAccessKey, cmp.Or(d.SessionToken, d.Token), d.Expiration}, source)
}

// process runs a command that prints credentials.
func process(ctx context.Context, command string) (Credentials, error) {
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, "sh", "-c", command)
	if runtime.GOOS == "windows" {
		cmd = exec.CommandContext(ctx, "cmd.exe", "/C", command)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return Credentials{}, fmt.Errorf("%w: %s", err, bytes.TrimSpace(stderr.Bytes()))
	}
	var d document
	if err := jsonx.Unmarshal(out, &d); err != nil {
		return Credentials{}, errors.New("the output is not the expected JSON") // which could contain a secret
	}
	return d.credentials("the process")
}

// container asks the endpoint that ECS and EKS Pod Identity provide.
func container(ctx context.Context) (Credentials, error) {
	target := os.Getenv("AWS_CONTAINER_CREDENTIALS_FULL_URI")
	if relative := os.Getenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"); relative != "" {
		target = "http://169.254.170.2" + relative
	}
	r, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return Credentials{}, err
	}
	// The token must not be sent in the clear to anything but the local machine.
	if host := r.URL.Hostname(); r.URL.Scheme != "https" && host != "localhost" && host != "169.254.170.2" && host != "169.254.170.23" && host != "fd00:ec2::23" {
		if ip, err := netip.ParseAddr(host); err != nil || !ip.IsLoopback() {
			return Credentials{}, fmt.Errorf("AWS_CONTAINER_CREDENTIALS_FULL_URI: %s is neither local nor using https", host)
		}
	}
	token := os.Getenv("AWS_CONTAINER_AUTHORIZATION_TOKEN")
	if file := os.Getenv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"); file != "" {
		data, err := os.ReadFile(file)
		if err != nil {
			return Credentials{}, fmt.Errorf("reading the token for container credentials: %w", err)
		}
		token = strings.TrimSpace(string(data))
	}
	if token != "" {
		r.Header.Set("Authorization", token)
	}
	var d document
	if err := fetchJSON(local, r, &d); err != nil {
		return Credentials{}, fmt.Errorf("getting container credentials: %w", err)
	}
	return d.credentials("the container endpoint")
}

// instance asks the metadata service of an EC2 instance, version 2.
func instance(ctx context.Context) (Credentials, error) {
	if strings.EqualFold(os.Getenv("AWS_EC2_METADATA_DISABLED"), "true") {
		return Credentials{}, ErrNoCredentials
	}
	base := strings.TrimSuffix(cmp.Or(os.Getenv("AWS_EC2_METADATA_SERVICE_ENDPOINT"), "http://169.254.169.254"), "/") + "/latest/"
	call := func(method, path, header, value string) ([]byte, error) {
		r, err := http.NewRequestWithContext(ctx, method, base+path, nil)
		if err != nil {
			return nil, err
		}
		r.Header.Set(header, value)
		return fetch(local, r)
	}
	token, err := call(http.MethodPut, "api/token", "X-Aws-Ec2-Metadata-Token-Ttl-Seconds", "300")
	if err != nil {
		if ctx.Err() != nil {
			return Credentials{}, err
		}
		return Credentials{}, ErrNoCredentials // this is not an EC2 instance
	}
	const roles = "meta-data/iam/security-credentials/"
	name, err := call(http.MethodGet, roles, "X-Aws-Ec2-Metadata-Token", string(token))
	if err != nil {
		return Credentials{}, fmt.Errorf("%w; the EC2 instance has no role: %w", ErrNoCredentials, err)
	}
	first, _, _ := strings.Cut(strings.TrimSpace(string(name)), "\n")
	data, err := call(http.MethodGet, roles+first, "X-Aws-Ec2-Metadata-Token", string(token))
	var d document
	if err == nil {
		err = jsonx.Unmarshal(data, &d)
	}
	if err != nil {
		return Credentials{}, fmt.Errorf("getting the credentials of the EC2 instance: %w", err)
	}
	return d.credentials("the EC2 metadata service")
}

// fetch sends r and returns the body of the response, also if it is an error.
func fetch(client *http.Client, r *http.Request) ([]byte, error) {
	resp, err := client.Do(r)
	if err != nil {
		if u, ok := errors.AsType[*url.Error](err); ok {
			err = u.Err
		}
		return nil, fmt.Errorf("%s: %w", r.URL.Host, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err == nil && resp.StatusCode != http.StatusOK {
		err = fmt.Errorf("%s: HTTP %d", r.URL.Host, resp.StatusCode)
	}
	return data, err
}

func fetchJSON(client *http.Client, r *http.Request, out any) error {
	data, err := fetch(client, r)
	if err != nil {
		var body struct {
			Message     string `json:"message"`
			Description string `json:"error_description"`
		}
		if jsonx.Unmarshal(data, &body) == nil && cmp.Or(body.Message, body.Description) != "" {
			err = fmt.Errorf("%w: %s", err, cmp.Or(body.Message, body.Description))
		}
		return err
	}
	return jsonx.Unmarshal(data, out)
}
