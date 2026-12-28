package awsauth

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

// isolate hides the environment and the home directory of the machine, and
// returns the directory for the shared configuration.
func isolate(t *testing.T) string {
	t.Helper()
	for _, v := range os.Environ() {
		if name, _, _ := strings.Cut(v, "="); strings.HasPrefix(name, "AWS_") {
			t.Setenv(name, "")
		}
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("AWS_EC2_METADATA_DISABLED", "true")
	dir := filepath.Join(home, ".aws")
	if err := os.MkdirAll(filepath.Join(dir, "sso", "cache"), 0o700); err != nil {
		t.Fatal(err)
	}
	return dir
}

func write(t *testing.T, content string, path ...string) string {
	t.Helper()
	name := filepath.Join(path...)
	if err := os.WriteFile(name, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return name
}

func serve(t *testing.T, h http.HandlerFunc) string {
	t.Helper()
	s := httptest.NewServer(h)
	t.Cleanup(s.Close)
	return s.URL
}

func check(t *testing.T, c *Chain, id, token string) {
	t.Helper()
	got, err := c.Credentials(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if got.AccessKeyID != id || got.SessionToken != token || got.SecretAccessKey == "" {
		t.Errorf("got %q with token %q", got.AccessKeyID, got.SessionToken)
	}
}

const stsAnswer = `<%[1]sResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><%[1]sResult><Credentials>
<AccessKeyId>%[2]s</AccessKeyId><SecretAccessKey>s</SecretAccessKey><SessionToken>t</SessionToken><Expiration>%[3]s</Expiration>
</Credentials></%[1]sResult></%[1]sResponse>`

func inOneHour() string { return time.Now().Add(time.Hour).UTC().Format(time.RFC3339) }

func TestOrder(t *testing.T) {
	dir := isolate(t)
	if _, err := (&Chain{}).Credentials(t.Context()); !errors.Is(err, ErrNoCredentials) {
		t.Error(err)
	}
	if _, err := (&Chain{}).Region(); err == nil {
		t.Error("a region was found")
	}
	write(t, "# comment\n[default]\nregion = eu-west-1\naws_access_key_id = overridden\ns3 =\n  region = nested\n[profile work]\nregion=eu-central-1 # Frankfurt\n[services x]\nregion = no\n", dir, "config")
	write(t, "[default]\naws_access_key_id=file\naws_secret_access_key=s\n[work]\naws_access_key_id = work\naws_secret_access_key = s;x\naws_session_token = t\n", dir, "credentials")
	check(t, &Chain{}, "file", "")
	check(t, &Chain{Profile: "work"}, "work", "t")
	for profile, want := range map[string]string{"": "eu-west-1", "work": "eu-central-1"} {
		if got, err := (&Chain{Profile: profile}).Region(); got != want || err != nil {
			t.Error(got, err)
		}
	}
	t.Setenv("AWS_PROFILE", "work")
	check(t, &Chain{}, "work", "t")
	t.Setenv("AWS_ACCESS_KEY_ID", "env")
	t.Setenv("AWS_SECRET_ACCESS_KEY", "s")
	t.Setenv("AWS_REGION", "us-west-2")
	check(t, &Chain{}, "env", "")
	check(t, &Chain{Profile: "work"}, "work", "t")
	check(t, &Chain{Static: Credentials{AccessKeyID: "static", SecretAccessKey: "s"}}, "static", "")
	if got, _ := (&Chain{Profile: "work"}).Region(); got != "us-west-2" {
		t.Error(got)
	}
	if _, err := (&Chain{Profile: "typo"}).Credentials(t.Context()); err == nil || errors.Is(err, ErrNoCredentials) || !strings.Contains(err.Error(), "typo") {
		t.Error(err)
	}
}

func TestRoles(t *testing.T) {
	dir := isolate(t)
	t.Setenv("AWS_ENDPOINT_URL_STS", serve(t, func(w http.ResponseWriter, r *http.Request) {
		_ = r.ParseForm()
		f := r.Form
		auth := r.Header.Get("Authorization")
		switch f.Get("Action") {
		case "AssumeRole":
			if f.Get("RoleArn") == "arn:aws:iam::1:role/forbidden" {
				w.WriteHeader(http.StatusForbidden)
				fmt.Fprint(w, `<ErrorResponse><Error><Type>Sender</Type><Code>AccessDenied</Code><Message>not you</Message></Error></ErrorResponse>`)
				return
			}
			// Each step of a chain of roles is signed with the credentials of the one before.
			id, _, _ := strings.Cut(strings.TrimPrefix(auth, "AWS4-HMAC-SHA256 Credential="), "/")
			fmt.Fprintf(w, stsAnswer, "AssumeRole", id+">"+strings.TrimPrefix(f.Get("RoleArn"), "arn:aws:iam::1:role/")+f.Get("ExternalId")+f.Get("DurationSeconds"), inOneHour())
		case "AssumeRoleWithWebIdentity":
			if auth != "" || f.Get("RoleSessionName") == "" {
				t.Error(auth, f)
			}
			fmt.Fprintf(w, stsAnswer, "AssumeRoleWithWebIdentity", f.Get("WebIdentityToken")+f.Get("RoleArn"), inOneHour())
		}
	}))
	write(t, `
[profile base]
aws_access_key_id = base
aws_secret_access_key = s
[profile one]
role_arn = arn:aws:iam::1:role/one
source_profile = base
external_id = -x
duration_seconds = 900
[profile two]
role_arn = arn:aws:iam::1:role/two
source_profile = one
[profile self]
role_arn = arn:aws:iam::1:role/self
source_profile = self
aws_access_key_id = self
aws_secret_access_key = s
[profile env]
role_arn = arn:aws:iam::1:role/env
credential_source = Environment
[profile loop]
role_arn = arn:aws:iam::1:role/loop
source_profile = pool
[profile pool]
role_arn = arn:aws:iam::1:role/pool
source_profile = loop
[profile empty]
[profile broken]
role_arn = arn:aws:iam::1:role/broken
source_profile = empty
[profile forbidden]
role_arn = arn:aws:iam::1:role/forbidden
source_profile = base
[profile mfa]
role_arn = arn:aws:iam::1:role/mfa
source_profile = base
mfa_serial = arn:aws:iam::1:mfa/me
[profile web]
role_arn = web
web_identity_token_file = `+write(t, "token-\n", dir, "token")+"\n", dir, "config")
	check(t, &Chain{Profile: "one"}, "base>one-x900", "t")
	check(t, &Chain{Profile: "two"}, "base>one-x900>two", "t")
	check(t, &Chain{Profile: "self"}, "self>self", "t")
	check(t, &Chain{Profile: "web"}, "token-web", "t")
	for profile, want := range map[string]string{
		"loop": "leads back", "broken": "no AWS credentials", "forbidden": "AccessDenied: not you", "mfa": "MFA", "env": "no AWS credentials",
	} {
		if _, err := (&Chain{Profile: profile}).Credentials(t.Context()); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", profile, err)
		}
	}
	t.Setenv("AWS_WEB_IDENTITY_TOKEN_FILE", filepath.Join(dir, "token"))
	t.Setenv("AWS_ROLE_ARN", "irsa")
	check(t, &Chain{}, "token-irsa", "t")
	t.Setenv("AWS_ACCESS_KEY_ID", "outer")
	t.Setenv("AWS_SECRET_ACCESS_KEY", "s")
	check(t, &Chain{Profile: "env"}, "outer>env", "t")
}

func TestSSO(t *testing.T) {
	dir := isolate(t)
	url := serve(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/token" {
			fmt.Fprint(w, `{"accessToken":"renewed","refreshToken":"next","expiresIn":3600}`)
			return
		}
		q := r.URL.Query()
		if r.URL.Path != "/federation/credentials" || q.Get("role_name") != "Dev" || q.Get("account_id") != "12" {
			t.Error(r.URL)
		}
		token := r.Header.Get("X-Amz-Sso_bearer_token")
		if token == "revoked" {
			w.WriteHeader(http.StatusUnauthorized)
			fmt.Fprint(w, `{"message":"Session token not found or invalid"}`)
			return
		}
		fmt.Fprintf(w, `{"roleCredentials":{"accessKeyId":%q,"secretAccessKey":"s","sessionToken":"t","expiration":%d}}`, token, time.Now().Add(time.Hour).UnixMilli())
	})
	t.Setenv("AWS_ENDPOINT_URL_SSO", url)
	t.Setenv("AWS_ENDPOINT_URL_SSO_OIDC", url)
	write(t, `
[sso-session corp]
sso_region = eu-central-1
sso_start_url = https://corp.awsapps.com/start
[profile session]
sso_session = corp
sso_account_id = 12
sso_role_name = Dev
[default]
sso_region = eu-central-1
sso_start_url = https://old.awsapps.com/start
sso_account_id = 12
sso_role_name = Dev
`, dir, "config")
	if _, err := (&Chain{}).Credentials(t.Context()); err == nil || !strings.Contains(err.Error(), "aws sso login") {
		t.Error(err)
	}
	// The names are the SHA-1 of the session name and of the start URL.
	session := filepath.Join(dir, "sso", "cache", "ee0bfd2552fbd840c02cc48b6e823320543c450f.json")
	legacy := filepath.Join(dir, "sso", "cache", "33d5ca4bf3b1a62edb96b47f7c203034a43ac435.json")
	write(t, `{"accessToken":"legacy","expiresAt":"`+inOneHour()+`"}`, legacy)
	check(t, &Chain{}, "legacy", "t")
	write(t, `{"accessToken":"revoked","expiresAt":"`+inOneHour()+`"}`, legacy)
	if _, err := (&Chain{}).Credentials(t.Context()); err == nil || !strings.Contains(err.Error(), "Session token not found") {
		t.Error(err)
	}
	write(t, `{"accessToken":"legacy","expiresAt":"2020-01-01T00:00:00Z"}`, legacy)
	if _, err := (&Chain{}).Credentials(t.Context()); err == nil || !strings.Contains(err.Error(), "expired") {
		t.Error(err)
	}
	write(t, `{"accessToken":"old","expiresAt":"2020-01-01T00:00:00Z","refreshToken":"r","clientId":"i","clientSecret":"s","registrationExpiresAt":"`+inOneHour()+`","region":"kept"}`, session)
	check(t, &Chain{Profile: "session"}, "renewed", "t")
	data, _ := os.ReadFile(session)
	for _, want := range []string{`"accessToken":"renewed"`, `"refreshToken":"next"`, `"region":"kept"`, `"clientId":"i"`} {
		if !strings.Contains(string(data), want) {
			t.Errorf("the stored token lacks %s: %s", want, data)
		}
	}
}

func TestProcess(t *testing.T) {
	if _, err := os.Stat("/bin/sh"); err != nil {
		t.Skip("needs a shell")
	}
	dir := isolate(t)
	write(t, `
[default]
credential_process = echo '{"Version":1,"AccessKeyId":"process","SecretAccessKey":"s","SessionToken":"t"}'
[profile failing]
credential_process = echo "please log in" >&2; exit 3
[profile chatty]
credential_process = echo secret
`, dir, "config")
	check(t, &Chain{}, "process", "t")
	if _, err := (&Chain{Profile: "failing"}).Credentials(t.Context()); err == nil || !strings.Contains(err.Error(), "please log in") {
		t.Error(err)
	}
	if _, err := (&Chain{Profile: "chatty"}).Credentials(t.Context()); err == nil || strings.Contains(err.Error(), "secret") {
		t.Error(err)
	}
}

func TestContainer(t *testing.T) {
	dir := isolate(t)
	url := serve(t, func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `{"AccessKeyId":%q,"SecretAccessKey":"s","Token":"t","Expiration":%q}`, r.URL.Path+r.Header.Get("Authorization"), inOneHour())
	})
	t.Setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", url+"/pod")
	check(t, &Chain{}, "/pod", "t")
	t.Setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN", "ignored")
	t.Setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", write(t, "-token\n", dir, "token"))
	check(t, &Chain{}, "/pod-token", "t")
	t.Setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://example.com/pod")
	if _, err := (&Chain{}).Credentials(t.Context()); err == nil || !strings.Contains(err.Error(), "neither local") {
		t.Error(err)
	}
}

func TestInstance(t *testing.T) {
	isolate(t)
	t.Setenv("AWS_EC2_METADATA_DISABLED", "")
	hasRole := true
	t.Setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", serve(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPut && r.URL.Path == "/latest/api/token" && r.Header.Get("X-Aws-Ec2-Metadata-Token-Ttl-Seconds") != "":
			fmt.Fprint(w, "session")
		case r.Header.Get("X-Aws-Ec2-Metadata-Token") != "session":
			w.WriteHeader(http.StatusUnauthorized)
		case !hasRole:
			w.WriteHeader(http.StatusNotFound)
		case r.URL.Path == "/latest/meta-data/iam/security-credentials/":
			fmt.Fprint(w, "server")
		case r.URL.Path == "/latest/meta-data/iam/security-credentials/server":
			fmt.Fprintf(w, `{"Code":"Success","AccessKeyId":"ec2","SecretAccessKey":"s","Token":"t","Expiration":%q}`, inOneHour())
		}
	}))
	check(t, &Chain{}, "ec2", "t")
	hasRole = false
	if _, err := (&Chain{}).Credentials(t.Context()); !errors.Is(err, ErrNoCredentials) {
		t.Error(err)
	}
}

type transport func(*http.Request) (*http.Response, error)

func (f transport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestCaching(t *testing.T) {
	dir := isolate(t)
	t.Setenv("AWS_WEB_IDENTITY_TOKEN_FILE", write(t, "token", dir, "token"))
	t.Setenv("AWS_ROLE_ARN", "role")
	synctest.Test(t, func(t *testing.T) {
		var calls atomic.Int32
		fail := false
		c := &Chain{HTTP: &http.Client{Transport: transport(func(r *http.Request) (*http.Response, error) {
			calls.Add(1)
			select {
			case <-time.After(time.Second):
			case <-r.Context().Done():
				return nil, r.Context().Err()
			}
			w := httptest.NewRecorder()
			if fail {
				w.WriteHeader(http.StatusInternalServerError)
			} else {
				fmt.Fprintf(w, stsAnswer, "AssumeRoleWithWebIdentity", fmt.Sprint("id", calls.Load()), inOneHour())
			}
			return w.Result(), nil
		})}}
		get := func(want string) {
			t.Helper()
			var wg sync.WaitGroup
			for range 10 {
				wg.Go(func() {
					if got, err := c.Credentials(context.Background()); got.AccessKeyID != want || err != nil {
						t.Errorf("got %q %v, want %q", got.AccessKeyID, err, want)
					}
				})
			}
			wg.Wait()
		}

		// A caller that gives up neither waits nor spoils the search of the others.
		ctx, cancel := context.WithTimeout(context.Background(), time.Millisecond)
		defer cancel()
		if _, err := c.Credentials(ctx); !errors.Is(err, context.DeadlineExceeded) {
			t.Error(err)
		}
		get("id2")
		time.Sleep(30 * time.Minute)
		get("id2")
		time.Sleep(26 * time.Minute) // less than five minutes left
		fail = true
		if got, err := c.Credentials(context.Background()); got.AccessKeyID != "id2" || err != nil {
			t.Error(got, err)
		}
		time.Sleep(5 * time.Minute)
		var wg sync.WaitGroup
		for range 10 { // which all get the error of one request
			wg.Go(func() {
				if _, err := c.Credentials(context.Background()); err == nil {
					t.Error("expired credentials were returned")
				}
			})
		}
		wg.Wait()
		fail = false
		get("id5")
	})
}

func TestEndpoint(t *testing.T) {
	isolate(t)
	for in, want := range map[[2]string]string{
		{"bedrock-runtime", "eu-west-1"}:  "https://bedrock-runtime.eu-west-1.amazonaws.com",
		{"sts", "cn-north-1"}:             "https://sts.cn-north-1.amazonaws.com.cn",
		{"portal.sso", "eusc-de-east-1"}:  "https://portal.sso.eusc-de-east-1.amazonaws.eu",
		{"bedrock-runtime", "us-gov-w-1"}: "https://bedrock-runtime.us-gov-w-1.amazonaws.com",
	} {
		if got := Endpoint(in[0], in[1]); got != want {
			t.Errorf("got %s, want %s", got, want)
		}
	}
	t.Setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "http://localhost:1/")
	if got := Endpoint("bedrock-runtime", "eu-west-1"); got != "http://localhost:1" {
		t.Error(got)
	}
}
