// Package gcpauth obtains access tokens for Google Cloud.
package gcpauth

import (
	"cmp"
	"context"
	"crypto"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

const (
	scope         = "https://www.googleapis.com/auth/cloud-platform"
	tokenServer   = "https://oauth2.googleapis.com/token"
	metadataHost  = "169.254.169.254"
	refreshBefore = 4 * time.Minute // Google hands out new tokens from about then on
	refreshLimit  = 30 * time.Second
)

// Credentials obtains access tokens and keeps them until they expire. The zero
// value uses the application default credentials: the file named by
// GOOGLE_APPLICATION_CREDENTIALS, the one written by "gcloud auth
// application-default login", or the metadata server of the machine. It is
// safe for concurrent use and must not be copied after the first use.
type Credentials struct {
	// JSON is the key of a service account, or the credentials of a user, in
	// place of the application default credentials.
	JSON []byte
	// HTTP reaches the token server. The default is a client of its own.
	HTTP *http.Client

	mu      sync.Mutex
	key     *key // nil until it has been read
	token   token
	pending *refresh
}

// key is the content of a credentials file. An empty Type stands for the
// metadata server.
type key struct {
	Type         string `json:"type"`
	ProjectID    string `json:"project_id"`
	QuotaProject string `json:"quota_project_id"`

	// For a service account.
	Email      string `json:"client_email"`
	KeyID      string `json:"private_key_id"`
	PrivateKey string `json:"private_key"`
	TokenURI   string `json:"token_uri"`

	// For a user.
	ClientID     string `json:"client_id"`
	ClientSecret string `json:"client_secret"`
	RefreshToken string `json:"refresh_token"`
}

type token struct {
	text    string
	expires time.Time
}

// refresh is a request for a token that several callers can wait for.
type refresh struct {
	done chan struct{}
	err  error
}

// Token returns an access token that is valid for some minutes at least.
func (c *Credentials) Token(ctx context.Context) (string, error) {
	c.mu.Lock()
	if time.Until(c.token.expires) > refreshBefore {
		defer c.mu.Unlock()
		return c.token.text, nil
	}
	r := c.pending
	if r == nil {
		// The refresh serves everyone who is waiting, so it goes on when this
		// caller gives up.
		r = &refresh{done: make(chan struct{})}
		c.pending = r
		go c.refresh(context.WithoutCancel(ctx), r)
	}
	c.mu.Unlock()

	select {
	case <-ctx.Done():
		return "", context.Cause(ctx)
	case <-r.done:
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if r.err != nil && time.Now().After(c.token.expires) { // an old token may still do
		return "", r.err
	}
	return c.token.text, nil
}

func (c *Credentials) refresh(ctx context.Context, r *refresh) {
	ctx, cancel := context.WithTimeout(ctx, refreshLimit)
	defer cancel()
	k, err := c.load()
	var t token
	if err == nil {
		t, err = c.fetch(ctx, k)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err == nil {
		c.token = t
	}
	r.err = err
	c.pending = nil
	close(r.done)
}

// Project returns the project the credentials belong to, or "" if they do not
// tell. The environment variable GOOGLE_CLOUD_PROJECT takes precedence.
func (c *Credentials) Project(ctx context.Context) (string, error) {
	if p := cmp.Or(os.Getenv("GOOGLE_CLOUD_PROJECT"), os.Getenv("GCLOUD_PROJECT")); p != "" {
		return p, nil
	}
	k, err := c.load()
	if err != nil {
		return "", err
	}
	if k.Type != "" {
		return cmp.Or(k.ProjectID, k.QuotaProject), nil
	}
	body, err := c.metadata(ctx, "project/project-id")
	return strings.TrimSpace(string(body)), err
}

// Authorize adds a token to a request. It fits httpx.Client.Authorize.
func (c *Credentials) Authorize(ctx context.Context, r *http.Request, _ []byte) error {
	t, err := c.Token(ctx)
	if err != nil {
		return err
	}
	r.Header.Set("Authorization", "Bearer "+t)
	if k, err := c.load(); err == nil && k.QuotaProject != "" && r.Header.Get("X-Goog-User-Project") == "" {
		r.Header.Set("X-Goog-User-Project", k.QuotaProject)
	}
	return nil
}

// load reads the credentials the first time it is called.
func (c *Credentials) load() (*key, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.key != nil {
		return c.key, nil
	}
	data, source := c.JSON, "the given credentials"
	if len(data) == 0 {
		var err error
		if data, source, err = defaultFile(); err != nil {
			return nil, fmt.Errorf("%w: %w", llm.ErrAuth, err)
		}
	}
	k := &key{}
	if len(data) > 0 {
		if err := jsonx.Unmarshal(data, k); err != nil {
			return nil, fmt.Errorf("%w: %s are not valid JSON", llm.ErrAuth, source) // the error could show a secret
		}
		if k.Type != "service_account" && k.Type != "authorized_user" {
			return nil, fmt.Errorf("%w: %s have the type %q; only service_account and authorized_user are supported", llm.ErrAuth, source, k.Type)
		}
	}
	c.key = k
	return k, nil
}

// defaultFile reads the file of the application default credentials. If there
// is none, it returns nothing.
func defaultFile() (data []byte, name string, err error) {
	if name = os.Getenv("GOOGLE_APPLICATION_CREDENTIALS"); name != "" {
		data, err = os.ReadFile(name)
		return data, "the credentials in " + name, err
	}
	dir := os.Getenv("CLOUDSDK_CONFIG")
	if dir == "" {
		if runtime.GOOS == "windows" {
			dir = filepath.Join(os.Getenv("APPDATA"), "gcloud")
		} else if home, err := os.UserHomeDir(); err == nil {
			dir = filepath.Join(home, ".config", "gcloud")
		}
	}
	name = filepath.Join(dir, "application_default_credentials.json")
	data, err = os.ReadFile(name)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, "", nil
	}
	return data, "the credentials in " + name, err
}

func (c *Credentials) fetch(ctx context.Context, k *key) (token, error) {
	form := url.Values{}
	switch k.Type {
	case "service_account":
		assertion, err := k.assertion(time.Now())
		if err != nil {
			return token{}, fmt.Errorf("%w: %w", llm.ErrAuth, err)
		}
		form.Set("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer")
		form.Set("assertion", assertion)
	case "authorized_user":
		form.Set("grant_type", "refresh_token")
		form.Set("client_id", k.ClientID)
		form.Set("client_secret", k.ClientSecret)
		form.Set("refresh_token", k.RefreshToken)
	default:
		body, err := c.metadata(ctx, "instance/service-accounts/default/token")
		if err != nil {
			return token{}, err
		}
		return parseToken(body)
	}
	body, err := c.do(ctx, httpx.Request{Path: cmp.Or(k.TokenURI, tokenServer), Body: []byte(form.Encode()), Type: "application/x-www-form-urlencoded"})
	if err != nil {
		return token{}, err
	}
	return parseToken(body)
}

func parseToken(body []byte) (token, error) {
	var t struct {
		AccessToken string `json:"access_token"`
		ExpiresIn   int    `json:"expires_in"`
	}
	if err := jsonx.Unmarshal(body, &t); err != nil || t.AccessToken == "" {
		return token{}, fmt.Errorf("%w: the token server did not send a token", llm.ErrBadResponse)
	}
	return token{t.AccessToken, time.Now().Add(time.Duration(t.ExpiresIn) * time.Second)}, nil
}

// metadata asks the server that tells a machine at Google about itself.
func (c *Credentials) metadata(ctx context.Context, path string) ([]byte, error) {
	host := cmp.Or(os.Getenv("GCE_METADATA_HOST"), metadataHost)
	body, err := c.do(ctx, httpx.Request{
		Method: http.MethodGet, Path: "http://" + host + "/computeMetadata/v1/" + path,
		Header: http.Header{"Metadata-Flavor": {"Google"}}, Settings: llm.Settings{Timeout: 5 * time.Second},
	})
	if err != nil { // most likely this is not a machine at Google
		return nil, fmt.Errorf("%w: there are no Google Cloud credentials, and the metadata server cannot be used: %v", llm.ErrAuth, err)
	}
	return body, nil
}

func (c *Credentials) do(ctx context.Context, req httpx.Request) ([]byte, error) {
	client := httpx.Client{Provider: "Google Cloud authentication", HTTP: c.HTTP, Classify: func(e *llm.APIError) {
		if e.Kind == llm.ErrInvalidRequest { // such as invalid_grant for a revoked token
			e.Kind = llm.ErrAuth
		}
		var body struct {
			Description string `json:"error_description"`
		}
		if jsonx.Unmarshal(e.Body, &body) == nil && body.Description != "" {
			e.Message += ": " + body.Description
		}
	}}
	resp, err := client.Do(ctx, req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	return io.ReadAll(io.LimitReader(resp.Body, 1<<20))
}

// assertion signs a statement with which a service account asks for a token.
func (k *key) assertion(now time.Time) (string, error) {
	block, _ := pem.Decode([]byte(k.PrivateKey))
	if block == nil {
		return "", errors.New("the service account has no private key in PEM format")
	}
	var private *rsa.PrivateKey
	if parsed, err := x509.ParsePKCS8PrivateKey(block.Bytes); err == nil {
		private, _ = parsed.(*rsa.PrivateKey)
	} else if private, err = x509.ParsePKCS1PrivateKey(block.Bytes); err != nil {
		return "", errors.New("the private key of the service account cannot be read")
	}
	if private == nil {
		return "", errors.New("the private key of the service account is not an RSA key")
	}
	part := func(v any) string { return base64.RawURLEncoding.EncodeToString(jsonx.MustMarshal(v)) }
	unsigned := part(map[string]any{"alg": "RS256", "typ": "JWT", "kid": k.KeyID}) + "." + part(map[string]any{
		"iss": k.Email, "scope": scope, "aud": cmp.Or(k.TokenURI, tokenServer),
		"iat": now.Unix(), "exp": now.Add(time.Hour).Unix(),
	})
	digest := sha256.Sum256([]byte(unsigned))
	signature, err := rsa.SignPKCS1v15(rand.Reader, private, crypto.SHA256, digest[:])
	if err != nil {
		return "", err
	}
	return unsigned + "." + base64.RawURLEncoding.EncodeToString(signature), nil
}
