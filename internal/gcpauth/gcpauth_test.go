package gcpauth

import (
	"context"
	"crypto"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/pem"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// isolate keeps the tests away from the credentials of this machine.
func isolate(t *testing.T) {
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", "")
	t.Setenv("CLOUDSDK_CONFIG", t.TempDir())
	t.Setenv("GOOGLE_CLOUD_PROJECT", "")
	t.Setenv("GCLOUD_PROJECT", "")
	t.Setenv("GCE_METADATA_HOST", "127.0.0.1:1")
}

func reply(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(body))}
}

type server func(r *http.Request, form url.Values) *http.Response

func (s server) RoundTrip(r *http.Request) (*http.Response, error) {
	var form url.Values
	if r.Body != nil {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			return nil, err
		}
		if form, err = url.ParseQuery(string(body)); err != nil {
			return nil, err
		}
	}
	return s(r, form), nil
}

func TestServiceAccount(t *testing.T) {
	isolate(t)
	private, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	pkcs8, err := x509.MarshalPKCS8PrivateKey(private)
	if err != nil {
		t.Fatal(err)
	}
	for name, block := range map[string]*pem.Block{
		"PKCS 8": {Type: "PRIVATE KEY", Bytes: pkcs8},
		"PKCS 1": {Type: "RSA PRIVATE KEY", Bytes: x509.MarshalPKCS1PrivateKey(private)},
	} {
		t.Run(name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if got := r.FormValue("grant_type"); got != "urn:ietf:params:oauth:grant-type:jwt-bearer" {
					t.Error(got)
				}
				unsigned, signature, _ := cutLast(r.FormValue("assertion"), ".")
				digest := sha256.Sum256([]byte(unsigned))
				raw, err := base64.RawURLEncoding.DecodeString(signature)
				if err != nil {
					t.Error(err)
				}
				if err := rsa.VerifyPKCS1v15(&private.PublicKey, crypto.SHA256, digest[:], raw); err != nil {
					t.Error(err)
				}
				header, claims, _ := strings.Cut(unsigned, ".")
				if got := decode(t, header); got["alg"] != "RS256" || got["kid"] != "key-1" {
					t.Error(got)
				}
				got := decode(t, claims)
				if got["iss"] != "robot@example.test" || got["scope"] != scope || got["aud"] != "http://"+r.Host+"/token" || got["exp"].(float64)-got["iat"].(float64) != 3600 {
					t.Error(got)
				}
				w.Write([]byte(`{"access_token":"abc","expires_in":3599,"token_type":"Bearer"}`))
			}))
			defer srv.Close()
			c := Credentials{HTTP: srv.Client(), JSON: jsonx.MustMarshal(map[string]any{
				"type": "service_account", "project_id": "my-project", "private_key_id": "key-1", "client_email": "robot@example.test",
				"private_key": string(pem.EncodeToMemory(block)), "token_uri": srv.URL + "/token",
			})}
			if got, err := c.Token(t.Context()); err != nil || got != "abc" {
				t.Error(got, err)
			}
			if got, err := c.Project(t.Context()); err != nil || got != "my-project" {
				t.Error(got, err)
			}
		})
	}
}

func cutLast(s, sep string) (string, string, bool) {
	i := strings.LastIndex(s, sep)
	return s[:max(i, 0)], s[i+1:], i >= 0
}

func decode(t *testing.T, s string) map[string]any {
	t.Helper()
	raw, err := base64.RawURLEncoding.DecodeString(s)
	if err != nil {
		t.Error(err)
	}
	var out map[string]any
	if err := jsonx.Unmarshal(raw, &out); err != nil {
		t.Error(err)
	}
	return out
}

const user = `{"type":"authorized_user","client_id":"id","client_secret":"secret","refresh_token":"refresh","quota_project_id":"billed"}`

func TestUser(t *testing.T) {
	isolate(t)
	file := filepath.Join(os.Getenv("CLOUDSDK_CONFIG"), "application_default_credentials.json")
	if err := os.WriteFile(file, []byte(user), 0o600); err != nil {
		t.Fatal(err)
	}
	c := Credentials{HTTP: &http.Client{Transport: server(func(r *http.Request, form url.Values) *http.Response {
		if r.URL.String() != tokenServer || form.Encode() != "client_id=id&client_secret=secret&grant_type=refresh_token&refresh_token=refresh" {
			t.Error(r.URL, form)
		}
		return reply(200, `{"access_token":"abc","expires_in":3599}`)
	})}}
	r, _ := http.NewRequest(http.MethodPost, "https://example.test", nil)
	if err := c.Authorize(t.Context(), r, nil); err != nil {
		t.Fatal(err)
	}
	if r.Header.Get("Authorization") != "Bearer abc" || r.Header.Get("X-Goog-User-Project") != "billed" {
		t.Error(r.Header)
	}
	if got, err := c.Project(t.Context()); err != nil || got != "billed" {
		t.Error(got, err)
	}
	t.Setenv("GOOGLE_CLOUD_PROJECT", "other")
	if got, err := c.Project(t.Context()); err != nil || got != "other" {
		t.Error(got, err)
	}
}

func TestMetadataServer(t *testing.T) {
	isolate(t)
	t.Setenv("GCE_METADATA_HOST", "metadata.test")
	c := Credentials{HTTP: &http.Client{Transport: server(func(r *http.Request, _ url.Values) *http.Response {
		if r.Header.Get("Metadata-Flavor") != "Google" {
			t.Error(r.Header)
		}
		switch r.URL.String() {
		case "http://metadata.test/computeMetadata/v1/instance/service-accounts/default/token":
			return reply(200, `{"access_token":"abc","expires_in":3599}`)
		case "http://metadata.test/computeMetadata/v1/project/project-id":
			return reply(200, "my-project")
		}
		return reply(404, "")
	})}}
	if got, err := c.Token(t.Context()); err != nil || got != "abc" {
		t.Error(got, err)
	}
	if got, err := c.Project(t.Context()); err != nil || got != "my-project" {
		t.Error(got, err)
	}
}

func TestTokenIsShared(t *testing.T) {
	isolate(t)
	synctest.Test(t, func(t *testing.T) {
		var requests atomic.Int32
		c := Credentials{JSON: []byte(user), HTTP: &http.Client{Transport: server(func(*http.Request, url.Values) *http.Response {
			time.Sleep(time.Second)
			switch requests.Add(1) {
			case 1:
				return reply(200, `{"access_token":"first","expires_in":3600}`)
			case 2:
				return reply(503, `{"error":"unavailable"}`)
			}
			return reply(200, `{"access_token":"second","expires_in":3600}`)
		})}}
		want := func(token string, count int32) {
			t.Helper()
			var wg sync.WaitGroup
			for range 10 {
				wg.Go(func() {
					if got, err := c.Token(t.Context()); err != nil || got != token {
						t.Error(got, err)
					}
				})
			}
			wg.Wait()
			if got := requests.Load(); got != count {
				t.Errorf("%d requests, expected %d", got, count)
			}
		}

		// Whoever asked first can give up without harm to the others.
		ctx, cancel := context.WithTimeout(t.Context(), time.Millisecond)
		defer cancel()
		if _, err := c.Token(ctx); !errors.Is(err, context.DeadlineExceeded) {
			t.Error(err)
		}
		want("first", 1)
		time.Sleep(30 * time.Minute)
		want("first", 1)
		time.Sleep(27 * time.Minute)
		want("first", 2) // no new token yet, but the old one is still valid
		want("second", 3)
	})
}

func TestErrors(t *testing.T) {
	isolate(t)
	for name, x := range map[string]struct {
		json    string
		status  int
		body    string
		kind    error
		message string
	}{
		"revoked":     {user, 400, `{"error":"invalid_grant","error_description":"Token has been expired or revoked."}`, llm.ErrAuth, "invalid_grant: Token has been expired or revoked."},
		"unavailable": {user, 503, ``, llm.ErrOverloaded, "HTTP 503"},
		"no token":    {user, 200, `{"id_token":"abc"}`, llm.ErrBadResponse, "did not send a token"},
		"other type":  {`{"type":"external_account"}`, 0, ``, llm.ErrAuth, "external_account"},
		"no JSON":     {`hunter2`, 0, ``, llm.ErrAuth, "not valid JSON"},
		"no key":      {`{"type":"service_account","private_key":"hunter2"}`, 0, ``, llm.ErrAuth, "PEM"},
		"nothing":     {``, 404, ``, llm.ErrAuth, "no Google Cloud credentials"},
	} {
		t.Run(name, func(t *testing.T) {
			c := Credentials{JSON: []byte(x.json), HTTP: &http.Client{Transport: server(func(*http.Request, url.Values) *http.Response {
				if x.status == 0 {
					t.Error("a request was sent")
				}
				return reply(x.status, x.body)
			})}}
			_, err := c.Token(t.Context())
			if !errors.Is(err, x.kind) || !strings.Contains(err.Error(), x.message) || strings.Contains(err.Error(), "hunter2") {
				t.Error(err)
			}
		})
	}
	t.Setenv("GOOGLE_APPLICATION_CREDENTIALS", filepath.Join(t.TempDir(), "missing.json"))
	if _, err := new(Credentials).Token(t.Context()); !errors.Is(err, llm.ErrAuth) || !strings.Contains(err.Error(), "missing.json") {
		t.Error(err)
	}
}
