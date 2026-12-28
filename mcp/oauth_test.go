package mcp

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/auth"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
	"golang.org/x/oauth2"
)

// oauth hands out a token once the server has asked for one.
type oauth struct{ token *string }

func (o oauth) TokenSource(context.Context) (oauth2.TokenSource, error) {
	if o.token == nil || *o.token == "" {
		return nil, nil
	}
	return oauth2.StaticTokenSource(&oauth2.Token{AccessToken: *o.token}), nil
}

func (o oauth) Authorize(_ context.Context, _ *http.Request, r *http.Response) error {
	r.Body.Close()
	*o.token = "fresh"
	return nil
}

var _ auth.OAuthHandler = oauth{}

func TestOAuth(t *testing.T) {
	srv := newServer(nil)
	h := sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil)
	web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer fresh" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		h.ServeHTTP(w, r)
	}))
	defer web.Close()
	s := &Server{URL: web.URL, OAuth: oauth{new("")}}
	defer s.Close()
	if _, text, err := call(t, s, "echo", `{"text":"hi"}`); err != nil || text != "echo: hi" {
		t.Fatal(text, err)
	}
}
