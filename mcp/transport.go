package mcp

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os/exec"
	"strings"
	"sync"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/llm"
)

// transport returns what a new connection is made with, and what a program it
// starts will write to stderr.
func (s *Server) transport(ctx context.Context) (sdk.Transport, *tail, error) {
	ways := 0
	for _, set := range []bool{s.Command != nil, s.URL != "", s.Transport != nil} {
		if set {
			ways++
		}
	}
	if ways != 1 {
		return nil, nil, errors.New("exactly one of Command, URL and Transport has to be set")
	}
	switch {
	case s.Transport != nil:
		t, err := s.Transport(ctx)
		if err == nil && t == nil {
			err = errors.New("the Transport function returned nil")
		}
		return t, nil, err
	case s.Command != nil:
		// A Cmd can be started only once.
		c := s.Command
		cmd := &exec.Cmd{
			Path: c.Path, Args: c.Args, Env: c.Env, Dir: c.Dir, Err: c.Err,
			Stderr: c.Stderr, ExtraFiles: c.ExtraFiles, SysProcAttr: c.SysProcAttr, WaitDelay: c.WaitDelay,
		}
		var stderr *tail
		if cmd.Stderr == nil {
			stderr = &tail{}
			cmd.Stderr = stderr
			if cmd.WaitDelay == 0 { // processes it has left behind can keep stderr open
				cmd.WaitDelay = time.Second
			}
		}
		return &sdk.CommandTransport{Command: cmd}, stderr, nil
	}

	u, err := url.Parse(s.URL)
	if err != nil {
		return nil, nil, errors.New("the URL is malformed") // the error would contain all of it
	}
	if u.Scheme != "http" && u.Scheme != "https" || u.Host == "" {
		return nil, nil, fmt.Errorf("the URL has to begin with https:// or http://, not %s://", u.Scheme)
	}
	client := s.httpClient(u)
	if s.sse(u) {
		if s.OAuth != nil {
			return nil, nil, llm.Unsupportedf("OAuth with the SSE transport")
		}
		return &sdk.SSEClientTransport{Endpoint: s.URL, HTTPClient: client}, nil, nil
	}
	if s.OAuth != nil && s.Token != "" {
		return nil, nil, errors.New("Token and OAuth cannot be used together")
	}
	return &sdk.StreamableClientTransport{Endpoint: s.URL, HTTPClient: client, OAuthHandler: s.OAuth}, nil, nil
}

func (s *Server) sse(u *url.URL) bool {
	return s.SSE || strings.HasSuffix(strings.TrimSuffix(u.Path, "/"), "/sse")
}

// headers returns what is sent with every request.
func (s *Server) headers() http.Header {
	h := s.Header.Clone()
	if s.Token != "" {
		if h == nil {
			h = http.Header{}
		}
		h.Set("Authorization", "Bearer "+s.Token)
	}
	return h
}

func (s *Server) httpClient(origin *url.URL) *http.Client {
	client := s.HTTP
	if client == nil {
		client = http.DefaultClient
	}
	h := s.headers()
	if len(h) == 0 {
		return client
	}
	c := *client
	c.Transport = &headerTransport{base: client.Transport, origin: origin, header: h}
	return &c
}

// headerTransport adds headers to requests to one origin. The server decides
// where some of the requests go, and must not get to send secrets elsewhere.
type headerTransport struct {
	base   http.RoundTripper
	origin *url.URL
	header http.Header
}

func (t *headerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	if r.URL.Scheme == t.origin.Scheme && strings.EqualFold(r.URL.Host, t.origin.Host) {
		r = r.Clone(r.Context())
		for name, values := range t.header {
			r.Header[http.CanonicalHeaderKey(name)] = values
		}
	}
	return base.RoundTrip(r)
}

// tail keeps the end of what is written to it.
type tail struct {
	mu   sync.Mutex
	data []byte
}

const tailSize = 2000

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.data = append(t.data, p...)
	if n := len(t.data) - tailSize; n > 0 {
		t.data = append(t.data[:0], t.data[n:]...)
	}
	return len(p), nil
}

func (t *tail) String() string {
	if t == nil {
		return ""
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return strings.TrimSpace(strings.ToValidUTF8(string(t.data), ""))
}
