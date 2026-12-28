package mcp

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"strings"
	"sync/atomic"
	"testing"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/tool"
)

func TestPreferNative(t *testing.T) {
	const address = "https://mcp.example.com/mcp"
	able := func(p *llm.Profile) { p.NativeTools = []string{native.KindMCP} }
	for _, c := range []struct {
		name   string
		server *Server
		model  func(*llm.Profile)
		native bool
	}{
		{"both can", &Server{URL: address, Token: "t", AllowedTools: []string{"known"}}, able, true},
		{"model cannot", &Server{URL: address}, func(*llm.Profile) {}, false},
		{"not together with other tools", &Server{URL: address}, func(p *llm.Profile) { able(p); p.NativeAlone = true }, false},
		{"program", &Server{Command: exec.Command("x")}, able, false},
		{"headers", &Server{URL: address, Header: http.Header{"X": {"y"}}}, able, false},
		{"functions", &Server{URL: address, OnLog: func(context.Context, *sdk.LoggingMessageParams) {}}, able, false},
		{"unencrypted", &Server{URL: "http://mcp.example.com"}, able, false},
		{"this computer", &Server{URL: "https://localhost/mcp"}, able, false},
		{"internal name", &Server{URL: "https://tools.internal/mcp"}, able, false},
		{"internal address", &Server{URL: "https://10.0.0.1/mcp"}, able, false},
		{"public address", &Server{URL: "https://8.8.8.8/mcp"}, able, true},
		{"malformed", &Server{URL: "https://a b/"}, able, false},
	} {
		c.server.KnownTools = []*sdk.Tool{{Name: "known"}}
		m := agenttest.Script(agenttest.Text("done"))
		c.model(&m.ModelInfo.Profile)
		if _, err := newAgent(t, m, PreferNative(c.server, tool.Prefix(c.server, "x_"))).Run(t.Context(), "go"); err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		p := m.Prompts()[0]
		if c.native {
			if len(p.Tools) != 0 || len(p.NativeTools) != 1 {
				t.Errorf("%s: %+v", c.name, p)
				continue
			}
			got := p.NativeTools[0].(*native.MCP)
			if got.URL != c.server.URL || got.Token != c.server.Token || len(got.AllowedTools) != len(c.server.AllowedTools) || strings.Contains(got.Name, ".") {
				t.Errorf("%s: %+v", c.name, got)
			}
		} else if len(p.Tools) != 1 || p.Tools[0].Name != "x_known" || len(p.NativeTools) != 0 {
			t.Errorf("%s: %+v", c.name, p)
		}
	}
}

func TestPreferNativeInstructions(t *testing.T) {
	s, _ := connected(t, newServer(&sdk.ServerOptions{Instructions: "Speak up."}), "")
	s.TrustInstructions = true
	m := agenttest.Script(agenttest.Text("done"))
	if _, err := newAgent(t, m, PreferNative(s, nil)).Run(t.Context(), "go"); err != nil {
		t.Fatal(err)
	}
	if p := m.Prompts()[0]; len(p.Instructions) != 1 || len(p.Tools) != 1 {
		t.Errorf("%+v", p)
	}
	if text, err := (&fallback{s, tool.List{}}).Instructions(t.Context()); text != "" || err != nil {
		t.Errorf("%q, %v", text, err)
	}
}

func TestPerRun(t *testing.T) {
	noLeaks(t)
	srv := newServer(&sdk.ServerOptions{Instructions: "Speak up."})
	add(srv, "who", func(_ context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		return text(r.Extra.Header.Get("Authorization")), nil
	})
	web := httptest.NewServer(sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil))
	defer web.Close()
	var opened atomic.Int32
	var last *Server
	open := func(ctx context.Context) (*Server, error) {
		opened.Add(1)
		s := &Server{URL: web.URL, Token: deps.From[string](ctx), TrustInstructions: true}
		last = s
		return s, nil
	}
	prefixed := func(set tool.Set) tool.Set { return tool.Prefix(set, "my_") }
	for _, user := range []string{"ada", "bob"} {
		m := agenttest.Script(agenttest.Call("my_who", `{}`), agenttest.Text("done"))
		if _, err := newAgent(t, m, PerRun(open, prefixed)).Run(t.Context(), "go", agent.Deps(user)); err != nil {
			t.Fatal(err)
		}
		if r := lastResult(m); r.Text != "Bearer "+user {
			t.Errorf("%+v", r)
		}
		if i := m.Prompts()[0].Instructions; len(i) != 1 {
			t.Errorf("instructions = %+v", i)
		}
		if last.life.Err() == nil {
			t.Error("the server was not closed")
		}
	}
	if opened.Load() != 2 {
		t.Errorf("opened %d times", opened.Load())
	}

	// Load on demand: the server is not opened before, and closed all the same.
	m := agenttest.Script(agenttest.Call("load_capability", `{"id":"people"}`), agenttest.Call("who", `{}`), agenttest.Text("done"))
	if _, err := newAgent(t, m, agent.OnDemand("people", "Who is who", PerRun(open, nil))).Run(t.Context(), "go", agent.Deps("eve")); err != nil {
		t.Fatal(err)
	}
	if r := lastResult(m); r.Text != "Bearer eve" || opened.Load() != 3 {
		t.Errorf("%+v, opened %d times", r, opened.Load())
	}
	last.wg.Wait()

	broken := PerRun(func(context.Context) (*Server, error) { return nil, errors.New("who are you?") }, nil)
	_, err := newAgent(t, agenttest.Script(), broken).Run(t.Context(), "go")
	if err == nil || !strings.Contains(err.Error(), "who are you?") {
		t.Errorf("err = %v", err)
	}
}

func TestSpec(t *testing.T) {
	noLeaks(t)
	t.Setenv("MCP_TOKEN", "t0ken")
	srv := newServer(nil)
	add(srv, "who", func(_ context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		return text(r.Extra.Header.Get("Authorization") + r.Extra.Header.Get("X-Team")), nil
	})
	web := httptest.NewServer(sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil))
	defer web.Close()
	m := agenttest.Script(agenttest.Call("x_who", `{}`), agenttest.Text("done"))
	s, err := spec.Parse([]byte(`{"use": [{"mcp": {"url": "` + web.URL + `", "token": {"env": "MCP_TOKEN"}, "headers": {"X-Team": "blue"}, "prefix": "x_", "tools": ["who"], "native": true}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var r spec.Registry
	Register(&r, nil)
	opts, err := r.Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := newAgent(t, m, opts...).Run(t.Context(), "go"); err != nil {
		t.Fatal(err)
	}
	if got := lastResult(m); got.Text != "Bearer t0kenblue" || len(m.Prompts()[0].Tools) != 1 {
		t.Errorf("%+v", got)
	}
}

func TestSpecCommand(t *testing.T) {
	noLeaks(t)
	t.Setenv("MCP_TOKEN", "t0ken")
	s, err := spec.Parse([]byte(`{"use": [{"mcp": {"command": "server", "args": ["-v"], "env": {"MCP_TEST_SERVER": "ok", "API_KEY": {"env": "MCP_TOKEN"}}}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var r spec.Registry
	Register(&r, func(c *exec.Cmd) error {
		if c.Args[0] != "server" {
			return errors.New("unknown program")
		}
		c.Path, c.Err = child("ok").Path, nil
		return nil
	})
	opts, err := r.Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	m := agenttest.Script(agenttest.Call("env", `{}`), agenttest.Text("done"))
	if _, err := newAgent(t, m, opts...).Run(t.Context(), "go"); err != nil {
		t.Fatal(err)
	}
	if got := lastResult(m).Text; !strings.Contains(got, "API_KEY=t0ken") || strings.Contains(got, "MCP_TOKEN") {
		t.Errorf("environment: %s", got)
	}
}

func TestSpecRefuses(t *testing.T) {
	var none, some spec.Registry
	Register(&none, nil)
	Register(&some, func(c *exec.Cmd) error {
		if c.Args[0] == "rm" {
			return errors.New("too dangerous")
		}
		return nil
	})
	for _, c := range []struct{ config, want string }{
		{`{}`, "either url or command"},
		{`{"url": "https://a.example", "command": "x"}`, "either url or command"},
		{`{"command": "x"}`, "not allowed here"},
		{`{"url": "file:///etc/passwd"}`, "has to begin with"},
		{`{"url": "https://me:pw@a.example"}`, "contains a password"},
		{`{"url": "https://a.example?api_key=5"}`, "looks like a secret"},
		{`{"url": "https://a b.example"}`, "malformed"},
		{`{"url": "https://a.example", "args": ["x"]}`, "for servers with a command"},
		{`{"url": "https://a.example", "headers": {"Authorization": "Bearer x"}}`, "take it from the environment"},
		{`{"url": "https://a.example", "headers": {"X": {"env": "MCP_NOT_SET"}}}`, "MCP_NOT_SET is not set"},
		{`{"url": "https://a.example", "token": {"env": "MCP_NOT_SET"}}`, "MCP_NOT_SET is not set"},
		{`{"url": "https://a.example", "token": "x"}`, "token"},
		{`{"url": "https://a.example", "color": "red"}`, "color"},
	} {
		if err := configure(t, &none, c.config); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", c.config, err)
		}
	}
	for _, c := range []struct{ config, want string }{
		{`{"command": "rm"}`, "too dangerous"},
		{`{"command": "x", "env": {"DB_PASSWORD": "x"}}`, "take it from the environment"},
		{`{"command": "x", "native": true}`, "for servers with a url"},
	} {
		if err := configure(t, &some, c.config); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", c.config, err)
		}
	}
	if err := configure(t, &some, `{"command": "x"}`); err != nil {
		t.Error(err)
	}
}

func configure(t *testing.T, r *spec.Registry, config string) error {
	t.Helper()
	s, err := spec.Parse([]byte(`{"use": [{"mcp": ` + config + `}]}`))
	if err == nil {
		_, err = r.Options(t.Context(), s)
	}
	return err
}
