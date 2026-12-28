package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// TestMain turns the test binary into an MCP server when a test starts it as one.
func TestMain(m *testing.M) {
	switch os.Getenv("MCP_TEST_SERVER") {
	case "":
		os.Exit(m.Run())
	case "broken":
		fmt.Fprintln(os.Stderr, "no database")
		os.Exit(3)
	case "service":
		if err := (&Service{Tools: agenttestTool("hello", "hi")}).Run(context.Background(), nil); err != nil {
			os.Exit(1)
		}
	default:
		s := newServer(nil)
		add(s, "env", func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			return text(strings.Join(os.Environ(), "\n")), nil
		})
		add(s, "exit", func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			os.Exit(1)
			return nil, nil
		})
		if err := s.Run(context.Background(), &sdk.StdioTransport{}); err != nil {
			os.Exit(1)
		}
	}
}

const legacy = "2025-11-25"

// both runs a test with either generation of the protocol.
func both(t *testing.T, test func(t *testing.T, version string)) {
	for _, v := range []string{legacy, modernVersion} {
		t.Run(v, func(t *testing.T) { test(t, v) })
	}
}

func newServer(o *sdk.ServerOptions) *sdk.Server {
	s := sdk.NewServer(&sdk.Implementation{Name: "test", Version: "1"}, o)
	add(s, "echo", func(_ context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		var in struct{ Text string }
		if err := json.Unmarshal(r.Params.Arguments, &in); err != nil {
			return nil, err
		}
		return text("echo: " + in.Text), nil
	})
	return s
}

func add(s *sdk.Server, name string, h sdk.ToolHandler) {
	s.AddTool(&sdk.Tool{Name: name, Description: "Does " + name + ".", InputSchema: map[string]any{
		"type": "object", "properties": map[string]any{"text": map[string]any{"type": "string"}},
	}}, h)
}

func text(s string) *sdk.CallToolResult {
	return &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: s}}}
}

// connected returns a client of s. It counts the connections.
func connected(t *testing.T, s *sdk.Server, version string) (*Server, *atomic.Int32) {
	t.Helper()
	n := new(atomic.Int32)
	c := &Server{Name: "test", ProtocolVersion: version, Transport: func(context.Context) (sdk.Transport, error) {
		n.Add(1)
		client, server := sdk.NewInMemoryTransports()
		_, err := s.Connect(context.Background(), server, nil)
		return client, err
	}}
	t.Cleanup(func() { c.Close() })
	return c, n
}

// noLeaks fails the test if goroutines are left when everything was cleaned up.
func noLeaks(t *testing.T) {
	before := runtime.NumGoroutine()
	t.Cleanup(func() {
		http.DefaultTransport.(*http.Transport).CloseIdleConnections()
		for range 300 {
			if runtime.NumGoroutine() <= before {
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
		buf := make([]byte, 1<<20)
		t.Errorf("%d goroutines before, %d after:\n%s", before, runtime.NumGoroutine(), buf[:runtime.Stack(buf, true)])
	})
}

// abandon ends the sessions that nobody could end because the server was made
// unreachable.
func abandon(t *testing.T, s *sdk.Server) {
	t.Cleanup(func() {
		for session := range s.Sessions() {
			session.Close()
		}
	})
}

func names(tools []tool.Tool) (out []string) {
	for _, t := range tools {
		out = append(out, t.Name)
	}
	return out
}

func find(t *testing.T, s tool.Set, name string) tool.Tool {
	t.Helper()
	tools, err := s.Tools(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range tools {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("no tool %s among %v", name, names(tools))
	return tool.Tool{}
}

// call calls a tool the way an agent does.
func call(t *testing.T, s tool.Set, name, args string) (tool.Result, string, error) {
	t.Helper()
	v, err := find(t, s, name).Handler(t.Context(), []byte(args))
	if err != nil {
		return tool.Result{}, "", err
	}
	r, text, err := tool.Render(v)
	if err != nil {
		t.Fatal(err)
	}
	return r, text, nil
}

func newAgent(t *testing.T, m llm.Model, opts ...agent.Option) *agent.Agent[string] {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// lastResult returns the result the model has read last.
func lastResult(m *agenttest.Model) *llm.ToolResultPart {
	prompts := m.Prompts()
	msgs := prompts[len(prompts)-1].Messages
	for _, p := range msgs[len(msgs)-1].(*llm.Request).Parts {
		if r, ok := p.(*llm.ToolResultPart); ok {
			return r
		}
	}
	return nil
}

func TestAgentUsesServer(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		s, connections := connected(t, newServer(&sdk.ServerOptions{Instructions: "Speak up."}), version)
		m := agenttest.Script(agenttest.Call("fs_echo", `{"text":"hi"}`), agenttest.Text("done"))
		a := newAgent(t, m, agent.Tools(tool.Prefix(s, "fs_")))
		if n := connections.Load(); n != 0 {
			t.Fatalf("%d connections before the first run", n)
		}
		res, err := a.Run(t.Context(), "go")
		if err != nil {
			t.Fatal(err)
		}
		if res.Output != "done" || lastResult(m).Text != "echo: hi" {
			t.Errorf("output %q, result %q", res.Output, lastResult(m).Text)
		}
		p := m.Prompts()[0]
		if len(p.Tools) != 1 || p.Tools[0].Name != "fs_echo" || p.Tools[0].Description != "Does echo." || len(p.Tools[0].Parameters.Properties) != 1 {
			t.Errorf("tools = %+v", p.Tools)
		}
		if len(p.Instructions) != 0 {
			t.Errorf("instructions of a server nobody trusts: %+v", p.Instructions)
		}
		if n := connections.Load(); n != 1 {
			t.Errorf("%d connections", n)
		}
	})
}

func TestInstructions(t *testing.T) {
	s, _ := connected(t, newServer(&sdk.ServerOptions{Instructions: "Speak up."}), "")
	s.TrustInstructions = true
	m := agenttest.Script(agenttest.Text("done"))
	if _, err := newAgent(t, m, agent.Tools(tool.Prefix(s, "x_"))).Run(t.Context(), "go"); err != nil {
		t.Fatal(err)
	}
	if i := m.Prompts()[0].Instructions; len(i) != 1 || i[0].Text != "Speak up." {
		t.Errorf("instructions = %+v", i)
	}
}

func TestConcurrentRunsShareConnection(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		s, connections := connected(t, newServer(nil), version)
		var wg sync.WaitGroup
		for i := range 20 {
			wg.Go(func() {
				m := agenttest.Script(agenttest.Call("echo", fmt.Sprintf(`{"text":"%d"}`, i)), agenttest.Text("done"))
				a, err := agent.New[string](m, agent.Tools(s))
				if err == nil {
					_, err = a.Run(t.Context(), "go")
				}
				if err != nil {
					t.Error(err)
				} else if got := lastResult(m).Text; got != fmt.Sprintf("echo: %d", i) {
					t.Errorf("run %d got %q", i, got)
				}
			})
		}
		wg.Wait()
		if n := connections.Load(); n != 1 {
			t.Errorf("%d connections", n)
		}
	})
}

func TestReconnect(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		srv := newServer(nil)
		s, connections := connected(t, srv, version)
		if _, text, err := call(t, s, "echo", `{"text":"1"}`); err != nil || text != "echo: 1" {
			t.Fatal(text, err)
		}
		s.mu.Lock()
		noticed := s.current.ctx.Done()
		s.mu.Unlock()
		for session := range srv.Sessions() {
			session.Close()
		}
		<-noticed
		if _, text, err := call(t, s, "echo", `{"text":"2"}`); err != nil || text != "echo: 2" {
			t.Fatal(text, err)
		}
		if n := connections.Load(); n != 2 {
			t.Errorf("%d connections", n)
		}
	})
}

// A call is repeated on a new connection only if that is harmless.
func TestConnectionLostDuringCall(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		srv := newServer(nil)
		var calls atomic.Int32
		var cut func()
		over := make(chan bool)
		h := func(ctx context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			if calls.Add(1) == 1 {
				cut()
				<-over
			}
			return text("again"), nil
		}
		add(srv, "write", h)
		srv.AddTool(&sdk.Tool{Name: "read", InputSchema: map[string]any{"type": "object"}, Annotations: &sdk.ToolAnnotations{ReadOnlyHint: true}}, h)
		s := &Server{ProtocolVersion: version, Transport: func(context.Context) (sdk.Transport, error) {
			here, there := net.Pipe()
			cut = func() { here.Close() }
			_, err := srv.Connect(context.Background(), &sdk.IOTransport{Reader: there, Writer: there}, nil)
			return &sdk.IOTransport{Reader: here, Writer: here}, err
		}}
		defer s.Close()
		defer close(over)
		_, _, err := call(t, s, "write", `{}`)
		if !errors.Is(err, sdk.ErrConnectionClosed) || !strings.Contains(err.Error(), "unknown whether") {
			t.Errorf("err = %v", err)
		}
		calls.Store(0)
		if _, text, err := call(t, s, "read", `{}`); err != nil || text != "again" {
			t.Errorf("%q, %v", text, err)
		}
	})
}

func TestCancellationReachesServer(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		srv := newServer(nil)
		started, stopped := make(chan bool), make(chan bool)
		add(srv, "wait", func(ctx context.Context, _ *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			started <- true
			<-ctx.Done()
			stopped <- true
			return nil, ctx.Err()
		})
		s, connections := connected(t, srv, version)
		ctx, cancel := context.WithCancel(t.Context())
		go func() { <-started; cancel() }()
		a := newAgent(t, agenttest.Script(agenttest.Call("wait", `{}`)), agent.Tools(s))
		if _, err := a.Run(ctx, "go"); !errors.Is(err, context.Canceled) {
			t.Errorf("err = %v", err)
		}
		select {
		case <-stopped:
		case <-time.After(5 * time.Second):
			t.Fatal("the server is still working")
		}
		// Others can go on.
		if _, _, err := call(t, s, "echo", `{}`); err != nil || connections.Load() != 1 {
			t.Errorf("%v, %d connections", err, connections.Load())
		}
	})
}

func TestTimeoutIsToldToModel(t *testing.T) {
	srv := newServer(nil)
	add(srv, "wait", func(ctx context.Context, _ *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	})
	s, _ := connected(t, srv, "")
	s.Timeout = 20 * time.Millisecond
	m := agenttest.Script(agenttest.Call("wait", `{}`), agenttest.Text("done"))
	if _, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go"); err != nil {
		t.Fatal(err)
	}
	if r := lastResult(m); r.Outcome != llm.Retried || !strings.Contains(r.Text, "took longer") {
		t.Errorf("%+v", r)
	}
}

func TestClose(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		srv := newServer(nil)
		started := make(chan bool)
		add(srv, "wait", func(ctx context.Context, _ *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			started <- true
			<-ctx.Done()
			return nil, ctx.Err()
		})
		s, _ := connected(t, srv, version)
		wait := find(t, s, "wait")
		go func() { <-started; s.Close() }()
		if _, err := wait.Handler(t.Context(), []byte(`{}`)); !errors.Is(err, errClosed) {
			t.Errorf("call in flight: %v", err)
		}
		if err := s.Close(); err != nil {
			t.Errorf("closing twice: %v", err)
		}
		if _, err := s.Tools(t.Context()); !errors.Is(err, errClosed) {
			t.Errorf("after closing: %v", err)
		}
	})
	if err := new(Server).Close(); err != nil {
		t.Errorf("closing an unused server: %v", err)
	}
}

func TestConnectFails(t *testing.T) {
	noLeaks(t)
	hang := func(ctx context.Context) (sdk.Transport, error) { <-ctx.Done(); return nil, context.Cause(ctx) }
	for _, c := range []struct {
		name string
		s    *Server
		want string
	}{
		{"nothing set", &Server{}, "exactly one of"},
		{"two set", &Server{URL: "https://a.example", Command: exec.Command("x")}, "exactly one of"},
		{"scheme", &Server{URL: "file:///etc/passwd"}, "has to begin with"},
		{"malformed", &Server{URL: "http://a b/?token=hush"}, "malformed"},
		{"OAuth and token", &Server{URL: "https://a.example", Token: "x", OAuth: oauth{}}, "cannot be used together"},
		{"OAuth with SSE", &Server{URL: "https://a.example/sse", OAuth: oauth{}}, "OAuth with the SSE"},
		{"no program", &Server{Command: exec.Command("/does/not/exist")}, "no such file"},
		{"timeout", &Server{ConnectTimeout: time.Millisecond, Transport: hang}, "no answer within 1ms"},
		{"transport", &Server{Transport: func(context.Context) (sdk.Transport, error) { return nil, nil }}, "returned nil"},
		{"broken program", &Server{Command: child("broken")}, "no database"},
	} {
		_, err := c.s.Tools(t.Context())
		if err == nil || !strings.Contains(err.Error(), c.want) || strings.Contains(err.Error(), "hush") {
			t.Errorf("%s: %v", c.name, err)
		}
		c.s.Close()
	}
}

// Those who wait for a connection somebody else is making are not affected when
// that somebody gives up, but learn why it failed otherwise.
func TestWaitingForConnection(t *testing.T) {
	noLeaks(t)
	srv := newServer(nil)
	begun := make(chan bool, 1)
	var n atomic.Int32
	s := &Server{Transport: func(ctx context.Context) (sdk.Transport, error) {
		if n.Add(1) == 1 {
			begun <- true
			<-ctx.Done()
			return nil, context.Cause(ctx)
		}
		client, server := sdk.NewInMemoryTransports()
		_, err := srv.Connect(context.Background(), server, nil)
		return client, err
	}}
	defer s.Close()
	ctx, cancel := context.WithCancel(t.Context())
	var wg sync.WaitGroup
	wg.Go(func() {
		if _, err := s.Tools(ctx); !errors.Is(err, context.Canceled) {
			t.Errorf("first: %v", err)
		}
	})
	<-begun
	for range 3 {
		wg.Go(func() {
			if tools, err := s.Tools(t.Context()); err != nil || len(tools) != 1 {
				t.Errorf("waiting: %v, %v", tools, err)
			}
		})
	}
	short, stop := context.WithTimeout(t.Context(), 5*time.Millisecond)
	defer stop()
	if _, err := s.Tools(short); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("impatient: %v", err)
	}
	cancel()
	wg.Wait()
	if n.Load() != 2 {
		t.Errorf("%d attempts", n.Load())
	}
}

func child(mode string) *exec.Cmd {
	c := exec.Command(os.Args[0])
	c.Env = append(os.Environ(), "MCP_TEST_SERVER="+mode)
	return c
}

func TestCommand(t *testing.T) {
	noLeaks(t)
	s := &Server{Command: child("ok")}
	defer s.Close()
	if _, text, err := call(t, s, "echo", `{"text":"hi"}`); err != nil || text != "echo: hi" {
		t.Fatal(text, err)
	}
	// The program ends, and is started again for the next call.
	if _, _, err := call(t, s, "exit", `{}`); !errors.Is(err, sdk.ErrConnectionClosed) {
		t.Errorf("exit: %v", err)
	}
	if _, text, err := call(t, s, "echo", `{"text":"back"}`); err != nil || text != "echo: back" {
		t.Error(text, err)
	}
	if err := s.Close(); err != nil {
		t.Error(err)
	}
}

func TestHTTP(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		srv := newServer(nil)
		var seen sync.Map
		streamable := sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil)
		web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			seen.Store(r.Header.Get("Authorization")+"/"+r.Header.Get("X-Team"), true)
			streamable.ServeHTTP(w, r)
		}))
		defer web.Close()
		s := &Server{URL: web.URL + "/mcp?key=hush", Token: "t0ken", Header: http.Header{"x-team": {"blue"}}, ProtocolVersion: version}
		defer s.Close()
		if _, text, err := call(t, s, "echo", `{"text":"hi"}`); err != nil || text != "echo: hi" {
			t.Fatal(text, err)
		}
		s.Close()
		seen.Range(func(k, _ any) bool {
			if k != "Bearer t0ken/blue" {
				t.Errorf("headers %q", k)
			}
			return true
		})
	})
}

func TestHTTPServerRestart(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		var current atomic.Pointer[http.Handler]
		start := func(more ...string) {
			srv := newServer(nil)
			for _, name := range more {
				answers(srv, name, text(name))
			}
			srv.AddTool(&sdk.Tool{Name: "look", InputSchema: map[string]any{"type": "object"}, Annotations: &sdk.ToolAnnotations{ReadOnlyHint: true}},
				func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) { return text("seen"), nil })
			var h http.Handler = sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil)
			current.Store(&h)
			abandon(t, srv)
		}
		start()
		web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { (*current.Load()).ServeHTTP(w, r) }))
		defer web.Close()
		s := &Server{URL: web.URL, ProtocolVersion: version}
		defer s.Close()
		if _, _, err := call(t, s, "echo", `{}`); err != nil {
			t.Fatal(err)
		}
		start("new") // and it does not know the session
		web.CloseClientConnections()
		if _, text, err := call(t, s, "look", `{}`); err != nil || text != "seen" {
			t.Fatal(text, err)
		}
		for range 300 {
			if tools, err := s.Tools(t.Context()); err != nil {
				t.Fatal(err)
			} else if slices.Contains(names(tools), "new") {
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
		t.Error("the new tool did not appear")
	})
}

// What happens to a request that gets no answer over HTTP.
func TestHTTPTrouble(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		srv := newServer(nil)
		abandon(t, srv)
		h := sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil)
		var trouble atomic.Pointer[http.HandlerFunc]
		var calls atomic.Int32
		web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			r.Body = io.NopCloser(bytes.NewReader(body))
			if f := trouble.Load(); f != nil && bytes.Contains(body, []byte(`"tools/call"`)) {
				calls.Add(1)
				(*f)(w, r)
				return
			}
			h.ServeHTTP(w, r)
		}))
		defer web.Close()
		s := &Server{URL: web.URL, ProtocolVersion: version, KnownTools: []*sdk.Tool{
			{Name: "echo"}, {Name: "look", Annotations: &sdk.ToolAnnotations{ReadOnlyHint: true}},
		}}
		defer s.Close()
		if _, _, err := call(t, s, "echo", `{}`); err != nil {
			t.Fatal(err)
		}
		for name, f := range map[string]http.HandlerFunc{
			"hangs up":    func(http.ResponseWriter, *http.Request) { panic(http.ErrAbortHandler) },
			"unavailable": func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusServiceUnavailable) },
			"cut off": func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, ": wait\n\n")
			},
			"broken": func(w http.ResponseWriter, _ *http.Request) { http.Error(w, "oops", http.StatusInternalServerError) },
		} {
			if name == "cut off" && version == legacy {
				continue // the SDK waits for the answer to arrive on another stream
			}
			trouble.Store(&f)
			for tool, times := range map[string]int32{"echo": 1, "look": 2} {
				calls.Store(0)
				_, _, err := call(t, s, tool, `{}`)
				if _, retry := errors.AsType[*llm.RetryError](err); err == nil || retry {
					t.Errorf("%s: %s: %v", name, tool, err)
				}
				if unknown := strings.Contains(err.Error(), "unknown whether"); unknown != (tool == "echo") || calls.Load() != times {
					t.Errorf("%s: %s was called %d times: %v", name, tool, calls.Load(), err)
				}
			}
			trouble.Store(nil)
			if _, _, err := call(t, s, "echo", `{}`); err != nil {
				t.Errorf("after %s: %v", name, err)
			}
		}
		web.Listener.Close()
		web.CloseClientConnections()
		call(t, s, "echo", `{}`) // may still find an open connection
		if _, _, err := call(t, s, "echo", `{}`); err == nil || strings.Contains(err.Error(), "unknown whether") {
			t.Errorf("not running: %v", err)
		}
		s.Close()
	})
}

func TestErrorsHideAddress(t *testing.T) {
	web := httptest.NewServer(http.NotFoundHandler())
	url := web.URL + "/mcp?key=hush"
	web.Close()
	s := &Server{URL: url}
	defer s.Close()
	_, err := s.Tools(t.Context())
	if err == nil || strings.Contains(err.Error(), "hush") {
		t.Errorf("err = %v", err)
	}
}

func TestSSE(t *testing.T) {
	noLeaks(t)
	srv := newServer(nil)
	web := httptest.NewServer(sdk.NewSSEHandler(func(*http.Request) *sdk.Server { return srv }, nil))
	defer web.Close()
	s := &Server{URL: web.URL + "/sse"}
	defer s.Close()
	if _, text, err := call(t, s, "echo", `{"text":"hi"}`); err != nil || text != "echo: hi" {
		t.Fatal(text, err)
	}
	s.Close()
}

func TestHeadersStayWithOrigin(t *testing.T) {
	var got http.Header
	other := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) { got = r.Header }))
	defer other.Close()
	home := httptest.NewServer(nil)
	defer home.Close()
	s := &Server{URL: home.URL, Token: "secret", HTTP: &http.Client{}}
	_, _, err := s.transport(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	u, _ := http.NewRequest("GET", home.URL, nil)
	res, err := s.httpClient(u.URL).Get(other.URL)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	if got.Get("Authorization") != "" {
		t.Error("the token was sent to another host")
	}
}

func TestListChanged(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		srv := newServer(nil)
		var lists atomic.Int32
		srv.AddReceivingMiddleware(func(next sdk.MethodHandler) sdk.MethodHandler {
			return func(ctx context.Context, method string, r sdk.Request) (sdk.Result, error) {
				if method == "tools/list" {
					lists.Add(1)
				}
				return next(ctx, method, r)
			}
		})
		s, _ := connected(t, srv, version)
		for range 3 {
			if tools, err := s.Tools(t.Context()); err != nil || !slices.Equal(names(tools), []string{"echo"}) {
				t.Fatal(names(tools), err)
			}
		}
		// The first list can be older than the announcement of changes.
		if n := lists.Load(); n != 1 && (version == legacy || n != 2) {
			t.Errorf("listed %d times", n)
		}
		add(srv, "extra", func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) { return text("x"), nil })
		for range 200 {
			tools, err := s.Tools(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			if slices.Equal(names(tools), []string{"echo", "extra"}) {
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
		t.Error("the new tool did not appear")
	})
}

func TestSession(t *testing.T) {
	s, _ := connected(t, newServer(nil), "")
	session, err := s.Session(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if err := session.Ping(t.Context(), nil); err != nil && session.InitializeResult().ProtocolVersion == legacy {
		t.Error(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := s.Session(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v", err)
	}
}
