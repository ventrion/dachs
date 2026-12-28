package mcp

import (
	"context"

	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// serve runs a service in memory and returns a client of it.
func serve(t *testing.T, service *Service) *Server {
	t.Helper()
	ctx, stop := context.WithCancel(context.Background())
	s := &Server{Name: "service", Transport: func(context.Context) (sdk.Transport, error) {
		client, server := sdk.NewInMemoryTransports()
		go service.Run(ctx, server)
		return client, nil
	}}
	t.Cleanup(func() { s.Close(); stop() })
	return s
}

func agenttestTool(name, result string) tool.Tool {
	return tool.New(name, "", func(context.Context, struct{}) (string, error) { return result, nil })
}

type sum struct {
	Sum int `json:"sum"`
}

func TestServiceTools(t *testing.T) {
	type in struct {
		A int `json:"a" minimum:"0"`
		B int `json:"b"`
	}
	var reported []string
	n := 0
	service := &Service{
		Name: "calc", Instructions: "Count.",
		OnError: func(_ context.Context, tool string, err error) { reported = append(reported, tool+": "+err.Error()) },
		Tools: tool.List{
			tool.New("add", "Adds.", func(ctx context.Context, x in) (sum, error) {
				if tool.CallFrom(ctx).Tool != "add" || RequestFrom(ctx) == nil {
					t.Error("the tool does not know its call")
				}
				return sum{x.A + x.B}, nil
			}, Annotate(sdk.ToolAnnotations{ReadOnlyHint: true, Title: "Addition"}), tool.ShowReturns()),
			tool.New("untyped", "", func(context.Context, struct{}) (*tool.Result, error) { return &tool.Result{Value: sum{4}}, nil }),
			tool.New("liar", "", func(context.Context, struct{}) (any, error) { return 5, nil }, tool.ShowReturns(), func(t *tool.Tool) { t.Returns = t.Parameters }),
			tool.New("retry", "", func(context.Context, struct{}) (string, error) { return "", llm.Retryf("use another") }),
			tool.New("fail", "", func(context.Context, struct{}) (string, error) { return "", llm.Failf("closed today") }),
			tool.New("result", "", func(context.Context, struct{}) (any, error) {
				return &tool.Result{Value: "bad", Failed: true}, nil
			}),
			tool.New("break", "", func(context.Context, struct{}) (string, error) { return "", errors.New("password is hunter2") }),
			tool.New("pause", "", func(context.Context, struct{}) (string, error) { return "", tool.AskApproval(nil) }),
			tool.New("slow", "", func(ctx context.Context, _ struct{}) (string, error) { <-ctx.Done(); return "", ctx.Err() }, tool.Timeout(5*time.Millisecond)),
			tool.New("hidden", "", func(context.Context, struct{}) (string, error) { return "", nil }, tool.PreparedBy(func(context.Context, *tool.Tool) (bool, error) { return false, nil })),
			tool.New("counted", "", func(context.Context, struct{}) (string, error) { return "", nil }, tool.PreparedBy(func(_ context.Context, t *tool.Tool) (bool, error) {
				n++
				t.Description = "Prepared."
				return true, nil
			})),
			tool.New("files", "", func(context.Context, struct{}) ([]*llm.File, error) {
				return []*llm.File{llm.Data(png, "image/png"), llm.Data([]byte("RIFF"), "audio/wav"), llm.Data([]byte("%PDF"), "application/pdf"),
					{Data: []byte("a,b"), MediaType: "text/csv", Name: "t.csv"}, {URL: "https://a.example/x.pdf", MediaType: "application/pdf"}}, nil
			}),
		},
		Setup: func(s *sdk.Server) { answers(s, "native", text("from the SDK")) },
	}
	s := serve(t, service)
	s.ErrorsAsResults, s.TrustHints = true, true

	add := find(t, s, "add")
	d := ToolOf(add)
	if d.Annotations == nil || !d.Annotations.ReadOnlyHint || !add.Kind.Harmless() || add.Description != "Adds." || !add.Returns.Is("object") {
		t.Errorf("%+v", d)
	}
	if find(t, s, "counted").Description != "Prepared." || n == 0 {
		t.Error("Prepare was not called")
	}
	tools, _ := s.Tools(t.Context())
	if slices.Contains(names(tools), "hidden") {
		t.Error("a hidden tool is visible")
	}

	for _, c := range []struct{ name, args, want string }{
		{"add", `{"a":1,"b":2}`, `{"sum":3}`},
		{"add", `{"a":-1,"b":2}`, "Invalid arguments"},
		{"untyped", `{}`, `{"sum":4}`},
		{"liar", `{}`, "internal error"},
		{"native", `{}`, "from the SDK"},
		{"retry", `{}`, "use another"},
		{"fail", `{}`, "closed today"},
		{"result", `{}`, "bad"},
		{"break", `{}`, "internal error"},
		{"pause", `{}`, "internal error"},
		{"slow", `{}`, "took longer than 5ms"},
	} {
		if r, text, err := call(t, s, c.name, c.args); err != nil || !strings.Contains(text, c.want) || strings.Contains(text, "hunter2") {
			t.Errorf("%s(%s) = %q, %v", c.name, c.args, text, err)
		} else if failed := c.name != "native" && c.want[0] != '{'; r.Failed != failed {
			t.Errorf("%s(%s): failed = %v", c.name, c.args, r.Failed)
		}
	}
	if want := []string{"liar: tool liar should return an object, but has returned int", "break: password is hunter2", "pause: tool call is waiting for approval"}; !slices.Equal(reported, want) {
		t.Errorf("reported %q", reported)
	}

	r, text, err := call(t, s, "files", `{}`)
	if err != nil || len(r.Files) != 3 || r.Files[2].MediaType != "application/pdf" {
		t.Errorf("%+v, %v", r.Files, err)
	}
	if !strings.Contains(text, "a,b") || !strings.Contains(text, "https://a.example/x.pdf") {
		t.Errorf("text = %q", text)
	}
}

func TestServiceTellsKind(t *testing.T) {
	kind := func(k tool.Kind, opts ...tool.Option) tool.Tool {
		return agenttestTool("t"+string(k)+fmt.Sprint(len(opts)), "").With(append(opts, tool.OfKind(k))...)
	}
	s := serve(t, &Service{Tools: tool.List{
		kind(tool.Searches), kind(tool.Edits), kind(""), kind(tool.Reads, Annotate(sdk.ToolAnnotations{Title: "Careful"})),
	}})
	s.TrustHints = true
	want := map[string]bool{"tsearch0": true, "tedit0": false, "t0": false, "tread1": false}
	tools, err := s.Tools(t.Context())
	if err != nil || len(tools) != len(want) {
		t.Fatal(names(tools), err)
	}
	for _, c := range tools {
		if a := ToolOf(c).Annotations; (a != nil && a.ReadOnlyHint) != want[c.Name] || c.Kind.Harmless() != want[c.Name] {
			t.Errorf("%s: %+v, kind %q", c.Name, a, c.Kind)
		}
	}
}

func TestServiceRefuses(t *testing.T) {
	for name, set := range map[string]tool.Set{
		"approval":     agenttestTool("x", "").With(tool.NeedsApproval()),
		"external":     tool.External[struct{}]("x", ""),
		"broken set":   tool.Func(func(context.Context) ([]tool.Tool, error) { return nil, errors.New("no database") }),
		"broken tool":  tool.Tool{Name: "x"},
		"broken hook":  agenttestTool("x", "").With(tool.PreparedBy(func(context.Context, *tool.Tool) (bool, error) { return true, errors.New("oops") })),
		"broken again": tool.Tool{Name: "a b"},
	} {
		var got error
		s := serve(t, &Service{Tools: set, OnError: func(_ context.Context, _ string, err error) { got = err }})
		if _, err := s.Tools(t.Context()); err == nil || got == nil || strings.Contains(err.Error(), "database") {
			t.Errorf("%s: %v, reported %v", name, err, got)
		}
		s.KnownTools = []*sdk.Tool{{Name: "x"}}
		if _, _, err := call(t, s, "x", `{}`); err == nil {
			t.Errorf("%s: the call succeeded", name)
		}
	}
	// A client may call what does not exist.
	s := serve(t, &Service{})
	s.KnownTools = []*sdk.Tool{{Name: "x"}}
	if _, _, err := call(t, s, "x", `{}`); err == nil || !strings.Contains(err.Error(), "unknown tool") {
		t.Errorf("err = %v", err)
	}
}

func TestServeAgent(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		done := make(chan bool)
		research := func() *agent.Agent[string] {
			search := tool.New("search", "", func(context.Context, struct{}) (string, error) {
				<-done // a message that arrives after the result would be dropped
				return "found", nil
			})
			m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				if len(p.Messages) == 1 {
					return agenttest.Parts(agenttest.ToolCall("search", `{}`))(t.Context(), p)
				}
				return agenttest.Text("42")(t.Context(), p)
			})
			return newAgent(t, m, agent.Tools(search))
		}()
		service := &Service{Tools: research.Tool("research", "Finds out.")}
		web := httptest.NewServer(service)
		defer web.Close()
		s := &Server{URL: web.URL, ProtocolVersion: version}
		defer s.Close()
		var got []string
		s.OnProgress = func(_ context.Context, p *sdk.ProgressNotificationParams) {
			got = append(got, p.Message)
			done <- true
		}
		m := agenttest.Script(agenttest.Call("research", `{"prompt":"What?"}`), agenttest.Text("done"))
		if _, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go"); err != nil {
			t.Fatal(err)
		}
		if r := lastResult(m); r.Text != "42" {
			t.Errorf("%+v", r)
		}
		if !reflect.DeepEqual(got, []string{"Calling search"}) {
			t.Errorf("progress %q", got)
		}
		s.Close()
	})
}

func TestReportProgress(t *testing.T) {
	if err := ReportProgress(t.Context(), 1, 2, "x"); err != nil {
		t.Error(err)
	}
	type step struct {
		done, total float64
		message     string
	}
	want := []step{{0, 3, "start"}, {2, 3, "two"}, {3, 0, "RUN"}}
	helper := newAgent(t, agenttest.Script(agenttest.Text("ok")))
	seen := make(chan step)
	service := &Service{
		Progress: func(ev agent.Event) string {
			if _, ok := ev.(*agent.RunStarted); ok {
				return "RUN"
			}
			return ""
		},
		Tools: tool.New("work", "", func(ctx context.Context, _ struct{}) (string, error) {
			for _, w := range want[:2] {
				if err := ReportProgress(ctx, w.done, w.total, w.message); err != nil {
					return "", err
				}
			}
			res, err := helper.Run(ctx, "go")
			if err != nil {
				return "", err
			}
			for _, w := range want {
				if got := <-seen; got != w {
					t.Errorf("got %+v, want %+v", got, w)
				}
			}
			return res.Output, nil
		}),
	}
	s := serve(t, service)
	s.OnProgress = func(_ context.Context, p *sdk.ProgressNotificationParams) {
		seen <- step{p.Progress, p.Total, p.Message}
	}
	if _, text, err := call(t, s, "work", `{}`); err != nil || text != "ok" {
		t.Errorf("%q, %v", text, err)
	}
}

func TestServiceOverHTTPAsksClient(t *testing.T) {
	noLeaks(t)
	poet := newAgent(t, ClientModel{})
	web := httptest.NewServer(&Service{Tools: poet.Tool("poet", ""), AskClient: true, HTTP: &sdk.StreamableHTTPOptions{SessionTimeout: time.Second}})
	defer web.Close()
	s := &Server{URL: web.URL, Sampling: agenttest.Script(agenttest.Text("Roses"))}
	defer s.Close()
	if _, text, err := call(t, s, "poet", `{"prompt":"x"}`); err != nil || text != "Roses" {
		t.Errorf("%q, %v", text, err)
	}
	s.Close()
}

func TestServiceSeesClient(t *testing.T) {
	who := tool.New("who", "", func(ctx context.Context, _ struct{}) (string, error) {
		return RequestFrom(ctx).Extra.Header.Get("X-User"), nil
	})
	web := httptest.NewServer(&Service{Tools: who})
	defer web.Close()
	s := &Server{URL: web.URL, Header: http.Header{"X-User": {"ada"}}}
	defer s.Close()
	if _, text, err := call(t, s, "who", `{}`); err != nil || text != "ada" {
		t.Errorf("%q, %v", text, err)
	}
	if RequestFrom(t.Context()) != nil {
		t.Error("a request out of nowhere")
	}
}

func TestServiceCancelled(t *testing.T) {
	for _, c := range []struct {
		name, version string
		web           bool
		options       *sdk.StreamableHTTPOptions
	}{
		{name: "older", version: legacy},
		{name: "newer", version: modernVersion},
		{name: "older over HTTP", version: legacy, web: true, options: &sdk.StreamableHTTPOptions{}},
		{name: "newer over HTTP", version: modernVersion, web: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			noLeaks(t)
			started, stopped := make(chan bool), make(chan bool)
			wait := tool.New("wait", "", func(ctx context.Context, _ struct{}) (string, error) {
				started <- true
				<-ctx.Done()
				stopped <- true
				return "", ctx.Err()
			})
			service := &Service{Tools: wait, HTTP: c.options, OnError: func(_ context.Context, _ string, err error) { t.Error(err) }}
			var s *Server
			if c.web {
				web := httptest.NewServer(service)
				defer web.Close()
				s = &Server{URL: web.URL}
				defer s.Close()
			} else {
				s = serve(t, service)
			}
			s.ProtocolVersion = c.version
			ctx, cancel := context.WithCancel(t.Context())
			go func() { <-started; cancel() }()
			if _, err := find(t, s, "wait").Handler(ctx, []byte(`{}`)); !errors.Is(err, context.Canceled) {
				t.Errorf("err = %v", err)
			}
			select {
			case <-stopped:
			case <-time.After(5 * time.Second):
				t.Error("the tool is still working")
			}
		})
	}
}

// What an agent does on behalf of another one is reported once.
func TestProgressOfNestedAgents(t *testing.T) {
	var got []string
	seen := make(chan bool)
	leaf := tool.New("leaf", "", func(context.Context, struct{}) (string, error) {
		<-seen // about middle
		<-seen // about leaf
		return "found", nil
	})
	inner := newAgent(t, agenttest.Script(agenttest.Call("leaf", `{}`), agenttest.Text("inner")), agent.Tools(leaf))
	outer := newAgent(t, agenttest.Script(agenttest.Call("middle", `{"prompt":"x"}`), agenttest.Text("outer")), agent.Tools(inner.Tool("middle", "")))
	s := serve(t, &Service{Tools: outer.Tool("top", "")})
	s.OnProgress = func(_ context.Context, p *sdk.ProgressNotificationParams) {
		got = append(got, p.Message)
		seen <- true
	}
	if _, text, err := call(t, s, "top", `{"prompt":"x"}`); err != nil || text != "outer" {
		t.Fatal(text, err)
	}
	if !slices.Equal(got, []string{"Calling middle", "Calling leaf"}) {
		t.Errorf("got %q", got)
	}
}

func TestServiceOverStdio(t *testing.T) {
	noLeaks(t)
	s := &Server{Command: child("service")}
	defer s.Close()
	if _, text, err := call(t, s, "hello", `{}`); err != nil || text != "hi" {
		t.Errorf("%q, %v", text, err)
	}
	if err := s.Close(); err != nil {
		t.Error(err)
	}
}
