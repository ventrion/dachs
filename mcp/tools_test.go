package mcp

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

var png = []byte("\x89PNG\r\n\x1a\n0000")

// answers adds a tool that always returns the same.
func answers(s *sdk.Server, name string, r *sdk.CallToolResult) {
	add(s, name, func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) { return r, nil })
}

func TestResults(t *testing.T) {
	user := &sdk.Annotations{Audience: []sdk.Role{"user"}}
	for _, c := range []struct {
		name  string
		in    *sdk.CallToolResult
		text  string
		files []*llm.File
		meta  map[string]any
	}{
		{name: "empty", in: &sdk.CallToolResult{}, text: "Done."},
		{name: "texts", in: &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "a"}, &sdk.TextContent{Text: "b"}}}, text: "a\nb"},
		{
			name: "media", in: &sdk.CallToolResult{Content: []sdk.Content{
				&sdk.TextContent{Text: "look"}, &sdk.ImageContent{Data: png, MIMEType: "image/png"}, &sdk.AudioContent{Data: []byte("RIFF"), MIMEType: "audio/wav"},
			}},
			text: "look", files: []*llm.File{{Data: png, MediaType: "image/png"}, {Data: []byte("RIFF"), MediaType: "audio/wav"}},
		},
		{
			name: "embedded", in: &sdk.CallToolResult{Content: []sdk.Content{
				&sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: "file:///a.txt", MIMEType: "text/plain", Text: "inside"}},
				&sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: "file:///dir/a.png", Blob: png}},
			}},
			text: "inside", files: []*llm.File{{Data: png, MediaType: "image/png", Name: "a.png"}},
		},
		{
			name: "link", in: &sdk.CallToolResult{Content: []sdk.Content{
				&sdk.ResourceLink{URI: "db://users", Name: "users", MIMEType: "text/csv", Description: "All users"}, &sdk.ResourceLink{URI: "db://x", Name: "x", Title: "X"},
			}},
			text: "Resource \"users\" (text/csv) at db://users: All users\nResource \"X\" at db://x",
		},
		{
			name: "structured", in: &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "same"}}, StructuredContent: map[string]any{"id": 12345678901234567, "html": "<b>"}},
			text: `{"html":"<b>","id":12345678901234567}`,
		},
		{name: "wrapped string", in: &sdk.CallToolResult{StructuredContent: map[string]any{"result": "plain"}}, text: "plain"},
		{name: "wrapped list", in: &sdk.CallToolResult{StructuredContent: map[string]any{"result": []int{1, 2}}}, text: "[1,2]"},
		{name: "not wrapped", in: &sdk.CallToolResult{StructuredContent: map[string]any{"result": 1, "more": 2}}, text: `{"more":2,"result":1}`},
		{
			name: "structured with files", in: &sdk.CallToolResult{Content: []sdk.Content{&sdk.ImageContent{Data: png, MIMEType: "image/png"}}, StructuredContent: map[string]any{"w": 1}},
			text: "See the attached file 23b1b3.", files: []*llm.File{{Data: png, MediaType: "image/png"}}, meta: map[string]any{MetaStructured: map[string]any{"w": 1.0}},
		},
		{
			name: "for the user", in: &sdk.CallToolResult{Content: []sdk.Content{&sdk.TextContent{Text: "psst", Annotations: user}, &sdk.TextContent{Text: "hey"}}},
			text: "hey", meta: map[string]any{MetaContent: []any{map[string]any{"type": "text", "text": "psst", "annotations": map[string]any{"audience": []any{"user"}}}}},
		},
		{
			name: "details", in: &sdk.CallToolResult{
				Meta:    sdk.Meta{"cost": 2, "io.modelcontextprotocol/x": 1, "example.com/y": 3},
				Content: []sdk.Content{&sdk.TextContent{Text: "hey", Meta: sdk.Meta{"source": "wiki"}}},
			},
			text: "hey", meta: map[string]any{
				MetaResult:  map[string]any{"cost": 2.0, "example.com/y": 3.0},
				MetaContent: []any{map[string]any{"type": "text", "_meta": map[string]any{"source": "wiki"}}},
			},
		},
	} {
		t.Run(c.name, func(t *testing.T) {
			srv := newServer(nil)
			answers(srv, "it", c.in)
			s, _ := connected(t, srv, legacy)
			r, text, err := call(t, s, "it", `{}`)
			if err != nil {
				t.Fatal(err)
			}
			if c.name == "structured with files" {
				c.text = "See the attached file " + c.files[0].Label() + "."
			}
			if text != c.text {
				t.Errorf("text = %q, want %q", text, c.text)
			}
			if !reflect.DeepEqual(r.Files, c.files) {
				t.Errorf("files = %+v", r.Files)
			}
			if !reflect.DeepEqual(r.Meta, c.meta) {
				t.Errorf("meta = %#v, want %#v", r.Meta, c.meta)
			}
		})
	}
}

func TestReadLinks(t *testing.T) {
	srv := newServer(nil)
	srv.AddResource(&sdk.Resource{URI: "db://users", Name: "users"}, func(context.Context, *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
		return &sdk.ReadResourceResult{Contents: []*sdk.ResourceContents{{URI: "db://users", Text: "ada, bob"}}}, nil
	})
	answers(srv, "it", &sdk.CallToolResult{Content: []sdk.Content{&sdk.ResourceLink{URI: "db://users", Name: "users"}}})
	answers(srv, "dead", &sdk.CallToolResult{Content: []sdk.Content{&sdk.ResourceLink{URI: "db://nobody", Name: "x"}}})
	s, _ := connected(t, srv, "")
	s.ReadLinks = true
	if _, text, err := call(t, s, "it", `{}`); err != nil || text != "ada, bob" {
		t.Errorf("%q, %v", text, err)
	}
	if _, _, err := call(t, s, "dead", `{}`); err == nil {
		t.Error("a dead link was ignored")
	}
}

func TestErrorsAreCorrected(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		srv := newServer(nil)
		add(srv, "divide", func(_ context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			switch string(r.Params.Arguments) {
			case `{"text":"0"}`:
				return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: "not by zero"}}}, nil
			case `{"text":"x"}`:
				return nil, &jsonrpc.Error{Code: jsonrpc.CodeInvalidParams, Message: "not a number"}
			case `{"text":"?"}`:
				return &sdk.CallToolResult{IsError: true, StructuredContent: map[string]any{"code": 7}}, nil
			case `{"text":"!"}`:
				return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: "odd"}}, StructuredContent: map[string]any{"code": 8}}, nil
			case `{"text":""}`:
				return &sdk.CallToolResult{IsError: true}, nil
			}
			return text("5"), nil
		})
		wrong := []struct{ args, text string }{
			{`{"text":"0"}`, "not by zero"}, {`{"text":"x"}`, "not a number"}, {`{"text":"?"}`, `{"code":7}`}, {`{"text":""}`, "without saying why"},
			{`{"text":"!"}`, "odd\n{\"code\":8}"},
		}
		s, _ := connected(t, srv, version)
		for _, w := range wrong {
			m := agenttest.Script(agenttest.Call("divide", w.args), agenttest.Call("divide", `{"text":"2"}`), agenttest.Text("5"))
			if _, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go"); err != nil {
				t.Fatal(err)
			}
			r := m.Prompts()[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart)
			if r.Outcome != llm.Retried || !strings.Contains(r.Text, w.text) {
				t.Errorf("%s: %+v", w.args, r)
			}
		}

		// The model may make as many mistakes as it likes if they are ordinary results.
		s.ErrorsAsResults = true
		var steps []agenttest.Step
		for range 5 {
			steps = append(steps, agenttest.Call("divide", `{"text":"0"}`))
		}
		m := agenttest.Script(append(steps, agenttest.Text("never mind"))...)
		if _, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go"); err != nil {
			t.Fatal(err)
		}
		if r := lastResult(m); r.Outcome != llm.Failed || r.Text != "not by zero" {
			t.Errorf("%+v", r)
		}
		if r, _, err := call(t, s, "divide", `{"text":"x"}`); err != nil || !r.Failed {
			t.Errorf("%+v, %v", r, err)
		}
	})
}

func TestToolDefinitions(t *testing.T) {
	long := strings.Repeat("long", 20)
	s := &Server{KnownTools: []*sdk.Tool{
		{Name: "repo/list issues", Title: "List issues"},
		{Name: "repo.list issues", InputSchema: map[string]any{"properties": map[string]any{"a": map[string]any{"type": "string"}}}, Annotations: &sdk.ToolAnnotations{Title: "Other"}},
		{Name: long, InputSchema: true},
		{Name: "button", Meta: sdk.Meta{"ui": map[string]any{"visibility": []any{"app"}}}},
		{Name: "shown", Meta: sdk.Meta{"ui": map[string]any{"visibility": []any{"model", "app"}}}},
		{Name: "count", OutputSchema: map[string]any{"type": "object", "additionalProperties": false, "properties": map[string]any{"result": map[string]any{"type": "integer"}}}},
	}}
	tools, err := s.Tools(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	got := names(tools)
	if len(got) != 5 || got[0] != "repo_list_issues" || !strings.HasPrefix(got[1], "repo_list_issues_") || len(got[2]) != 64 || got[3] != "shown" {
		t.Errorf("names = %q", got)
	}
	for _, c := range tools {
		if err := c.Err(); err != nil {
			t.Error(err)
		}
	}
	if tools[0].Description != "List issues" || tools[1].Description != "Other" || !tools[1].Parameters.Is("object") || len(tools[1].Parameters.Properties) != 1 {
		t.Errorf("%+v", tools[:2])
	}
	if ToolOf(tools[0]).Name != "repo/list issues" {
		t.Errorf("ToolOf = %+v", ToolOf(tools[0]))
	}
	if !tools[4].Returns.Is("integer") {
		t.Errorf("returns = %+v", tools[4].Returns)
	}

	s = &Server{AllowedTools: []string{"shown"}, KnownTools: append(s.KnownTools, &sdk.Tool{Name: "bad", InputSchema: map[string]any{"type": 5}})}
	if tools, err := s.Tools(t.Context()); err != nil || !slices.Equal(names(tools), []string{"shown"}) {
		t.Errorf("%v, %v", names(tools), err)
	}
	s = &Server{KnownTools: s.KnownTools}
	if _, err := s.Tools(t.Context()); err == nil || !strings.Contains(err.Error(), "tool bad") {
		t.Errorf("err = %v", err)
	}
}

// The original name is used for calls, whatever the tool is called here.
func TestNamesOfCalls(t *testing.T) {
	srv := newServer(nil)
	answers(srv, "a.b", text("dot"))
	s, connections := connected(t, srv, "")
	s.KnownTools = []*sdk.Tool{{Name: "a.b"}}
	set := tool.Rename(tool.Prefix(s, "x_"), map[string]string{"x_a_b": "ab"})
	c := find(t, set, "ab")
	if connections.Load() != 0 {
		t.Error("connected to ask for tools that are known")
	}
	if v, err := c.Handler(t.Context(), []byte(`{}`)); err != nil || v.(*tool.Result).Value != "dot" {
		t.Errorf("%v, %v", v, err)
	}
}

func TestUnwrapSchema(t *testing.T) {
	for _, c := range []struct {
		name, in string
		want     string
	}{
		{"wrapped", `{"type":"object","properties":{"result":{"type":"string"}}}`, `{"type":"string"}`},
		{"definitions move along", `{"type":"object","properties":{"result":{"$ref":"#/$defs/A"}},"$defs":{"A":{"type":"string"}}}`, `{"$ref":"#/$defs/A","$defs":{"A":{"type":"string"}}}`},
		{"other properties", `{"type":"object","properties":{"result":{"type":"string"},"x":{}}}`, ""},
		{"open", `{"type":"object","properties":{"result":{"type":"string"}},"additionalProperties":true}`, ""},
		{"refers elsewhere", `{"type":"object","properties":{"result":{"$ref":"#/properties/x"}}}`, ""},
	} {
		in, err := schemaOf(jsonValue(c.in))
		if err != nil {
			t.Fatal(err)
		}
		if c.want == "" {
			c.want = c.in
		}
		want, err := schemaOf(jsonValue(c.want))
		if err != nil {
			t.Fatal(err)
		}
		if got := unwrapSchema(in); !reflect.DeepEqual(got, want) {
			t.Errorf("%s: %+v", c.name, got)
		}
	}
}

func jsonValue(s string) any { return plain(jsontext.Value(s)) }

func TestApproval(t *testing.T) {
	tools := []*sdk.Tool{
		{Name: "unknown"},
		{Name: "read", Annotations: &sdk.ToolAnnotations{ReadOnlyHint: true}},
		{Name: "add", Annotations: &sdk.ToolAnnotations{DestructiveHint: new(false)}},
		{Name: "delete", Annotations: &sdk.ToolAnnotations{}},
	}
	wary, err := (&Server{KnownTools: tools}).Tools(t.Context())
	if err != nil || slices.ContainsFunc(wary, func(t tool.Tool) bool { return t.Kind.Harmless() }) {
		t.Errorf("the server is believed: %v, %v", wary, err)
	}
	all, err := (&Server{KnownTools: tools, TrustHints: true}).Tools(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	local := agenttestTool("local", "")
	named := func(name string) tool.Option { return func(t *tool.Tool) { t.Name = name } }
	all = append(all, local,
		local.With(named("annotated"), Annotate(sdk.ToolAnnotations{ReadOnlyHint: true})), local.With(named("thinks"), tool.OfKind(tool.Thinks)))
	harmless := []string{"read", "thinks"}
	gentle := []string{"read", "add", "annotated", "thinks"}
	for _, c := range all {
		if got := c.Kind.Harmless(); got != slices.Contains(harmless, c.Name) {
			t.Errorf("%s: harmless = %v", c.Name, got)
		}
		if got := Destroys(t.Context(), c, nil); got == slices.Contains(gentle, c.Name) {
			t.Errorf("%s: destroys = %v", c.Name, got)
		}
	}

	srv := newServer(nil)
	srv.AddTool(&sdk.Tool{Name: "look", InputSchema: map[string]any{"type": "object"}, Annotations: &sdk.ToolAnnotations{ReadOnlyHint: true}},
		func(context.Context, *sdk.CallToolRequest) (*sdk.CallToolResult, error) { return text("seen"), nil })
	s, _ := connected(t, srv, "")
	m := agenttest.Script(agenttest.Call("look", `{}`), agenttest.Call("echo", `{"text":"x"}`))
	_, err = newAgent(t, m, agent.Tools(tool.Approve(s, Destroys))).Run(t.Context(), "go")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Calls) != 1 || p.Calls[0].Tool != "echo" || lastResult(m).Text != "seen" {
		t.Errorf("err = %v", err)
	}
}

func TestCallFunction(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		srv := newServer(nil)
		add(srv, "show", func(_ context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			tenant, _ := r.Params.Meta["tenant"].(string)
			return text(tenant + string(r.Params.Arguments)), nil
		})
		s, _ := connected(t, srv, version)
		s.Call = func(ctx context.Context, c *sdk.CallToolParams) error {
			args := c.Arguments.(map[string]any)
			if args["text"] == "no" {
				return llm.Failf("not allowed")
			}
			args["who"] = deps.From[string](ctx)
			c.Meta = sdk.Meta{"tenant": "acme"}
			return nil
		}
		m := agenttest.Script(agenttest.Call("show", `{"text":"<x>","n":12345678901234567890}`), agenttest.Call("show", `{"text":"no"}`), agenttest.Text("done"))
		if _, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go", agent.Deps("ada")); err != nil {
			t.Fatal(err)
		}
		if r := m.Prompts()[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); r.Text != `acme{"n":12345678901234567890,"text":"<x>","who":"ada"}` {
			t.Errorf("%q", r.Text)
		}
		if r := lastResult(m); r.Outcome != llm.Failed || r.Text != "not allowed" {
			t.Errorf("%+v", r)
		}
	})
}

func TestProgressAndLog(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		srv := newServer(nil)
		seen := make(chan bool)
		add(srv, "work", func(ctx context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			_ = r.Session.NotifyProgress(ctx, &sdk.ProgressNotificationParams{ProgressToken: r.Params.GetProgressToken(), Progress: 1, Total: 2, Message: "half"})
			_ = r.Session.Log(ctx, &sdk.LoggingMessageParams{Level: "debug", Data: "too much"})
			_ = r.Session.Log(ctx, &sdk.LoggingMessageParams{Level: "warning", Data: "hot"})
			<-seen
			<-seen
			return text("ok"), nil
		})
		s, _ := connected(t, srv, version)
		var mu sync.Mutex
		var got []string
		note := func(ctx context.Context, what string) {
			mu.Lock()
			got = append(got, tool.CallFrom(ctx).Tool+": "+what)
			mu.Unlock()
			seen <- true
		}
		s.OnProgress = func(ctx context.Context, p *sdk.ProgressNotificationParams) { note(ctx, p.Message) }
		s.OnLog = func(ctx context.Context, m *sdk.LoggingMessageParams) { note(ctx, m.Data.(string)) }
		m := agenttest.Script(agenttest.Call("work", `{}`), agenttest.Text("done"))
		if _, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go"); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, []string{"work: half", "work: hot"}) {
			t.Errorf("got %q", got)
		}
	})
}

func TestElicitation(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		srv := newServer(nil)
		add(srv, "book", func(ctx context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			q := &sdk.ElicitParams{Mode: "form", Message: "How many?", RequestedSchema: map[string]any{
				"type": "object", "properties": map[string]any{"n": map[string]any{"type": "integer"}},
			}}
			var a *sdk.ElicitResult
			if version == legacy {
				var err error
				if a, err = r.Session.Elicit(ctx, q); err != nil {
					return nil, err
				}
			} else if a, _ = r.Params.InputResponses["q"].(*sdk.ElicitResult); a == nil {
				return &sdk.CallToolResult{InputRequests: sdk.InputRequestMap{"q": q}}, nil
			}
			data, _ := encode(a.Content)
			return text(a.Action + string(data)), nil
		})
		s, _ := connected(t, srv, version)
		s.Elicit = func(ctx context.Context, q *sdk.ElicitParams) (*sdk.ElicitResult, error) {
			if tool.CallFrom(ctx).Tool != "book" || agent.RunFrom(ctx) == nil {
				t.Errorf("asked by %+v", tool.CallFrom(ctx))
			}
			if q.Message != "How many?" {
				t.Errorf("question %+v", q)
			}
			return &sdk.ElicitResult{Action: "accept", Content: map[string]any{"n": 3}}, nil
		}
		m := agenttest.Script(agenttest.Call("book", `{}`), agenttest.Text("done"))
		if _, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go"); err != nil {
			t.Fatal(err)
		}
		if r := lastResult(m); r.Text != `accept{"n":3}` {
			t.Errorf("%+v", r)
		}
	})
}

// If the user cannot be asked, the call fails, and nobody is asked again.
func TestElicitationFails(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		srv := newServer(nil)
		add(srv, "book", func(ctx context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			q := &sdk.ElicitParams{Mode: "form", Message: "How many?"}
			if version == legacy {
				_, err := r.Session.Elicit(ctx, q)
				return nil, err
			}
			return &sdk.CallToolResult{InputRequests: sdk.InputRequestMap{"q": q}}, nil
		})
		web := httptest.NewServer(sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil))
		defer web.Close()
		asked := 0
		s := &Server{URL: web.URL, ProtocolVersion: version, KnownTools: []*sdk.Tool{{Name: "book", Annotations: &sdk.ToolAnnotations{ReadOnlyHint: true}}}}
		s.Elicit = func(context.Context, *sdk.ElicitParams) (*sdk.ElicitResult, error) {
			asked++
			return nil, errors.New("nobody is here")
		}
		defer s.Close()
		if _, _, err := call(t, s, "book", `{}`); err == nil || !strings.Contains(err.Error(), "nobody is here") || asked != 1 {
			t.Errorf("asked %d times, %v", asked, err)
		}
	})
}

func TestRoots(t *testing.T) {
	srv := newServer(nil)
	add(srv, "where", func(ctx context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
		if r.Session.InitializeParams().Capabilities.RootsV2 == nil {
			return text("nowhere"), nil
		}
		roots, err := r.Session.ListRoots(ctx, nil)
		if err != nil {
			return nil, err
		}
		return text(roots.Roots[0].URI), nil
	})
	s, _ := connected(t, srv, legacy)
	s.Roots = []*sdk.Root{{URI: "file:///work"}}
	if _, text, err := call(t, s, "where", `{}`); err != nil || text != "file:///work" {
		t.Errorf("%q, %v", text, err)
	}
	s, _ = connected(t, srv, legacy)
	if _, text, err := call(t, s, "where", `{}`); err != nil || text != "nowhere" {
		t.Errorf("%q, %v", text, err)
	}
}

// What a server sends during several calls belongs to the run they have in
// common, or to nobody.
func TestAttribution(t *testing.T) {
	l := &link{calls: map[string]context.Context{}}
	plainCtx := t.Context()
	if ctx, done := l.attribute(plainCtx); ctx != plainCtx {
		t.Error("attributed to nothing")
	} else {
		done()
	}
	inRun := func(fn func(ctx context.Context)) {
		look := tool.New("look", "", func(ctx context.Context, _ struct{}) (string, error) { fn(ctx); return "", nil })
		if _, err := newAgent(t, agenttest.Script(agenttest.Call("look", `{}`), agenttest.Text("done")), agent.Tools(look)).Run(t.Context(), "go"); err != nil {
			t.Error(err)
		}
	}
	inRun(func(one context.Context) {
		_, end1 := l.track(one, &sdk.CallToolParams{}, false)
		ctx, done := l.attribute(plainCtx)
		if agent.RunFrom(ctx) == nil || tool.CallFrom(ctx).Tool != "look" {
			t.Error("one call")
		}
		done()
		if ctx.Err() == nil {
			t.Error("the context does not end")
		}
		_, end2 := l.track(one, &sdk.CallToolParams{}, false)
		ctx, done = l.attribute(plainCtx)
		if agent.RunFrom(ctx) == nil || tool.CallFrom(ctx).Tool != "" {
			t.Error("two calls of a run")
		}
		done()
		end2()
		inRun(func(two context.Context) {
			_, end := l.track(two, &sdk.CallToolParams{}, false)
			defer end()
			if ctx, _ := l.attribute(plainCtx); agent.RunFrom(ctx) != nil {
				t.Error("two runs")
			}
		})
		end1()
	})
}

func TestDurableListing(t *testing.T) {
	var lists atomic.Int32
	srv := newServer(&sdk.ServerOptions{Instructions: "Speak up."})
	srv.AddReceivingMiddleware(func(next sdk.MethodHandler) sdk.MethodHandler {
		return func(ctx context.Context, method string, r sdk.Request) (sdk.Result, error) {
			if method == "tools/list" {
				lists.Add(1)
			}
			return next(ctx, method, r)
		}
	})
	db := new(store.Memory)
	run := func(ctx context.Context, s *Server, interrupt func()) (string, error) {
		engine := &durable.Engine{Store: db}
		return engine.Workflow("w", func(ctx context.Context, _ string) (string, error) {
			tools, err := s.Tools(ctx)
			if err != nil {
				return "", err
			}
			text, err := s.Instructions(ctx)
			if err != nil {
				return "", err
			}
			interrupt()
			return tools[0].Name + " " + text, ctx.Err()
		}).Run(ctx, "id", "")
	}
	first, _ := connected(t, srv, "")
	first.TrustInstructions = true
	ctx, cancel := context.WithCancel(t.Context())
	if _, err := run(ctx, first, cancel); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	unreachable := &Server{Name: "test", TrustInstructions: true, Transport: func(context.Context) (sdk.Transport, error) { return nil, errors.New("gone") }}
	if got, err := run(t.Context(), unreachable, func() {}); err != nil || got != "echo Speak up." {
		t.Errorf("%q, %v", got, err)
	}
	if lists.Load() != 1 {
		t.Errorf("listed %d times", lists.Load())
	}
}
