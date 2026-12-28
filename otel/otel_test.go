package otel_test

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	upstream "go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/evals"
	"github.com/ventrion/dachs/graph"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/otel"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

// backend keeps everything that is recorded.
type backend struct {
	t      *testing.T
	spans  *tracetest.InMemoryExporter
	reader *sdkmetric.ManualReader
	mu     sync.Mutex
	logs   []sdklog.Record
}

func (b *backend) Export(_ context.Context, records []sdklog.Record) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, r := range records {
		b.logs = append(b.logs, r.Clone())
	}
	return nil
}
func (b *backend) Shutdown(context.Context) error   { return nil }
func (b *backend) ForceFlush(context.Context) error { return nil }

func newBackend(t *testing.T) (*backend, otel.Config) {
	b := &backend{t: t, spans: tracetest.NewInMemoryExporter(), reader: sdkmetric.NewManualReader()}
	return b, otel.Config{
		Tracers: sdktrace.NewTracerProvider(sdktrace.WithSyncer(b.spans)),
		Meters:  sdkmetric.NewMeterProvider(sdkmetric.WithReader(b.reader)),
		Loggers: sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewSimpleProcessor(b))),
	}
}

// tree shows how spans are nested, in the order in which they began.
func (b *backend) tree() string {
	spans := b.spans.GetSpans()
	slices.SortStableFunc(spans, func(x, y tracetest.SpanStub) int { return x.StartTime.Compare(y.StartTime) })
	var out strings.Builder
	var show func(parent trace.SpanID, indent string)
	show = func(parent trace.SpanID, indent string) {
		for _, s := range spans {
			if s.Parent.SpanID() == parent {
				fmt.Fprint(&out, indent, s.Name)
				if s.Status.Code == codes.Error {
					fmt.Fprint(&out, " !", b.attrs(s)["error.type"])
				}
				for _, e := range s.Events {
					fmt.Fprint(&out, " <", e.Name, ">")
				}
				fmt.Fprintln(&out)
				show(s.SpanContext.SpanID(), indent+"  ")
			}
		}
	}
	show(trace.SpanID{}, "")
	return out.String()
}

func (b *backend) attrs(s tracetest.SpanStub) map[string]any { return values(s.Attributes) }

func values(list []attribute.KeyValue) map[string]any {
	out := map[string]any{}
	for _, a := range list {
		out[string(a.Key)] = a.Value.AsInterface()
	}
	return out
}

// span returns the attributes of the n-th span with a name.
func (b *backend) span(name string, n int) map[string]any {
	b.t.Helper()
	for _, s := range b.spans.GetSpans() {
		if s.Name == name {
			if n--; n < 0 {
				return b.attrs(s)
			}
		}
	}
	b.t.Fatalf("no span %q in\n%s", name, b.tree())
	return nil
}

// metrics returns the points of each metric as text.
func (b *backend) metrics() map[string][]string {
	b.t.Helper()
	var data metricdata.ResourceMetrics
	if err := b.reader.Collect(context.Background(), &data); err != nil {
		b.t.Fatal(err)
	}
	out := map[string][]string{}
	for _, s := range data.ScopeMetrics {
		for _, m := range s.Metrics {
			add := func(set attribute.Set, value any) {
				labels := values(set.ToSlice())
				var names []string
				for _, k := range slices.Sorted(maps.Keys(labels)) {
					names = append(names, fmt.Sprint(strings.TrimPrefix(k, "gen_ai."), "=", labels[k]))
				}
				out[m.Name] = append(out[m.Name], fmt.Sprint(value, " ", strings.Join(names, " ")))
			}
			switch d := m.Data.(type) {
			case metricdata.Histogram[float64]:
				for _, p := range d.DataPoints {
					if m.Unit == "s" {
						add(p.Attributes, p.Count)
					} else {
						add(p.Attributes, p.Sum)
					}
				}
			case metricdata.Histogram[int64]:
				for _, p := range d.DataPoints {
					add(p.Attributes, p.Sum)
				}
			case metricdata.Sum[int64]:
				for _, p := range d.DataPoints {
					add(p.Attributes, p.Value)
				}
			}
			slices.Sort(out[m.Name])
		}
	}
	return out
}

func same[T any](t *testing.T, what string, got, want T) {
	t.Helper()
	if g, w := fmt.Sprint(got), fmt.Sprint(want); g != w {
		t.Errorf("%s:\n%s\nwant\n%s", what, g, w)
	}
}

func subset(t *testing.T, got map[string]any, want map[string]any) {
	t.Helper()
	for k, w := range want {
		if g, ok := got[k]; !ok || fmt.Sprint(g) != fmt.Sprint(w) {
			t.Errorf("%s is %v, want %v", k, got[k], w)
		}
	}
}

func respond(u llm.Usage, reason llm.FinishReason, parts ...llm.ResponsePart) agenttest.Step {
	return agenttest.Respond(&llm.Response{Parts: parts, Usage: u, FinishReason: reason, ID: "r1", Model: "test-1", Provider: "test"})
}

type city struct {
	City string `json:"city"`
}

func TestAgent(t *testing.T) {
	b, c := newBackend(t)
	c.Attributes = func(ctx context.Context) []attribute.KeyValue {
		return []attribute.KeyValue{attribute.String("tenant", fmt.Sprint(agent.RunFrom(ctx).Meta()["tenant"]))}
	}
	expert := agent.Must(agent.New[string](agenttest.Script(respond(llm.Usage{InputTokens: 3, OutputTokens: 4}, llm.FinishStop, &llm.TextPart{Text: "Oslo"})), agent.Name("expert")))
	both := make(chan struct{})
	meet := func(ctx context.Context, in city) (string, error) {
		select { // only returns if the calls run in parallel
		case both <- struct{}{}:
		case <-both:
		}
		if trace.SpanFromContext(ctx).SpanContext().SpanID() == (trace.SpanID{}) {
			t.Error("a tool has no span")
		}
		return "sunny in " + in.City, nil
	}
	a := agent.Must(agent.New[city](agenttest.Script(
		respond(llm.Usage{InputTokens: 100, CacheReadTokens: 50, CacheWriteTokens: 10, OutputTokens: 20, ThinkingTokens: 5, InputAudioTokens: 30, OutputAudioTokens: 1, Cost: 0.5}, llm.FinishToolCalls,
			&llm.ToolCallPart{Tool: "meet", CallID: "1", Args: `{"city":"Rome"}`}, &llm.ToolCallPart{Tool: "meet", CallID: "2", Args: `{"city":"Bonn"}`}, &llm.ToolCallPart{Tool: "ask", CallID: "3", Args: `{"prompt":"which?"}`}),
		respond(llm.Usage{InputTokens: 200, OutputTokens: 10, Cost: 0.25}, llm.FinishToolCalls, &llm.ToolCallPart{Tool: "output", CallID: "4", Args: `{"city":"Oslo"}`}),
	), agent.Name("travel"), agent.Meta("tenant", "acme"), agent.OutputMode(llm.OutputTool), agent.Instructions("Be brief."),
		agent.DescribeOutput("output", ""), agent.Settings(llm.Settings{
			MaxTokens: 9, Temperature: new(0.5), TopP: new(0.25), TopK: 3, Seed: new(7), PresencePenalty: new(0.1), FrequencyPenalty: new(0.2),
			Stop: []string{"x"}, Thinking: "high", ServiceTier: "flex",
		}),
		agent.Tools(tool.New("meet", "Meets.", meet), expert.Tool("ask", "Asks."))))
	ctx := agent.Override(t.Context(), otel.Trace(c), otel.Trace(otel.Config{})) // the second one does nothing
	res, err := a.Run(ctx, "Where?")
	if err != nil {
		t.Fatal(err)
	}
	same(t, "output", res.Output.City, "Oslo")

	tree := b.tree()
	for _, want := range []string{"invoke_agent travel\n  chat script\n", "  execute_tool meet\n", "  execute_tool ask\n    invoke_agent expert\n      chat script\n", "  chat script\n  execute_tool output\n"} {
		if !strings.Contains(tree, want) {
			t.Errorf("%q is not in\n%s", want, tree)
		}
	}
	same(t, "number of spans", strings.Count(tree, "\n"), 9)
	id := res.Conversation.ID
	subset(t, b.span("invoke_agent travel", 0), map[string]any{
		"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "travel", "gen_ai.agent.invocation.root": true, "gen_ai.conversation.id": id, "tenant": "acme",
		"gen_ai.request.model": "script", "gen_ai.usage.input_tokens": 300, "gen_ai.usage.output_tokens": 30, "operation.cost": 0.75,
		"gen_ai.response.finish_reasons": []string{"tool_calls"},
		"gen_ai.system_instructions":     `[{"type":"text","content":"Be brief."}]`,
		"gen_ai.input.messages":          `[{"role":"user","parts":[{"type":"text","content":"Where?"}]}]`,
		"gen_ai.output.messages":         `[{"role":"assistant","parts":[{"type":"tool_call","id":"4","name":"output","arguments":{"city":"Oslo"}}],"finish_reason":"tool_calls"}]`,
	})
	if _, ok := b.span("invoke_agent expert", 0)["gen_ai.agent.invocation.root"]; ok {
		t.Error("the expert is a root")
	}
	var first map[string]any
	for _, s := range b.spans.GetSpans() {
		if a := b.attrs(s); a["gen_ai.usage.input_tokens"] == int64(100) {
			first = a
			same(t, "kind", s.SpanKind, trace.SpanKindClient)
		}
	}
	subset(t, first, map[string]any{
		"gen_ai.operation.name": "chat", "gen_ai.provider.name": "test", "gen_ai.request.model": "script", "gen_ai.response.model": "test-1", "gen_ai.response.id": "r1",
		"gen_ai.agent.name": "travel", "gen_ai.conversation.id": id, "tenant": "acme",
		"gen_ai.request.max_tokens": 9, "gen_ai.request.temperature": 0.5, "gen_ai.request.top_p": 0.25, "gen_ai.request.top_k": 3, "gen_ai.request.seed": 7,
		"gen_ai.request.presence_penalty": 0.1, "gen_ai.request.frequency_penalty": 0.2, "gen_ai.request.stop_sequences": []string{"x"},
		"gen_ai.request.reasoning.level": "high", "gen_ai.request.service_tier": "flex",
		"gen_ai.usage.output_tokens": 20, "gen_ai.usage.cache_read.input_tokens": 50, "gen_ai.usage.cache_write.input_tokens": 10,
		"gen_ai.usage.reasoning.output_tokens": 5, "gen_ai.usage.audio.input_tokens": 30, "gen_ai.usage.audio.output_tokens": 1, "operation.cost": 0.5,
	})
	if s := fmt.Sprint(first["gen_ai.tool.definitions"]); !strings.Contains(s, `{"type":"function","name":"meet","description":"Meets.","parameters":{`) {
		t.Error("tools are", s)
	}
	subset(t, b.span("execute_tool ask", 0), map[string]any{
		"gen_ai.tool.name": "ask", "gen_ai.tool.call.id": "3", "gen_ai.tool.type": "function", "gen_ai.tool.description": "Asks.", "gen_ai.agent.name": "travel",
		"gen_ai.tool.call.arguments": `{"prompt":"which?"}`, "gen_ai.tool.call.result": "Oslo",
	})

	m := b.metrics()
	by := " agent.name=travel operation.name=chat provider.name=test request.model=script response.model=test-1"
	same(t, "requests", m["gen_ai.client.inference.duration"], []string{"1 agent.name=expert operation.name=chat provider.name=test request.model=script response.model=test-1", "2" + by})
	same(t, "input", m["gen_ai.client.inference.operation.input_tokens"][1], "300"+by)
	same(t, "output", m["gen_ai.client.inference.operation.output_tokens"][0], "30"+by)
	same(t, "cost", m["operation.cost"], []string{"0.75" + by})
	same(t, "used", m["gen_ai.client.inference.usage.input_tokens"], []string{
		"270" + by + " token.modality=unknown", "3 agent.name=expert operation.name=chat provider.name=test request.model=script response.model=test-1 token.modality=unknown", "30" + by + " token.modality=audio"})
	same(t, "cached", m["gen_ai.client.inference.usage.cache_read.input_tokens"], []string{"50" + by + " token.modality=unknown"})
	same(t, "tools", m["gen_ai.execute_tool.duration"], []string{
		"1 agent.name=travel operation.name=execute_tool tool.name=ask", "1 agent.name=travel operation.name=execute_tool tool.name=output", "2 agent.name=travel operation.name=execute_tool tool.name=meet"})
	run := " agent.invocation.root=true agent.name=travel operation.name=invoke_agent request.model=script"
	same(t, "runs", m["gen_ai.invoke_agent.duration"][0], "1"+run)
	same(t, "requests of a run", m["gen_ai.invoke_agent.inference_calls"][1], "2"+run)
	same(t, "calls of a run", m["gen_ai.invoke_agent.tool_calls"][1], "4"+run)
	if _, ok := m["gen_ai.client.inference.time_to_first_chunk"]; ok {
		t.Error("requests that are not streamed have no first chunk")
	}
}

func TestFailures(t *testing.T) {
	overloaded := &llm.APIError{Status: 529, Message: "secret", Kind: llm.ErrOverloaded}
	type out struct{ N int }
	for _, tt := range []struct {
		name string
		run  func(ctx context.Context) error
		want string
	}{
		{"provider", func(ctx context.Context) error {
			_, err := agent.Must(agent.New[string](agenttest.Script(agenttest.Fail(overloaded)))).Run(ctx, "x")
			return err
		}, "invoke_agent !529\n  chat script !529\n"},
		{"corrections", func(ctx context.Context) error {
			n := 0
			a := agent.Must(agent.New[string](agenttest.Script(agenttest.Call("t", `{"city":1}`), agenttest.Call("t", `{"city":""}`), agenttest.Call("t", `{"city":"x"}`), agenttest.Text("bad"), agenttest.Text("good")),
				agent.Tools(tool.New("t", "T.", func(_ context.Context, in city) (tool.Result, error) {
					if in.City == "" {
						return tool.Result{}, llm.Retryf("secret")
					}
					return tool.Result{Value: "secret", Failed: true}, nil
				})),
				agent.CheckOutput(func(_ context.Context, s string) error {
					if n++; s == "bad" {
						return llm.Retryf("secret")
					}
					return nil
				})))
			_, err := a.Run(ctx, "x")
			return errors.Join(err, errors.New("ok"))
		}, `invoke_agent
  chat script
  chat script <dachs.retry>
  execute_tool t !*llm.RetryError
  chat script <dachs.retry>
  execute_tool t !_OTHER
  chat script
  chat script <dachs.retry>
`},
		{"tool", func(ctx context.Context) error {
			a := agent.Must(agent.New[out](agenttest.Script(agenttest.Call("t", `{}`)), agent.Name("a"),
				agent.Tools(tool.New("t", "T.", func(context.Context, struct{}) (string, error) { return "", fmt.Errorf("secret: %w", errors.New("x")) }))))
			_, err := a.Run(ctx, "x")
			return err
		}, "invoke_agent a !_OTHER\n  chat script\n  execute_tool t !_OTHER\n"},
		{"timeout", func(ctx context.Context) error {
			a := agent.Must(agent.New[string](agenttest.Func(func(ctx context.Context, _ *llm.Prompt) (*llm.Response, error) { <-ctx.Done(); return nil, ctx.Err() }), agent.Timeout(time.Millisecond)))
			_, err := a.Run(ctx, "x")
			return err
		}, "invoke_agent !timeout\n  chat func !timeout\n"},
		{"paused", func(ctx context.Context) error {
			a := agent.Must(agent.New[string](agenttest.Script(agenttest.Call("t", `{}`), agenttest.Text("ok")),
				agent.Tools(tool.New("t", "T.", func(ctx context.Context, _ struct{}) (string, error) {
					if !tool.CallFrom(ctx).Approved {
						return "", tool.AskApproval(nil)
					}
					return "secret", nil
				}))))
			_, err := a.Run(ctx, "x")
			p, ok := errors.AsType[*agent.Paused](err)
			if !ok {
				t.Fatal(err)
			}
			_, err = a.Run(ctx, "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
			return errors.Join(err, errors.New("ok"))
		}, "invoke_agent <dachs.paused>\n  chat script\n  execute_tool t <dachs.paused>\ninvoke_agent\n  execute_tool t\n  chat script\n"},
		{"limits", func(ctx context.Context) error {
			a := agent.Must(agent.New[string](agenttest.Func(respond(llm.Usage{OutputTokens: 9}, "", &llm.ToolCallPart{Tool: "t", CallID: "1", Args: "{}"})),
				agent.Tools(tool.New("t", "T.", func(context.Context, struct{}) (string, error) { return "", nil }))))
			_, err := a.Run(ctx, "x", agent.Limit(agent.Limits{OutputTokens: 5}))
			_, again := a.Run(ctx, "x", agent.Limit(agent.Limits{Requests: 1}))
			return errors.Join(err, again)
		}, "invoke_agent !*agent.LimitError\n  chat func\ninvoke_agent !*agent.LimitError\n  chat func\n  execute_tool t\n"},
		{"keep going", func(ctx context.Context) error {
			n := 0
			a := agent.Must(agent.New[out](agenttest.Script(agenttest.Call("out", `{"N":1}`), agenttest.Call("out", `{"N":1}`)), agent.OutputMode(llm.OutputTool), agent.DescribeOutput("out", ""),
				agent.Use(agent.Hooks{Output: func(ctx context.Context, o *agent.OutputCall, next agent.OutputFunc) (any, error) {
					if n++; n == 1 {
						return nil, agent.KeepGoing("go on")
					}
					return next(ctx, o)
				}})))
			_, err := a.Run(ctx, "x")
			return errors.Join(err, errors.New("ok"))
		}, "invoke_agent\n  chat script\n  chat script\n  execute_tool out\n"},
	} {
		for _, quiet := range []bool{false, true} {
			t.Run(fmt.Sprint(tt.name, " ", quiet), func(t *testing.T) {
				b, c := newBackend(t)
				c.NoContent = quiet
				if err := tt.run(agent.Override(t.Context(), otel.Trace(c))); err == nil {
					t.Error("no error")
				}
				same(t, "spans", b.tree(), tt.want)
				if all := fmt.Sprintf("%+v", b.spans.GetSpans()); quiet && (strings.Contains(all, "secret") || strings.Contains(all, "messages")) {
					t.Errorf("has content: %s", all)
				}
			})
		}
	}
}

func TestStream(t *testing.T) {
	b, c := newBackend(t)
	m := agenttest.Func(agenttest.Text("Hello, world"))
	a := agent.Must(agent.New[string](m, otel.Trace(c)))
	if _, err := a.Stream(t.Context(), "x").Result(); err != nil {
		t.Fatal(err)
	}
	s := b.span("chat func", 0)
	if first, _ := s["gen_ai.response.time_to_first_chunk"].(float64); first <= 0 || s["gen_ai.request.stream"] != true {
		t.Error(s)
	}
	same(t, "metric", len(b.metrics()["gen_ai.client.inference.time_to_first_chunk"]), 1)

	// Without an agent.
	b.spans.Reset()
	direct := otel.Model(m, c)
	for range direct.Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("x")}}) {
		break
	}
	subset(t, b.span("chat func", 0), map[string]any{"gen_ai.response.finish_reasons": []string{"interrupted"}, "gen_ai.request.stream": true})
	b.spans.Reset()
	for range direct.Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("x")}}) {
	}
	if s := b.span("chat func", 0); !strings.Contains(fmt.Sprint(s["gen_ai.output.messages"]), "Hello, world") {
		t.Error(s)
	}
	b.spans.Reset()
	if _, err := direct.Generate(t.Context(), &llm.Prompt{}); err != nil {
		t.Error(err)
	}
	b.span("chat func", 0)
	b.spans.Reset()
	broken := otel.Model(brokenModel{m}, c)
	for range broken.Stream(t.Context(), &llm.Prompt{}) {
	}
	same(t, "a broken stream", b.tree(), "chat func !500\n")
	subset(t, b.span("chat func", 0), map[string]any{"gen_ai.response.finish_reasons": []string{"error"}})
	if _, ok := llm.As[brokenModel](broken); !ok {
		t.Error("the model is hidden")
	}

	// A model chosen by a function is recorded once, and its first chunk if it is wrapped.
	b.spans.Reset()
	a = agent.Must(agent.New[string](nil, agent.ModelFunc(func(context.Context) (llm.Model, error) { return direct, nil }), otel.Trace(c)))
	if _, err := a.Stream(t.Context(), "x").Result(); err != nil {
		t.Fatal(err)
	}
	same(t, "spans", b.tree(), "invoke_agent\n  chat func\n")
	if b.span("chat func", 0)["gen_ai.request.stream"] != true {
		t.Error("it does not know that it streams")
	}
	b.spans.Reset()
	if a, err := a.With(agent.ModelFunc(func(context.Context) (llm.Model, error) { return m, nil })); err != nil {
		t.Fatal(err)
	} else if _, err := a.Run(t.Context(), "x"); err != nil {
		t.Fatal(err)
	}
	same(t, "spans", b.tree(), "invoke_agent\n  chat func\n")
}

// TestDurable interrupts a workflow and lets it go on.
func TestDurable(t *testing.T) {
	b, c := newBackend(t)
	engine := &durable.Engine{Store: &store.Memory{}}
	interrupt, broken := func() {}, true
	a := agent.Must(agent.New[city](agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		switch len(p.Messages) {
		case 1:
			return agenttest.Call("out", `{"city":1}`)(ctx, p)
		case 3:
			if broken {
				broken = false
				interrupt()
				return nil, ctx.Err()
			}
		}
		return agenttest.Call("out", `{"city":"x"}`)(ctx, p)
	}), otel.Trace(c), agent.Name("a"), agent.OutputMode(llm.OutputTool), agent.DescribeOutput("out", ""), durable.Agent()))
	flow := engine.Workflow("flow", func(ctx context.Context, in string) (string, error) {
		r, err := a.Run(ctx, in)
		if err != nil {
			return "", err
		}
		_, err = a.Run(ctx, in)
		return r.Output.City, err
	})
	ctx, cancel := context.WithCancel(t.Context())
	interrupt = cancel
	if _, err := flow.Run(ctx, "1", "x"); err == nil {
		t.Fatal("not interrupted")
	}
	same(t, "first attempt", b.tree(), "invoke_agent a\n  chat func\n  execute_tool out !*llm.RetryError\n  chat func !canceled <dachs.retry>\n")
	b.spans.Reset()
	if out, err := flow.Run(t.Context(), "1", "x"); out != "x" || err != nil {
		t.Fatal(out, err)
	}
	same(t, "second attempt", b.tree(), "invoke_agent a\n  chat func <dachs.retry>\n  execute_tool out\ninvoke_agent a\n  chat func\n  execute_tool out !*llm.RetryError\n  chat func <dachs.retry>\n  execute_tool out\n")
}

func TestWorkflow(t *testing.T) {
	b, c := newBackend(t)
	upstream.SetTracerProvider(c.Tracers)
	upstream.SetMeterProvider(c.Meters)
	upstream.SetLoggerProvider(c.Loggers)
	ctx := agent.Override(t.Context(), otel.Trace(otel.Config{}))
	a := agent.Must(agent.New[string](agenttest.Auto()))
	g := graph.New[struct{}, string, string]("g")
	write := g.Step("write", func(ctx context.Context, _ *graph.Run[struct{}], in string) (string, error) {
		r, err := a.Run(ctx, in)
		if err != nil {
			return "", err
		}
		return r.Output, nil
	})
	ask := g.Ask[string, string]("ask")
	g.Start().To(write)
	write.To(ask)
	ask.To(g.End())
	_, err := otel.Workflow(ctx, otel.Config{}, "research", func(ctx context.Context) (string, error) { return g.Run(ctx, nil, "x") })
	if _, ok := errors.AsType[*graph.Paused](err); !ok {
		t.Fatal(err)
	}
	same(t, "spans", b.tree(), "invoke_workflow research <dachs.paused>\n  invoke_agent\n    chat auto\n")
	same(t, "name", b.span("invoke_workflow research", 0)["gen_ai.workflow.name"], "research")

	otel.Scores(otel.Config{})(ctx, &evals.Trial{Scores: []evals.Score{{Name: "x", Value: 1.5}}})
	same(t, "events", len(b.logs), 1)
}

func TestScores(t *testing.T) {
	b, c := newBackend(t)
	c.Attributes = func(context.Context) []attribute.KeyValue { return []attribute.KeyValue{attribute.Int("n", 1)} }
	m := &evals.Monitor{Report: otel.Scores(c), Evaluators: []evals.Evaluator{
		evals.FuncOf("polite", func(context.Context, *evals.Trial) (evals.Score, error) {
			return evals.Pass(true, "says please"), nil
		}),
		evals.Contains{Value: "nothing"},
		evals.FuncOf("length", func(context.Context, *evals.Trial) (float64, error) { return 2.5, nil }),
		evals.FuncOf("tone", func(context.Context, *evals.Trial) (string, error) { return "warm", nil }),
		evals.FuncOf("broken", func(context.Context, *evals.Trial) (string, error) { return "", errors.New("oops") }),
	}}
	a := agent.Must(agent.New[string](agenttest.Func(agenttest.Text("please")), otel.Trace(c), m.Agent()))
	if _, err := a.Run(t.Context(), "x"); err != nil {
		t.Fatal(err)
	}
	if err := m.Wait(t.Context()); err != nil {
		t.Fatal(err)
	}
	got := map[string]map[string]any{}
	for _, r := range b.logs {
		attrs := map[string]any{}
		r.WalkAttributes(func(a attribute.KeyValue) bool { attrs[string(a.Key)] = a.Value.AsInterface(); return true })
		got[fmt.Sprint(attrs["gen_ai.evaluation.name"])] = attrs
		same(t, "name", r.EventName(), "gen_ai.evaluation.result")
		if run := b.spans.GetSpans()[1]; r.SpanID() != run.SpanContext.SpanID() || run.Name != "invoke_agent" {
			t.Error("the event does not belong to the run")
		}
	}
	const e = "gen_ai.evaluation."
	for name, want := range map[string]map[string]any{
		"polite":   {e + "score.label": "pass", e + "score.value": 1.0, e + "explanation": "says please", "n": 1},
		"contains": {e + "score.label": "fail", e + "score.value": 0.0},
		"length":   {e + "score.value": 2.5},
		"tone":     {e + "score.label": "warm"},
		"broken":   {"error.type": "_OTHER"},
	} {
		if got[name] == nil {
			t.Errorf("no event for %s in %v", name, got)
			continue
		}
		subset(t, got[name], want)
	}
}
