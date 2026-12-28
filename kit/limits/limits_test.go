package limits_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/limits"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

type readArgs struct {
	Path string `json:"path"`
	Line int    `json:"line,omitzero"`
}

func reader(read func(readArgs) (string, error)) agent.Option {
	return agent.Tools(tool.New("read", "", func(_ context.Context, in readArgs) (string, error) { return read(in) }))
}

func run(t *testing.T, m llm.Model, opts ...agent.Option) (*agent.Result[string], error) {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a.Run(t.Context(), "Go.")
}

// remarks returns what the model was told by a source, by request.
func remarks(m *agenttest.Model, source string) map[int]string {
	out := map[int]string{}
	for i, p := range m.Prompts() {
		if r, ok := p.Messages[len(p.Messages)-1].(*llm.Request); ok {
			for _, part := range r.Parts {
				if c, ok := part.(*llm.ContextPart); ok && c.Source == source {
					out[i+1] = c.Text
				}
			}
		}
	}
	return out
}

func TestLoopsOfCalls(t *testing.T) {
	a, b, a2 := agenttest.Call("read", `{"path":"a","line":1}`), agenttest.Call("read", `{"path":"b"}`), agenttest.Call("read", `{"line":1, "path":"a"}`)
	n := 0
	same := func(readArgs) (string, error) { return "x", nil }
	other := func(readArgs) (string, error) { n++; return fmt.Sprint(n), nil }
	for _, c := range []struct {
		name  string
		read  func(readArgs) (string, error)
		steps []agenttest.Step
		at    int
		want  string
	}{
		{"same result", same, []agenttest.Step{a, a2, a}, 4, "last 3 calls of read"},
		{"same error", func(readArgs) (string, error) { return "", llm.Failf("no such file") }, []agenttest.Step{a, a2, a}, 4, "last 3 calls of read"},
		{"between others", same, []agenttest.Step{a, b, a, a}, 5, "last 3 calls of read"},
		{"same call", other, []agenttest.Step{a, a, a, a, a}, 6, "same call of read 5 times"},
		{"in turn", other, []agenttest.Step{a, b, a, b, a, b}, 7, "read and read in turn, 3 times"},
		{"no loop", other, []agenttest.Step{a, b, a, a, b}, 0, ""},
	} {
		m := agenttest.Script(append(c.steps, agenttest.Text("done"))...)
		_, err := run(t, m, reader(c.read), limits.StopLoops(limits.Loops{}))
		got := remarks(m, "loops")
		if err != nil || c.at == 0 && len(got) != 0 || c.at != 0 && (len(got) != 1 || !strings.Contains(got[c.at], c.want)) {
			t.Errorf("%s: %v %v", c.name, got, err)
		}

		if c.at == 0 {
			continue
		}
		m = agenttest.Script(append(c.steps, agenttest.Text("done"))...)
		_, err = run(t, m, reader(c.read), limits.StopLoops(limits.Loops{Found: limits.EndRun}))
		if e, ok := errors.AsType[*limits.LoopError](err); !ok || len(e.Loop.Tools) == 0 || !strings.Contains(err.Error(), "goes round in circles") {
			t.Errorf("%s: %v", c.name, err)
		}
		m = agenttest.Script(append(c.steps, agenttest.Text("done"))...)
		if _, err = run(t, m, reader(c.read), limits.StopLoops(limits.Loops{SameResult: -1, SameCall: -1, Alternating: -1, SameText: -1, Repeats: -1, Window: -1})); err != nil || len(remarks(m, "loops")) != 0 {
			t.Errorf("%s: %v", c.name, err)
		}
	}
}

func TestLoopOfTexts(t *testing.T) {
	m := agenttest.Script(agenttest.Text("Done, I think."), agenttest.Text("done,  I think."), agenttest.Text("Done, I think."), agenttest.Text("Better"))
	_, err := run(t, m, agent.OutputRetries(5), limits.StopLoops(limits.Loops{}), agent.CheckOutput(func(_ context.Context, s string) error {
		if s != "Better" {
			return llm.Retryf("no")
		}
		return nil
	}))
	if got := remarks(m, "loops"); err != nil || len(got) != 1 || !strings.Contains(got[4], "same answer 3 times") {
		t.Error(got, err)
	}
}

func TestRepetition(t *testing.T) {
	passage := "Let me check the config file once more. "
	long := "First. " + strings.Repeat(passage, 500)
	for name, first := range map[string]agenttest.Step{
		"text":      agenttest.Text(long),
		"thinking":  agenttest.Parts(&llm.ThinkingPart{Text: long}),
		"arguments": agenttest.Call("read", `{"path":"`+long),
	} {
		m := agenttest.Script(first, agenttest.Text("Fine."))
		received, rejected := 0, 0
		r, err := run(t, m, reader(func(readArgs) (string, error) { return "", nil }), limits.StopLoops(limits.Loops{}), agent.OnEvent(func(_ context.Context, ev agent.Event) {
			switch ev := ev.(type) {
			case *llm.PartDelta:
				received += len(ev.Text + ev.Thinking + ev.Args)
			case *agent.ResponseRejected:
				rejected++
			}
		}))
		if err != nil || r.Output != "Fine." || rejected != 1 {
			t.Fatal(name, r, err, rejected)
		}
		if received < 2000 || received > 2600 {
			t.Errorf("%s: stopped after %d characters", name, received)
		}
		if got := remarks(m, "loops"); !strings.Contains(got[2], "same passage") {
			t.Error(name, got)
		}
		// The remark and the response that was stopped are not kept.
		if h := r.Messages(); len(h) != 2 || len(h[0].(*llm.Request).Parts) != 1 {
			t.Errorf("%s: %d messages", name, len(h))
		}

		m = agenttest.Script(first, first)
		_, err = run(t, m, reader(func(readArgs) (string, error) { return "", nil }), limits.StopLoops(limits.Loops{}))
		if e, ok := errors.AsType[*limits.LoopError](err); !ok || !strings.Contains(e.Loop.Passage, "config file") || e.Loop.Count < 8 {
			t.Error(name, err)
		}
	}

	var table strings.Builder
	for i := range 300 {
		fmt.Fprintf(&table, "| %d | item %d |\n", i, i*7)
	}
	for name, text := range map[string]string{
		"table":   table.String(),
		"line":    strings.Repeat("=", 5000),
		"numbers": strings.Repeat("0 1 0 1 1 0 0 1 0 1 0 1 1 1 0\n", 200),
		"few":     strings.Repeat(passage, 6) + strings.Repeat("A sentence that is different. ", 6),
		"ending":  strings.Repeat("abcdefghijkl", 400),
	} {
		if r, err := run(t, agenttest.Script(agenttest.Text(text)), limits.StopLoops(limits.Loops{})); err != nil || r.Output != text {
			t.Errorf("%s was stopped: %v", name, err)
		}
	}
}

func TestCalls(t *testing.T) {
	a, b, c := agenttest.Call("read", `{"path":"a"}`), agenttest.Call("read", `{"path":"b"}`), agenttest.Call("read", `{"path":"c"}`)
	results := func(m *agenttest.Model) string {
		var out []string
		for _, p := range m.Prompts() {
			for _, part := range p.Messages[len(p.Messages)-1].(*llm.Request).Parts {
				if r, ok := part.(*llm.ToolResultPart); ok {
					out = append(out, r.Text)
				}
			}
		}
		return strings.Join(out, "|")
	}
	tries := 0
	read := func(in readArgs) (string, error) {
		if in.Path == "b" {
			if tries++; tries == 1 {
				return "", llm.Failf("busy")
			}
		}
		return "ok " + in.Path, nil
	}
	m := agenttest.Script(a, a, b, b, c, agenttest.Text("done"))
	if _, err := run(t, m, reader(read), limits.Calls(limits.PerRun{Tools: map[string]int{"read": 3}, Once: []string{"read"}})); err != nil {
		t.Fatal(err)
	}
	if got := results(m); !strings.HasPrefix(got, "ok a|You have already made this call") || !strings.Contains(got, "|busy|ok b|You have used all 3 calls of read.") {
		t.Error(got)
	}
	m = agenttest.Script(a, c, agenttest.Text("done"))
	if _, err := run(t, m, reader(read), limits.Calls(limits.PerRun{Total: 1})); err != nil || !strings.Contains(results(m), "used all 1 tool calls") {
		t.Error(results(m), err)
	}
	if _, err := agent.New[string](m, limits.Calls(limits.PerRun{Tools: map[string]int{"read": 0}})); err == nil {
		t.Error("no error")
	}

	// A call that has to be approved counts once.
	approve := agent.OnPaused(func(_ context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
		return agent.Decisions{calls[0].CallID: agent.Approve()}, nil
	})
	pay := tool.New("read", "", func(ctx context.Context, in readArgs) (string, error) {
		if !tool.CallFrom(ctx).Approved {
			return "", tool.AskApproval(nil)
		}
		return "paid", nil
	})
	m = agenttest.Script(a, c, agenttest.Text("done"))
	if _, err := run(t, m, agent.Tools(pay), approve, limits.Calls(limits.PerRun{Tools: map[string]int{"read": 2}})); err != nil || results(m) != "paid|paid" {
		t.Error(results(m), err)
	}
}

func reply(u llm.Usage, parts ...llm.ResponsePart) agenttest.Step {
	return agenttest.Respond(&llm.Response{Parts: parts, Usage: u})
}

func TestWrapUp(t *testing.T) {
	read := func(readArgs) (string, error) { return "x", nil }
	call := agenttest.ToolCall("read", `{"path":"a"}`)
	for _, c := range []struct {
		limit agent.Limits
		usage func(i int) llm.Usage
		at    int
		want  any
	}{
		{agent.Limits{Requests: 3}, nil, 3, "requests"},
		{agent.Limits{Requests: 1}, nil, 1, "requests"},
		{agent.Limits{ToolCalls: 2}, nil, 3, "tool_calls"},
		{agent.Limits{OutputTokens: 100}, func(int) llm.Usage { return llm.Usage{OutputTokens: 30} }, 3, "output_tokens"},
		{agent.Limits{InputTokens: 1000}, func(i int) llm.Usage { return llm.Usage{InputTokens: 100 * i} }, 3, "input_tokens"},
		{agent.Limits{TotalTokens: 1000}, func(i int) llm.Usage { return llm.Usage{InputTokens: 100 * i, OutputTokens: 1} }, 3, "total_tokens"},
		{agent.Limits{Cost: 1}, func(i int) llm.Usage { return llm.Usage{Cost: 0.3} }, 3, "cost"},
		{agent.Limits{}, nil, 0, nil},
	} {
		i := 0
		m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			i++
			if i > 6 || p.ToolChoice.Mode == llm.ChooseNone {
				return agenttest.Text("What I have so far.")(ctx, p)
			}
			r := &llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "read", CallID: fmt.Sprint(i), Args: call.Args}}}
			if c.usage != nil {
				r.Usage = c.usage(i)
			}
			return r, nil
		})
		r, err := run(t, m, reader(read), agent.Limit(c.limit), limits.WrapUp(limits.WrapUpConfig{}))
		if err != nil {
			t.Errorf("%+v: %v", c.limit, err)
			continue
		}
		if r.Meta[limits.WrappedUp] != c.want || c.at != 0 && (i != c.at || remarks(m, "limits")[c.at] == "") {
			t.Errorf("%+v: %v in request %d", c.limit, r.Meta, i)
		}
	}
}

func TestWrapUpKeepsOutput(t *testing.T) {
	type answer struct {
		Text string `json:"text"`
	}
	m := agenttest.Script(agenttest.Call("read", `{"path":"a"}`), agenttest.Call(agent.DefaultOutputName, `{"text":"x"}`))
	a := agent.Must(agent.New[answer](m, reader(func(readArgs) (string, error) { return "", nil }), agent.OutputMode(llm.OutputTool), agent.Limit(agent.Limits{Requests: 2}), limits.WrapUp(limits.WrapUpConfig{Prompt: "Now!"})))
	r, err := a.Run(t.Context(), "Go.")
	if err != nil || r.Output.Text != "x" {
		t.Fatal(r, err)
	}
	last := m.Prompts()[1]
	if c := last.ToolChoice; c.Mode != llm.ChooseRequired || len(c.Names) != 1 || c.Names[0] != agent.DefaultOutputName || len(last.Tools) != 2 || remarks(m, "limits")[2] != "Now!" {
		t.Errorf("%+v", last)
	}
}

func TestWrapUpInTime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		n := 0
		m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			n++
			time.Sleep(10 * time.Second)
			if p.ToolChoice.Mode == llm.ChooseNone {
				return agenttest.Text("done")(ctx, p)
			}
			return agenttest.Call("read", `{"path":"a"}`)(ctx, p)
		})
		r, err := run(t, m, reader(func(readArgs) (string, error) { time.Sleep(20 * time.Second); return "", nil }), agent.Timeout(100*time.Second),
			limits.WrapUp(limits.WrapUpConfig{}), limits.ShowRemaining(limits.Remaining{}))
		// After two steps, 40 seconds are left. Another step and an answer would
		// take exactly as long, which is too much.
		if err != nil || r.Meta[limits.WrappedUp] != "time" || n != 3 {
			t.Error(r, err, n)
		}
	})
}

func TestShowRemaining(t *testing.T) {
	b := &limits.Budgets{List: []limits.Budget{{Cost: 10}, {Tokens: 5000, Per: limits.Month, Name: "team"}}}
	m := agenttest.Script(reply(llm.Usage{InputTokens: 1000, OutputTokens: 234, Cost: 0.555}, agenttest.ToolCall("read", `{"path":"a"}`)), agenttest.Text("done"))
	r, err := run(t, m, reader(func(readArgs) (string, error) { return "", nil }), b.Agent(),
		agent.Limit(agent.Limits{Requests: 20, ToolCalls: 3, TotalTokens: 200_000, Cost: 2}), limits.ShowRemaining(limits.Remaining{Budgets: b}))
	if err != nil {
		t.Fatal(err)
	}
	want := "What is left for this task:\n- 19 requests, including this one\n- 2 tool calls\n- about 198k tokens\n- $1.44\n- $9.44 today\n- about 3.7k tokens this month (team)"
	if got := remarks(m, "limits")[2]; got != want {
		t.Errorf("%s", got)
	}
	for _, msg := range r.Messages() {
		if q, ok := msg.(*llm.Request); ok {
			for _, p := range q.Parts {
				if _, ok := p.(*llm.ContextPart); ok {
					t.Error("the remark was kept")
				}
			}
		}
	}

	m = agenttest.Script(agenttest.Call("read", `{"path":"a"}`), agenttest.Text("done"))
	if _, err := run(t, m, reader(func(readArgs) (string, error) { return "", nil }), agent.Limit(agent.Limits{Requests: 100, ToolCalls: 1}), limits.ShowRemaining(limits.Remaining{From: 0.5})); err != nil {
		t.Fatal(err)
	}
	if got := remarks(m, "limits"); len(got) != 1 || got[2] != "What is left for this task:\n- 0 tool calls\nCome to an end now." {
		t.Errorf("%v", got)
	}
	if _, err := run(t, agenttest.Script(), limits.ShowRemaining(limits.Remaining{Budgets: b})); err == nil || !strings.Contains(err.Error(), "Budgets.Agent") {
		t.Error(err)
	}
}

type customer string

func from(ctx context.Context) (customer, error) { return deps.From[customer](ctx), nil }

func TestBudgets(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		mem := &store.Memory{}
		var spent []limits.Status
		b := &limits.Budgets{
			Store: mem,
			List: []limits.Budget{
				{Cost: 1},
				{Name: "customer", Per: limits.Month, Of: func(ctx context.Context) (string, error) {
					c, err := from(ctx)
					return string(c), err
				}, Limits: func(ctx context.Context) (float64, int, error) {
					if c, _ := from(ctx); c == "blocked" {
						return -1, 0, nil
					}
					return 0, 1500, nil
				}},
				{Per: limits.Conversation, Tokens: 700},
				{Per: limits.Total},
			},
			Spent: func(_ context.Context, s []limits.Status) { spent = s },
		}
		usage := llm.Usage{InputTokens: 400, OutputTokens: 100, Cost: 0.1}
		inner := agent.Must(agent.New[string](agenttest.Func(reply(usage, &llm.TextPart{Text: "inner"}))))
		ask := func(c customer, opts ...agent.Option) error {
			m := agenttest.Script(reply(usage, agenttest.ToolCall("ask", `{"prompt":"x"}`)), reply(usage, &llm.TextPart{Text: "x"}))
			a := agent.Must(agent.New[string](m, agent.Tools(inner.Tool("ask", "")), b.Agent()))
			_, err := a.Run(t.Context(), "Go.", append(opts, agent.Deps(c))...)
			return err
		}
		// The request of the inner agent uses up what is left of the conversation.
		err := ask("a")
		e, ok := errors.AsType[*limits.BudgetError](err)
		if !ok || e.Status.Per != limits.Conversation || e.Status.Tokens != 1000 || !strings.Contains(err.Error(), "1000 of 700 tokens spent in this conversation") {
			t.Fatal(err)
		}
		if len(spent) != 4 || spent[0].Cost != 0.2 || spent[0].Requests != 2 || spent[1].Of != "a" || spent[1].Used() != 1000.0/1500 {
			t.Errorf("%+v", spent)
		}
		if err := ask("a"); err == nil || !strings.Contains(err.Error(), "this month (customer)") {
			t.Error(err)
		}
		if err := ask("blocked"); err == nil || !strings.Contains(err.Error(), "$0.00 of $-1.00") {
			t.Error(err)
		}
		ask("b")
		all, err := b.Status(deps.With(t.Context(), customer("b")), "b")
		if err != nil || len(all) != 3 || all[0].Cost != 0.5 || all[1].Tokens != 1000 || all[1].Exhausted() || all[0].Exhausted() {
			t.Errorf("%+v %v", all, err)
		}
		if some, _ := b.Status(t.Context(), ""); len(some) != 2 {
			t.Errorf("%+v", some)
		}

		// A new day.
		time.Sleep(24 * time.Hour)
		all, _ = b.Status(deps.With(t.Context(), customer("a")), "a")
		if all[0].Cost != 0 || all[1].Tokens != 1500 || all[2].Cost != 0.5 {
			t.Errorf("%+v", all)
		}
		time.Sleep(31 * 24 * time.Hour)
		if err := b.Clean(t.Context(), time.Now().Add(-time.Hour)); err != nil {
			t.Fatal(err)
		}
		n := 0
		for range mem.List(t.Context(), store.Query{}) {
			n++
		}
		if all, _ = b.Status(deps.With(t.Context(), customer("a")), "a"); n != 1 || all[2].Cost != 0.5 {
			t.Error(n, all)
		}
	})
}

func TestBudgetConfiguration(t *testing.T) {
	for _, list := range [][]limits.Budget{{{Per: "week"}}, {{Cost: 1}, {Tokens: 1, Per: limits.Day}}} {
		if _, err := agent.New[string](agenttest.Script(), (&limits.Budgets{List: list}).Agent()); err == nil {
			t.Error("no error")
		}
	}
	failing := &limits.Budgets{List: []limits.Budget{{Of: func(context.Context) (string, error) { return "", errors.New("who?") }}}}
	if _, err := run(t, agenttest.Script(), failing.Agent()); err == nil || !strings.Contains(err.Error(), "who?") {
		t.Error(err)
	}
	// Models of tests have no price.
	free := &limits.Budgets{List: []limits.Budget{{Cost: 1}}, NeedPrices: true}
	_, err := run(t, agenttest.Script(agenttest.Text("x")), free.Agent())
	all, _ := free.Status(t.Context(), "")
	if err == nil || all[0].Unpriced != 1 {
		t.Errorf("%v %+v", err, all)
	}
	if e, ok := errors.AsType[*agent.RunError](err); !ok || len(e.Conversation.Messages) != 2 {
		t.Error("the response is lost")
	}
}

func TestBudgetInWorkflow(t *testing.T) {
	b := &limits.Budgets{List: []limits.Budget{{Cost: 1}}}
	m := agenttest.Script(reply(llm.Usage{Cost: 0.25}, agenttest.ToolCall("read", `{"path":"a"}`)), reply(llm.Usage{Cost: 0.25}, &llm.TextPart{Text: "done"}))
	fail := true
	a := agent.Must(agent.New[string](m, b.Agent(), durable.Agent(), reader(func(readArgs) (string, error) { return "", nil })))
	engine := &durable.Engine{Store: &store.Memory{}}
	flow := engine.Workflow("w", func(ctx context.Context, _ string) (string, error) {
		r, err := a.Run(ctx, "Go.")
		if err != nil {
			return "", err
		}
		if fail {
			fail = false
			return "", errors.New("crash")
		}
		return r.Output, nil
	})
	if _, err := flow.Run(t.Context(), "1", ""); err == nil {
		t.Fatal("no crash")
	}
	if err := engine.Restart(t.Context(), "1"); err != nil {
		t.Fatal(err)
	}
	if out, err := flow.Run(t.Context(), "1", ""); err != nil || out != "done" {
		t.Fatal(out, err)
	}
	if all, _ := b.Status(t.Context(), ""); all[0].Cost != 0.5 || all[0].Requests != 2 {
		t.Errorf("%+v", all)
	}
}

// What a response costs counts even if it is the last thing the run gets.
func TestBudgetOfFailedRequest(t *testing.T) {
	b := &limits.Budgets{List: []limits.Budget{{Tokens: 1_000_000}}}
	big := agenttest.Respond(&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "x"}}, FinishReason: llm.FinishStop, Usage: llm.Usage{InputTokens: 90_000}})
	a := agent.Must(agent.New[string](agenttest.Script(big), b.Agent(), agent.Limit(agent.Limits{TotalTokens: 50_000})))
	if _, err := a.Run(t.Context(), "x"); err == nil {
		t.Fatal("no error")
	}
	if s, err := b.Status(t.Context(), ""); err != nil || s[0].Tokens != 90_000 {
		t.Error(s, err)
	}
}
