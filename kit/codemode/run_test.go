package codemode_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/codemode"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

func newAgent(t *testing.T, m llm.Model, opts ...agent.Option) *agent.Agent[string] {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// stored returns the conversation as it is after it was stored as JSON.
func stored(t *testing.T, c agent.Conversation) agent.Conversation {
	t.Helper()
	b, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	var out agent.Conversation
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestToolsAreHidden(t *testing.T) {
	s := &shop{}
	m := agenttest.Script(program("refund(id=1)"), agenttest.Text("ok"))
	plan := tool.New("plan", "Makes a plan.", func(context.Context, struct{}) (string, error) { return "", nil }, tool.OfKind(tool.Thinks))
	res, err := newAgent(t, m, agent.Tools(s.tools()), agent.Tools(plan), codemode.Tools(codemode.Config{})).Run(t.Context(), "Go.")
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	var text string
	for _, d := range m.Prompts()[0].Tools {
		names = append(names, d.Name)
		if d.Name == "run_code" {
			text = d.Description
		}
	}
	if slices.Sort(names); !slices.Equal(names, []string{"plan", "run_code"}) {
		t.Error("the model sees", names)
	}
	for _, want := range []string{
		"order(id: int) -> {id: int, total: float, note?: str}\n    Returns an order.\n    id: The number of the order",
		`list_orders(customer: str, limit: int = 3, status: "open" | "closed" = None) -> list[int]` + "\n    Lists the orders of a customer.\n    Newest first.",
		"refund(id: int) -> str",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("%q is missing in\n%s", want, text)
		}
	}
	if u := res.Usage; u.Requests != 2 || u.ToolCalls != 2 {
		t.Errorf("%d requests and %d calls were counted", u.Requests, u.ToolCalls)
	}
}

func TestSelection(t *testing.T) {
	names := func(opts ...agent.Option) string {
		m := agenttest.Script(agenttest.Text("ok"))
		if _, err := newAgent(t, m, append([]agent.Option{agent.Tools((&shop{}).tools())}, opts...)...).Run(t.Context(), "Go."); err != nil {
			t.Fatal(err)
		}
		var list []string
		for _, d := range m.Prompts()[0].Tools {
			list = append(list, d.Name)
		}
		slices.Sort(list)
		return strings.Join(list, " ")
	}
	if got := names(codemode.Tools(codemode.Config{Tools: []string{"order"}})); got != "list-orders refund run_code" {
		t.Error(got)
	}
	if got := names(codemode.Tools(codemode.Config{Select: func(t tool.Tool) bool { return t.Name != "refund" }})); got != "refund run_code" {
		t.Error(got)
	}
	if got := names(codemode.Tools(codemode.Config{Tools: []string{"other"}})); got != "list-orders order refund" {
		t.Error("without functions there is no use for programs:", got)
	}
	hide := agent.Use(agent.Hooks{Tools: func(_ context.Context, tools []tool.Tool) ([]tool.Tool, error) {
		return slices.DeleteFunc(slices.Clone(tools), func(t tool.Tool) bool { return t.Name == "run_code" }), nil
	}})
	if got := names(hide, codemode.Tools(codemode.Config{})); got != "list-orders order refund" {
		t.Error("the tools must stay if there are no programs:", got)
	}
}

func TestConfigErrors(t *testing.T) {
	for _, opt := range []agent.Option{
		codemode.Tools(codemode.Config{Tools: []string{"a"}, Select: func(tool.Tool) bool { return true }}),
		codemode.Tools(codemode.Config{Steps: -1}),
		codemode.Tools(codemode.Config{Library: &codemode.Library{}}),
		codemode.Orchestrate(codemode.Workflow{Tasks: -1}),
	} {
		if _, err := agent.New[string](agenttest.Auto(), opt); err == nil || !strings.HasPrefix(err.Error(), "codemode: ") {
			t.Error(err)
		}
	}
}

func TestFailures(t *testing.T) {
	for _, c := range []struct {
		name, code string
		outcome    llm.Outcome
		want       []string
		not        []string
	}{
		{"in the program", "a = order(id=1)\nrefund(id=1)\nprint('x')\ndef f(d):\n  return d['nope']\nf(a)", llm.Retried, []string{
			`The program has failed: key "nope" not in dict`, "Line 5 in f: return d['nope']", "called from line 6: f(a)",
			`1. order(id=1) returned {"id":1,"total":1.5}`, "2. refund(id=1) returned refunded 1", "not undone", "It had printed:\nx",
		}, nil},
		{"of a tool", "order(id=1)\norder(id=901)", llm.Failed, []string{"The program has failed: order: There is no order 901.", "Line 2: order(id=901)", "2. order(id=901) failed: There is no order 901."}, nil},
		{"wrong arguments", "order(id='x')", llm.Retried, []string{"order: "}, nil},
		{"unknown argument", "order(number=1)", llm.Retried, []string{"number", "order(id: int)"}, []string{"made these calls"}},
		{"missing argument", "list_orders()", llm.Retried, []string{"customer"}, nil},
		{"syntax", "x = 1\nimport os", llm.Retried, []string{"nothing has happened", "Line 2", "There is no import"}, nil},
		{"unknown name", "refnd(id=1)", llm.Retried, []string{"Line 1: undefined: refnd"}, nil},
		{"f-string", "x = 1\nprint(f'{x}')", llm.Retried, []string{"There are no f-strings"}, nil},
		{"empty", " \n", llm.Retried, []string{"empty"}, nil},
		{"own failure", "fail('no', 'way')", llm.Retried, []string{"no way"}, nil},
		{"load", "load('os', 'x')", llm.Retried, []string{"load"}, nil},
		{"no functions but those given", "open('/etc/passwd')", llm.Retried, []string{"undefined: open"}, nil},
		{"guards are out of reach", "$guard", llm.Retried, []string{"Line 1"}, nil},
		{"too much work", "refund(id=1)\nwhile True:\n  pass", llm.Retried, []string{"3000000 steps", "1. refund(id=1) returned refunded 1"}, nil},
		{"attempt cannot save it", "def f():\n  while True:\n    pass\nattempt(f)\nrefund(id=1)", llm.Retried, []string{"3000000 steps"}, []string{"refunded"}},
		{"too many calls", "parallel(lambda i: refund(id=i), range(101))", llm.Retried, []string{"more than the 100 calls"}, []string{"refunded"}},
		{"attempt cannot make more calls", "for i in range(200):\n  attempt(refund, id=1)", llm.Retried, []string{"more than the 100 calls", "(80 more)", "100. refund(id=1) returned"}, []string{"80. "}},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := try(t, c.code, codemode.Config{}, agent.Tools((&shop{}).tools()))
			if got.Outcome != c.outcome {
				t.Error(got.Outcome)
			}
			for _, w := range c.want {
				if !strings.Contains(got.Text, w) {
					t.Errorf("%q is missing in\n%s", w, got.Text)
				}
			}
			for _, w := range c.not {
				if strings.Contains(got.Text, w) {
					t.Errorf("%q must not be in\n%s", w, got.Text)
				}
			}
		})
	}
}

func TestOutputIsCut(t *testing.T) {
	c := codemode.Config{Output: 100}
	if got := try(t, "'é' * 1000", c, agent.Tools((&shop{}).tools())); !strings.HasPrefix(got.Text, strings.Repeat("é", 50)+"\n[1900 more bytes") {
		t.Error(got.Text)
	}
	if got := try(t, "for i in range(100):\n  print('é' * 9)", c, agent.Tools((&shop{}).tools())); len(got.Text) > 200 || !strings.Contains(got.Text, "more bytes were printed") {
		t.Error(got.Text)
	}
}

// pausing runs an agent whose model runs one program, until it pauses.
func pausing(t *testing.T, code string, opts ...agent.Option) (build func(m llm.Model) *agent.Agent[string], p *agent.Paused) {
	t.Helper()
	build = func(m llm.Model) *agent.Agent[string] {
		return newAgent(t, m, append(opts, codemode.Tools(codemode.Config{}))...)
	}
	_, err := build(agenttest.Script(program(code))).Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatal(err)
	}
	return build, p
}

const refunds = `a = order(id=1)
print("got", a["id"])
r = parallel(lambda i: refund(id=i), [1, 2])
order(id=3)
r`

func TestApproval(t *testing.T) {
	for _, c := range []struct {
		name   string
		decide func(calls []agent.PendingCall) agent.Decisions
		want   string
		log    string
	}{
		{"approved", func(p []agent.PendingCall) agent.Decisions {
			return agent.Decisions{p[0].CallID: agent.Approve(), p[1].CallID: agent.Approve()}
		}, "got 1\nResult: [\"refunded 1\",\"refunded 2\"]", "order(1) refund(1) refund(2) order(3)"},
		{"other arguments", func(p []agent.PendingCall) agent.Decisions {
			return agent.Decisions{p[0].CallID: agent.Approve().WithArgs(orderArgs{ID: 7}), p[1].CallID: agent.Approve()}
		}, "got 1\nResult: [\"refunded 7\",\"refunded 2\"]", "order(1) refund(2) refund(7) order(3)"},
		{"answered", func(p []agent.PendingCall) agent.Decisions {
			return agent.Decisions{p[0].CallID: agent.Answer("done by hand"), p[1].CallID: agent.Approve()}
		}, "got 1\nResult: [\"done by hand\",\"refunded 2\"]", "order(1) refund(2) order(3)"},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := &shop{}
			build, p := pausing(t, refunds, agent.Tools(s.tools(tool.NeedsApproval())))
			if len(p.Calls) != 2 || p.Calls[0].Tool != "refund" || string(p.Calls[0].Args) != `{"id":1}` || p.Calls[0].Agent != "" {
				t.Fatalf("%+v", p.Calls)
			}
			if s.all() != "order(1)" {
				t.Error("before the decision:", s.all())
			}
			res, err := build(agenttest.Script(agenttest.Text("ok"))).Run(t.Context(), "", agent.Resume(stored(t, p.Conversation), c.decide(p.Calls)))
			if err != nil {
				t.Fatal(err)
			}
			if got := answers(res.Messages()); len(got) != 1 || got[0].Text != c.want {
				t.Errorf("%+v", got[0])
			}
			// The two refunds happen at the same time.
			log := strings.Fields(s.all())
			if len(log) == 4 {
				slices.Sort(log[1:3])
			}
			if got := strings.Join(log, " "); got != c.log {
				t.Error(got)
			}
		})
	}
}

func TestDenied(t *testing.T) {
	s := &shop{}
	build, p := pausing(t, refunds, agent.Tools(s.tools(tool.NeedsApproval())))
	res, err := build(agenttest.Script(agenttest.Text("ok"))).Run(t.Context(), "", agent.Resume(stored(t, p.Conversation), agent.Decisions{
		p.Calls[0].CallID: agent.Deny("Not this one."), p.Calls[1].CallID: agent.Approve(),
	}))
	if err != nil {
		t.Fatal(err)
	}
	got := answers(res.Messages())[0]
	if got.Outcome != llm.Failed || !strings.Contains(got.Text, "Not this one.") || !strings.Contains(got.Text, "3. refund(id=2) returned refunded 2") {
		t.Errorf("%s: %s", got.Outcome, got.Text)
	}
	if s.all() != "order(1) refund(2)" {
		t.Error(s.all())
	}
}

func TestDeniedAndHandled(t *testing.T) {
	s := &shop{}
	build, p := pausing(t, "v, err = attempt(refund, id=1)\n[v, err]", agent.Tools(s.tools(tool.NeedsApproval())))
	res, err := build(agenttest.Script(agenttest.Text("ok"))).Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Deny("No.")}))
	if err != nil {
		t.Fatal(err)
	}
	if got := answers(res.Messages())[0]; !strings.Contains(got.Text, "No.") || got.Outcome != llm.Succeeded {
		t.Errorf("%s: %s", got.Outcome, got.Text)
	}
}

// The consent is for one call with its arguments, and not for the next one.
func TestApprovalIsForOneCall(t *testing.T) {
	s := &shop{}
	build, p := pausing(t, "refund(id=1)\nrefund(id=1)", agent.Tools(s.tools(tool.NeedsApproval())))
	for range 1 {
		_, err := build(agenttest.Script()).Run(t.Context(), "", agent.Resume(stored(t, p.Conversation), agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
		next, ok := errors.AsType[*agent.Paused](err)
		if !ok || s.all() != "refund(1)" {
			t.Fatal(err, s.all())
		}
		p = next
	}
	res, err := build(agenttest.Script(agenttest.Text("ok"))).Run(t.Context(), "", agent.Resume(stored(t, p.Conversation), agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err != nil || s.all() != "refund(1) refund(1)" || answers(res.Messages())[0].Text != "refunded 1" {
		t.Error(err, s.all())
	}
}

// The consent for a call is not one for the calls its tool makes in turn.
func TestApprovalIsNotPassedOn(t *testing.T) {
	s := &shop{}
	clerk := tool.New("clerk", "", func(ctx context.Context, in orderArgs) (any, error) {
		s.did("clerk")
		return agent.RunFrom(ctx).Call(ctx, "refund", quote(in))
	}, tool.NeedsApproval())
	build, p := pausing(t, "clerk(id=1)", agent.Tools(s.tools(tool.NeedsApproval())), agent.Tools(clerk))
	_, err := build(agenttest.Script(agenttest.Text("ok"))).Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if _, ok := errors.AsType[*agent.Paused](err); !ok || s.all() != "clerk" {
		t.Error(err, s.all())
	}
}

func TestOnPaused(t *testing.T) {
	s := &shop{}
	m := agenttest.Script(program(refunds), agenttest.Text("ok"))
	asked := 0
	res, err := newAgent(t, m, agent.Tools(s.tools(tool.NeedsApproval())), codemode.Tools(codemode.Config{}),
		agent.OnPaused(func(_ context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
			asked += len(calls)
			d := agent.Decisions{}
			for _, c := range calls {
				d[c.CallID] = agent.Approve()
			}
			return d, nil
		})).Run(t.Context(), "Go.")
	if err != nil || asked != 2 || answers(res.Messages())[0].Outcome != llm.Succeeded {
		t.Error(err, asked)
	}
}

// If the functions behave differently after a pause, the program must not
// silently get the wrong results.
func TestChangedProgram(t *testing.T) {
	s := &shop{}
	_, p := pausing(t, "refund(id=order(id=1)['id'])", agent.Tools(s.tools(tool.NeedsApproval())))
	c := stored(t, p.Conversation)
	for _, m := range c.Pending[0].Nested.Messages {
		if r, ok := m.(*llm.Request); ok {
			for _, part := range r.Parts {
				if res, ok := part.(*llm.ToolResultPart); ok {
					res.Text = `{"id": 5}`
				}
			}
		}
	}
	res, err := newAgent(t, agenttest.Script(agenttest.Text("ok")), agent.Tools(s.tools(tool.NeedsApproval())), codemode.Tools(codemode.Config{})).
		Run(t.Context(), "", agent.Resume(c, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err != nil {
		t.Fatal(err)
	}
	if got := answers(res.Messages())[0]; got.Outcome != llm.Retried || !strings.Contains(got.Text, "where it had made another call") {
		t.Errorf("%s: %s", got.Outcome, got.Text)
	}
}

// A function the program needs is gone when it is resumed.
func TestMissingFunction(t *testing.T) {
	s := &shop{}
	_, p := pausing(t, "refund(id=order(id=1)['id'])", agent.Tools(s.tools(tool.NeedsApproval())))
	res, err := newAgent(t, agenttest.Script(agenttest.Text("ok")), agent.Tools(tool.Only(s.tools(tool.NeedsApproval()), "refund")), codemode.Tools(codemode.Config{})).
		Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err != nil {
		t.Fatal(err)
	}
	if got := answers(res.Messages())[0].Text; !strings.Contains(got, "cannot go on, because its functions have changed") || !strings.Contains(got, "2. refund(id=1) returned refunded 1") {
		t.Error(got)
	}
}

func TestHooksEventsAndLimits(t *testing.T) {
	s := &shop{}
	var seen []string
	watch := agent.Use(agent.Hooks{Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
		seen = append(seen, c.Tool.Name)
		if c.Tool.Name == "run_code" && !c.Tool.Kind.Harmless() {
			t.Error("it is the calls of a program that need permission")
		}
		return next(ctx, c)
	}})
	m := agenttest.Script(program("order(id=1)\norder(id=2)['id']"), agenttest.Text("ok"))
	a := newAgent(t, m, agent.Tools(s.tools()), watch, codemode.Tools(codemode.Config{}))
	var events []string
	stream := a.Stream(t.Context(), "Go.")
	for ev := range stream.Events() {
		switch ev := ev.(type) {
		case *agent.ToolStarted:
			events = append(events, "+"+ev.Tool)
		case *agent.ToolFinished:
			events = append(events, "-"+ev.Result.Tool)
		}
	}
	if got := strings.Join(events, " "); got != "+run_code +order -order +order -order -run_code" {
		t.Error(got)
	}
	if got := strings.Join(seen, " "); got != "run_code order order" {
		t.Error(got)
	}

	s = &shop{}
	m = agenttest.Script(program("[order(id=i)['id'] for i in range(9)]"), agenttest.Text("ok"))
	_, err := newAgent(t, m, agent.Tools(s.tools()), codemode.Tools(codemode.Config{}), agent.Limit(agent.Limits{ToolCalls: 4})).Run(t.Context(), "Go.")
	if _, ok := errors.AsType[*agent.LimitError](err); !ok || s.all() != "order(0) order(1) order(2)" {
		t.Error(err, s.all())
	}
}

func TestParallelCalls(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		slow := tool.New("slow", "", func(ctx context.Context, in orderArgs) (int, error) {
			time.Sleep(time.Second)
			return in.ID, nil
		})
		m := agenttest.Script(program("sum(parallel(lambda i: slow(id=i), range(10)))"), agenttest.Text("ok"))
		start := time.Now()
		res, err := newAgent(t, m, agent.Tools(slow), codemode.Tools(codemode.Config{Parallel: 4})).Run(t.Context(), "Go.")
		if err != nil {
			t.Fatal(err)
		}
		if got := answers(res.Messages())[0].Text; got != "45" || time.Since(start) != 3*time.Second {
			t.Error(got, time.Since(start))
		}
	})
}

func TestTimeouts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		slow := tool.New("slow", "", func(ctx context.Context, in orderArgs) (int, error) {
			select {
			case <-time.After(time.Duration(in.ID) * time.Second):
				return in.ID, nil
			case <-ctx.Done():
				return 0, ctx.Err()
			}
		})
		// The limit is for each call, not for the program.
		m := agenttest.Script(program("[slow(id=4), slow(id=4), attempt(slow, id=9)[1] != None]"), agenttest.Text("ok"))
		res, err := newAgent(t, m, agent.Tools(slow), codemode.Tools(codemode.Config{}), agent.ToolTimeout(5*time.Second)).Run(t.Context(), "Go.")
		if err != nil {
			t.Fatal(err)
		}
		if got := answers(res.Messages())[0].Text; got != "[4,4,true]" {
			t.Error(got)
		}
		m = agenttest.Script(program("slow(id=100)"))
		start := time.Now()
		if _, err := newAgent(t, m, agent.Tools(slow), codemode.Tools(codemode.Config{}), agent.Timeout(5*time.Second)).Run(t.Context(), "Go."); err == nil || time.Since(start) != 5*time.Second {
			t.Error(err, time.Since(start))
		}
	})
}

var errStop = errors.New("stop")

func TestCancel(t *testing.T) {
	for _, code := range []string{"stop()\nwhile True:\n  pass", "attempt(stop)\nrefund(id=1)"} {
		s := &shop{}
		ctx, cancel := context.WithCancelCause(t.Context())
		defer cancel(nil)
		stop := tool.New("stop", "", func(context.Context, struct{}) (string, error) { cancel(errStop); return "", nil })
		m := agenttest.Script(program(code), agenttest.Text("ok"))
		_, err := newAgent(t, m, agent.Tools(s.tools()), agent.Tools(stop), codemode.Tools(codemode.Config{Steps: 1e12})).Run(ctx, "Go.")
		if !errors.Is(err, errStop) || s.all() != "" {
			t.Error(err, s.all())
		}
	}
}

// A program that is computing notices that it was cancelled.
func TestCancelComputation(t *testing.T) {
	ctx, cancel := context.WithTimeoutCause(t.Context(), 50*time.Millisecond, errStop)
	defer cancel()
	m := agenttest.Script(program("while True:\n  attempt(sorted, range(1000))"), agenttest.Text("ok"))
	_, err := newAgent(t, m, agent.Tools((&shop{}).tools()), codemode.Tools(codemode.Config{Steps: 1e12})).Run(ctx, "Go.")
	if !errors.Is(err, errStop) {
		t.Error(err)
	}
}

// two calls run_code twice in the same response.
func two(first, second string) agenttest.Step {
	return agenttest.Parts(&llm.ToolCallPart{Tool: "run_code", CallID: "1", Args: quote(map[string]string{"code": first})},
		&llm.ToolCallPart{Tool: "run_code", CallID: "2", Args: quote(map[string]string{"code": second})})
}

// Programs can use a lot of memory, so only one of them runs at a time.
func TestOneProgramAtATime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		running := 0
		work := tool.New("work", "", func(context.Context, struct{}) (int, error) {
			running++
			defer func() { running-- }()
			time.Sleep(time.Second)
			return running, nil
		})
		start := time.Now()
		m := agenttest.Script(two("x = work()\nx", "[x, work()]"), agenttest.Text("ok"))
		res, err := newAgent(t, m, agent.Tools(work), codemode.Tools(codemode.Config{Keep: 100})).Run(t.Context(), "Go.")
		if err != nil {
			t.Fatal(err)
		}
		if a := answers(res.Messages()); a[0].Text != "1" || a[1].Text != "[1,1]" || time.Since(start) != 2*time.Second {
			t.Error(a[0].Text, a[1].Text, time.Since(start))
		}
	})
}

func TestRetries(t *testing.T) {
	bad := program("nope")
	m := agenttest.Script(bad, bad, bad, bad, program("1"), agenttest.Text("ok"))
	if _, err := newAgent(t, m, agent.Tools((&shop{}).tools()), codemode.Tools(codemode.Config{})).Run(t.Context(), "Go."); err != nil {
		t.Error(err)
	}
	m = agenttest.Script(bad, bad, bad, bad, bad)
	if _, err := newAgent(t, m, agent.Tools((&shop{}).tools()), codemode.Tools(codemode.Config{})).Run(t.Context(), "Go."); err == nil {
		t.Error("a model that never gets it right goes on forever")
	}
}

func TestKeep(t *testing.T) {
	s := &shop{}
	c := codemode.Tools(codemode.Config{Keep: 1000})
	m := agenttest.Script(
		program("a = order(id=1)\nb = set([1, 2])\n_c = 1\ndef f():\n  return 1\nbig = 'x' * 2000\nlen(big)"),
		program("a['id'] += 1\nb.append(3)\nx = 1\nfail('oops')"), // does not count
		program("a['id'] += 1\nb.append(3)\n[a['id'], b]"),
		program("a['id'] += 1\n[a['id'], b, refund(id=5)]"),
	)
	a := newAgent(t, m, agent.Tools(s.tools(tool.NeedsApproval())), c)
	_, err := a.Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatal(err)
	}
	if !strings.Contains(m.Prompts()[0].Tools[0].Description, "Variables of earlier programs") {
		t.Error("the model is not told")
	}
	m = agenttest.Script(program("a['id'] += 1\n[a['id'], b]"), program("c"), agenttest.Text("ok"))
	a = newAgent(t, m, agent.Tools(s.tools(tool.NeedsApproval())), c)
	res, err := a.Run(t.Context(), "", agent.Resume(stored(t, p.Conversation), agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err != nil {
		t.Fatal(err)
	}
	got := answers(res.Conversation.Messages)
	want := []string{"2000\n[The next program will not have these variables", "oops", "[2,[1,2,3]]", `[3,[1,2,3],"refunded 5"]`, "[4,[1,2,3]]", "undefined: c"}
	for i, w := range want {
		if !strings.Contains(got[i].Text, w) {
			t.Errorf("%d: %q is missing in\n%s", i, w, got[i].Text)
		}
	}
	if strings.Contains(got[0].Text, "_c") || !strings.Contains(got[0].Text, "big") {
		t.Error(got[0].Text)
	}
}

// A tool that is an agent of its own can pause within a program.
func TestNestedAgent(t *testing.T) {
	s := &shop{}
	build := func(m llm.Model, workers llm.Model) *agent.Agent[string] {
		clerk := newAgent(t, workers, agent.Name("clerk"), agent.Tools(s.tools(tool.NeedsApproval())))
		return newAgent(t, m, agent.Tools(clerk.Tool("clerk", "Does things.")), codemode.Tools(codemode.Config{}))
	}
	worker := func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		if got := answers(p.Messages); len(got) > 0 {
			return agenttest.Text("clerk: "+got[0].Text)(context.Background(), p)
		}
		id := "1"
		if strings.Contains(quote(p.Messages[0]), "two") {
			id = "2"
		}
		return agenttest.Call("refund", `{"id":`+id+`}`)(context.Background(), p)
	}
	_, err := build(agenttest.Script(program("parallel(clerk, ['one', 'two'])")), agenttest.Func(worker)).Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Calls) != 2 || p.Calls[0].Agent != "clerk" {
		t.Fatal(err)
	}
	res, err := build(agenttest.Script(agenttest.Text("ok")), agenttest.Func(worker)).Run(t.Context(), "", agent.Resume(stored(t, p.Conversation), agent.Decisions{
		p.Calls[0].CallID: agent.Approve(), p.Calls[1].CallID: agent.Approve(),
	}))
	if err != nil {
		t.Fatal(err)
	}
	if got := answers(res.Messages())[0].Text; got != `["clerk: refunded 1","clerk: refunded 2"]` {
		t.Error(got)
	}
	log := strings.Fields(s.all())
	if slices.Sort(log); strings.Join(log, " ") != "refund(1) refund(2)" {
		t.Error(log)
	}
}

func TestFiles(t *testing.T) {
	photo := tool.New("photo", "", func(context.Context, struct{}) (tool.Result, error) {
		return tool.Result{Value: "a photo", Files: []*llm.File{{MediaType: "image/png", Data: []byte("png")}}}, nil
	})
	got := try(t, "photo()", codemode.Config{}, agent.Tools(photo))
	if got.Text != "a photo" || len(got.Files) != 1 {
		t.Errorf("%+v", got)
	}
}
