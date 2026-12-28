package plan_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/plan"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

const three = `{"tasks":[{"text":"Read the code","status":"doing"},{"text":"Write a parser"},{"text":"Test","after":[2]}]}`

func newAgent(t *testing.T, m llm.Model, opts ...agent.Option) *agent.Agent[string] {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// told returns the plans a model was shown apart from results, by request.
func told(m *agenttest.Model, source string) map[int]string {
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

// result returns the last result among the messages.
func result(t *testing.T, h llm.History) *llm.ToolResultPart {
	t.Helper()
	for _, m := range slices.Backward(h) {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range slices.Backward(r.Parts) {
				if p, ok := p.(*llm.ToolResultPart); ok {
					return p
				}
			}
		}
	}
	t.Fatal("no result")
	return nil
}

func TestTasks(t *testing.T) {
	m := agenttest.Script(
		agenttest.Call("write_plan", three),
		agenttest.Call("update_plan", `{"change":[{"id":1,"status":"done"},{"id":2,"status":"doing"}],"add":[{"text":"The lexer","parent":2},{"text":"Its tests","parent":4}]}`),
		agenttest.Call("update_plan", `{"change":[{"id":2,"text":"Write a scanner","status":"done"},{"id":3,"after":[]}],"remove":[4]}`),
		agenttest.Text("ok"),
		agenttest.Text("still here"),
	)
	var changes []*plan.Changed
	a := newAgent(t, m, plan.Tasks(plan.Config{}), agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if c, ok := ev.(*plan.Changed); ok {
			changes = append(changes, c)
		}
	}))
	r, err := a.Run(t.Context(), "Go.")
	if err != nil {
		t.Fatal(err)
	}
	p := m.Prompts()
	for i, want := range []string{
		"1. [>] Read the code\n2. [ ] Write a parser\n3. [ ] Test (after 2)",
		"1. [x] Read the code\n2. [>] Write a parser\n   4. [ ] The lexer\n      5. [ ] Its tests\n3. [ ] Test (after 2)",
		"1. [x] Read the code\n2. [x] Write a scanner\n3. [ ] Test",
	} {
		if got := result(t, p[i+1].Messages).Text; got != want {
			t.Errorf("%d:\n%s", i, got)
		}
	}
	if len(changes) != 3 || len(changes[1].Old.Tasks) != 3 || len(changes[1].New.Tasks) != 5 {
		t.Errorf("%+v", changes)
	}
	now := plan.Of(r.Conversation.Messages)
	if now.Finished() || len(now.Ready()) != 1 || now.Ready()[0].Text != "Test" {
		t.Errorf("%+v", now)
	}
	if n := told(m, "plan"); len(n) != 0 {
		t.Errorf("the plan was repeated: %v", n)
	}
	if s := p[0].SystemText(); !strings.Contains(s, "write_plan") || s != p[3].SystemText() {
		t.Errorf("%s", s)
	}
	// It is still there in the next run, also if the results are not in sight.
	h := append(r.Conversation.Messages, &llm.Response{Parts: []llm.ResponsePart{&llm.CompactionPart{Summary: "Working."}}})
	if _, err := a.Run(t.Context(), "Go on.", agent.History(h)); err != nil || told(m, "plan")[5] != now.String() {
		t.Error(err, told(m, "plan"))
	}
}

func TestMistakes(t *testing.T) {
	for in, want := range map[string]string{
		`{"tasks":[{"text":" "}]}`:                                              "task 1 has no text",
		`{"tasks":[{"text":"a","after":[2]}]}`:                                  "comes after task 2, which does not exist",
		`{"tasks":[{"text":"a","parent":2}]}`:                                   "part of task 2, which does not exist",
		`{"tasks":[{"text":"a","after":[2]},{"text":"b","after":[1]}]}`:         "wait for each other",
		`{"tasks":[{"text":"a","parent":2},{"text":"b","parent":1}]}`:           "part of itself",
		`{"tasks":[{"text":"a","after":[2],"status":"doing"},{"text":"b"}]}`:    "task 1 has to wait for task 2",
		`{"tasks":[{"text":"a","after":[2],"status":"finished"},{"text":"b"}]}`: "status",
	} {
		m := agenttest.Script(agenttest.Call("write_plan", in), agenttest.Text("ok"))
		r, err := newAgent(t, m, plan.Tasks(plan.Config{})).Run(t.Context(), "Go.")
		if err != nil || len(plan.Of(r.Conversation.Messages).Tasks) != 0 {
			t.Error(err)
		} else if data, _ := json.Marshal(m.Prompts()[1].Messages[2]); !strings.Contains(string(data), want) {
			t.Errorf("%s: %s", in, data)
		}
	}
	for _, in := range []string{`{"change":[{"id":9,"status":"done"}]}`, `{"remove":[9]}`} {
		m := agenttest.Script(agenttest.Call("write_plan", three), agenttest.Call("update_plan", in), agenttest.Text("ok"))
		r, err := newAgent(t, m, plan.Tasks(plan.Config{})).Run(t.Context(), "Go.")
		if err != nil || len(plan.Of(r.Conversation.Messages).Tasks) != 3 {
			t.Error(err)
		}
	}
	for _, c := range []plan.Config{
		{Start: plan.Plan{Tasks: []plan.Task{{ID: 1, Text: "a"}, {ID: 1, Text: "b"}}}},
		{Key: func(context.Context) (string, error) { return "", nil }},
	} {
		if _, err := agent.New[string](nil, plan.Tasks(c)); err == nil {
			t.Errorf("no error for %+v", c)
		}
	}
	if _, err := agent.New[string](nil, plan.First(plan.Approval{Active: func(context.Context) bool { return true }})); err == nil {
		t.Error("no error without Approved")
	}
}

// One agent makes the plan, and another one, which knows nothing else, carries
// it out.
func TestHandover(t *testing.T) {
	c := plan.Config{Store: &store.Memory{}, Key: func(context.Context) (string, error) { return "issue 403", nil }}
	planner := agenttest.Script(agenttest.Call("write_plan", three), agenttest.Text("Planned."))
	r, err := newAgent(t, planner, plan.Tasks(c)).Run(t.Context(), "Make a plan.")
	if err != nil {
		t.Fatal(err)
	}
	made := plan.Of(r.Conversation.Messages)
	m := agenttest.Script(
		agenttest.Call("other", "{}"),
		agenttest.Call("update_plan", `{"change":[{"id":1,"status":"done"}]}`),
		agenttest.Text("Done."),
	)
	// Somebody else changes the plan in the meantime.
	other := tool.New("other", "", func(ctx context.Context, _ struct{}) (string, error) {
		_, err := store.Update(ctx, c.Store, "plan/issue 403", func(p *plan.Plan, _ bool) error {
			p.Tasks = p.Tasks[:2]
			return nil
		})
		return "ok", err
	})
	if _, err := newAgent(t, m, plan.Tasks(c), agent.Tools(other)).Run(t.Context(), "Carry out the plan."); err != nil {
		t.Fatal(err)
	}
	if n := told(m, "plan"); len(n) != 2 || n[1] != made.String() || n[2] != "1. [>] Read the code\n2. [ ] Write a parser" {
		t.Errorf("%v", n)
	}
	// Without a store the plan can be handed over by the program.
	m = agenttest.Script(agenttest.Text("Done."))
	if _, err := newAgent(t, m, plan.Tasks(plan.Config{Start: made})).Run(t.Context(), "Go."); err != nil || told(m, "plan")[1] != made.String() {
		t.Error(err, told(m, "plan"))
	}
	broken := plan.Config{Store: &store.Memory{}, Key: func(context.Context) (string, error) { return "", errors.New("no user") }}
	if _, err := newAgent(t, m, plan.Tasks(broken)).Run(t.Context(), "Go."); err == nil || !strings.Contains(err.Error(), "no user") {
		t.Error(err)
	}
}

func TestFirst(t *testing.T) {
	var ran []string
	do := func(name string, k tool.Kind) tool.Tool {
		return tool.New(name, "", func(context.Context, struct{}) (string, error) { ran = append(ran, name); return "ok", nil }, tool.OfKind(k))
	}
	m := agenttest.Script(
		agenttest.Parts(agenttest.ToolCall("look", "{}"), agenttest.ToolCall("edit", "{}"), agenttest.ToolCall("unknown", "{}")),
		agenttest.Call("write_plan", three),
		agenttest.Call("present_plan", `{"plan":"All of it."}`),
		agenttest.Call("present_plan", `{"plan":"Half of it."}`),
		agenttest.Call("edit", "{}"),
		agenttest.Text("ok"),
		agenttest.Call("edit", "{}"),
		agenttest.Text("ok"),
	)
	a := newAgent(t, m, agent.Tools(do("look", tool.Reads), do("edit", tool.Edits), do("unknown", "")), plan.Tasks(plan.Config{}), plan.First(plan.Approval{}))
	_, err := a.Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || !slices.Equal(ran, []string{"look"}) || p.Calls[0].Meta["summary"] != "All of it." || p.Calls[0].Meta["plan"] == nil {
		t.Fatal(err, ran, p)
	}
	_, err = a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Deny("Too much.")}))
	if p, ok = errors.AsType[*agent.Paused](err); !ok || !strings.Contains(result(t, m.Prompts()[3].Messages).Text, "Too much.") {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err != nil || !slices.Equal(ran, []string{"look", "edit"}) {
		t.Fatal(err, ran)
	}
	// The approval lasts.
	if _, err := a.Run(t.Context(), "More.", agent.Continue(r.Conversation)); err != nil || len(ran) != 3 {
		t.Error(err, ran)
	}
	n := told(m, "state")
	if len(n) != 2 || !strings.HasPrefix(n[1], "Plan first.") || !strings.HasPrefix(n[5], "The plan was approved.") {
		t.Errorf("%v", n)
	}
}

func TestSwitch(t *testing.T) {
	on, ran := true, 0
	c := plan.Approval{
		Active:   func(context.Context) bool { return on },
		Approved: func(context.Context) error { on = false; return nil },
		Allow:    func(_ context.Context, c *agent.ToolCall) bool { return strings.Contains(string(c.Args), "ls") },
	}
	sh := tool.New("sh", "", func(context.Context, struct {
		Command string `json:"command"`
	}) (string, error) {
		ran++
		return "ok", nil
	}, tool.OfKind(tool.Executes))
	yes := agent.OnPaused(func(_ context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
		return agent.Decisions{calls[0].CallID: agent.Approve()}, nil
	})
	script := func() *agenttest.Model {
		return agenttest.Script(
			agenttest.Call("sh", `{"command":"ls"}`),
			agenttest.Call("sh", `{"command":"rm x"}`),
			agenttest.Call("present_plan", `{"plan":"Remove x."}`),
			agenttest.Call("sh", `{"command":"rm x"}`),
			agenttest.Call("present_plan", `{"plan":"Again."}`),
			agenttest.Text("ok"),
		)
	}
	m := script()
	a := newAgent(t, m, agent.Tools(sh), plan.First(c), yes)
	r, err := a.Run(t.Context(), "Go.")
	if err != nil || ran != 2 || on {
		t.Fatal(err, ran, on)
	}
	if last := result(t, m.Prompts()[5].Messages); !strings.Contains(last.Text, "no need") {
		t.Error(last.Text)
	}
	on = true // the user wants to see the next plan again
	if _, err := a.Run(t.Context(), "More.", agent.Continue(r.Conversation), agent.Model(script())); err != nil || ran != 4 || on {
		t.Error(err, ran, on)
	}
	broken := plan.Approval{Active: func(context.Context) bool { return true }, Approved: func(context.Context) error { return errors.New("db") }}
	if _, err := newAgent(t, agenttest.Script(agenttest.Call("present_plan", `{"plan":""}`)), plan.First(broken), yes).Run(t.Context(), "Go."); err == nil || !strings.Contains(err.Error(), "db") {
		t.Error(err)
	}
}

// A workflow that is repeated comes to the same plan without calling the tools.
func TestInWorkflow(t *testing.T) {
	for _, s := range []store.Store{nil, &store.Memory{}} {
		calls, crash := 0, true
		wait := tool.New("wait", "", func(ctx context.Context, _ struct{}) (string, error) {
			calls++
			return "ok", nil
		})
		m := agenttest.Script(
			agenttest.Call("write_plan", three),
			agenttest.Call("update_plan", `{"change":[{"id":1,"status":"done"}]}`),
			agenttest.Call("wait", "{}"),
			agenttest.Call("update_plan", `{"change":[{"id":2,"status":"done"}]}`),
			agenttest.Call("update_plan", `{"add":[{"text":"Celebrate"}]}`),
			agenttest.Text("ok"),
		)
		a := newAgent(t, m, plan.Tasks(plan.Config{Store: s}), agent.Tools(wait), durable.Agent())
		e := &durable.Engine{Store: &store.Memory{}}
		flow := e.Workflow("work", func(ctx context.Context, in string) (string, error) {
			r, err := a.Run(ctx, in)
			if err != nil {
				return "", err
			}
			if crash {
				crash = false
				return "", errors.New("crash")
			}
			return plan.Of(r.Conversation.Messages).String(), nil
		})
		if _, err := flow.Run(t.Context(), "1", "Go."); err == nil {
			t.Fatal("expected a crash")
		}
		if err := e.Restart(t.Context(), "1"); err != nil {
			t.Fatal(err)
		}
		got, err := flow.Run(t.Context(), "1", "Go.")
		if err != nil || got != "1. [x] Read the code\n2. [x] Write a parser\n3. [ ] Test\n4. [ ] Celebrate" || calls != 1 {
			t.Errorf("%v %d\n%s", err, calls, got)
		}
	}
}
