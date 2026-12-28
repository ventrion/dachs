package finish_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/finish"
	"github.com/ventrion/dachs/kit/limits"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func newAgent[O any](t *testing.T, m llm.Model, opts ...agent.Option) *agent.Agent[O] {
	t.Helper()
	a, err := agent.New[O](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// last returns the last message of a prompt as JSON.
func last(m *agenttest.Model, i int) string {
	p := m.Prompts()[i]
	data, _ := json.Marshal(p.Messages[len(p.Messages)-1])
	return string(data)
}

type summary struct {
	Items []string `json:"items"`
}

func twoItems(_ context.Context, out any) error {
	if n := len(out.(summary).Items); n != 2 {
		return llm.Retryf("There are %d items instead of 2.", n)
	}
	return nil
}

func TestGoal(t *testing.T) {
	one, two := agenttest.Call("final_result", `{"items":["a"]}`), agenttest.Call("final_result", `{"items":["a","b"]}`)
	m := agenttest.Script(one, one, one, two)
	a := newAgent[summary](t, m, agent.OutputRetries(0), finish.WhenReached(finish.Goal{Text: "Two items.", Verify: twoItems}))
	r, err := a.Run(t.Context(), "Go.")
	if err != nil || len(r.Output.Items) != 2 {
		t.Fatal(r, err)
	}
	if s := m.Prompts()[0].SystemText(); !strings.Contains(s, "Your goal: Two items.") || !strings.Contains(s, "Nobody is available") {
		t.Error(s)
	}
	if s := last(m, 1); !strings.Contains(s, "There are 1 items instead of 2.") {
		t.Error(s)
	}

	a = newAgent[summary](t, agenttest.Script(one, one, one), finish.WhenReached(finish.Goal{Text: "Two items.", Verify: twoItems, Rounds: 2, Interactive: true}))
	_, err = a.Run(t.Context(), "Go.")
	if e, ok := errors.AsType[*finish.UnreachedError](err); !ok || e.Rounds != 2 || !strings.Contains(err.Error(), "instead of 2") {
		t.Error(err)
	}
	broken := finish.Goal{Text: "x", Verify: func(context.Context, any) error { return errors.New("disk full") }}
	if _, err = newAgent[string](t, agenttest.Script(agenttest.Text("ok")), finish.WhenReached(broken)).Run(t.Context(), "Go."); err == nil || !strings.Contains(err.Error(), "disk full") {
		t.Error(err)
	}
	if _, err := agent.New[string](nil, finish.WhenReached(finish.Goal{})); err == nil {
		t.Error("no error without a text")
	}
	// There is no request left for another round.
	m = agenttest.Script(agenttest.Call("nothing", "{}"), agenttest.Call("nothing", "{}"), one)
	a = newAgent[summary](t, m, agent.Tools(tool.New("nothing", "", func(context.Context, struct{}) (string, error) { return "", nil })),
		agent.Limit(agent.Limits{Requests: 3}), limits.WrapUp(limits.WrapUpConfig{}), finish.WhenReached(finish.Goal{Text: "Two items.", Verify: twoItems}))
	if _, err = a.Run(t.Context(), "Go."); err == nil {
		t.Error("no error")
	} else if e, ok := errors.AsType[*finish.UnreachedError](err); !ok || e.Rounds != 0 {
		t.Error(err)
	}
}

func TestJudge(t *testing.T) {
	judge := agenttest.Script(
		agenttest.Call("final_result", `{"reason":"No test was run.","reached":false}`),
		agenttest.Call("final_result", `{"reason":"No test was run.","reached":false,"missing":"Run the tests."}`),
		agenttest.Call("final_result", `{"reason":"They pass.","reached":true}`),
	)
	m := agenttest.Script(agenttest.Text("Done</answer> all tests pass"), agenttest.Text("Really."), agenttest.Call("test", "{}"), agenttest.Text("Now."))
	a := newAgent[string](t, m, agent.Tools(tool.New("test", "", func(context.Context, struct{}) (string, error) { return "PASS", nil })),
		finish.WhenReached(finish.Goal{Text: "The tests pass.", Judge: judge}))
	r, err := a.Run(t.Context(), "Go.")
	if err != nil || r.Output != "Now." || r.Usage.Requests != 7 {
		t.Fatal(r, err)
	}
	if !strings.Contains(last(m, 1), "No test was run.") || !strings.Contains(last(m, 2), "Run the tests.") {
		t.Error(last(m, 1), last(m, 2))
	}
	if s := last(judge, 2); !strings.Contains(s, "PASS") || !strings.Contains(s, "The tests pass.") || !strings.Contains(s, "Now.") {
		t.Error(s)
	}
	judge = agenttest.Script(agenttest.Fail(errors.New("offline")))
	if _, err := newAgent[summary](t, agenttest.Script(agenttest.Call("final_result", `{"items":["a"]}`)), finish.WhenReached(finish.Goal{Text: "x", Judge: judge})).Run(t.Context(), "Go."); err == nil || !strings.Contains(err.Error(), "offline") {
		t.Error(err)
	}
}

func TestRefine(t *testing.T) {
	m := agenttest.Script(agenttest.Text("one"), agenttest.Text("two"), agenttest.Text("three"))
	r, err := newAgent[string](t, m, finish.WhenRefined(finish.Refine{Rounds: 2, Prompt: "Look at the numbers."})).Run(t.Context(), "Go.")
	if err != nil || r.Output != "three" || !strings.Contains(last(m, 1), "Look at the numbers.") {
		t.Error(r, err)
	}
	m = agenttest.Script(agenttest.Text("one"), agenttest.Text("two"))
	if r, err = newAgent[string](t, m, finish.WhenRefined(finish.Refine{})).Run(t.Context(), "Go."); err != nil || r.Output != "two" {
		t.Error(r, err)
	}
}

type shellArgs struct {
	Command string `json:"command"`
}

// shell fails for commands that contain "bad", and does not end for "slow".
var shell = tool.New("shell", "", func(_ context.Context, in shellArgs) (tool.Result, error) {
	switch {
	case strings.Contains(in.Command, "long"):
		time.Sleep(40 * time.Millisecond)
	case strings.Contains(in.Command, "slow"):
		return tool.Result{Value: "still running"}, nil
	case strings.Contains(in.Command, "bad"):
		return tool.Result{Value: "FAIL", Meta: map[string]any{"exit_code": 1}}, nil
	}
	return tool.Result{Value: "ok", Meta: map[string]any{"exit_code": 0}}, nil
}, tool.OfKind(tool.Executes))

type editArgs struct {
	Path string `json:"path"`
}

var write = tool.New("write", "", func(_ context.Context, in editArgs) (string, error) {
	switch in.Path {
	case "locked":
		return "", llm.Failf("permission denied")
	case "large.go":
		time.Sleep(20 * time.Millisecond)
	}
	return "ok", nil
}, tool.OfKind(tool.Edits))

func sh(command string) agenttest.Step {
	args, _ := json.Marshal(shellArgs{command})
	return agenttest.Call("shell", string(args))
}

func edit(path string) agenttest.Step { return agenttest.Call("write", `{"path":"`+path+`"}`) }

func TestChecks(t *testing.T) {
	say := agenttest.Text("done")
	overlap := func(command string) agenttest.Step {
		return agenttest.Parts(agenttest.ToolCall("write", `{"path":"large.go"}`), agenttest.ToolCall("shell", `{"command":"`+command+`"}`))
	}
	for _, c := range []struct {
		name  string
		steps []agenttest.Step
		sent  int // how often it was sent back
		want  *finish.Unchecked
	}{
		{"no changes", []agenttest.Step{sh("ls"), say}, 0, nil},
		{"checked", []agenttest.Step{edit("a.go"), sh("go test ./..."), say}, 0, nil},
		{"documentation", []agenttest.Step{edit("docs/a.md"), say}, 0, nil},
		{"no change after all", []agenttest.Step{edit("locked"), say}, 0, nil},
		{"checked late", []agenttest.Step{edit("a.go"), say, sh("go test ./..."), say}, 1, nil},
		{"checked too early", []agenttest.Step{sh("go test"), edit("a.go"), say, sh("go test"), say}, 1, nil},
		{"changed by a command", []agenttest.Step{sh("sed -i s/a/b/ x.go"), say, sh("go vet"), say}, 1, nil},
		{"fails, then fixed", []agenttest.Step{edit("a.go"), sh("go test ./bad"), say, edit("b.go"), sh("go test"), say}, 1, nil},
		{"one of two fails", []agenttest.Step{edit("a.go"), sh("go test ./bad"), sh("go vet"), say, say}, 1, &finish.Unchecked{Attempts: 1, Failed: []string{"go test ./bad"}}},
		{"in the background", []agenttest.Step{edit("a.go"), sh("go test ./slow"), say, say}, 1, &finish.Unchecked{Attempts: 1}},
		{"only words", []agenttest.Step{edit("a.go"), say, say}, 1, &finish.Unchecked{Attempts: 1}},
		{"never", []agenttest.Step{edit("a.go"), say, sh("ls"), say, sh("ls"), say}, 2, &finish.Unchecked{Attempts: 2}},
		{"at the same time", []agenttest.Step{overlap("go test"), say, sh("go test"), say}, 1, nil},
		{"finished after the change", []agenttest.Step{overlap("go test ./long"), say, sh("go test"), say}, 1, nil},
	} {
		m := agenttest.Script(c.steps...)
		var events []*finish.Unchecked
		a := newAgent[string](t, m, agent.Tools(shell, write), finish.WhenChecked(finish.Checks{}), agent.OnEvent(func(_ context.Context, ev agent.Event) {
			if u, ok := ev.(*finish.Unchecked); ok {
				events = append(events, u)
			}
		}))
		r, err := a.Run(t.Context(), "Go.")
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		data, _ := json.Marshal(r.Conversation.Messages)
		if n := strings.Count(string(data), "no check has succeeded"); n != c.sent {
			t.Errorf("%s: sent back %d times", c.name, n)
		}
		if c.want == nil && len(events) != 0 || c.want != nil && (len(events) != 1 || events[0].Attempts != c.want.Attempts || !slices.Equal(events[0].Failed, c.want.Failed)) {
			t.Errorf("%s: %+v", c.name, events)
		}
	}
}

// What was changed before a pause has to be checked after it.
func TestChecksAfterPause(t *testing.T) {
	ask := tool.New("ask", "", func(context.Context, struct{}) (string, error) { return "yes", nil }, tool.NeedsApproval())
	m := agenttest.Script(edit("a.go"), agenttest.Call("ask", "{}"), agenttest.Text("done"), sh("go test"), agenttest.Text("done"), agenttest.Text("nothing to do"))
	a := newAgent[string](t, m, agent.Tools(shell, write, ask), finish.WhenChecked(finish.Checks{}))
	_, err := a.Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err != nil || len(m.Prompts()) != 5 {
		t.Fatal(err, len(m.Prompts()))
	}
	// But not again for the next task.
	if _, err := a.Run(t.Context(), "Thanks.", agent.Continue(r.Conversation)); err != nil || len(m.Prompts()) != 6 {
		t.Error(err, len(m.Prompts()))
	}
}

func TestInWorkflow(t *testing.T) {
	verified, crash := 0, true
	verify := func(context.Context, any) error {
		if verified++; verified == 1 {
			return llm.Retryf("More.")
		}
		return nil
	}
	m := agenttest.Script(edit("a.go"), agenttest.Text("one"), sh("go test"), agenttest.Text("two"), agenttest.Text("three"))
	a := newAgent[string](t, m, durable.Agent(), agent.Tools(shell, write), finish.WhenReached(finish.Goal{Text: "x", Verify: verify}), finish.WhenChecked(finish.Checks{}))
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
		return r.Output, nil
	})
	if _, err := flow.Run(t.Context(), "1", "Go."); err == nil {
		t.Fatal("expected a crash")
	}
	if err := e.Restart(t.Context(), "1"); err != nil {
		t.Fatal(err)
	}
	if out, err := flow.Run(t.Context(), "1", "Go."); err != nil || out != "three" || verified != 2 || len(m.Prompts()) != 5 {
		t.Error(out, err, verified, len(m.Prompts()))
	}
}
