package background_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/background"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func call(name, id, args string) *llm.ToolCallPart {
	return &llm.ToolCallPart{Tool: name, CallID: id, Args: args}
}

func last(p *llm.Prompt) string {
	var b strings.Builder
	for _, p := range p.Messages[len(p.Messages)-1].(*llm.Request).Parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			fmt.Fprintf(&b, "[%s%s] %s\n", p.CallID, p.Outcome, p.Text)
		case *llm.ContextPart:
			fmt.Fprintf(&b, "<%s> %s\n", p.Key, p.Text)
		case *llm.UserPart:
			fmt.Fprintf(&b, "%s: %d\n", p.Author, len(p.Content))
		}
	}
	return b.String()
}

// late lets a model take its time, so that everything that happens meanwhile is
// in the next request.
func late(d time.Duration, step at.Step) at.Step {
	return func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) { time.Sleep(d); return step(ctx, p) }
}

func contains(t *testing.T, text string, parts ...string) {
	t.Helper()
	for _, p := range parts {
		if !strings.Contains(text, p) {
			t.Errorf("%q is missing in:\n%s", p, text)
		}
	}
}

// slow takes as many seconds as its argument says, and fails in the way it says.
func slow(name string, opts ...tool.Option) tool.Tool {
	return tool.New(name, "Takes time.", func(ctx context.Context, in struct {
		Seconds int    `json:"seconds"`
		Fail    string `json:"fail,omitzero"`
	}) (tool.Result, error) {
		select {
		case <-time.After(time.Duration(in.Seconds) * time.Second):
		case <-ctx.Done():
			return tool.Result{}, ctx.Err()
		}
		switch in.Fail {
		case "retry":
			return tool.Result{}, llm.Retryf("Use another number.")
		case "fail":
			return tool.Result{}, llm.Failf("The machine is off.")
		case "failed":
			return tool.Result{Value: "It was in vain.", Failed: true}, nil
		case "ask":
			if !tool.CallFrom(ctx).Approved {
				return tool.Result{}, tool.AskApproval(nil)
			}
		case "break":
			return tool.Result{}, errBroken
		case "file":
			return tool.Result{Value: "A file.", Files: []*llm.File{{Name: "a.png", MediaType: "image/png", Data: []byte("x")}}}, nil
		}
		return tool.Result{Value: fmt.Sprint(name, " is done")}, nil
	}, opts...)
}

var errBroken = errors.New("broken")

func TestBackground(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := at.Script(
			at.Parts(call("render", "1", `{"seconds":60}`), call("crawl", "2", `{"seconds":60,"run_in_background":true}`), call("crawl", "3", `{"seconds":1,"run_in_background":false}`),
				call("search", "4", `{"seconds":2}`), call("search", "5", `{"seconds":90}`), call("alone", "6", `{"seconds":20}`)),
			at.Parts(call("crawl", "7", `{"seconds":1,"run_in_background":"yes"}`), call("crawl", "8", `{"seconds":"x","run_in_background":true}`)),
			late(35*time.Second, at.Text("I am waiting.")), at.Text("Still."), at.Text("done"),
		)
		shorten := agent.Use(agent.Hooks{Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
			v, err := next(ctx, c)
			if r, ok := v.(tool.Result); ok {
				r.Value = strings.ToUpper(fmt.Sprint(r.Value))
				return r, err
			}
			return v, err
		}})
		a := agent.Must(agent.New[string](m, agent.Tools(slow("render"), slow("crawl"), slow("search"), slow("alone", tool.Exclusive())), shorten,
			background.Tools(background.Config{Always: []string{"render", "alone"}, Choice: []string{"crawl"}, After: 10 * time.Second})))
		var finished []string
		start := time.Now()
		s := a.Stream(t.Context(), "Go.")
		for ev := range s.Events() {
			if f, ok := ev.(*background.Finished); ok {
				finished = append(finished, fmt.Sprint(f.Result.CallID, " ", f.Duration))
			}
		}
		if r, err := s.Result(); err != nil || r.Output != "done" {
			t.Fatal(err, r)
		}
		if d := time.Since(start); d != 90*time.Second {
			t.Error(d)
		}
		slices.Sort(finished)
		if !slices.Equal(finished, []string{"1 1m0s", "2 1m0s", "5 1m30s"}) {
			t.Error(finished)
		}
		p := m.Prompts()
		contains(t, p[0].Instructions[0].Text, "in the background: render", "if you set run_in_background: crawl", "are moved")
		for _, tl := range p[0].Tools {
			if strings.Contains(tl.Parameters.String(), "run_in_background") != (tl.Name == "crawl") {
				t.Error(tl.Name, tl.Parameters)
			}
		}
		contains(t, last(p[1]), "[1] Started.", "[2] Started.", "[3] CRAWL IS DONE", "[4] SEARCH IS DONE", "[5] Started.", "[6] ALONE IS DONE")
		contains(t, last(p[2]), "[7retried] run_in_background must be true or false", "[8retried]")
		contains(t, last(p[3]), "<render 1> The call has returned:\n\nRENDER IS DONE", "<crawl 2> The call has returned:")
		contains(t, last(p[4]), "<search 5> The call has returned:")
	})
}

func TestOutcomes(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := at.Script(
			at.Parts(call("a", "1", `{"seconds":1,"fail":"retry"}`), call("a", "2", `{"seconds":1,"fail":"fail"}`), call("a", "3", `{"seconds":1,"fail":"failed"}`),
				call("a", "4", `{"seconds":1,"fail":"file"}`)),
			late(time.Minute, at.Text("waiting")),
			at.Parts(call("a", "5", `{"seconds":1,"fail":"ask"}`)),
			at.Text("waiting"),
			at.Parts(call("a", "6", `{"seconds":1,"fail":"ask"}`)),
			at.Text("waiting"),
			at.Text("done"),
		)
		a := agent.Must(agent.New[string](m, agent.Tools(slow("a")), background.Tools(background.Config{Always: []string{"a"}})))
		_, err := a.Run(t.Context(), "Go.")
		p, ok := errors.AsType[*agent.Paused](err)
		if !ok || p.Calls[0].CallID != "6" {
			t.Fatal(err)
		}
		contains(t, last(m.Prompts()[2]), "try again:\n\nUse another number.", "has failed:\n\nThe machine is off.", "has failed:\n\nIt was in vain.", "returned:\n\nA file.", "tool a: 2")
		contains(t, last(m.Prompts()[4]), "Make it again")
		// After a decision, nothing is in the way of the background.
		if r, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{"6": agent.Approve()})); err != nil || r.Output != "done" {
			t.Fatal(err)
		}
		contains(t, last(m.Prompts()[5]), "[6] Started.")
	})
	m := at.Script(at.Parts(call("a", "1", `{"seconds":0,"fail":"break"}`)), at.Text("waiting"), at.Text("done"))
	_, err := agent.Must(agent.New[string](m, agent.Tools(slow("a")), background.Tools(background.Config{Always: []string{"a"}}))).Run(t.Context(), "Go.")
	if te, ok := errors.AsType[*agent.ToolError](err); !ok || te.CallID != "1" || !errors.Is(err, errBroken) {
		t.Error(err)
	}
}

// A decision about a call is made before it goes to the background.
func TestApprovalFirst(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		guard := agent.Use(agent.Hooks{Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
			if !c.Approved {
				return nil, tool.AskApproval(nil)
			}
			return next(ctx, c)
		}})
		for _, opts := range [][]agent.Option{{agent.Tools(slow("a")), guard}, {agent.Tools(slow("a", tool.NeedsApproval()))}} {
			m := at.Script(at.Parts(call("a", "1", `{"seconds":1}`)), at.Text("waiting"), at.Text("done"))
			a := agent.Must(agent.New[string](m, append(opts, background.Tools(background.Config{Always: []string{"a"}}))...))
			_, err := a.Run(t.Context(), "Go.")
			p, ok := errors.AsType[*agent.Paused](err)
			if !ok {
				t.Fatal(err)
			}
			if _, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{"1": agent.Approve()})); err != nil {
				t.Fatal(err)
			}
			contains(t, last(m.Prompts()[1]), "[1] Started.")
			contains(t, last(m.Prompts()[2]), "a is done")
		}
	})
}

func TestCalls(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		calls := &background.Calls{}
		m := at.Script(at.Parts(call("a", "1", `{"seconds":60}`), call("a", "2", `{"seconds":60}`), call("a", "3", `{"seconds":60}`)), at.Text("waiting"), at.Text("still"), at.Text("done"))
		a := agent.Must(agent.New[string](m, agent.Tools(slow("a")), background.Tools(background.Config{Calls: calls})))
		var kept background.Call
		go func() {
			time.Sleep(time.Second)
			list := calls.List()
			if len(list) != 3 || list[0].Background || list[0].Args == "" || list[0].Started.IsZero() {
				t.Error(list)
				return
			}
			for _, c := range list {
				switch c.ID {
				case "1":
					if !c.Move() || c.Move() {
						t.Error("it can be moved once")
					}
				case "2":
					c.Cancel()
				case "3":
					c.Move()
					kept = c
				}
			}
			time.Sleep(time.Second)
			if list := calls.List(); len(list) != 2 || !list[0].Background {
				t.Error(list)
			}
			kept.Cancel()
		}()
		if _, err := a.Run(t.Context(), "Go."); err != nil {
			t.Fatal(err)
		}
		if kept.Cancel() || kept.Move() || (background.Call{}).Move() || (background.Call{}).Cancel() || len(calls.List()) != 0 {
			t.Error("the calls have ended")
		}
		p := m.Prompts()
		if len(p[0].Instructions) != 0 {
			t.Error("the model need not know about it")
		}
		contains(t, last(p[1]), "[1] Started.", "[2failed] The call was cancelled by the user.", "[3] Started.")
		contains(t, last(p[2]), "<a 3> The call has failed:\n\nThe call was cancelled by the user.")
		contains(t, last(p[3]), "<a 1> The call has returned:")
	})
}

// Calls of other tools, and those in a workflow, run as if nothing had changed.
func TestForeground(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		outer := tool.New("outer", "", func(ctx context.Context, _ struct{}) (any, error) {
			return agent.RunFrom(ctx).Call(ctx, "a", `{"seconds":1}`)
		})
		opts := []agent.Option{agent.Tools(slow("a"), outer), background.Tools(background.Config{Always: []string{"a"}, After: time.Millisecond}), durable.Agent()}
		m := at.Script(at.Parts(call("outer", "1", `{}`)), at.Text("waiting"), at.Text("done"))
		if _, err := agent.Must(agent.New[string](m, opts...)).Run(t.Context(), "Go."); err != nil {
			t.Fatal(err)
		}
		contains(t, last(m.Prompts()[2]), "<outer 1> The call has returned:\n\na is done")

		m = at.Script(at.Parts(call("a", "1", `{"seconds":1}`)), at.Text("done"))
		a := agent.Must(agent.New[string](m, opts...))
		_, err := (&durable.Engine{Store: &store.Memory{}}).Workflow("w", func(ctx context.Context, in string) (string, error) {
			_, err := a.Run(ctx, in)
			return "", err
		}).Run(t.Context(), "1", "Go.")
		if err != nil {
			t.Fatal(err)
		}
		contains(t, last(m.Prompts()[1]), "[1] a is done")
	})
}

func TestConfig(t *testing.T) {
	if _, err := agent.New[string](at.Auto(), background.Tools(background.Config{Always: []string{"a"}, Choice: []string{"a"}})); err == nil {
		t.Error("a contradiction")
	}
	own := tool.New("own", "", func(context.Context, struct {
		X bool `json:"run_in_background"`
	}) (string, error) {
		return "", nil
	})
	if _, err := agent.Must(agent.New[string](at.Auto(), agent.Tools(own), background.Tools(background.Config{Choice: []string{"own"}}))).Run(t.Context(), "Go."); err == nil {
		t.Error("the argument is taken")
	}
	r := spec.New()
	background.Register(r, nil)
	s, err := spec.Parse([]byte(`{"use":[{"background_tools":{"always":["a"],"after":"10s"}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	opts, err := r.Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	m := at.Script(at.Parts(call("a", "1", `{"seconds":0}`)), at.Text("waiting"), at.Text("done"))
	if _, err := agent.Must(agent.New[string](m, append(opts, agent.Tools(slow("a")))...)).Run(t.Context(), "Go."); err != nil {
		t.Error(err)
	}
	contains(t, m.Prompts()[0].Instructions[0].Text, "in the background: a", "are moved")
}

// The panic of a tool reaches the caller of the run, as always.
func TestPanic(t *testing.T) {
	bad := tool.New("bad", "", func(context.Context, struct{}) (string, error) { panic("bug") })
	for name, c := range map[string]background.Config{"movable": {Calls: &background.Calls{}}, "always": {Always: []string{"bad"}}, "after": {After: time.Second}} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				a := agent.Must(agent.New[string](at.Script(at.Call("bad", "{}"), at.Text("x")), agent.Tools(bad), background.Tools(c)))
				defer func() {
					if p := recover(); !strings.Contains(fmt.Sprint(p), "bug") {
						t.Error(p)
					}
					if c.Calls != nil && len(c.Calls.List()) != 0 {
						t.Error("the call is still there")
					}
				}()
				_, err := a.Run(t.Context(), "x")
				t.Error(err)
			})
		})
	}
}
