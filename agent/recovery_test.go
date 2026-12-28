package agent_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"math/rand/v2"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

type none struct{}

func does(name string, fn func(ctx context.Context) (string, error), opts ...tool.Option) tool.Tool {
	return tool.New(name, name, func(ctx context.Context, _ none) (string, error) { return fn(ctx) }, opts...)
}

// counter is a tool that counts how often it was executed.
func counter(name string, n *int, opts ...tool.Option) tool.Tool {
	return does(name, func(context.Context) (string, error) { *n++; return name + " done", nil }, opts...)
}

func paused(t *testing.T, err error) agent.Conversation {
	t.Helper()
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatalf("not paused: %v", err)
	}
	return p.Conversation
}

func failed(t *testing.T, err error) agent.Conversation {
	t.Helper()
	e, ok := errors.AsType[*agent.RunError](err)
	if !ok {
		t.Fatalf("not failed: %v", err)
	}
	return e.Conversation
}

func dump(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}

// What a run is given stays with it, even if it fails before the first request.
func TestFailureBeforeTheStart(t *testing.T) {
	broken := errors.New("quota service is down")
	c := agent.Conversation{ID: "1", Messages: llm.History{llm.UserText("I am Ann"), &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "hello"}}}}, Usage: llm.Usage{Requests: 1}}
	a := mustNew[string](t, at.Script(), agent.Use(agent.Hooks{Run: func(context.Context, func(context.Context) error) error { return broken }}))
	_, err := a.Run(t.Context(), "next", agent.Continue(c))
	if got := failed(t, err); !errors.Is(err, broken) || dump(got) != dump(c) {
		t.Errorf("%v: %s", err, dump(got))
	}
}

func TestInterruptedResponse(t *testing.T) {
	var got []string
	del := tool.New("delete", "", func(_ context.Context, in struct {
		Except string `json:"except,omitzero"`
	}) (string, error) {
		got = append(got, "except "+in.Except)
		return "ok", nil
	})
	for name, first := range map[string]at.Step{
		"text": at.Text("Send the money, but not before you have checked the name."),
		"call": at.Call("delete", `{"except":"important.txt"}`),
	} {
		t.Run(name, func(t *testing.T) {
			got = nil
			m := at.Script(first, at.Text("the complete answer"))
			a := mustNew[string](t, m, agent.Tools(del))
			s := a.Stream(t.Context(), "x")
			for ev := range s.Events() {
				switch ev := ev.(type) {
				case *llm.PartDelta:
					s.Run().Cancel(errors.New("connection lost"))
				case *llm.PartStart:
					if _, ok := ev.Part.(*llm.ToolCallPart); ok {
						s.Run().Cancel(errors.New("connection lost"))
					}
				}
			}
			_, err := s.Result()
			r := run(t, a, "", agent.Continue(failed(t, err)))
			if r.Output != "the complete answer" || got != nil {
				t.Errorf("%q, %v", r.Output, got)
			}
		})
	}
}

// Calls whose results are known are not executed again, whatever happens next.
func TestResultsAreKept(t *testing.T) {
	broken := errors.New("broken")
	both := at.Parts(at.ToolCall("mail", "{}"), at.ToolCall("other", "{}"))
	setup := func(n *int, other tool.Tool, opts ...agent.Option) (*agent.Agent[string], *bool) {
		down := new(bool)
		tools := tool.Func(func(context.Context) ([]tool.Tool, error) {
			if *down {
				return nil, broken
			}
			return []tool.Tool{counter("mail", n), other}, nil
		})
		return mustNew[string](t, at.Script(both, at.Text("done")), append(opts, agent.Tools(tools))...), down
	}

	t.Run("resuming fails", func(t *testing.T) {
		n, m := 0, 0
		a, down := setup(&n, counter("other", &m, tool.NeedsApproval()))
		_, err := a.Run(t.Context(), "x")
		c := paused(t, err)
		*down = true
		_, err = a.Run(t.Context(), "", agent.Resume(c, agent.Decisions{"call_other": agent.Approve()}))
		if got := failed(t, err); len(got.Pending) != 1 || len(got.Messages) != len(c.Messages) {
			t.Error(dump(got))
		}
		*down = false
		_, err = a.Run(t.Context(), "", agent.Continue(failed(t, err)))
		run(t, a, "", agent.Resume(paused(t, err), agent.Decisions{"call_other": agent.Approve()}))
		if n != 1 || m != 1 {
			t.Error(n, m)
		}
	})
	t.Run("composing fails", func(t *testing.T) {
		n := 0
		fail := true
		a, _ := setup(&n, does("other", func(ctx context.Context) (string, error) {
			_, err := agent.RunFrom(ctx).Steer(llm.Text("Bergen"))
			return "ok", err
		}), agent.Use(agent.Hooks{Compose: func(ctx context.Context, _ *llm.Request) error {
			if fail && agent.RunFrom(ctx).Step() == 2 {
				return broken
			}
			return nil
		}}))
		_, err := a.Run(t.Context(), "x")
		c := failed(t, err)
		if strings.Count(dump(c), "Bergen") != 1 {
			t.Error("the message is lost:", dump(c))
		}
		fail = false
		run(t, a, "", agent.Continue(c))
		if n != 1 {
			t.Error(n)
		}
	})
	t.Run("task fails", func(t *testing.T) {
		n := 0
		a, _ := setup(&n, does("other", func(ctx context.Context) (string, error) {
			r := agent.RunFrom(ctx)
			err := r.Go(ctx, func(context.Context) error { return broken })
			return "ok", errors.Join(err, r.SubmitOutput(ctx, "output"))
		}))
		_, err := a.Run(t.Context(), "x")
		if !errors.Is(err, broken) {
			t.Fatal(err)
		}
		run(t, a, "", agent.Continue(failed(t, err)))
		if n != 1 {
			t.Error(n)
		}
	})
	t.Run("inside of an agent", func(t *testing.T) {
		n, fail := 0, true
		inner := mustNew[string](t, at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			switch {
			case len(p.Messages) == 1:
				return at.Call("mail", "{}")(ctx, p)
			case fail:
				return nil, broken
			}
			return at.Text("done")(ctx, p)
		}), agent.Name("inner"), agent.Tools(counter("mail", &n)))
		a := mustNew[string](t, at.Script(at.Call("inner", `{"prompt":"x"}`), at.Text("done")), agent.Tools(inner.Tool("inner", "")))
		_, err := a.Run(t.Context(), "x")
		if !errors.Is(err, broken) {
			t.Fatal(err)
		}
		fail = false
		run(t, a, "", agent.Continue(failed(t, err)))
		if n != 1 {
			t.Error(n)
		}
	})
}

func TestSteeringWhileCallsWait(t *testing.T) {
	n := 0
	a := mustNew[City](t, at.Script(at.Parts(at.ToolCall("final_result", `{"name":"Oslo","country":""}`), at.ToolCall("refund", "{}"))),
		agent.End(agent.EndEarly), agent.Tools(counter("refund", &n, tool.NeedsApproval())),
		agent.OnEvent(func(ctx context.Context, ev agent.Event) {
			if _, ok := ev.(*agent.ResponseReceived); ok {
				_, _ = agent.RunFrom(ctx).Steer(llm.Text("I meant Bergen"))
			}
		}))
	_, err := a.Run(t.Context(), "x")
	if c := paused(t, err); strings.Count(dump(c), "Bergen") != 1 {
		t.Error(dump(c))
	}
}

func TestSubmittedOutputWaits(t *testing.T) {
	n := 0
	submit := does("submit", func(ctx context.Context) (string, error) {
		return "ok", agent.RunFrom(ctx).SubmitOutput(ctx, City{Name: "Oslo"})
	})
	a := mustNew[City](t, at.Script(at.Parts(at.ToolCall("submit", "{}"), at.ToolCall("refund", "{}"))), agent.Tools(submit, counter("refund", &n, tool.NeedsApproval())))
	_, err := a.Run(t.Context(), "x")
	var c agent.Conversation
	if err := json.Unmarshal([]byte(dump(paused(t, err))), &c); err != nil {
		t.Fatal(err)
	}
	r := run(t, a, "", agent.Resume(c, agent.Decisions{"call_refund": agent.Approve()}))
	if r.Output.Name != "Oslo" || n != 1 || r.Conversation.Output != nil {
		t.Error(r.Output, n, r.Conversation.Output)
	}
}

func TestTaskFailsWhileCallsWait(t *testing.T) {
	n := 0
	broken := errors.New("upload failed")
	bg := does("bg", func(ctx context.Context) (string, error) {
		return "ok", agent.RunFrom(ctx).Go(ctx, func(context.Context) error { return broken })
	})
	a := mustNew[string](t, at.Script(at.Parts(at.ToolCall("bg", "{}"), at.ToolCall("refund", "{}")), at.Text("done")), agent.Tools(bg, counter("refund", &n, tool.NeedsApproval())))
	_, err := a.Run(t.Context(), "x")
	c := failed(t, err)
	if _, ok := errors.AsType[*agent.Paused](err); ok || !errors.Is(err, broken) || len(c.Pending) != 1 {
		t.Fatal(err, c.Pending)
	}
	if run(t, a, "", agent.Resume(c, agent.Decisions{"call_refund": agent.Approve()})); n != 1 {
		t.Error(n)
	}
}

func TestApprovalOfOtherCalls(t *testing.T) {
	yes := agent.OnPaused(func(_ context.Context, list []agent.PendingCall) (agent.Decisions, error) {
		d := agent.Decisions{}
		for _, c := range list {
			d[c.CallID] = agent.Approve()
		}
		return d, nil
	})
	n := 0
	ask := does("ask", func(context.Context) (string, error) {
		n++
		return "", tool.AskUser(map[string]any{"question": "which?"})
	})
	_, err := mustNew[string](t, at.Script(at.Call("ask", "{}")), agent.Tools(ask), yes).Run(t.Context(), "x")
	if n != 1 || err == nil || !strings.Contains(err.Error(), "cannot be approved") {
		t.Error(n, err)
	}

	// Approval comes before the result from outside.
	external := mustNew[string](t, at.Script(at.Call("delete", "{}")), agent.Tools(tool.Approve(tool.External[none]("delete", ""), nil)))
	_, err = external.Run(t.Context(), "x")
	c := paused(t, err)
	if c.Pending[0].Kind != tool.ForApproval {
		t.Error(c.Pending)
	}
	_, err = external.Run(t.Context(), "", agent.Resume(c, agent.Decisions{"call_delete": agent.Approve()}))
	if p, ok := errors.AsType[*agent.Paused](err); !ok || p.Calls[0].Kind != tool.ForResult {
		t.Error(err)
	}

	// Two executions, but one call.
	n = 0
	twice := does("twice", func(ctx context.Context) (string, error) {
		if n++; !tool.CallFrom(ctx).Approved {
			return "", tool.AskApproval(nil)
		}
		return "ok", nil
	})
	r := run(t, mustNew[string](t, at.Script(at.Call("twice", "{}"), at.Text("done")), agent.Tools(twice), yes, agent.Limit(agent.Limits{ToolCalls: 1})), "x")
	if n != 2 || r.Usage.ToolCalls != 1 {
		t.Error(n, r.Usage.ToolCalls)
	}

	// A tool that is never content.
	n = 0
	always := does("always", func(context.Context) (string, error) { n++; return "", tool.AskApproval(nil) })
	_, err = mustNew[string](t, at.Script(at.Call("always", "{}")), agent.Tools(always), yes).Run(t.Context(), "x")
	if n > 1000 || err == nil {
		t.Error(n, err)
	}
}

func TestLimitInParallel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sub := mustNew[string](t, at.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
			time.Sleep(time.Second)
			return at.Text("x")(nil, nil)
		}), agent.Name("sub"))
		var parts []llm.ResponsePart
		for i := range 10 {
			parts = append(parts, &llm.ToolCallPart{Tool: "sub", CallID: fmt.Sprint(i), Args: `{"prompt":"x"}`})
		}
		for limit, ok := range map[int]bool{3: false, 11: false, 12: true} {
			a := mustNew[string](t, at.Script(at.Parts(parts...), at.Text("done")), agent.Tools(sub.Tool("sub", "")), agent.Limit(agent.Limits{Requests: limit}))
			r, err := a.Run(t.Context(), "x")
			if ok != (err == nil) {
				t.Fatal(limit, err)
			}
			if ok {
				if r.Usage.Requests != 12 {
					t.Error(r.Usage.Requests)
				}
			} else if e, _ := errors.AsType[*agent.RunError](err); e.Usage.Requests > limit {
				t.Errorf("%d requests with a limit of %d", e.Usage.Requests, limit)
			}
		}
	})
}

func TestCleanupAfterPanic(t *testing.T) {
	var log []string
	f := does("f", func(ctx context.Context) (string, error) {
		r := agent.RunFrom(ctx)
		r.Cleanup(func() { log = append(log, "cleanup") })
		_ = r.Go(ctx, func(ctx context.Context) error { <-ctx.Done(); log = append(log, "task"); return nil })
		panic("bug")
	})
	func() {
		defer func() {
			if p := recover(); !strings.Contains(fmt.Sprint(p), "bug") {
				t.Error(p)
			}
		}()
		_, _ = mustNew[string](t, at.Script(at.Call("f", "{}")), agent.Tools(f)).Run(t.Context(), "x")
	}()
	if fmt.Sprint(log) != "[task cleanup]" {
		t.Error(log)
	}
}

func TestLeavingAtTheEnd(t *testing.T) {
	s := mustNew[string](t, at.Script(at.Text("answer"))).Stream(t.Context(), "x")
	for ev := range s.Events() {
		if _, ok := ev.(*agent.RunFinished); ok {
			break
		}
	}
	if r, err := s.Result(); err != nil || r.Output != "answer" {
		t.Error(r, err)
	}
}

func TestCallIDsAreDistinct(t *testing.T) {
	type args struct {
		N int `json:"n"`
	}
	echo := tool.New("echo", "", func(_ context.Context, in args) (string, error) { return fmt.Sprint("result ", in.N), nil })
	var calls []llm.ResponsePart
	for i, id := range []string{"0", "0", "", "0-2", ""} {
		calls = append(calls, &llm.ToolCallPart{Tool: "echo", CallID: id, Args: fmt.Sprintf(`{"n":%d}`, i)})
	}
	m := at.Script(at.Parts(calls...), at.Text("x"))
	run(t, mustNew[string](t, m, agent.Tools(echo)), "x")
	h := m.Prompts()[1].Messages
	seen := map[string]bool{}
	for i, p := range h[2].(*llm.Request).Parts {
		r := p.(*llm.ToolResultPart)
		if c := h[1].(*llm.Response).ToolCalls()[i]; r.CallID != c.CallID || r.Text != fmt.Sprint("result ", i) || seen[r.CallID] {
			t.Errorf("%q: %q", r.CallID, r.Text)
		}
		seen[r.CallID] = true
	}
	if len(seen) != len(calls) || calls[1].(*llm.ToolCallPart).CallID != "0" {
		t.Error(seen, "or the model's response was changed")
	}
}

func TestCallersHistoryIsNotChanged(t *testing.T) {
	h := llm.History{llm.UserText("hi")}
	before := dump(h)
	a := mustNew[string](t, at.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) { return at.Text("x")(nil, nil) }),
		agent.Use(agent.Hooks{Compose: func(_ context.Context, r *llm.Request) error {
			r.Parts = append(r.Parts, &llm.ContextPart{Source: "memory", Text: "secret"})
			return nil
		}}))
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() { _, _ = a.Run(t.Context(), "", agent.History(h)) })
	}
	wg.Wait()
	if dump(h) != before {
		t.Error(dump(h))
	}
}

// Runs are interrupted at random, paused, resumed and continued. The model must
// always get a valid history, and no call may be executed twice.
func TestRandomRuns(t *testing.T) {
	for seed := range uint64(100) {
		randomRuns(t, seed)
	}
}

func randomRuns(t *testing.T, seed uint64) {
	rnd := rand.New(rand.NewPCG(seed, 1))
	var mu sync.Mutex
	number := func(n int) int { mu.Lock(); defer mu.Unlock(); return rnd.IntN(n) }
	chance := func(n int) bool { return number(n) == 0 }
	executed := map[string]int{}
	serial := 0
	m := at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		if why := invalid(p.Messages); why != "" {
			t.Errorf("seed %d: %s\n%s", seed, why, dump(p.Messages))
		}
		switch {
		case chance(12):
			return nil, errors.New("outage")
		case chance(30):
			return nil, &llm.APIError{Kind: llm.ErrContextTooLong}
		case chance(4):
			return at.Text("a text that is long enough")(nil, nil)
		}
		var parts []llm.ResponsePart
		if chance(2) {
			parts = append(parts, &llm.TextPart{Text: "let me see what I can do"})
		}
		for range 1 + number(3) {
			name := []string{"ok", "ok", "approve", "ask", "fails", "retry", "steer", "sub"}[number(8)]
			mu.Lock()
			serial++
			parts = append(parts, &llm.ToolCallPart{Tool: name, CallID: fmt.Sprint("c", serial), Args: `{"prompt":"x"}`})
			mu.Unlock()
		}
		return at.Parts(parts...)(nil, nil)
	})
	counted := func(name string, fn func(ctx context.Context) error, opts ...tool.Option) tool.Tool {
		return tool.New(name, name, func(ctx context.Context, _ struct {
			Prompt string `json:"prompt"`
		}) (string, error) {
			err := fn(ctx)
			if err == nil {
				mu.Lock()
				defer mu.Unlock()
				executed[tool.CallFrom(ctx).ID]++
			}
			return "ok", err
		}, opts...)
	}
	fine := func(context.Context) error { return nil }
	sub := mustNew[string](t, m, agent.Name("s"), agent.ToolRetries(20), agent.Limit(agent.Limits{Requests: 6}),
		agent.Tools(counted("ok", fine), counted("approve", fine, tool.NeedsApproval())))
	a := mustNew[string](t, m, agent.ToolRetries(20), agent.Limit(agent.Limits{Requests: 8}),
		compact.Auto(compact.Config{Tokens: 400, Strategies: []compact.Strategy{compact.ClearResults(compact.Results{}), compact.Drop(compact.Window{Keep: 50})}}),
		agent.Tools(
			counted("ok", fine),
			counted("approve", fine, tool.NeedsApproval()),
			counted("ask", func(context.Context) error { return tool.AskUser(nil) }),
			counted("fails", func(context.Context) error {
				if chance(2) {
					return errors.New("broken")
				}
				return nil
			}),
			counted("retry", func(context.Context) error { return llm.Retryf("no") }),
			counted("steer", func(ctx context.Context) error { _, err := agent.RunFrom(ctx).Steer(llm.Text("news")); return err }),
			sub.Tool("sub", "sub"),
		))

	var c agent.Conversation
	var d agent.Decisions
	for range 8 {
		prompt := ""
		if len(c.Messages) == 0 || chance(3) {
			prompt = "do it"
		}
		s := a.Stream(t.Context(), prompt, agent.Continue(c), agent.Decide(d))
		for ev := range s.Events() {
			_, delta := ev.(*llm.PartDelta)
			_, started := ev.(*agent.ToolStarted)
			if delta && chance(60) || started && chance(40) {
				s.Run().Cancel(errors.New("stop"))
			}
		}
		d = nil
		r, err := s.Result()
		if p, ok := errors.AsType[*agent.Paused](err); ok {
			c, d = p.Conversation, agent.Decisions{}
			for _, call := range p.Calls {
				switch n := number(4); {
				case n == 0:
				case n == 1:
					d[call.CallID] = agent.Deny("no")
				case call.Kind == tool.ForApproval:
					d[call.CallID] = agent.Approve()
				default:
					d[call.CallID] = agent.Answer("yes")
				}
			}
		} else if err != nil {
			c = failed(t, err)
		} else {
			c = r.Conversation
		}
		data := dump(c)
		c = agent.Conversation{}
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			t.Fatal(err)
		}
	}
	for id, n := range executed {
		if n > 1 {
			t.Errorf("seed %d: call %s was executed %d times", seed, id, n)
		}
	}
}

// invalid says why a provider would refuse a history.
func invalid(h llm.History) string {
	open := map[string]bool{}
	for i, m := range h {
		switch m := m.(type) {
		case *llm.Response:
			for _, c := range m.ToolCalls() {
				if open[c.CallID] {
					return "duplicate call"
				}
				open[c.CallID] = true
			}
			if len(m.ToolCalls()) < len(open) {
				return fmt.Sprintf("message %d: calls without results %v", i, open)
			}
		case *llm.Request:
			for _, p := range m.Parts {
				if r, ok := p.(*llm.ToolResultPart); ok {
					if !open[r.CallID] {
						return fmt.Sprintf("message %d: result without call %s", i, r.CallID)
					}
					delete(open, r.CallID)
				}
			}
			if len(open) > 0 {
				return fmt.Sprintf("message %d: calls without results %v", i, open)
			}
		}
	}
	if len(open) > 0 {
		return "open calls at the end"
	}
	return ""
}

// An agent that is limited to one run at a time can call itself.
func TestLimitedAgentCallsItself(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var a *agent.Agent[string]
		self := does("self", func(ctx context.Context) (string, error) {
			r, err := a.Run(ctx, "inside")
			if err != nil {
				return "", err
			}
			return r.Output, nil
		})
		a = mustNew[string](t, at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			if len(p.Messages) == 1 && strings.Contains(dump(p.Messages), "outside") {
				return at.Call("self", "{}")(ctx, p)
			}
			return at.Text("done")(ctx, p)
		}), agent.MaxConcurrentRuns(1), agent.Tools(self))
		ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
		defer cancel()
		if _, err := a.Run(ctx, "outside"); err != nil {
			t.Error(err)
		}
	})
}
