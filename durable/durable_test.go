package durable_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

var errCrash = errors.New("crash")

// crashing is a store that stops working before or after the n-th change.
type crashing struct {
	store.Store
	mu     sync.Mutex
	left   int
	before bool
	dead   bool
	kill   context.CancelCauseFunc
}

func (c *crashing) change(fn func() error) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.dead {
		return errCrash
	}
	c.left--
	if c.left != 0 {
		return fn()
	}
	c.dead = true
	defer c.kill(errCrash)
	if !c.before {
		_ = fn()
	}
	return errCrash
}

func (c *crashing) Put(ctx context.Context, key string, value []byte, revision string) (rev string, err error) {
	err = c.change(func() (err error) { rev, err = c.Store.Put(ctx, key, value, revision); return err })
	return rev, err
}

func (c *crashing) Delete(ctx context.Context, key, revision string) error {
	return c.change(func() error { return c.Store.Delete(ctx, key, revision) })
}

// world counts what happens outside.
type world struct {
	mu   sync.Mutex
	done map[string]int
	log  []string

	failed bool // the model has failed once
}

func (w *world) do(what string) int {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.done == nil {
		w.done = map[string]int{}
	}
	w.done[what]++
	w.log = append(w.log, what)
	return w.done[what]
}

// everywhere runs a workflow without interruption, and then again with a crash
// before and after each entry. The result must always be the same, and only
// what was interrupted may happen twice.
func everywhere(t *testing.T, define func(e *durable.Engine, w *world) *durable.Workflow[string, string], want string, onStart func(e *durable.Engine)) {
	t.Helper()
	start := func(e *durable.Engine) {
		if onStart != nil {
			onStart(e)
		}
	}
	changes := 0
	synctest.Test(t, func(t *testing.T) {
		count := &crashing{Store: &store.Memory{}}
		e := &durable.Engine{Store: count}
		w := &world{}
		flow := define(e, w)
		if err := flow.Submit(t.Context(), "id", "in"); err != nil {
			t.Fatal(err)
		}
		start(e)
		count.left = 0
		got, err := flow.Run(t.Context(), "id", "in")
		if err != nil || got != want {
			t.Fatalf("got %q, %v", got, err)
		}
		for k, n := range w.done {
			if n != 1 {
				t.Errorf("without a crash, %s happened %d times", k, n)
			}
		}
		changes = -count.left
		// Asking again must not do anything.
		if again, err := flow.Run(t.Context(), "id", "other"); err != nil || again != want || len(w.log) != len(w.done) {
			t.Error(again, err, w.log)
		}
	})
	if t.Failed() {
		return
	}
	for n := 1; n <= changes; n++ {
		for _, before := range []bool{true, false} {
			t.Run(fmt.Sprintf("crash %d before=%v", n, before), func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) {
					good := &store.Memory{}
					ctx, kill := context.WithCancelCause(t.Context())
					bad := &crashing{Store: good, before: before, kill: kill}
					w := &world{}
					e := &durable.Engine{Store: bad}
					flow := define(e, w)
					if err := flow.Submit(ctx, "id", "in"); err != nil {
						t.Fatal(err)
					}
					start(e)
					bad.mu.Lock()
					bad.left = n
					bad.mu.Unlock()
					// The last changes only tidy up, so an error is not certain.
					if got, err := flow.Run(ctx, "id", "in"); err == nil && got != want {
						t.Errorf("got %q", got)
					}
					synctest.Wait()

					e = &durable.Engine{Store: good}
					got, err := define(e, w).Run(t.Context(), "id", "in")
					if err != nil || got != want {
						t.Errorf("got %q, %v", got, err)
					}
					twice := 0
					for k, n := range w.done {
						if n > 2 {
							t.Errorf("%s happened %d times", k, n)
						}
						if n == 2 {
							twice++
						}
					}
					if limit := 2; twice > limit { // two steps can be in progress
						t.Errorf("%d things happened twice: %v", twice, w.log)
					}
				})
			})
		}
	}
}

func TestSteps(t *testing.T) {
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		return e.Workflow("steps", func(ctx context.Context, in string) (string, error) {
			step := func(ctx context.Context, name string) (string, error) {
				return durable.Step(ctx, name, func(context.Context) (string, error) { w.do(name); return strings.ToUpper(name), nil })
			}
			a, err := step(ctx, "a")
			if err != nil {
				return "", err
			}
			if err := durable.Sleep(ctx, 25*time.Second); err != nil {
				return "", err
			}
			// A failure that is survived must be remembered, or else the loop
			// would give the third item the result of the second.
			var kept []string
			for i := range 3 {
				s, err := durable.Step(ctx, "item", func(context.Context) (string, error) {
					w.do(fmt.Sprint("item ", i))
					if i == 1 {
						return "", llm.Retryf("bad item")
					}
					return fmt.Sprint(i), nil
				})
				if retry, ok := errors.AsType[*llm.RetryError](err); ok {
					s = retry.Message
				} else if err != nil {
					return "", err
				}
				kept = append(kept, s)
			}
			outer, err := durable.Step(ctx, "outer", func(ctx context.Context) (string, error) {
				b, err := step(ctx, "b")
				if err != nil {
					return "", err
				}
				c, err := step(ctx, "c")
				return b + c, err
			})
			if err != nil {
				return "", err
			}
			var wg sync.WaitGroup
			out := make([]string, 2)
			errs := make([]error, 2)
			for i := range 2 {
				wg.Go(func() { out[i], errs[i] = step(ctx, fmt.Sprint("parallel ", i)) })
			}
			wg.Wait()
			if err := errors.Join(errs...); err != nil {
				return "", err
			}
			return fmt.Sprint(in, a, kept, outer, out), nil
		})
	}, "inA[0 bad item 2]BC[PARALLEL 0 PARALLEL 1]", nil)
}

func TestMessages(t *testing.T) {
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		return e.Workflow("messages", func(ctx context.Context, _ string) (string, error) {
			var got []string
			for range 2 {
				m, err := durable.Receive[string](ctx, "note")
				if err != nil {
					return "", err
				}
				got = append(got, m)
			}
			n, err := durable.Receive[int](ctx, "number")
			return fmt.Sprint(got, n), err
		})
	}, "[one two] 3", func(e *durable.Engine) {
		for _, m := range []string{"one", "two"} {
			if err := e.Send(context.Background(), "id", "note", m); err != nil {
				panic(err)
			}
		}
		go func() {
			time.Sleep(15 * time.Second)
			// Sent to the store rather than the engine, as another process would.
			_ = (&durable.Engine{Store: e.Store.(*crashing).Store}).Send(context.Background(), "id", "number", 3)
		}()
	})
}

func TestAgent(t *testing.T) {
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		// The model makes two calls at once, one of which needs approval; then
		// asks another agent; then fails once; then answers.
		model := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			n := len(p.Messages)
			results := func() string {
				var texts []string
				for _, part := range p.Messages[n-1].(*llm.Request).Parts {
					switch part := part.(type) {
					case *llm.ToolResultPart:
						texts = append(texts, part.Text)
					case *llm.UserPart:
						texts = append(texts, "note")
					}
				}
				slices.Sort(texts)
				return strings.Join(texts, ",")
			}
			w.do(fmt.Sprint("request ", n))
			switch n {
			case 1:
				return said(&llm.ToolCallPart{Tool: "pay", CallID: "1", Args: `{"n":1}`}, &llm.ToolCallPart{Tool: "count", CallID: "2", Args: `{"n":2}`}), nil
			case 3:
				if r := results(); r != "counted 2,note,paid 1" {
					return nil, fmt.Errorf("got %q", r)
				}
				return said(&llm.ToolCallPart{Tool: "ask", CallID: "3", Args: `{"prompt":"why"}`}), nil
			case 5:
				if !w.failed {
					w.failed = true
					w.done["request 5"]-- // the second attempt is meant to happen
					w.log = w.log[:len(w.log)-1]
					return nil, &llm.APIError{Status: 503, Kind: llm.ErrOverloaded}
				}
			}
			return said(&llm.TextPart{Text: "done: " + results()}), nil
		})
		expert := agent.Must(agent.New[string](agenttest.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
			w.do("expert")
			return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "because"}}, Usage: llm.Usage{InputTokens: 100}}, nil
		}), agent.Name("expert"), durable.Agent()))
		type args struct {
			N int `json:"n"`
		}
		a := agent.Must(agent.New[string](model, durable.Agent(), agent.Tools(
			tool.New("pay", "Pay.", func(ctx context.Context, in args) (string, error) {
				if !tool.CallFrom(ctx).Approved {
					return "", tool.AskApproval(nil)
				}
				if durable.Key(ctx) == "" {
					return "", errors.New("no key")
				}
				w.do("pay")
				return fmt.Sprint("paid ", in.N), nil
			}),
			tool.New("count", "Count.", func(ctx context.Context, in args) (string, error) {
				w.do("count")
				run := agent.RunFrom(ctx)
				run.SetMeta("counted", in.N)
				_, err := run.Enqueue(&llm.UserPart{Content: []llm.Content{llm.Text("a note")}})
				return fmt.Sprint("counted ", in.N), err
			}),
			expert.Tool("ask", "Ask."),
		), agent.OnPaused(func(ctx context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
			ok, err := durable.Receive[bool](ctx, "approval")
			if err != nil || !ok {
				return nil, errors.Join(err, errors.New("not approved"))
			}
			return agent.Decisions{calls[0].CallID: agent.Approve()}, nil
		}), agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
			r, err := next(ctx, p)
			if errors.Is(err, llm.ErrOverloaded) {
				return next(ctx, p)
			}
			return r, err
		}})))
		return e.Workflow("agent", func(ctx context.Context, in string) (string, error) {
			r, err := a.Run(ctx, in)
			if err != nil {
				return "", err
			}
			return fmt.Sprint(r.Output, " ", r.Meta["counted"], " ", r.Usage.Requests, " ", r.Usage.ToolCalls, " ", r.Usage.InputTokens >= 100), nil
		})
	}, "done: because 2 4 3 true", func(e *durable.Engine) {
		if err := e.Send(context.Background(), "id", "approval", true); err != nil {
			panic(err)
		}
	})
}

func said(parts ...llm.ResponsePart) *llm.Response { return &llm.Response{Parts: parts} }

func TestFailureAndRestart(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		e := &durable.Engine{Store: &store.Memory{}}
		w := &world{}
		broken := true
		flow := e.Workflow("f", func(ctx context.Context, in int) (int, error) {
			var wg sync.WaitGroup
			var bad error
			wg.Go(func() {
				_, bad = durable.Step(ctx, "bad", func(context.Context) (int, error) {
					w.do("bad")
					if broken {
						return 0, errors.New("broken")
					}
					return 1, nil
				})
			})
			wg.Go(func() { // starts after the failure, which is therefore stored
				time.Sleep(time.Second)
				_, _ = durable.Step(ctx, "good", func(context.Context) (int, error) { w.do("good"); return 1, nil })
			})
			wg.Wait()
			return in + 1, bad
		})
		_, err := flow.Run(t.Context(), "x", 1)
		if err == nil || err.Error() != "broken" {
			t.Fatal(err)
		}
		_, err = flow.Run(t.Context(), "x", 1)
		if failed, ok := errors.AsType[*durable.FailedError](err); !ok || failed.Message != "broken" {
			t.Fatal(err)
		}
		broken = false
		if err := e.Restart(t.Context(), "x"); err != nil {
			t.Fatal(err)
		}
		out, err := flow.Run(t.Context(), "x", 1)
		if err != nil || out != 2 || w.done["good"] != 1 || w.done["bad"] != 2 {
			t.Error(out, err, w.done)
		}
	})
}

func TestRecoverCancelAndPanic(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		shared := &store.Memory{}
		ctx, stop := context.WithCancel(t.Context())
		define := func(e *durable.Engine) (a, b, c *durable.Workflow[string, string]) {
			a = e.Workflow("a", func(ctx context.Context, in string) (string, error) { return in + "!", durable.Sleep(ctx, time.Hour) })
			b = e.Workflow("b", func(ctx context.Context, in string) (string, error) { return durable.Receive[string](ctx, "never") })
			c = e.Workflow("c", func(ctx context.Context, in string) (string, error) { panic("oh") })
			return a, b, c
		}
		var wg sync.WaitGroup
		engines := make([]*durable.Engine, 3)
		for i := range engines {
			engines[i] = &durable.Engine{Store: shared}
			define(engines[i])
			wg.Go(func() { _ = engines[i].Recover(ctx) })
		}
		client := &durable.Engine{Store: shared} // submits but does not work
		a, b, c := define(client)
		for id, f := range map[string]*durable.Workflow[string, string]{"1": a, "2": b, "3": c} {
			if err := f.Submit(ctx, id, "hi"); err != nil {
				t.Fatal(err)
			}
		}
		time.Sleep(30 * time.Minute)
		if err := client.Cancel(ctx, "2"); err != nil {
			t.Fatal(err)
		}
		if _, err := b.Run(ctx, "2", ""); !errors.Is(err, durable.ErrCancelled) {
			t.Error(err)
		}
		if out, err := a.Run(ctx, "1", ""); err != nil || out != "hi!" {
			t.Error(out, err)
		}
		if _, err := c.Run(ctx, "3", ""); err == nil || !strings.Contains(err.Error(), "panic: oh") {
			t.Error(err)
		}
		if err := client.Forget(ctx, "3"); err != nil {
			t.Error(err)
		}
		var ids []string
		for r, err := range client.List(ctx) {
			if err != nil {
				t.Fatal(err)
			}
			ids = append(ids, r.ID+string(r.Status))
		}
		if fmt.Sprint(ids) != "[1done 2cancelled]" {
			t.Error(ids)
		}
		if _, err := client.Get(ctx, "4"); !errors.Is(err, durable.ErrNotFound) {
			t.Error(err)
		}
		if err := client.Send(ctx, "4", "x", 1); !errors.Is(err, durable.ErrNotFound) {
			t.Error(err)
		}
		if _, err := b.Run(ctx, "1", ""); err == nil {
			t.Error("ran a workflow of another kind")
		}
		stop()
		wg.Wait()
	})
}

func TestOutsideOfWorkflow(t *testing.T) {
	n, err := durable.Step(t.Context(), "x", func(context.Context) (int, error) { return 3, nil })
	if n != 3 || err != nil || durable.In(t.Context()) || durable.Key(t.Context()) != "" {
		t.Error(n, err)
	}
	a := agent.Must(agent.New[string](agenttest.Script(agenttest.Text("hi")), durable.Agent()))
	if r, err := a.Run(t.Context(), "x"); err != nil || r.Output != "hi" {
		t.Error(r, err)
	}
}

func TestEmptyValuesSurvive(t *testing.T) {
	e := &durable.Engine{Store: &store.Memory{}}
	calls, crash := 0, true
	flow := e.Workflow("empty", func(ctx context.Context, in string) (string, error) {
		s, err := durable.Step(ctx, "nothing", func(context.Context) (string, error) { calls++; return "", nil })
		if err != nil || s != "" || in != "" {
			return "", fmt.Errorf("got %q and %q: %w", in, s, err)
		}
		if crash {
			crash = false
			return "", errors.New("crash")
		}
		return "", nil
	})
	if _, err := flow.Run(t.Context(), "1", ""); err == nil || err.Error() != "crash" {
		t.Fatal(err)
	}
	if err := e.Restart(t.Context(), "1"); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if out, err := flow.Run(t.Context(), "1", ""); out != "" || err != nil {
			t.Fatal(out, err)
		}
	}
	if calls != 1 {
		t.Error("the step was run", calls, "times")
	}
}

// What the model has loaded is in effect after a crash too.
func TestOnDemand(t *testing.T) {
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		do := tool.New("do", "", func(context.Context, struct{}) (string, error) { w.do("the work"); return "did it", nil })
		// Without the tool, the model could not get to its answer.
		m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			switch len(p.Messages) {
			case 1:
				return &llm.Response{Parts: []llm.ResponsePart{agenttest.ToolCall("load_capability", `{"id":"x"}`)}}, nil
			case 3:
				if len(p.Tools) != 2 {
					return nil, fmt.Errorf("%d tools", len(p.Tools))
				}
				return &llm.Response{Parts: []llm.ResponsePart{agenttest.ToolCall("do", `{}`)}}, nil
			}
			return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: fmt.Sprint("done with ", len(p.Tools), " tools")}}}, nil
		})
		a := agent.Must(agent.New[string](m, agent.OnDemand("x", "", agent.Tools(do)), durable.Agent()))
		return e.Workflow("load", func(ctx context.Context, in string) (string, error) {
			r, err := a.Run(ctx, in)
			if err != nil {
				return "", err
			}
			return r.Output, nil
		})
	}, "done with 2 tools", nil)
}

// Work in the background can be faster or slower when a workflow is repeated.
// The model still has to hear of all results, and of each of them once.
func TestBackgroundOrder(t *testing.T) {
	attempts := map[*world]int{}
	delays := []map[string]time.Duration{{"a": time.Minute, "b": 3 * time.Minute}, {"a": 4 * time.Minute, "b": time.Millisecond}}
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		delay := delays[attempts[w]%2]
		attempts[w]++
		model := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			if len(p.Messages) == 1 {
				return said(&llm.ToolCallPart{Tool: "start", CallID: "1", Args: `{}`}), nil
			}
			var heard []string
			for _, m := range p.Messages {
				if r, ok := m.(*llm.Request); ok {
					for _, part := range r.Parts {
						if c, ok := part.(*llm.ContextPart); ok {
							heard = append(heard, c.Text)
						}
					}
				}
			}
			slices.Sort(heard)
			time.Sleep(2 * time.Minute)
			return said(&llm.TextPart{Text: "heard " + strings.Join(heard, " ")}), nil
		})
		a := agent.Must(agent.New[string](model, durable.Agent(), agent.Tools(durable.Volatile(
			tool.New("start", "", func(ctx context.Context, _ struct{}) (string, error) {
				run := agent.RunFrom(ctx)
				for _, name := range []string{"a", "b"} {
					if err := run.Go(ctx, func(ctx context.Context) error {
						time.Sleep(delay[name])
						text, err := durable.Step(ctx, "work "+name, func(context.Context) (string, error) { w.do(name); return name, nil })
						if err != nil {
							return err
						}
						_, err = run.Enqueue(&llm.ContextPart{Source: "task", Key: name, Text: text, Time: run.Runtime().Now()})
						return err
					}); err != nil {
						return "", err
					}
				}
				time.Sleep(time.Second) // when repeated, b is done before the next request
				return "started", nil
			}),
		))))
		return e.Workflow("background", func(ctx context.Context, in string) (string, error) {
			r, err := a.Run(ctx, in)
			if err != nil {
				return "", err
			}
			return r.Output, nil
		})
	}, "heard a b", nil)
}

// What is remembered is what the model and the tools have said, not what the
// hooks of others have made of it, even of those that want to be last.
func TestInsideOtherHooks(t *testing.T) {
	engine := &durable.Engine{Store: &store.Memory{}}
	calls, hooks, broken := 0, 0, true
	interrupt := func() {}
	act := tool.New("act", "", func(context.Context, struct{}) (string, error) { calls++; return "raw", nil })
	last := func(s *agent.Setup) error {
		s.Last(agent.Use(agent.Hooks{Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
			hooks++
			v, err := next(ctx, c)
			if err != nil {
				return nil, err
			}
			_, text, err := tool.Render(v)
			return fmt.Sprint("checked ", hooks, " ", text), err
		}}))
		return nil
	}
	a := agent.Must(agent.New[string](agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		if len(p.Messages) == 1 {
			return agenttest.Call("act", `{}`)(ctx, p)
		}
		if broken {
			broken = false
			interrupt()
			return nil, ctx.Err()
		}
		return agenttest.Text(p.Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart).Text)(ctx, p)
	}), durable.Agent(), last, agent.Tools(act)))
	flow := engine.Workflow("flow", func(ctx context.Context, in string) (string, error) {
		r, err := a.Run(ctx, in)
		if err != nil {
			return "", err
		}
		return r.Output, nil
	})
	ctx, cancel := context.WithCancel(t.Context())
	interrupt = cancel
	if _, err := flow.Run(ctx, "1", "x"); err == nil {
		t.Fatal("not interrupted")
	}
	if out, err := flow.Run(t.Context(), "1", "x"); err != nil || out != "checked 2 raw" || calls != 1 {
		t.Errorf("%q, %v, %d calls", out, err, calls)
	}
}
