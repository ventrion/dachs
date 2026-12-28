package codemode_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/codemode"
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
func everywhere(t *testing.T, define func(e *durable.Engine, w *world) *durable.Workflow[string, string], want string, limit int, onStart func(e *durable.Engine)) {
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
					if twice > limit { // as many can be in progress
						t.Errorf("%d things happened twice: %v", twice, w.log)
					}
				})
			})
		}
	}
}

// approve waits for a message for each question.
func approve(ctx context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
	ok, err := durable.Receive[bool](ctx, "approval")
	if err != nil || !ok {
		return nil, errors.Join(err, errors.New("not approved"))
	}
	d := agent.Decisions{}
	for _, c := range calls {
		d[c.CallID] = agent.Approve()
	}
	return d, nil
}

func say(e *durable.Engine) {
	for range 3 {
		if err := e.Send(context.Background(), "id", "approval", true); err != nil {
			panic(err)
		}
	}
}

// inFlow defines a workflow with a run of an agent.
func inFlow(e *durable.Engine, a *agent.Agent[string]) *durable.Workflow[string, string] {
	return e.Workflow("flow", func(ctx context.Context, in string) (string, error) {
		r, err := a.Run(ctx, in)
		if err != nil {
			return "", err
		}
		return fmt.Sprintf("%s (%d requests, %d calls)", r.Output, r.Usage.Requests, r.Usage.ToolCalls), nil
	})
}

// scripted is a model that answers with the steps, by the length of the
// conversation, and says what the last result was in the end.
func scripted(w *world, name string, steps ...agenttest.Step) llm.Model {
	return agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		n := len(p.Messages) / 2
		w.do(fmt.Sprint(name, " ", n))
		if n < len(steps) {
			return steps[n](ctx, p)
		}
		var texts []string
		for _, r := range answers(p.Messages) {
			texts = append(texts, r.Text)
		}
		return agenttest.Text(strings.Join(texts, " | "))(ctx, p)
	})
}

type numbered struct {
	N int `json:"n"`
}

// counting is a tool that does something outside.
func counting(w *world, name string, opts ...tool.Option) tool.Tool {
	return tool.New(name, "", func(ctx context.Context, in numbered) (string, error) {
		if durable.Key(ctx) == "" {
			return "", errors.New("no key")
		}
		// The same call can be meant to happen several times.
		w.do(fmt.Sprint(name, " ", in.N, " ", durable.Key(ctx)))
		return fmt.Sprint(name, " ", in.N), nil
	}, opts...)
}

func TestDurable(t *testing.T) {
	const code = `
print(look(n=1))
paid = parallel(lambda i: pay(n=i), [1, 2])
same = [look(n=1), look(n=1)]
print(expert("why"))
paid + same + [pay(n=3)]`
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		expert := agent.Must(agent.New[string](scripted(w, "expert", agenttest.Call("look", `{"n":9}`)), agent.Tools(counting(w, "look")), agent.Name("expert"), durable.Agent()))
		return inFlow(e, agent.Must(agent.New[string](scripted(w, "model", program(code), program("look(n=1)")),
			agent.Tools(counting(w, "look"), counting(w, "pay", tool.NeedsApproval()), expert.Tool("expert", "Knows.")),
			agent.OnPaused(approve), codemode.Tools(codemode.Config{}), durable.Agent())))
	}, "look 1\nlook 9\nResult: [\"pay 1\",\"pay 2\",\"look 1\",\"look 1\",\"pay 3\"] | look 1 (5 requests, 14 calls)", 2, say)
}

func TestDurableVariables(t *testing.T) {
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		return inFlow(e, agent.Must(agent.New[string](scripted(w, "model", program("x = [look(n=1)]"), program("x.append(look(n=2))"), program("fail(look(n=3))"), program("x")),
			agent.Tools(counting(w, "look")), codemode.Tools(codemode.Config{Keep: 1000}), durable.Agent())))
	}, "The program is done. It has printed nothing, and its last line has no value. | The program is done. It has printed nothing, and its last line has no value. | "+
		"The program has failed: look 3\nLine 1: fail(look(n=3))\n\nBefore that it had made these calls. What they have done is not undone, so do not repeat those that change something:\n"+
		"1. look(n=3) returned look 3\n\nFix the problem and try again. | [\"look 1\",\"look 2\"] (5 requests, 7 calls)", 1, nil)
}

// Two programs at the same time, both of which have agents work at the same time.
func TestDurableInParallel(t *testing.T) {
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		expert := agent.Must(agent.New[string](agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			task := string(p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Content[0].(llm.Text))
			w.do("expert " + task)
			// The first ones take longest, so that they finish the other way round.
			time.Sleep(time.Duration('z'-task[0]) * time.Second)
			return agenttest.Text("about "+task)(ctx, p)
		}), agent.Name("expert"), durable.Agent()))
		id := 0
		ticket := tool.New("ticket", "", func(ctx context.Context, in numbered) (string, error) {
			w.do("ticket " + durable.Key(ctx))
			w.mu.Lock()
			defer w.mu.Unlock()
			id++
			return fmt.Sprint(id > 0), nil
		})
		both := agenttest.Parts(
			&llm.ToolCallPart{Tool: "run_code", CallID: "1", Args: quote(map[string]string{"code": `parallel(expert, ["a", "b"]) + [ticket(n=1)]`})},
			&llm.ToolCallPart{Tool: "run_code", CallID: "2", Args: quote(map[string]string{"code": `[ticket(n=1)] + parallel(expert, ["c", "d"])`})},
		)
		return inFlow(e, agent.Must(agent.New[string](scripted(w, "model", both), agent.Tools(ticket, expert.Tool("expert", "Knows.")), codemode.Tools(codemode.Config{}), durable.Agent())))
	}, `["about a","about b","true"] | ["true","about c","about d"] (6 requests, 8 calls)`, 5, nil)
}

// Calls that are the same get their results in the same order when they are
// repeated, though it is chance which of them has its turn first.
func TestDurableOrder(t *testing.T) {
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		ticket := tool.New("ticket", "", func(ctx context.Context, _ numbered) (int, error) {
			w.do("ticket " + durable.Key(ctx))
			w.mu.Lock()
			defer w.mu.Unlock()
			return len(w.log), nil
		})
		use := tool.New("use", "", func(_ context.Context, in struct {
			N       int   `json:"n"`
			Tickets []int `json:"tickets"`
		}) (string, error) {
			w.do(fmt.Sprint("use ", in.N))
			return "", nil
		})
		return inFlow(e, agent.Must(agent.New[string](scripted(w, "model", program("t = parallel(lambda i: ticket(n=1), range(6))\nfor i in range(3):\n  use(n=i, tickets=t)\n'ok'")),
			agent.Tools(ticket, use), codemode.Tools(codemode.Config{Parallel: 1}), durable.Agent())))
	}, "ok (2 requests, 10 calls)", 1, nil)
}

// Two programs that work at the same time get ahead of each other in another
// way when they are repeated.
func TestDurablePrograms(t *testing.T) {
	everywhere(t, func(e *durable.Engine, w *world) *durable.Workflow[string, string] {
		look := tool.New("look", "", func(_ context.Context, in numbered) (string, error) {
			w.do(fmt.Sprint("look ", in.N))
			time.Sleep(time.Duration(in.N) * time.Second)
			return fmt.Sprint("saw ", in.N), nil
		})
		return inFlow(e, agent.Must(agent.New[string](scripted(w, "model", two("[look(n=9), look(n=8), look(n=7)]", "[look(n=1), look(n=2), look(n=3)]")),
			agent.Tools(look), codemode.Tools(codemode.Config{}), durable.Agent())))
	}, `["saw 9","saw 8","saw 7"] | ["saw 1","saw 2","saw 3"] (2 requests, 8 calls)`, 2, nil)
}
