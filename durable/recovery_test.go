package durable_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"strings"
	"sync/atomic"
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

// driver behaves like the driver of a database: it does nothing with a context
// that has ended, and sometimes loses the connection.
type driver struct {
	store.Store
	get  func(key string) // called after each Get
	fail atomic.Bool      // the next List
}

func (d *driver) Get(ctx context.Context, key string) (store.Item, error) {
	if ctx.Err() != nil {
		return store.Item{}, ctx.Err()
	}
	item, err := d.Store.Get(ctx, key)
	if d.get != nil {
		d.get(key)
	}
	return item, err
}

func (d *driver) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	if ctx.Err() != nil {
		return "", ctx.Err()
	}
	return d.Store.Put(ctx, key, value, revision)
}

func (d *driver) Delete(ctx context.Context, key, revision string) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return d.Store.Delete(ctx, key, revision)
}

func (d *driver) List(ctx context.Context, q store.Query) iter.Seq2[store.Item, error] {
	if d.fail.Swap(false) {
		return func(yield func(store.Item, error) bool) { yield(store.Item{}, errors.New("connection reset")) }
	}
	return d.Store.List(ctx, q)
}

func keys(t *testing.T, s store.Store) string {
	var all []string
	for item, err := range s.List(t.Context(), store.Query{KeysOnly: true}) {
		if err != nil {
			t.Fatal(err)
		}
		all = append(all, item.Key)
	}
	return strings.Join(all, " ")
}

// A workflow that tells somebody about a failure and then fails with it tries
// the step again after Restart.
func TestRestartTriesAgain(t *testing.T) {
	e := &durable.Engine{Store: &driver{Store: &store.Memory{}}}
	broken := true
	w := e.Workflow("pay", func(ctx context.Context, _ string) (string, error) {
		v, err := durable.Step(ctx, "pay", func(context.Context) (string, error) {
			if broken {
				return "", errors.New("bank is closed")
			}
			return "paid", nil
		})
		if err != nil {
			_, _ = durable.Step(ctx, "notify", func(context.Context) (string, error) { return "told", nil })
		}
		return v, err
	})
	if _, err := w.Run(t.Context(), "1", ""); err == nil {
		t.Fatal("no error")
	}
	broken = false
	if err := e.Restart(t.Context(), "1"); err != nil {
		t.Fatal(err)
	}
	if out, err := w.Run(t.Context(), "1", ""); out != "paid" {
		t.Error(out, err)
	}
}

func TestRecoverSurvivesErrors(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		s := &driver{Store: &store.Memory{}}
		var problems []string
		e := &durable.Engine{Store: s, OnError: func(err error) { problems = append(problems, err.Error()) }}
		w := e.Workflow("w", func(_ context.Context, in string) (string, error) {
			if in == "" {
				return "", errors.New("no input")
			}
			return "ok", nil
		})
		s.fail.Store(true)
		if err := e.Recover(ctx); err == nil {
			t.Error("the store does not work at all, and Recover does not say so")
		}
		done := make(chan error, 1)
		go func() { done <- e.Recover(ctx) }()
		time.Sleep(5 * time.Second)
		s.fail.Store(true)
		time.Sleep(5 * time.Second)
		if err := errors.Join(w.Submit(ctx, "1", "x"), w.Submit(ctx, "2", "")); err != nil {
			t.Fatal(err)
		}
		time.Sleep(5 * time.Second)
		if r, err := e.Get(ctx, "1"); err != nil || r.Status != durable.Done {
			t.Error(r.Status, err)
		}
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Error(err)
		}
		if fmt.Sprint(problems) != "[connection reset durable: workflow 2: no input]" {
			t.Error(problems)
		}
	})
}

// A workflow that makes do without a step does so when the step fails, not when
// the process ends.
func TestInterruptionIsNoFailure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		e := &durable.Engine{Store: &store.Memory{}}
		w := e.Workflow("w", func(ctx context.Context, _ string) (string, error) {
			v, err := durable.Step(ctx, "summarize", func(ctx context.Context) (string, error) {
				select {
				case <-ctx.Done():
					return "", ctx.Err()
				case <-time.After(time.Second):
					return "a summary", nil
				}
			})
			if err != nil {
				return "no summary", nil
			}
			return v, nil
		})
		ctx, cancel := context.WithTimeout(t.Context(), time.Millisecond)
		defer cancel()
		if out, err := w.Run(ctx, "1", ""); !errors.Is(err, context.DeadlineExceeded) {
			t.Error(out, err)
		}
		if out, err := w.Run(t.Context(), "1", ""); out != "a summary" {
			t.Error(out, err)
		}
	})
}

// stubborn is a workflow with a step that does not heed its context.
func stubborn(e *durable.Engine) (w *durable.Workflow[string, string], started, goOn chan bool) {
	started, goOn = make(chan bool, 9), make(chan bool, 9)
	return e.Workflow("w", func(ctx context.Context, in string) (string, error) {
		return durable.Step(ctx, "work", func(context.Context) (string, error) {
			started <- true
			<-goOn
			return "result for " + in, nil
		})
	}), started, goOn
}

func TestForgetRunning(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		data := &store.Memory{}
		e := &durable.Engine{Store: data}
		w, started, goOn := stubborn(e)
		done := make(chan error)
		go func() { _, err := w.Run(t.Context(), "report", "Ann"); done <- err }()
		<-started
		if err := errors.Join(e.Send(t.Context(), "report", "m", 1), e.Forget(t.Context(), "report")); err != nil {
			t.Fatal(err)
		}
		if err := w.Submit(t.Context(), "report", "Bob"); err != nil {
			t.Fatal(err)
		}
		goOn <- true
		if err := <-done; !errors.Is(err, durable.ErrCancelled) {
			t.Error(err)
		}
		goOn <- true
		if out, err := w.Run(t.Context(), "report", "Bob"); out != "result for Bob" {
			t.Error(out, err)
		}
		if err := e.Forget(t.Context(), "report"); err != nil || keys(t, data) != "" {
			t.Error(err, keys(t, data))
		}
	})
}

func TestRestartAfterCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		e := &durable.Engine{Store: &store.Memory{}}
		w, started, goOn := stubborn(e)
		done := make(chan error)
		go func() { _, err := w.Run(t.Context(), "1", "Ann"); done <- err }()
		<-started
		if err := errors.Join(e.Cancel(t.Context(), "1"), e.Restart(t.Context(), "1")); err != nil {
			t.Fatal(err)
		}
		goOn <- true
		<-done
		ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
		defer cancel()
		_ = e.Recover(ctx)
		if r, err := e.Get(t.Context(), "1"); r.Status != durable.Done {
			t.Error(r.Status, err)
		}
	})
}

// Another process gets done with a workflow just before this one begins.
func TestFailedElsewhere(t *testing.T) {
	data := &store.Memory{}
	tries := 0
	fn := func(context.Context, string) (string, error) { tries++; return "", errors.New("bad input") }
	a := (&durable.Engine{Store: data}).Workflow("w", fn)
	slow := &driver{Store: data}
	b := (&durable.Engine{Store: slow}).Workflow("w", fn)
	if err := a.Submit(t.Context(), "1", ""); err != nil {
		t.Fatal(err)
	}
	gets := 0
	slow.get = func(string) {
		if gets++; gets == 2 {
			_, _ = a.Run(t.Context(), "1", "")
		}
	}
	_, err := b.Run(t.Context(), "1", "")
	if _, ok := errors.AsType[*durable.FailedError](err); !ok || tries != 1 {
		t.Error(err, tries)
	}
}

func TestReceiveOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const name = "orders/approval"
		data := &store.Memory{}
		var got []string
		workflow := func() (*durable.Engine, *durable.Workflow[string, string]) {
			e := &durable.Engine{Store: data}
			return e, e.Workflow("w", func(ctx context.Context, _ string) (string, error) {
				got = nil
				for range 2 {
					m, err := durable.Receive[string](ctx, name)
					if err != nil {
						return "", err
					}
					got = append(got, m)
				}
				return "", nil
			})
		}
		e, w := workflow()
		if err := errors.Join(w.Submit(t.Context(), "1", ""), e.Send(t.Context(), "1", name, "first")); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
		defer cancel()
		_, _ = w.Run(ctx, "1", "")
		e, w = workflow()
		time.AfterFunc(time.Minute, func() { _ = e.Send(t.Context(), "1", name, "second") })
		if _, err := w.Run(t.Context(), "1", ""); err != nil || fmt.Sprint(got) != "[first second]" {
			t.Error(got, err)
		}
	})
}

// What a tool leaves in the background would be lost with a crash, unless the
// tool is part of the workflow.
func TestBackgroundOfTools(t *testing.T) {
	bg := tool.New("bg", "", func(ctx context.Context, _ struct {
		Prompt string `json:"prompt"`
	}) (string, error) {
		r := agent.RunFrom(ctx)
		return "started", r.Go(ctx, func(context.Context) error { _, err := r.Steer(llm.Text("news")); return err })
	})
	inner := agent.Must(agent.New[string](agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		if len(p.Messages) == 1 {
			return agenttest.Call("bg", `{"prompt":"x"}`)(ctx, p)
		}
		return agenttest.Text("fine")(ctx, p)
	}), agent.Name("inner"), agent.Tools(bg)))
	for name, c := range map[string]struct {
		tools tool.Set
		ok    bool
	}{
		"stored":   {bg, false},
		"volatile": {durable.Volatile(bg), true},
		"nested":   {inner.Tool("bg", ""), true}, // the inner run waits for it
	} {
		t.Run(name, func(t *testing.T) {
			a := agent.Must(agent.New[string](agenttest.Script(agenttest.Call("bg", `{"prompt":"x"}`), agenttest.Text("done"), agenttest.Text("done")), agent.Tools(c.tools), durable.Agent()))
			e := &durable.Engine{Store: &store.Memory{}}
			_, err := e.Workflow("w", func(ctx context.Context, in string) (string, error) {
				r, err := a.Run(ctx, in)
				if err != nil {
					return "", err
				}
				return r.Output, nil
			}).Run(t.Context(), "1", "x")
			if c.ok != (err == nil) || !c.ok && !errors.Is(err, errors.ErrUnsupported) {
				t.Error(err)
			}
		})
	}
}
