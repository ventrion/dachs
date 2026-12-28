package evals

import (
	"context"
	"math/rand/v2"
	"slices"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
)

// Monitor judges real calls, in the background and after they have returned.
// Use [Sometimes] for evaluators that are too expensive to look at every call.
//
//	m := &evals.Monitor{
//		Evaluators: []evals.Evaluator{
//			evals.MaxDuration{Limit: 10 * time.Second},
//			evals.Sometimes(0.01, evals.Judge{Model: judge, Rubric: "The answer is polite."}),
//		},
//		Report: func(ctx context.Context, t *evals.Trial) { … store or count the scores … },
//	}
//	a, err := agent.New[string](model, m.Agent())
//	…
//	m.Wait(ctx) // before the program ends
type Monitor struct {
	Evaluators []Evaluator
	// Report gets every trial that was judged. It can be called concurrently.
	Report func(ctx context.Context, t *Trial)
	// Failed also has calls judged that returned an error. Evaluators find it
	// in Trial.Error.
	Failed bool
	// Parallel is how many calls are judged at the same time. The default is
	// 10. When there are more, they are reported without scores and with a
	// failure named "monitor".
	Parallel int
	// Timeout limits the evaluators of a call. The default is 5 minutes.
	Timeout time.Duration
	// Judge is used by evaluators that need a model and have none.
	Judge llm.Model
	Meta  map[string]any

	mu      sync.Mutex
	running int
	idle    chan struct{} // closed when nothing is running
}

// Sometimes uses an evaluator only for a part of the trials, from 0 for none
// to 1 for all. An evaluator with a lower rate sees a part of the trials that
// one with a higher rate sees, so that most calls cause no work at all.
func Sometimes(rate float64, e Evaluator) Evaluator { return &sometimes{rate, e} }

type sometimes struct {
	rate float64
	Evaluator
}

type seedKey struct{}

// chosen returns the evaluators that are due for a trial.
func chosen(ctx context.Context, evaluators []Evaluator) []Evaluator {
	seed, ok := ctx.Value(seedKey{}).(float64)
	if !ok {
		seed = rand.Float64()
	}
	var list []Evaluator
	for _, e := range evaluators {
		if s, ok := e.(*sometimes); ok {
			if seed >= s.rate {
				continue
			}
			e = s.Evaluator
		}
		list = append(list, e)
	}
	return list
}

type unwatched struct{}

// Unwatched returns a context in which monitors do nothing, for tests and for
// calls that are not real. [Dataset.Run] uses it.
func Unwatched(ctx context.Context) context.Context {
	return context.WithValue(ctx, unwatched{}, true)
}

// Watch returns a function that does the same as do and has its calls judged.
func (m *Monitor) Watch[In, Out any](name string, do func(ctx context.Context, in In) (Out, error)) func(ctx context.Context, in In) (Out, error) {
	return func(ctx context.Context, in In) (Out, error) {
		var out Out
		err := m.watch(ctx, &Trial{Case: name, Input: in}, func(ctx context.Context) (any, error) {
			var err error
			out, err = do(ctx, in)
			return out, err
		})
		return out, err
	}
}

// Agent is an option that has the runs of an agent judged. The input of a
// trial is the text of the prompt.
//
// In a workflow, which may be interrupted and repeated, a run is judged once
// and before it returns, as a step of the workflow.
func (m *Monitor) Agent() agent.Option {
	return agent.Options(agent.Use(agent.Hooks{Run: func(ctx context.Context, next func(context.Context) error) error {
		run := agent.RunFrom(ctx)
		name := run.Agent()
		if name == "" {
			name = "agent"
		}
		return m.watch(ctx, &Trial{Case: name, Input: run.Prompt()}, func(ctx context.Context) (any, error) {
			if err := next(ctx); err != nil {
				return nil, err
			}
			out, _ := run.Output()
			return out, nil
		})
	}}), watch)
}

func (m *Monitor) watch(ctx context.Context, t *Trial, do func(context.Context) (any, error)) error {
	if ctx.Value(unwatched{}) != nil {
		_, err := do(ctx)
		return err
	}
	t.Meta = m.Meta
	workflow := durable.In(ctx)
	evaluators := m.Evaluators
	if !workflow {
		if evaluators = chosen(ctx, evaluators); len(evaluators) == 0 {
			_, err := do(ctx)
			return err
		}
	}
	err := observe(ctx, t, 0, do)
	if err != nil {
		if !m.Failed {
			return err
		}
		t.Error = err.Error()
	}
	if workflow {
		_, stepErr := durable.Step(ctx, "judging "+t.Case, func(ctx context.Context) (struct{}, error) {
			if evaluators := chosen(ctx, evaluators); len(evaluators) > 0 {
				m.judge(ctx, t, evaluators)
			}
			return struct{}{}, ctx.Err()
		})
		if err == nil {
			err = stepErr // the workflow was interrupted
		}
		return err
	}

	// What the caller does with its context after the call has no influence.
	background := context.WithoutCancel(ctx)
	m.mu.Lock()
	limit := m.Parallel
	if limit <= 0 {
		limit = 10
	}
	busy := m.running >= limit
	if m.running++; m.idle == nil {
		m.idle = make(chan struct{})
	}
	m.mu.Unlock()
	go func() {
		defer func() {
			m.mu.Lock()
			defer m.mu.Unlock()
			if m.running--; m.running == 0 {
				close(m.idle)
				m.idle = nil
			}
		}()
		if busy {
			t.Failures = append(t.Failures, Failure{"monitor", "too many other calls are being judged"})
			m.report(background, t)
			return
		}
		m.judge(background, t, evaluators)
	}()
	return err
}

func (m *Monitor) judge(ctx context.Context, t *Trial, evaluators []Evaluator) {
	timeout := m.Timeout
	if timeout <= 0 {
		timeout = 5 * time.Minute
	}
	within, cancel := context.WithTimeout(Unwatched(context.WithValue(ctx, judgeKey{}, m.Judge)), timeout)
	defer cancel()
	evaluate(within, t, slices.Clip(evaluators), 1, 0)
	m.report(ctx, t)
}

func (m *Monitor) report(ctx context.Context, t *Trial) {
	if m.Report != nil {
		m.Report(ctx, t)
	}
}

// Wait waits until all calls have been judged.
func (m *Monitor) Wait(ctx context.Context) error {
	m.mu.Lock()
	idle := m.idle
	m.mu.Unlock()
	if idle == nil {
		return nil
	}
	select {
	case <-idle:
		return nil
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}
