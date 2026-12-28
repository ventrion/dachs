// Package evals measures how well something built with language models works.
//
// A [Dataset] has cases with inputs and evaluators that judge outputs. Running
// a function on it gives a [Report]:
//
//	set := evals.Dataset[string, string]{
//		Name: "capitals",
//		Cases: []evals.Case[string, string]{
//			{Name: "France", Input: "What is the capital of France?", Want: new("Paris")},
//		},
//		Evaluators: []evals.Evaluator{
//			evals.Contains{Want: true, Fold: true},
//			evals.MaxDuration{Limit: 5 * time.Second},
//			evals.Judge{Model: model, Rubric: "The answer is a single short sentence.", Input: true},
//		},
//	}
//	report, err := set.Run(ctx, func(ctx context.Context, q string) (string, error) {
//		r, err := a.Run(ctx, q)
//		if err != nil {
//			return "", err
//		}
//		return r.Output, nil
//	}, evals.Options{})
//	fmt.Print(report)
//
// In a test, let [Report.Check] decide:
//
//	if err := report.Check(evals.Criteria{}); err != nil {
//		t.Error(err)
//	}
//
// What agents do while a case runs is recorded without further ado, so
// evaluators can also look at the tools that were called; see [Trial.Trace].
//
// A [Monitor] uses the same evaluators on a sample of real traffic.
package evals

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/ventrion/dachs/llm"
)

// Dataset is a collection of cases for functions that turn an In into an Out.
type Dataset[In, Out any] struct {
	Name  string
	Cases []Case[In, Out]
	// Evaluators judge every case.
	Evaluators []Evaluator
	// Analyzers look at the finished report.
	Analyzers []Analyzer
}

// Case is a single input.
type Case[In, Out any] struct {
	// Name identifies the case in reports. The default is its number.
	Name  string
	Input In
	// Want is the output that is hoped for, if that is known. What it means is
	// up to the evaluators.
	Want *Out
	Meta map[string]any
	// Evaluators judge this case, in addition to those of the dataset.
	Evaluators []Evaluator
}

// Options for running a dataset. The zero value runs each case once.
type Options struct {
	// Name of the experiment, for example the model or prompt that is tested.
	Name string
	Meta map[string]any
	// Repeat runs each case several times, to see how much results vary.
	Repeat int
	// Parallel is how many trials run at the same time. The default is 10.
	Parallel int
	// Timeout limits each attempt at a trial, not including the evaluators.
	Timeout time.Duration
	// Attempts is how often a failing function is called. The default is once.
	Attempts int
	// EvaluatorAttempts is the same for each evaluator.
	EvaluatorAttempts int
	// Wait is the pause after a failed attempt, which doubles every time. The
	// default is a second.
	Wait time.Duration
	// Judge is used by evaluators that need a model and have none.
	Judge llm.Model

	// Around surrounds a trial including its evaluators, to prepare what it
	// needs and to clean up. An error counts as a failed trial. The context
	// passed to next reaches the function and the evaluators.
	Around func(ctx context.Context, t *Trial, next func(context.Context) error) error
	// Prepare is called between the function and the evaluators and can add
	// metrics and attributes.
	Prepare func(ctx context.Context, t *Trial) error
	// Progress is called after every trial, never concurrently.
	Progress func(t *Trial, done, total int)
}

// Trial is one run of the function on a case. Evaluators must not change it.
type Trial struct {
	Case   string `json:"case"`
	Repeat int    `json:"repeat,omitzero"` // counted from 1 if there are several

	Input  any            `json:"input"`
	Output any            `json:"output,omitzero"`
	Want   any            `json:"want,omitzero"` // nil if the case has none
	Meta   map[string]any `json:"meta,omitempty"`

	Start    time.Time     `json:"start,omitzero"`
	Duration time.Duration `json:"duration"` // of the function

	// Metrics has what the function reported with [Count] and [Measure], and
	// how much the agents in it have used: requests, tool_calls, input_tokens,
	// output_tokens, cost and so on.
	Metrics map[string]float64 `json:"metrics,omitempty"`
	// Attributes has what the function reported with [Note].
	Attributes map[string]any `json:"attributes,omitempty"`
	// Trace is what happened in the function. It is a span without a name whose
	// children are the agents that ran and the steps recorded with [Step].
	Trace *Span `json:"trace,omitempty"`

	Scores []Score `json:"scores,omitempty"`
	// Error is why the function failed. Such a trial has no scores.
	Error string `json:"error,omitzero"`
	// Failures are errors of evaluators.
	Failures []Failure `json:"failures,omitempty"`
}

// Failure is an evaluator or analyzer that did not work.
type Failure struct {
	Name  string `json:"name"`
	Error string `json:"error"`
}

// Score is a finding of an evaluator.
type Score struct {
	// Name is what was judged. An evaluator that leaves it empty gets a name
	// from the type of the evaluator.
	Name string `json:"name"`
	// Value is a bool for something that is right or wrong, a float64 for
	// something that is measured, or a string for a label.
	Value  any    `json:"value"`
	Reason string `json:"reason,omitzero"`
}

// Pass returns a score that says whether something is right, and why.
func Pass(ok bool, reason string, args ...any) Score {
	return Score{Value: ok, Reason: fmt.Sprintf(reason, args...)}
}

// Run calls a function for every case and lets the evaluators judge the
// outputs. A function that fails does not end it: this is part of the report.
// When the context ends, Run returns its error together with a report of what
// was finished.
func (d Dataset[In, Out]) Run(ctx context.Context, do func(ctx context.Context, in In) (Out, error), o Options) (*Report, error) {
	repeat, parallel := max(o.Repeat, 1), o.Parallel
	if parallel <= 0 {
		parallel = 10
	}
	r := &Report{Name: o.Name, Dataset: d.Name, Meta: o.Meta, Start: time.Now()}
	if r.Name == "" {
		r.Name = d.Name
	}
	type job struct {
		c *Case[In, Out]
		t *Trial
	}
	var jobs []job
	names := map[string]bool{}
	for i := range d.Cases {
		c := &d.Cases[i]
		name := c.Name
		if name == "" {
			name = fmt.Sprintf("case %d", i+1)
		}
		if names[name] {
			return nil, fmt.Errorf("evals: two cases have the name %q", name)
		}
		names[name] = true
		for n := range repeat {
			t := &Trial{Case: name, Input: c.Input, Meta: c.Meta}
			if c.Want != nil {
				t.Want = *c.Want
			}
			if repeat > 1 {
				t.Repeat = n + 1
			}
			jobs = append(jobs, job{c, t})
		}
	}
	if len(jobs) == 0 {
		return nil, errors.New("evals: the dataset has no cases")
	}
	ctx = Unwatched(context.WithValue(ctx, judgeKey{}, o.Judge))

	var (
		wg    sync.WaitGroup
		mu    sync.Mutex
		done  int
		queue = make(chan job)
	)
	finished := map[*Trial]bool{}
	for range min(parallel, len(jobs)) {
		wg.Go(func() {
			for j := range queue {
				runTrial(ctx, j.t, slices.Concat(d.Evaluators, j.c.Evaluators), o, func(ctx context.Context) (any, error) { return do(ctx, j.c.Input) })
				mu.Lock()
				if ctx.Err() == nil {
					finished[j.t] = true
				}
				done++
				if o.Progress != nil {
					o.Progress(j.t, done, len(jobs))
				}
				mu.Unlock()
			}
		})
	}
feed:
	for _, j := range jobs {
		select {
		case queue <- j:
		case <-ctx.Done():
			break feed
		}
	}
	close(queue)
	wg.Wait()

	for _, j := range jobs {
		if finished[j.t] {
			r.Trials = append(r.Trials, j.t)
		}
	}
	r.Duration = time.Since(r.Start)
	if err := ctx.Err(); err != nil {
		return r, context.Cause(ctx)
	}
	r.Analyze(ctx, d.Analyzers...)
	return r, nil
}

func runTrial(ctx context.Context, t *Trial, evaluators []Evaluator, o Options, do func(context.Context) (any, error)) {
	body := func(ctx context.Context) error {
		err := attempts(ctx, o.Attempts, o.Wait, func() error { return observe(ctx, t, o.Timeout, do) })
		if err != nil {
			return err
		}
		if o.Prepare != nil {
			if err := o.Prepare(ctx, t); err != nil {
				return fmt.Errorf("preparing the evaluation: %w", err)
			}
		}
		evaluate(ctx, t, evaluators, o.EvaluatorAttempts, o.Wait)
		return nil
	}
	var err error
	if o.Around != nil {
		err = o.Around(ctx, t, body)
	} else {
		err = body(ctx)
	}
	if err != nil {
		t.Error, t.Scores, t.Failures = err.Error(), nil, nil
	}
}

// observe calls a function once and records in t what happens.
func observe(ctx context.Context, t *Trial, timeout time.Duration, do func(context.Context) (any, error)) error {
	if timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	rec := &recorder{metrics: map[string]float64{}, attributes: map[string]any{}, root: &Span{}}
	t.Start = time.Now()
	out, err := do(rec.attach(ctx))
	t.Duration = time.Since(t.Start)
	rec.finish(t)
	for _, s := range t.Trace.Children {
		Record(ctx, s) // for a trial around this one
	}
	if err != nil {
		return err
	}
	t.Output = out
	return nil
}

func attempts(ctx context.Context, n int, wait time.Duration, do func() error) error {
	if wait <= 0 {
		wait = time.Second
	}
	for i := 1; ; i++ {
		err := do()
		if err == nil || i >= n || ctx.Err() != nil {
			return err
		}
		select {
		case <-ctx.Done():
			return err
		case <-time.After(wait):
		}
		wait *= 2
	}
}

// Evaluate lets evaluators judge a trial, for example one that was stored, and
// adds their findings to it.
func Evaluate(ctx context.Context, t *Trial, evaluators ...Evaluator) {
	evaluate(ctx, t, evaluators, 1, 0)
}

func evaluate(ctx context.Context, t *Trial, evaluators []Evaluator, tries int, wait time.Duration) {
	type result struct {
		scores []Score
		err    error
	}
	results := make([]result, len(evaluators))
	var wg sync.WaitGroup
	for i, e := range evaluators {
		wg.Go(func() {
			results[i].err = attempts(ctx, tries, wait, func() (err error) {
				results[i].scores, err = e.Evaluate(ctx, t)
				return err
			})
		})
	}
	wg.Wait()

	names := map[string]int{}
	for _, s := range t.Scores {
		names[s.Name]++
	}
	for i, r := range results {
		name := nameOf(evaluators[i])
		if r.err != nil {
			t.Failures = append(t.Failures, Failure{name, r.err.Error()})
			continue
		}
		for _, s := range r.scores {
			if s.Name == "" {
				s.Name = name
			}
			v, err := normal(s.Value)
			if err != nil {
				t.Failures = append(t.Failures, Failure{s.Name, err.Error()})
				continue
			}
			s.Value = v
			// Two evaluators of the same kind must not hide each other.
			if names[s.Name]++; names[s.Name] > 1 {
				s.Name = fmt.Sprintf("%s %d", s.Name, names[s.Name])
			}
			t.Scores = append(t.Scores, s)
		}
	}
}

// Score returns the finding with a name.
func (t *Trial) Score(name string) (Score, bool) {
	i := slices.IndexFunc(t.Scores, func(s Score) bool { return s.Name == name })
	if i < 0 {
		return Score{}, false
	}
	return t.Scores[i], true
}

// Passed reports whether the function worked and no evaluator found something wrong.
func (t *Trial) Passed() bool {
	return t.Error == "" && !slices.ContainsFunc(t.Scores, func(s Score) bool { return s.Value == false })
}
