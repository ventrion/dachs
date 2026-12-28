package temporal

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"time"

	"go.temporal.io/sdk/temporal"
	"go.temporal.io/sdk/workflow"

	"github.com/ventrion/dachs/llm"
)

// stepInput tells an activity which step to do.
type stepInput struct {
	ID      string           `json:"id"` // of the call of the function
	Step    string           `json:"step"`
	Started time.Time        `json:"started"` // when the function was called
	Now     time.Time        `json:"now"`
	Done    map[string]entry `json:"done,omitempty"`
}

// entry is a finished step.
type entry struct {
	At    time.Time      `json:"at,omitzero"`
	Value jsontext.Value `json:"value,omitzero"`
	Error *failure       `json:"error,omitempty"`
	// Cancelled means that the workflow was cancelled during this step.
	Cancelled bool `json:"cancelled,omitzero"`
}

// flow is the backend in workflow code. Coroutines run one at a time, so it
// needs no lock. Its functions are not told which coroutine calls them, but
// Temporal has to be, so they keep track of it: one coroutine can only take over
// from another when that one blocks, which happens only in here.
type flow struct {
	id       string
	started  time.Time
	run      context.Context // ends when the workflow is cancelled
	current  workflow.Context
	done     map[string]entry
	options  func(step string) workflow.ActivityOptions
	activity func(workflow.Context, stepInput) workflow.Future
}

// Do implements durable.Backend. It never calls fn, except for steps that use
// Temporal themselves.
func (f *flow) Do(ctx context.Context, key string, fn func(context.Context) (jsontext.Value, error)) (jsontext.Value, error) {
	if err := ctx.Err(); err != nil {
		return nil, context.Cause(ctx)
	}
	if _, ok := ctx.Deadline(); ok {
		return nil, fmt.Errorf("temporal: step %q has a deadline from workflow code, such as agent.Timeout: %w; use the timeouts of activities and workflows", key, llm.ErrUnsupported)
	}
	c := f.current
	sub, cancel := workflow.WithCancel(c)
	ended := false
	workflow.Go(c, func(c workflow.Context) {
		_ = workflow.Await(c, func() bool { return ended || ctx.Err() != nil })
		cancel()
	})
	var e entry
	var err error
	if ctx.Value(nativeKey{}) != nil {
		e.Value, err = fn(context.WithValue(ctx, callerKey{}, sub))
		if err != nil {
			e.Error = encode(err)
		}
	} else {
		in := stepInput{ID: f.id, Step: key, Started: f.started, Now: workflow.Now(c), Done: f.done}
		if err = f.activity(f.configure(sub, key), in).Get(sub, &e); err != nil {
			e.Error = encodeActivity(err)
		}
		if e.Error != nil {
			err = e.Error.decode()
		}
	}
	ended, f.current = true, c
	if err != nil && ctx.Err() != nil {
		if f.run.Err() != nil {
			f.done[key] = entry{Cancelled: true}
		}
		return nil, context.Cause(ctx)
	}
	e.At = workflow.Now(c)
	f.done[key] = e
	return e.Value, err
}

func (f *flow) configure(ctx workflow.Context, key string) workflow.Context {
	var o workflow.ActivityOptions
	if f.options != nil {
		o = f.options(key)
	}
	if o.StartToCloseTimeout == 0 {
		o.StartToCloseTimeout = 10 * time.Minute
		if o.ScheduleToCloseTimeout > 0 {
			o.StartToCloseTimeout = min(o.StartToCloseTimeout, o.ScheduleToCloseTimeout)
		}
	}
	o.HeartbeatTimeout = cmp.Or(o.HeartbeatTimeout, 30*time.Second)
	o.Summary = cmp.Or(o.Summary, key)
	if o.RetryPolicy == nil {
		o.RetryPolicy = &temporal.RetryPolicy{MaximumAttempts: 10}
	}
	return workflow.WithActivityOptions(ctx, o)
}

// Now implements durable.Backend.
func (f *flow) Now(context.Context) time.Time { return workflow.Now(f.current) }

// Go implements durable.Backend.
func (f *flow) Go(_ context.Context, fn func()) {
	workflow.Go(f.current, func(c workflow.Context) {
		f.current = c
		fn()
	})
}

// Wait implements durable.Backend. Nothing but another coroutine can make
// ready true, and Temporal looks at the condition after each of them.
func (f *flow) Wait(ctx context.Context, _ <-chan struct{}, ready func() bool) error {
	c := f.current
	is := false
	_ = workflow.Await(c, func() bool {
		is = ready()
		return is || ctx.Err() != nil
	})
	f.current = c
	if !is {
		return context.Cause(ctx)
	}
	return nil
}

// encodeActivity returns the failure behind the error of an activity.
func encodeActivity(err error) *failure {
	if e, ok := errors.AsType[*temporal.ApplicationError](err); ok && e.HasDetails() {
		var f failure
		if e.Details(&f) == nil && f.Error != nil {
			return &f
		}
	}
	if temporal.IsTimeoutError(err) {
		err = fmt.Errorf("%w (%w)", err, context.DeadlineExceeded)
	}
	return encode(err)
}
