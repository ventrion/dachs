package temporal

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"strings"
	"sync"
	"time"

	"go.temporal.io/sdk/activity"
	"go.temporal.io/sdk/temporal"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// patience is how long the function may take to get to the step to do. All it
// does until then is computing, so something is wrong if it takes longer.
const patience = time.Minute

var (
	errDone     = errors.New("temporal: the step is done")
	errNotFound = errors.New("temporal: the workflow did not get to the step; it does something else than before, for example because its code was changed or is not deterministic")
)

type insideKey struct{} // set in the contexts of the step itself

// step is the activity.
func (w *Workflow[In, Out]) step(ctx context.Context, s stepInput, in In) (entry, error) {
	r := &replay{input: s, activity: ctx, clock: s.Started, ended: make(chan struct{}), inner: map[string]jsontext.Value{}}
	if activity.HasHeartbeatDetails(ctx) { // of an attempt that was interrupted
		_ = activity.GetHeartbeatDetails(ctx, &r.inner)
	}
	r.ctx, r.cancel = context.WithCancelCause(ctx)
	defer r.end(errDone)
	defer r.watch()()

	run := context.WithValue(r.ctx, stateKey{}, true)
	if w.OnEvent != nil {
		run = agent.Override(run, agent.Use(agent.Hooks{Event: func(ctx context.Context, ev agent.Event, next func(agent.Event)) {
			if _, ok := ev.(*stepOver); ok {
				r.mu.Lock()
				r.over = true
				r.mu.Unlock()
				return
			}
			if r.concerns(ctx, ev) {
				w.OnEvent(ctx, ev)
			}
			next(ev)
		}}))
	}
	if _, err := w.Run(durable.With(run, r, s.ID), in); !r.reached {
		if ctx.Err() != nil {
			return entry{}, ctx.Err()
		}
		return entry{}, temporal.NewApplicationError(fmt.Sprintf("%v (step %q; the workflow returned: %v)", errNotFound, s.Step, err), "NotDeterministic")
	}
	if r.err != nil {
		if ctx.Err() != nil {
			return entry{}, ctx.Err()
		}
		return fail(r.err)
	}
	return entry{Value: r.value}, nil
}

// replay is the backend in an activity.
type replay struct {
	input    stepInput
	activity context.Context
	ctx      context.Context // that of the function
	cancel   context.CancelCauseFunc
	once     sync.Once
	ended    chan struct{} // closed when there is nothing more to do

	mu      sync.Mutex
	clock   time.Time // of the workflow
	reached bool
	since   time.Time  // when the step was reached
	run     *agent.Run // that the step belongs to
	over    bool       // all events of the step have been delivered
	inner   map[string]jsontext.Value
	value   jsontext.Value
	err     error
}

// stepOver is put behind the events of a step. Those of a tool are delivered by
// the goroutine of the run, which can be after the tool has returned.
type stepOver struct{}

func (*stepOver) EventKind() string { return "temporal_step_over" }

// end makes the function return.
func (r *replay) end(cause error) {
	r.once.Do(func() { close(r.ended) })
	r.cancel(cause)
}

// Do implements durable.Backend.
func (r *replay) Do(ctx context.Context, key string, fn func(context.Context) (jsontext.Value, error)) (jsontext.Value, error) {
	if ctx.Value(insideKey{}) != nil {
		return r.nested(ctx, key, fn)
	}
	if e, ok := r.input.Done[key]; ok {
		if e.Cancelled {
			r.cancel(errCancelled)
			return nil, errCancelled
		}
		r.mu.Lock()
		if e.At.After(r.clock) {
			r.clock = e.At
		}
		r.mu.Unlock()
		if e.Error != nil {
			return nil, e.Error.decode()
		}
		return e.Value, nil
	}
	if key != r.input.Step {
		// It is done at the same time by another activity, or comes later.
		select {
		case <-ctx.Done():
			return nil, context.Cause(ctx)
		case <-r.activity.Done():
			return nil, context.Cause(r.activity)
		case <-r.ended:
			return nil, errDone
		}
	}
	r.mu.Lock()
	r.reached, r.since, r.run = true, time.Now(), agent.RunFrom(ctx)
	r.mu.Unlock()
	value, err := fn(context.WithValue(ctx, insideKey{}, true))
	r.mu.Lock()
	r.value = value
	r.err = errors.Join(r.err, err)
	run := r.run
	r.mu.Unlock()
	if run != nil {
		run.Emit(&stepOver{})
	}
	r.end(errDone)
	return value, err
}

// nested does a step inside of the step, such as a request of an agent called
// by a tool. Its result is kept with the heartbeat, for the case that the activity
// is interrupted.
func (r *replay) nested(ctx context.Context, key string, fn func(context.Context) (jsontext.Value, error)) (jsontext.Value, error) {
	if ctx.Value(nativeKey{}) != nil {
		return nil, fmt.Errorf("temporal: %q is not possible inside of a step; wrap the tool in durable.Volatile if it is part of one", key)
	}
	r.mu.Lock()
	value, ok := r.inner[key]
	r.mu.Unlock()
	if ok {
		return value, nil
	}
	value, err := fn(ctx)
	if err == nil {
		r.mu.Lock()
		r.inner[key] = value
		r.mu.Unlock()
		r.heartbeat()
	}
	return value, err
}

func (r *replay) heartbeat() {
	r.mu.Lock()
	inner := maps.Clone(r.inner)
	r.mu.Unlock()
	activity.RecordHeartbeat(r.activity, inner)
}

// watch sends heartbeats, through which Temporal also tells an activity that
// it is cancelled, and gives up if the step is not reached. The function it
// returns ends that.
func (r *replay) watch() (stop func()) {
	ctx, cancel := context.WithCancel(r.activity)
	var wg sync.WaitGroup
	wg.Go(func() {
		beat := time.NewTicker(max(activity.GetInfo(ctx).HeartbeatTimeout/3, time.Millisecond))
		defer beat.Stop()
		late := time.NewTimer(patience)
		defer late.Stop()
		for {
			select {
			case <-beat.C:
				r.heartbeat()
			case <-late.C:
				r.mu.Lock()
				reached := r.reached
				r.mu.Unlock()
				if !reached {
					r.end(errNotFound)
				}
			case <-ctx.Done():
				return
			}
		}
	})
	return func() { cancel(); wg.Wait() }
}

// concerns reports whether an event is part of the step.
func (r *replay) concerns(ctx context.Context, ev agent.Event) bool {
	switch ev := ev.(type) {
	case *agent.ToolStarted:
		return strings.HasSuffix(r.input.Step, "tool "+ev.Tool+" "+ev.CallID)
	case *agent.ToolFinished:
		return strings.HasSuffix(r.input.Step, "tool "+ev.Result.Tool+" "+ev.Result.CallID)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.reached && !r.over && r.owns(ctx)
}

// owns reports whether ctx is that of the run the step belongs to, and not of an
// agent called by it, whose events also arrive as an *agent.Nested.
func (r *replay) owns(ctx context.Context) bool {
	run := agent.RunFrom(ctx)
	if run == nil || r.run == nil {
		return run != nil && run.Parent() == nil
	}
	return run.ID() == r.run.ID()
}

// Now implements durable.Backend. Up to the step to do, time passes as it did in
// the workflow.
func (r *replay) Now(context.Context) time.Time {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.reached {
		return r.input.Now.Add(time.Since(r.since))
	}
	return r.clock
}

// Go implements durable.Backend.
func (r *replay) Go(ctx context.Context, fn func()) {
	go fn()
}

// Wait implements durable.Backend.
func (r *replay) Wait(ctx context.Context, wake <-chan struct{}, ready func() bool) error {
	for !ready() {
		select {
		case <-wake:
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
	return nil
}

// failure is the error of a step.
type failure struct {
	Limit *agent.LimitError `json:"limit,omitempty"`
	Error jsontext.Value    `json:"error"` // made by durable.EncodeError
}

func encode(err error) *failure {
	f := &failure{Error: durable.EncodeError(err)}
	f.Limit, _ = errors.AsType[*agent.LimitError](err)
	return f
}

func (f *failure) decode() error {
	if f.Limit != nil {
		return f.Limit
	}
	return durable.DecodeError(f.Error)
}

// fail returns the result of an activity whose step has failed. If trying again
// is pointless the activity succeeds, with the error as its result; so do
// errors that are answers to the model or to the workflow.
func fail(err error) (entry, error) {
	if p, ok := errors.AsType[*agent.Paused](err); ok {
		return entry{Error: encode(fmt.Errorf("temporal: an agent called by a tool waits for a decision; wrap the tool in durable.Volatile, so that the agent becomes a part of the workflow (%v)", p))}, nil
	}
	final := errors.Is(err, llm.ErrUnsupported)
	if _, ok := errors.AsType[*agent.LimitError](err); ok || tool.IsSignal(err) {
		final = true
	}
	if _, ok := errors.AsType[*agent.RunError](err); ok {
		final = final || !llm.IsTransient(err)
	}
	kind, delay := fmt.Sprintf("%T", err), time.Duration(0)
	if e, ok := errors.AsType[*llm.APIError](err); ok {
		final = final || !llm.IsTransient(err)
		kind, delay = "APIError", e.RetryAfter
	}
	if e, ok := errors.AsType[*temporal.ApplicationError](err); ok {
		final = final || e.NonRetryable()
		kind, delay = e.Type(), e.NextRetryDelay()
	}
	if final {
		return entry{Error: encode(err)}, nil
	}
	return entry{}, temporal.NewApplicationErrorWithOptions(err.Error(), kind, temporal.ApplicationErrorOptions{
		Details: []any{encode(err)}, NextRetryDelay: delay,
	})
}
