package durable

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"iter"
	"runtime/debug"
	"strings"
	"sync"
	"time"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/store"
)

// Engine runs workflows and keeps their progress in a store. Several processes
// can share a store; each workflow is run by one of them at a time.
type Engine struct {
	// Store is where to keep the workflows. Use store.Sub if other things are
	// kept there as well.
	Store store.Store
	// Lease is how long a workflow stays reserved for a process that is no
	// longer heard of. The default is 30 seconds.
	Lease time.Duration
	// Poll is the time between looking for messages and interrupted workflows.
	// The default is one second.
	Poll time.Duration
	// OnError gets the errors that [Engine.Recover] goes on after: those of the
	// store, and of the workflows it has run. If it is nil, they are ignored; what
	// has become of a workflow is in the store as well. It can be called by
	// several goroutines at the same time.
	OnError func(error)

	mu        sync.Mutex
	owner     string
	workflows map[string]func(ctx context.Context, r Record) (jsontext.Value, error)
	running   map[string]*execution
}

var (
	// ErrBusy means that another process is working on the workflow.
	ErrBusy = errors.New("durable: the workflow is running elsewhere")
	// ErrNotFound means that there is no workflow with the ID.
	ErrNotFound = errors.New("durable: no such workflow")
	// ErrCancelled is the reason a workflow ends for after [Engine.Cancel].
	ErrCancelled = errors.New("durable: the workflow was cancelled")
)

// FailedError is returned for a workflow that has failed earlier.
type FailedError struct{ ID, Message string }

func (e *FailedError) Error() string { return "durable: workflow " + e.ID + " failed: " + e.Message }

func orElse(d, def time.Duration) time.Duration {
	if d > 0 {
		return d
	}
	return def
}

func (e *Engine) journal() journal     { return journal{e.Store} }
func (e *Engine) lease() time.Duration { return orElse(e.Lease, 30*time.Second) }
func (e *Engine) poll() time.Duration  { return orElse(e.Poll, time.Second) }

// Workflow is a function known to an engine by name.
type Workflow[In, Out any] struct {
	engine *Engine
	name   string
}

// Workflow registers a function under a name that must stay the same as long
// as there are unfinished workflows. Register all workflows before [Engine.Recover].
// It panics if the name is taken.
func (e *Engine) Workflow[In, Out any](name string, fn func(ctx context.Context, in In) (Out, error)) *Workflow[In, Out] {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.workflows == nil {
		e.workflows = map[string]func(context.Context, Record) (jsontext.Value, error){}
	}
	if e.workflows[name] != nil {
		panic("durable: workflow " + name + " registered twice")
	}
	e.workflows[name] = func(ctx context.Context, r Record) (jsontext.Value, error) {
		var in In
		if err := jsonx.Unmarshal(r.Input, &in); err != nil {
			return nil, fmt.Errorf("durable: decoding the input of %s: %w", r.ID, err)
		}
		out, err := fn(ctx, in)
		if err != nil {
			return nil, err
		}
		return jsonx.Marshal(out)
	}
	return &Workflow[In, Out]{e, name}
}

// Run runs a workflow and returns its result. The ID identifies the work to be
// done, such as "invoice-2031": if there already is a workflow with this ID,
// Run continues it, or returns its result if it is done, whatever in is. If
// another process is working on it, Run waits for that.
//
// A workflow that has failed stays failed; see [Engine.Restart]. If ctx ends,
// the workflow is interrupted and can be continued later.
func (w *Workflow[In, Out]) Run(ctx context.Context, id string, in In) (Out, error) {
	var out Out
	if _, err := w.create(ctx, id, in); err != nil {
		return out, err
	}
	data, err := w.engine.finish(ctx, id)
	if err != nil {
		return out, err
	}
	err = jsonx.Unmarshal(data, &out)
	return out, err
}

// Submit stores a workflow without running it. A process that is in
// [Engine.Recover] will pick it up, maybe this one.
func (w *Workflow[In, Out]) Submit(ctx context.Context, id string, in In) error {
	_, err := w.create(ctx, id, in)
	return err
}

func (w *Workflow[In, Out]) create(ctx context.Context, id string, in In) (Record, error) {
	data, err := jsonx.Marshal(in)
	if err != nil {
		return Record{}, fmt.Errorf("durable: encoding the input: %w", err)
	}
	r, err := w.engine.journal().create(ctx, Record{ID: id, Instance: uuid.NewV7().String(), Workflow: w.name, Input: data, Status: Running, Created: time.Now().UTC()})
	if err == nil && r.Workflow != w.name {
		err = fmt.Errorf("durable: %s is a workflow of the kind %q, not %q", id, r.Workflow, w.name)
	}
	return r, err
}

// finish returns the output of a workflow, running it if nobody else does.
func (e *Engine) finish(ctx context.Context, id string) (jsontext.Value, error) {
	for {
		r, err := e.journal().get(ctx, id)
		if err != nil {
			return nil, err
		}
		switch r.Status {
		case Done:
			return r.Output, nil
		case Failed:
			return nil, &FailedError{id, r.Error}
		case Cancelled:
			return nil, ErrCancelled
		}
		out, err := e.execute(ctx, r)
		if errors.Is(err, errOver) {
			continue
		}
		if !errors.Is(err, ErrBusy) {
			return out, err
		}
		if err := pause(ctx, e.poll()); err != nil {
			return nil, err
		}
	}
}

func pause(ctx context.Context, d time.Duration) error {
	select {
	case <-time.After(d):
		return nil
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}

// execution is a workflow that runs in this process.
type execution struct {
	engine   *Engine
	id       string
	instance string
	owner    string
	ctx      context.Context
	cancel   context.CancelCauseFunc
	inbox    chan struct{} // closed and replaced when a message arrives

	mu      sync.Mutex
	entries map[string]entry
	failed  []failure       // not stored yet, see Do
	past    []failure       // stored by this execution
	taken   map[string]bool // messages that Receive has returned
}

type failure struct {
	key string
	err error
}

type executionKey struct{}

// execute runs a workflow. It returns ErrBusy if someone else is doing so.
func (e *Engine) execute(ctx context.Context, r Record) (jsontext.Value, error) {
	e.mu.Lock()
	fn := e.workflows[r.Workflow]
	if fn == nil {
		e.mu.Unlock()
		return nil, fmt.Errorf("durable: no workflow named %q is registered", r.Workflow)
	}
	if e.running[r.ID] != nil {
		e.mu.Unlock()
		return nil, ErrBusy
	}
	if e.owner == "" {
		e.owner = uuid.NewV7().String()
	}
	if e.running == nil {
		e.running = map[string]*execution{}
	}
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	x := &execution{engine: e, id: r.ID, instance: r.Instance, owner: e.owner, ctx: ctx, cancel: cancel, inbox: make(chan struct{}), taken: map[string]bool{}}
	e.running[r.ID] = x
	e.mu.Unlock()
	defer func() {
		e.mu.Lock()
		delete(e.running, r.ID)
		e.mu.Unlock()
	}()

	if err := e.journal().reserve(ctx, r.ID, r.Instance, x.owner, time.Now().Add(e.lease())); err != nil {
		return nil, err
	}
	release := func() {
		ctx, stop := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
		defer stop()
		_ = e.journal().reserve(ctx, r.ID, r.Instance, x.owner, time.Time{}) // it would expire anyway
	}
	entries, err := e.journal().entries(ctx, r.Instance)
	if err != nil {
		release()
		return nil, err
	}
	x.entries = entries
	for key, en := range entries {
		var m receipt
		if strings.Contains(key, receiveStep) && jsonx.Unmarshal(en.Value, &m) == nil && strings.HasPrefix(m.ID, x.messages()) {
			x.taken[m.ID] = true
		}
	}

	beat := make(chan struct{})
	go func() { defer close(beat); x.heartbeat(ctx) }()
	wctx := context.WithValue(With(ctx, x, r.ID), executionKey{}, x)
	out, err := guard(func() (jsontext.Value, error) { return fn(wctx, r) })
	interrupted := ctx.Err() != nil
	cause := context.Cause(ctx)
	cancel(nil)
	<-beat

	sctx, stop := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer stop()
	status, message := Done, ""
	switch {
	case interrupted && errors.Is(cause, ErrCancelled):
		status, out, err = Cancelled, nil, ErrCancelled
	case interrupted: // to be continued, even if it has made do without what was interrupted
		release()
		return nil, cmp.Or(err, cause)
	case err != nil:
		status, message = Failed, err.Error()
		x.forgive(sctx, err)
	}
	serr := e.journal().finish(sctx, r.ID, r.Instance, x.owner, status, out, message)
	if errors.Is(serr, ErrNotFound) { // forgotten, so nobody needs what was stored since
		return nil, errors.Join(ErrCancelled, e.journal().clear(sctx, r.Instance))
	}
	if serr != nil {
		return nil, errors.Join(err, fmt.Errorf("durable: storing the result of %s: %w", r.ID, serr))
	}
	return out, err
}

// guard turns a panic into an error, so that a broken workflow does not take
// down the process again and again when it is recovered.
func guard(fn func() (jsontext.Value, error)) (out jsontext.Value, err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("panic: %v\n\n%s", p, debug.Stack())
		}
	}()
	return fn()
}

// heartbeat extends the lease and notices when the workflow was cancelled.
func (x *execution) heartbeat(ctx context.Context) {
	lease := x.engine.lease()
	expires := time.Now().Add(lease)
	for pause(ctx, lease/3) == nil {
		until := time.Now().Add(lease)
		err := x.engine.journal().reserve(ctx, x.id, x.instance, x.owner, until)
		switch {
		case err == nil:
			expires = until
		case errors.Is(err, ErrCancelled):
			x.cancel(ErrCancelled)
			return
		case errors.Is(err, ErrBusy), errors.Is(err, errOver), errors.Is(err, ErrNotFound), time.Now().After(expires):
			x.cancel(fmt.Errorf("durable: lost the lease on %s: %w", x.id, err))
			return
		}
	}
}

// Do implements [Backend]. An error is stored only when the workflow starts
// another step after it, which means that the error has not ended the workflow.
func (x *execution) Do(ctx context.Context, key string, fn func(context.Context) (jsontext.Value, error)) (jsontext.Value, error) {
	x.mu.Lock()
	en, ok := x.entries[key]
	failed := x.failed
	if ok {
		x.mu.Unlock()
		if en.Error != nil {
			err := DecodeError(en.Error)
			x.remember(failure{key, err})
			return nil, err
		}
		return en.Value, nil
	}
	x.failed = nil
	x.mu.Unlock()
	// Cleaning up after an interruption, with a context of its own, must not
	// become part of the history.
	if err := errors.Join(context.Cause(x.ctx), context.Cause(ctx)); err != nil {
		return nil, err
	}
	for _, f := range failed {
		if err := x.store(ctx, f.key, entry{Error: EncodeError(f.err)}); err != nil {
			return nil, err
		}
		x.remember(f)
	}

	v, err := fn(ctx)
	if err != nil {
		// Agents that wait for a decision are run again, to get their state.
		if _, paused := errors.AsType[*agent.Paused](err); !paused && ctx.Err() == nil && x.ctx.Err() == nil {
			x.mu.Lock()
			x.failed = append(x.failed, failure{key, err})
			x.mu.Unlock()
		}
		return nil, err
	}
	if v == nil {
		v = jsontext.Value("null")
	}
	// The work is done, so store it even if the workflow has just been interrupted.
	return v, x.store(ctx, key, entry{Value: v})
}

func (x *execution) remember(f failure) {
	x.mu.Lock()
	x.past = append(x.past, f)
	x.mu.Unlock()
}

func (x *execution) store(ctx context.Context, key string, en entry) error {
	ctx, stop := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer stop()
	if err := x.engine.journal().append(ctx, x.instance, key, en); err != nil {
		return fmt.Errorf("durable: storing the result of %q: %w", key, err)
	}
	x.mu.Lock()
	x.entries[key] = en
	x.mu.Unlock()
	return nil
}

// forgive takes back stored failures that turned out to have ended the
// workflow. That happens when other steps were still being started.
func (x *execution) forgive(ctx context.Context, reason error) {
	x.mu.Lock()
	past := x.past
	x.mu.Unlock()
	for _, f := range past {
		if errors.Is(reason, f.err) {
			_ = x.engine.journal().remove(ctx, x.instance, f.key) // otherwise Restart is of no use
		}
	}
}

// Now implements [Backend].
func (x *execution) Now(context.Context) time.Time { return time.Now() }

// Go implements [Backend].
func (x *execution) Go(_ context.Context, fn func()) { go fn() }

// Wait implements [Backend].
func (x *execution) Wait(ctx context.Context, wake <-chan struct{}, ready func() bool) error {
	for !ready() {
		select {
		case <-wake:
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
	return nil
}

const receiveStep = "receive "

// receipt is the result of the step in which a message is received.
type receipt struct {
	ID      string         `json:"id"`
	Message jsontext.Value `json:"message"`
}

// Receive waits for a message sent to the workflow with [Engine.Send].
// Messages with the same name are received in the order in which they were
// sent. A workflow can wait for days, across restarts.
func Receive[T any](ctx context.Context, name string) (T, error) {
	var out T
	x, _ := ctx.Value(executionKey{}).(*execution)
	if x == nil {
		return out, errors.New("durable: Receive needs a workflow of the Engine in this package")
	}
	r, err := Step(ctx, receiveStep+name, func(ctx context.Context) (receipt, error) { return x.receive(ctx, name) })
	if err != nil {
		return out, err
	}
	if err := jsonx.Unmarshal(r.Message, &out); err != nil {
		return out, fmt.Errorf("durable: decoding the message %q: %w", name, err)
	}
	return out, nil
}

func (x *execution) receive(ctx context.Context, name string) (receipt, error) {
	prefix := x.messages() + store.Key(name, "")
	for {
		x.mu.Lock()
		inbox := x.inbox
		x.mu.Unlock()
		for item, err := range x.engine.Store.List(ctx, store.Query{Prefix: prefix}) {
			if err != nil {
				return receipt{}, err
			}
			if x.take(item.Key) {
				return receipt{item.Key, item.Value}, nil
			}
		}
		select {
		case <-inbox:
		case <-time.After(x.engine.poll()):
		case <-ctx.Done():
			return receipt{}, context.Cause(ctx)
		}
	}
}

// messages is what the keys of all messages to the workflow begin with.
func (x *execution) messages() string { return store.Key("message", x.instance, "") }

// take marks a message as received. It returns false if it already was.
func (x *execution) take(id string) bool {
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.taken[id] {
		return false
	}
	x.taken[id] = true
	return true
}

// Send sends a message to a workflow, whether it is running or not. The
// workflow gets it with [Receive].
func (e *Engine) Send(ctx context.Context, id, name string, message any) error {
	data, err := jsonx.Marshal(message)
	if err != nil {
		return fmt.Errorf("durable: encoding the message: %w", err)
	}
	if err := e.journal().send(ctx, id, name, data); err != nil {
		return err
	}
	e.mu.Lock()
	x := e.running[id]
	e.mu.Unlock()
	if x != nil { // saves waiting for the next poll
		x.mu.Lock()
		close(x.inbox)
		x.inbox = make(chan struct{})
		x.mu.Unlock()
	}
	return nil
}

// Get returns what is known about a workflow.
func (e *Engine) Get(ctx context.Context, id string) (Record, error) { return e.journal().get(ctx, id) }

// Cancel stops a workflow, wherever it runs. Other processes notice within a
// third of the lease.
func (e *Engine) Cancel(ctx context.Context, id string) error {
	if err := e.journal().setStatus(ctx, id, Cancelled); err != nil {
		return err
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if x := e.running[id]; x != nil {
		x.cancel(ErrCancelled)
	}
	return nil
}

// Restart lets a workflow that has failed or was cancelled continue after its
// last successful step. It only changes the status; the work is done by the
// next [Workflow.Run] with this ID, or by [Engine.Recover].
func (e *Engine) Restart(ctx context.Context, id string) error {
	return e.journal().setStatus(ctx, id, Running)
}

// Forget deletes a workflow and everything stored about it. If it is running
// it is cancelled, like with [Engine.Cancel]. The ID can be used again at once.
func (e *Engine) Forget(ctx context.Context, id string) error {
	if err := e.Cancel(ctx, id); err != nil {
		return err
	}
	return e.journal().erase(ctx, id)
}

// List calls yield for all workflows, in the order of their IDs.
func (e *Engine) List(ctx context.Context) iter.Seq2[Record, error] {
	return func(yield func(Record, error) bool) {
		for item, err := range e.Store.List(ctx, store.Query{Prefix: "workflow/"}) {
			var r Record
			if err == nil {
				err = jsonx.Unmarshal(item.Value, &r)
			}
			if !yield(r, err) || err != nil {
				return
			}
		}
	}
}

// Recover runs all workflows that were interrupted or submitted, and goes on
// looking for more until ctx ends. Then it waits for those it has started,
// which are interrupted by that as well. It is fine to call it in several
// processes with the same store. If the store cannot be reached at first,
// Recover returns the error; later it tries again.
func (e *Engine) Recover(ctx context.Context) error {
	var wg sync.WaitGroup
	defer wg.Wait()
	report := func(err error) {
		if err != nil && ctx.Err() == nil && e.OnError != nil {
			e.OnError(err)
		}
	}
	for first := true; ; first = false {
		err := e.journal().unfinished(ctx, func(r Record) {
			e.mu.Lock()
			ours := e.workflows[r.Workflow] != nil && e.running[r.ID] == nil
			e.mu.Unlock()
			if ours {
				wg.Go(func() {
					if _, err := e.execute(ctx, r); err != nil && !errors.Is(err, ErrBusy) && !errors.Is(err, errOver) && !errors.Is(err, ErrCancelled) {
						report(fmt.Errorf("durable: workflow %s: %w", r.ID, err))
					}
				})
			}
		})
		if first && err != nil && ctx.Err() == nil {
			return err
		}
		report(err)
		if pause(ctx, e.poll()) != nil {
			return context.Cause(ctx)
		}
	}
}
