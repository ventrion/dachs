package agent

import (
	"context"
	"fmt"
	"runtime/debug"
	"sync"
	"time"
	"uuid"
)

// Runtime is what an agent needs from its environment besides the model. A
// durable workflow engine replaces it to make runs repeatable.
type Runtime interface {
	Now() time.Time
	// NewID returns a unique ID. Only the goroutine of the run calls it.
	NewID() string
	// Go starts fn, which may run at the same time as the caller.
	Go(ctx context.Context, fn func())
	// Background is asked before [Run.Go] starts a task, with its context. An
	// error means that work cannot be left behind there, as in a tool whose
	// result is stored so that the tool is not called again.
	Background(ctx context.Context) error
	// Wait blocks until ready returns true, and fails if ctx ends before.
	// ready can become true whenever wake receives a value.
	Wait(ctx context.Context, wake <-chan struct{}, ready func() bool) error
	// Deliver returns the queued messages that join the next request. While tasks
	// run in the background, that depends on how fast they are, so a run that is
	// repeated has to get the messages it got the first time. key tells the
	// deliveries of a run apart.
	Deliver(ctx context.Context, key string, queued func() []QueuedMessage) ([]QueuedMessage, error)
}

type defaultRuntime struct{}

func (defaultRuntime) Now() time.Time                   { return time.Now() }
func (defaultRuntime) NewID() string                    { return uuid.NewV7().String() }
func (defaultRuntime) Go(_ context.Context, fn func())  { go fn() }
func (defaultRuntime) Background(context.Context) error { return nil }
func (defaultRuntime) Wait(ctx context.Context, wake <-chan struct{}, ready func() bool) error {
	for !ready() {
		select {
		case <-wake:
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
	return nil
}

func (defaultRuntime) Deliver(_ context.Context, _ string, queued func() []QueuedMessage) ([]QueuedMessage, error) {
	return queued(), nil
}

// group runs functions through a Runtime and waits for them. A panic in one of
// them continues in the waiting goroutine, as if it had called the function.
type group struct {
	run      *Run
	mu       sync.Mutex
	started  int
	running  int
	panicked any
}

func (g *group) start(ctx context.Context, fn func()) {
	g.reserve()
	g.launch(ctx, fn)
}

func (g *group) reserve() {
	g.mu.Lock()
	g.started++
	g.running++
	g.mu.Unlock()
}

func (g *group) launch(ctx context.Context, fn func()) {
	g.run.runtime.Go(ctx, func() {
		defer func() {
			p := recover()
			g.mu.Lock()
			g.running--
			if p != nil && g.panicked == nil {
				g.panicked = fmt.Sprintf("%v\n\n%s", p, debug.Stack())
			}
			g.mu.Unlock()
			g.run.signal()
		}()
		fn()
	})
}

func (g *group) done() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.running == 0
}

func (g *group) used() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.started > 0
}

// wait returns when all functions have returned. It does not stop when the
// context ends: the functions are expected to notice that themselves, and
// nothing they use may be left behind while they are still running.
func (g *group) wait(ctx context.Context, flush func()) {
	ctx = context.WithoutCancel(ctx)
	for {
		flush()
		if g.done() {
			break
		}
		g.run.runtime.Wait(ctx, g.run.wake, func() bool { return g.done() || g.run.hasEvents() })
	}
	flush()
	g.repanic()
}

// await is like wait after a panic.
func (g *group) await(ctx context.Context) {
	ctx = context.WithoutCancel(ctx)
	for !g.done() {
		g.run.runtime.Wait(ctx, g.run.wake, g.done)
	}
}

func (g *group) repanic() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.panicked != nil {
		panic(g.panicked)
	}
}
