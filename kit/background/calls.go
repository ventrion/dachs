package background

import (
	"context"
	"errors"
	"slices"
	"sync"
	"time"
)

// Calls shows an application which tools are running, so that a user who does
// not want to wait can move them to the background or cancel them. The zero
// value is ready for use. One can serve many runs.
type Calls struct {
	mu   sync.Mutex
	live []*running
}

// Call is a tool call that is being executed.
type Call struct {
	ID, Tool, Args        string
	RunID, ConversationID string
	Started               time.Time
	// Background is set if the model does not wait for the result.
	Background bool

	running *running
}

// List returns the calls that are running now, the oldest first.
func (c *Calls) List() []Call {
	c.mu.Lock()
	defer c.mu.Unlock()
	list := make([]Call, len(c.live))
	for i, r := range c.live {
		list[i] = r.Call
		r.mu.Lock()
		list[i].Background = r.background
		r.mu.Unlock()
		list[i].running = r
	}
	return list
}

func (c *Calls) add(r *running) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.live = append(c.live, r)
}

func (c *Calls) remove(r *running) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.live = slices.DeleteFunc(c.live, func(other *running) bool { return other == r })
}

// Move lets the model go on without waiting for the call. It returns false if
// the call has ended or is in the background already.
func (c Call) Move() bool { return c.running != nil && c.running.move() }

// Cancel stops the call. The model is told that the user has done so. It returns
// false if the call has ended.
func (c Call) Cancel() bool { return c.running != nil && c.running.stop() }

var errCancelled = errors.New("background: the call was cancelled")

type running struct {
	Call // does not change
	wake chan struct{}

	mu         sync.Mutex
	cancel     context.CancelCauseFunc
	entered    bool // the tool itself is running
	wanted     bool // in the background, as soon as it is entered
	background bool
	over       bool
	value      any
	err        error
}

func (r *running) begin(cancel context.CancelCauseFunc) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.cancel = cancel
}

func (r *running) enter(background bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.entered = true
	r.background = background || r.wanted
	r.signal()
}

func (r *running) move() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.over || r.background {
		return false
	}
	if r.wanted = true; r.entered {
		r.background = true
		r.signal()
	}
	return true
}

func (r *running) stop() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.over || r.cancel == nil {
		return false
	}
	r.cancel(errCancelled)
	return true
}

// finish stores the result and reports whether it is up to the background to
// deliver it.
func (r *running) finish(v any, err error) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.value, r.err, r.over = v, err, true
	r.signal()
	return r.background
}

func (r *running) settled() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.over || r.background
}

func (r *running) signal() {
	select {
	case r.wake <- struct{}{}:
	default:
	}
}
