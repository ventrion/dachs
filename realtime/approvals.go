package realtime

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"sync"

	"github.com/ventrion/dachs/agent"
)

// approvals holds the decisions about tool calls that the application makes
// with [Session.Decide].
type approvals struct {
	mu        sync.Mutex
	waiting   map[string]bool // IDs of calls
	announced map[string]bool // kinds and IDs
	given     agent.Decisions
	changed   chan struct{} // closed when there is a new decision
}

func (a *approvals) decide(d agent.Decisions) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	for id := range d {
		if !a.waiting[id] {
			return fmt.Errorf("realtime: no tool call with the ID %q waits for a decision", id)
		}
	}
	maps.Copy(a.given, d)
	close(a.changed)
	a.changed = make(chan struct{})
	return nil
}

// wait returns when all calls have been decided about.
func (a *approvals) wait(ctx context.Context, calls []agent.PendingCall) error {
	a.mu.Lock()
	for _, c := range calls {
		a.waiting[c.CallID] = true
	}
	for {
		missing := slices.ContainsFunc(calls, func(c agent.PendingCall) bool { _, ok := a.given[c.CallID]; return !ok })
		changed := a.changed
		a.mu.Unlock()
		if !missing {
			return nil
		}
		select {
		case <-changed:
		case <-ctx.Done():
			return context.Cause(ctx)
		}
		a.mu.Lock()
	}
}

// paused is a hook of the agent.
func (a *approvals) paused(_ context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	d := agent.Decisions{}
	for _, c := range calls {
		if decision, ok := a.given[c.CallID]; ok {
			d[c.CallID] = decision
			delete(a.given, c.CallID)
			delete(a.waiting, c.CallID)
		}
	}
	return d, nil
}

// announce reports whether the application has to be told about the calls. It
// does not if they come up again after a decision, to be settled with it.
func (a *approvals) announce(calls []agent.PendingCall) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	fresh := false
	for _, c := range calls {
		key := string(c.Kind) + c.CallID
		if !a.announced[key] {
			a.announced[key], a.waiting[c.CallID], fresh = true, true, true
		}
	}
	return fresh
}
