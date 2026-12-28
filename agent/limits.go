package agent

import (
	"fmt"
	"slices"

	"github.com/ventrion/dachs/llm"
)

// Limits end a run that consumes too much. Zero means no limit. Usage of
// agents called by tools counts towards the limits of the calling run.
//
// They are for one run: one that continues a conversation, also after a pause,
// starts at zero. [Conversation.Usage] has the total, and package kit/limits has
// budgets for a user or a day.
type Limits struct {
	Requests     int // model requests
	ToolCalls    int // executed tool calls
	InputTokens  int
	OutputTokens int
	TotalTokens  int
	Cost         float64 // US dollars; needs prices, see package pricing

	// CountFirst has the provider count the tokens of every prompt before it is
	// sent, so that the token limits are not exceeded by a large one. This
	// takes an additional request to providers that support it.
	CountFirst bool
}

// DefaultLimits apply to runs without the option [Limit]. They stop a model
// that goes round in circles.
var DefaultLimits = Limits{Requests: 50}

// Limit replaces the limits of a run.
func Limit(l Limits) Option { return func(s *Setup) error { s.limits = l; return nil } }

// LimitError reports that a run has reached one of its [Limits].
type LimitError struct {
	What  string // such as "requests"
	Limit float64
	Used  float64 // what would have been used
}

func (e *LimitError) Error() string {
	return fmt.Sprintf("limit of %v %s exceeded (%v)", e.Limit, e.What, e.Used)
}

func (l Limits) check(u llm.Usage) error {
	for _, c := range []struct {
		what        string
		limit, used float64
	}{
		{"requests", float64(l.Requests), float64(u.Requests)},
		{"tool calls", float64(l.ToolCalls), float64(u.ToolCalls)},
		{"input tokens", float64(l.InputTokens), float64(u.InputTokens)},
		{"output tokens", float64(l.OutputTokens), float64(u.OutputTokens)},
		{"tokens", float64(l.TotalTokens), float64(u.TotalTokens())},
		{"dollars", l.Cost, u.Cost},
	} {
		if c.limit > 0 && c.used > c.limit {
			return &LimitError{c.what, c.limit, c.used}
		}
	}
	return nil
}

// Allow returns a [*LimitError] if u, in addition to what was used so far, would
// exceed the limits of the run or of those that led to it. It is for tools and
// hooks that make requests of their own; report their usage with [Run.Spend].
func (r *Run) Allow(u llm.Usage) error {
	release, err := r.reserve(u)
	if err == nil {
		release()
	}
	return err
}

// reserve is like Allow for something that is about to be used. Until release is
// called, others that share a limit cannot use it too.
func (r *Run) reserve(u llm.Usage) (release func(), err error) {
	planned := !u.IsZero()
	var held []*Run
	release = func() {
		for _, r := range held {
			r.mu.Lock()
			r.reserved = slices.DeleteFunc(r.reserved, func(p *llm.Usage) bool { return p == &u })
			r.mu.Unlock()
		}
	}
	for ; r != nil; r = r.parent {
		r.mu.Lock()
		used := r.total.Add(u)
		if planned { // or else only what was used counts
			for _, p := range r.reserved {
				used = used.Add(*p)
			}
		}
		if err = r.limits.check(used); err == nil && planned {
			r.reserved = append(r.reserved, &u)
			held = append(held, r)
		}
		r.mu.Unlock()
		if err != nil {
			release()
			return nil, err
		}
	}
	return release, nil
}
