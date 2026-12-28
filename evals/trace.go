package evals

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"iter"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// The kinds of spans that agents make.
const (
	SpanAgent   = "agent"   // a run; its name is that of the agent
	SpanRequest = "request" // a model request; its name is the ID of the model
	SpanTool    = "tool"    // an attempt to run a tool; its name is that of the tool
	SpanStep    = "step"    // made with Step
)

// Span is something that happened, with what happened inside of it.
type Span struct {
	Kind     string        `json:"kind,omitzero"`
	Name     string        `json:"name,omitzero"`
	Start    time.Time     `json:"start,omitzero"`
	Duration time.Duration `json:"duration,omitzero"`
	// Args are the arguments of a tool.
	Args jsontext.Value `json:"args,omitzero"`
	// Usage is set for requests.
	Usage      *llm.Usage     `json:"usage,omitempty"`
	Attributes map[string]any `json:"attributes,omitempty"`
	// Error is why it failed.
	Error string `json:"error,omitzero"`
	// Paused is set for a tool call that waits for approval or for a result
	// and has not done its work.
	Paused   bool    `json:"paused,omitzero"`
	Children []*Span `json:"children,omitempty"`
}

// All returns the span and everything inside of it, in the order in which it began.
func (s *Span) All() iter.Seq[*Span] {
	return func(yield func(*Span) bool) { s.walk(yield) }
}

func (s *Span) walk(yield func(*Span) bool) bool {
	if s == nil {
		return true
	}
	if !yield(s) {
		return false
	}
	return !slices.ContainsFunc(s.Children, func(c *Span) bool { return !c.walk(yield) })
}

// Calls returns the calls to tools in the order in which they began, including
// those of agents used by other agents. Attempts that failed are left out
// unless failed is set, and those that wait for somebody always are.
func (s *Span) Calls(failed bool) []*Span {
	var calls []*Span
	for c := range s.All() {
		if c.Kind == SpanTool && !c.Paused && (failed || c.Error == "") {
			calls = append(calls, c)
		}
	}
	slices.SortStableFunc(calls, func(a, b *Span) int { return a.Start.Compare(b.Start) })
	return calls
}

// recorder collects what happens while the function of a trial runs.
type recorder struct {
	mu         sync.Mutex
	closed     bool
	metrics    map[string]float64
	attributes map[string]any
	root       *Span
}

type (
	recorderKey struct{}
	spanKey     struct{}
)

func (r *recorder) attach(ctx context.Context) context.Context {
	ctx = context.WithValue(ctx, recorderKey{}, r)
	ctx = context.WithValue(ctx, spanKey{}, r.root)
	return agent.Override(ctx, watch)
}

func recorderFrom(ctx context.Context) *recorder {
	r, _ := ctx.Value(recorderKey{}).(*recorder)
	return r
}

// begin adds a span to the one in ctx. The returned function ends it. Whatever
// happens after the function of the trial has returned is ignored.
func (r *recorder) begin(ctx context.Context, s *Span) (context.Context, func(err error, more func(*Span))) {
	parent, _ := ctx.Value(spanKey{}).(*Span)
	s.Start = time.Now()
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.closed {
		parent.Children = append(parent.Children, s)
	}
	return context.WithValue(ctx, spanKey{}, s), func(err error, more func(*Span)) {
		r.mu.Lock()
		defer r.mu.Unlock()
		if r.closed {
			return
		}
		s.Duration = time.Since(s.Start)
		if err != nil {
			s.Error = err.Error()
		}
		if more != nil {
			more(s)
		}
	}
}

func (r *recorder) finish(t *Trial) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.closed = true
	r.root.Start, r.root.Duration = t.Start, t.Duration
	var u llm.Usage
	agents := false
	for s := range r.root.All() {
		agents = agents || s.Kind == SpanAgent
		if s.Usage != nil {
			u = u.Add(*s.Usage)
		}
	}
	if agents {
		used := map[string]float64{
			"requests": float64(u.Requests), "tool_calls": float64(len(r.root.Calls(true))),
			"input_tokens": float64(u.InputTokens), "cache_read_tokens": float64(u.CacheReadTokens), "cache_write_tokens": float64(u.CacheWriteTokens),
			"output_tokens": float64(u.OutputTokens), "thinking_tokens": float64(u.ThinkingTokens), "cost": u.Cost,
		}
		for name, v := range used {
			if _, ok := r.metrics[name]; !ok && (v != 0 || name == "requests" || name == "tool_calls") {
				r.metrics[name] = v
			}
		}
	}
	t.Trace, t.Metrics, t.Attributes = r.root, maps.Clone(r.metrics), maps.Clone(r.attributes)
}

// watch is the agent option that records spans.
func watch(s *agent.Setup) error {
	if run := s.Run(); run != nil {
		// It can be added by a Monitor and by the context.
		added := run.Value(spanKey{}, func() any { return new(bool) }).(*bool)
		if *added {
			return nil
		}
		*added = true
	}
	return s.Apply(agent.Use(agent.Hooks{
		Run: func(ctx context.Context, next func(context.Context) error) error {
			r := recorderFrom(ctx)
			if r == nil {
				return next(ctx)
			}
			ctx, end := r.begin(ctx, &Span{Kind: SpanAgent, Name: agent.RunFrom(ctx).Agent()})
			err := next(ctx)
			end(err, nil)
			return err
		},
		Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
			r := recorderFrom(ctx)
			if r == nil {
				return next(ctx, p)
			}
			ctx, end := r.begin(ctx, &Span{Kind: SpanRequest, Name: agent.RunFrom(ctx).Model().Info().ID()})
			resp, err := next(ctx, p)
			end(err, func(s *Span) {
				if resp != nil {
					u := resp.Usage
					u.Requests = max(u.Requests, 1)
					s.Usage = &u
				}
			})
			return resp, err
		},
		Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
			r := recorderFrom(ctx)
			if r == nil {
				return next(ctx, c)
			}
			ctx, end := r.begin(ctx, &Span{Kind: SpanTool, Name: c.Tool.Name, Args: c.Args.Clone()})
			v, err := next(ctx, c)
			end(err, func(s *Span) {
				if _, ok := errors.AsType[*tool.PauseError](err); ok {
					s.Error, s.Paused = "", true
				}
			})
			return v, err
		},
	}))
}

// Step records a part of the function in the trace. Outside of a trial it only
// calls fn. Notes made in fn belong to the step.
func Step(ctx context.Context, name string, fn func(context.Context) error) error {
	r := recorderFrom(ctx)
	if r == nil {
		return fn(ctx)
	}
	ctx, end := r.begin(ctx, &Span{Kind: SpanStep, Name: name})
	err := fn(ctx)
	end(err, nil)
	return err
}

// Record adds a span to the trace, for example one that comes from another
// system. Outside of a trial it does nothing.
func Record(ctx context.Context, s *Span) {
	if r := recorderFrom(ctx); r != nil {
		parent, _ := ctx.Value(spanKey{}).(*Span)
		r.mu.Lock()
		defer r.mu.Unlock()
		if !r.closed {
			parent.Children = append(parent.Children, s)
		}
	}
}

// Count adds to a metric of the trial that ctx belongs to. Outside of a trial
// it does nothing, so it can stay in production code.
func Count(ctx context.Context, metric string, n float64) {
	set(ctx, func(r *recorder) { r.metrics[metric] += n })
}

// Measure sets a metric of the trial that ctx belongs to.
func Measure(ctx context.Context, metric string, value float64) {
	set(ctx, func(r *recorder) { r.metrics[metric] = value })
}

// Note sets an attribute of the trial that ctx belongs to, or of the [Step].
func Note(ctx context.Context, key string, value any) {
	span, _ := ctx.Value(spanKey{}).(*Span)
	set(ctx, func(r *recorder) {
		if span == r.root {
			r.attributes[key] = value
			return
		}
		if span.Attributes == nil {
			span.Attributes = map[string]any{}
		}
		span.Attributes[key] = value
	})
}

func set(ctx context.Context, fn func(*recorder)) {
	if r := recorderFrom(ctx); r != nil {
		r.mu.Lock()
		defer r.mu.Unlock()
		if !r.closed {
			fn(r)
		}
	}
}

// Query describes a span. Everything that is set must apply.
type Query struct {
	Kind        string         `json:"kind,omitzero" description:"agent, request, tool or step"`
	Name        string         `json:"name,omitzero" description:"The exact name"`
	Contains    string         `json:"contains,omitzero" description:"Part of the name"`
	Args        map[string]any `json:"args,omitempty" description:"Arguments of a tool, all of which must be equal"`
	Attributes  map[string]any `json:"attributes,omitempty"`
	MinDuration time.Duration  `json:"min_duration,omitzero"`
	MaxDuration time.Duration  `json:"max_duration,omitzero"`
	Failed      *bool          `json:"failed,omitzero" description:"Whether it ended in an error"`

	Not *Query  `json:"not,omitempty"`
	Any []Query `json:"any,omitempty"`
	// Child describes a span directly inside, Inside one at any depth.
	Child  *Query `json:"child,omitempty" description:"Something directly inside"`
	Inside *Query `json:"inside,omitempty" description:"Something inside at any depth"`
	// Within describes a span around this one, at any distance.
	Within *Query `json:"within,omitempty" description:"Something around it at any distance"`
}

// Find returns the spans that a query describes, in the order in which they began.
func (s *Span) Find(q Query) []*Span {
	var found []*Span
	var visit func(s *Span, around []*Span)
	visit = func(s *Span, around []*Span) {
		if q.matches(s, around) {
			found = append(found, s)
		}
		around = append(slices.Clip(around), s)
		for _, c := range s.Children {
			visit(c, around)
		}
	}
	if s != nil {
		for _, c := range s.Children {
			visit(c, nil)
		}
	}
	return found
}

func (q *Query) matches(s *Span, around []*Span) bool {
	switch {
	case q.Kind != "" && s.Kind != q.Kind,
		q.Name != "" && s.Name != q.Name,
		q.Contains != "" && !strings.Contains(s.Name, q.Contains),
		q.MinDuration > 0 && s.Duration < q.MinDuration,
		q.MaxDuration > 0 && s.Duration > q.MaxDuration,
		q.Failed != nil && *q.Failed != (s.Error != ""),
		q.Args != nil && !subset(q.Args, s.Args),
		q.Attributes != nil && !subset(q.Attributes, jsonx.MustMarshal(s.Attributes)),
		q.Not != nil && q.Not.matches(s, around),
		q.Any != nil && !slices.ContainsFunc(q.Any, func(a Query) bool { return a.matches(s, around) }),
		q.Child != nil && !q.Child.inside(s, around, false),
		q.Inside != nil && !q.Inside.inside(s, around, true):
		return false
	}
	if q.Within != nil {
		for i, a := range around {
			if q.Within.matches(a, around[:i]) {
				return true
			}
		}
		return false
	}
	return true
}

// inside reports whether something in s matches.
func (q *Query) inside(s *Span, around []*Span, deep bool) bool {
	around = append(slices.Clip(around), s)
	return slices.ContainsFunc(s.Children, func(c *Span) bool {
		return q.matches(c, around) || deep && q.inside(c, around, true)
	})
}

// subset reports whether JSON has all members of want with equal values.
func subset(want map[string]any, have jsontext.Value) bool {
	var h map[string]any
	if len(have) == 0 || jsonx.Unmarshal(have, &h) != nil {
		return false
	}
	for k, v := range want {
		got, ok := h[k]
		if !ok || !equal(v, got) {
			return false
		}
	}
	return true
}

// order sorts names for output that does not change from run to run.
func order[V any](m map[string]V) []string {
	return slices.SortedFunc(maps.Keys(m), cmp.Compare[string])
}
