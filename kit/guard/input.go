package guard

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
)

const withheldMessage = "[This message was withheld, because it was not accepted.]"

// Input checks what the user says before the model gets to read it: the prompt
// and messages that are queued while the agent works, each of them once. Text
// files are checked as well, see [Contents]; other files are not.
//
// If a check refuses something, the run ends with a [*Refusal]. A note takes the
// place of the message in the conversation, so that it can go on. Messages from
// the history that the run was given are not checked again.
func Input(checks ...Check) agent.Option {
	return option("Input", checks, func(s *agent.Setup, check Check) error {
		(&inputGuard{check: check}).install(s)
		return nil
	})
}

// InputParallel is like [Input], but the model starts to answer while the
// checks are still at work, which saves time if they ask a model themselves.
//
// Nothing of the answer is seen and no tool is called before the checks are
// done. If they refuse the message, the request is cancelled, and it is made
// again if they change it. What it has cost until then is lost. In a durable
// workflow it does the same as Input.
func InputParallel(checks ...Check) agent.Option {
	return option("InputParallel", checks, func(s *agent.Setup, check Check) error {
		(&inputGuard{check: check, parallel: true}).install(s)
		return nil
	})
}

type inputGuard struct {
	check    Check
	model    llm.Model // that of the run, which does not know it before the first request
	parallel bool
	pending  *verdict // about the messages in the request that is being made
	refused  bool     // while an answer was arriving
}

func (g *inputGuard) install(s *agent.Setup) {
	s.Last(func(s *agent.Setup) error { // after others have added what they have to say
		g.model = s.Model()
		h := agent.Hooks{Compose: g.compose}
		if g.parallel {
			h.Request, h.Run = g.request, g.around
			s.Surround(agent.Hooks{Event: g.event})
		}
		return s.Apply(agent.Use(h))
	})
}

func (g *inputGuard) compose(ctx context.Context, r *llm.Request) error {
	g.pending = nil
	if !slices.ContainsFunc(r.Parts, func(p llm.RequestPart) bool { _, ok := p.(*llm.UserPart); return ok }) {
		return nil
	}
	run := agent.RunFrom(ctx)
	ctx = context.WithValue(ctx, modelOfRun{}, g.model)
	if g.parallel && !durable.In(ctx) {
		v := &verdict{before: slices.Clone(r.Parts), err: errors.New("guard: a check has not finished"), done: make(chan struct{})}
		g.pending = v
		return run.Go(ctx, func(ctx context.Context) error {
			defer v.finish()
			v.after, v.err = g.screen(ctx, v.before)
			return nil
		})
	}
	var err error
	r.Parts, err = g.screen(ctx, r.Parts)
	return err
}

// screen returns the parts of a request as the model may see them. If there is
// an error, messages that were not found to be good are withheld.
func (g *inputGuard) screen(ctx context.Context, parts []llm.RequestPart) ([]llm.RequestPart, error) {
	parts = slices.Clone(parts)
	var first error
	for i, p := range parts {
		u, ok := p.(*llm.UserPart)
		if !ok {
			continue
		}
		checked, err := g.message(ctx, u)
		if err != nil {
			first = errors.Join(first, err)
			checked = new(*u)
			checked.Content = []llm.Content{llm.Text(withheldMessage)}
		}
		parts[i] = checked
	}
	return parts, first
}

// message checks a message. Texts that follow each other are checked together,
// so that nothing hides at their borders.
func (g *inputGuard) message(ctx context.Context, u *llm.UserPart) (*llm.UserPart, error) {
	var content []llm.Content
	changed := false
	for i := 0; i < len(u.Content); {
		if f, ok := u.Content[i].(*llm.File); ok {
			checked, err := contents(ctx, g.check, AtInput, f)
			if err != nil {
				return nil, err
			}
			changed = changed || checked != f
			content = append(content, checked)
			i++
			continue
		}
		var texts []string
		from := i
		for ; i < len(u.Content); i++ {
			t, ok := u.Content[i].(llm.Text)
			if !ok {
				break
			}
			texts = append(texts, string(t))
		}
		if from == i { // content of a kind that is not known here
			content = append(content, u.Content[i])
			i++
			continue
		}
		before := strings.Join(texts, "\n")
		after, err := g.check.at(ctx, AtInput, before)
		if err != nil {
			return nil, err
		}
		if after == before {
			content = append(content, u.Content[from:i]...)
		} else {
			changed = true
			content = append(content, llm.Text(after))
		}
	}
	if !changed {
		return u, nil
	}
	u = new(*u)
	u.Content = content
	return u, nil
}

// request makes the request while its messages are being checked.
func (g *inputGuard) request(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
	v := g.pending
	if v == nil {
		return next(ctx, p)
	}
	within, stop := context.WithCancelCause(ctx)
	defer stop(nil)
	v.otherwise(func() { stop(errors.New("guard: the input is not used")) })
	resp, err := next(within, p)
	if err := v.wait(ctx); err != nil {
		return nil, err
	}
	g.pending = nil
	if v.good() {
		return resp, err
	}
	run := agent.RunFrom(ctx)
	for _, m := range run.Messages() {
		if r, ok := m.(*llm.Request); ok {
			r.Parts = v.apply(r.Parts)
		}
	}
	if v.err != nil {
		g.refused = true
		return nil, v.err
	}
	p.Messages = slices.Clone(p.Messages)
	for i, m := range p.Messages {
		if r, ok := m.(*llm.Request); ok {
			r = new(*r)
			r.Parts = v.apply(r.Parts)
			p.Messages[i] = r
		}
	}
	return next(ctx, p)
}

// around removes what has arrived of an answer to a message that was refused.
func (g *inputGuard) around(ctx context.Context, next func(context.Context) error) error {
	err := next(ctx)
	if g.refused {
		if r := lastResponse(agent.RunFrom(ctx)); r != nil && r.State == llm.Interrupted {
			r.Parts = nil
		}
	}
	return err
}

// event holds back the answer until it is known whether the input is good.
func (g *inputGuard) event(ctx context.Context, ev agent.Event, next func(agent.Event)) {
	if v := g.pending; v != nil {
		switch ev.(type) {
		case *llm.PartStart, *llm.PartDelta, *llm.PartEnd, *agent.OutputStarted:
			if v.wait(ctx) != nil || !v.good() {
				return
			}
		}
	}
	next(ev)
}

// verdict is what a check in the background has to say about a request.
type verdict struct {
	before, after []llm.RequestPart
	err           error
	done          chan struct{}

	mu   sync.Mutex
	stop func() // is called if the request should not have been made
}

func (v *verdict) finish() {
	v.mu.Lock()
	defer v.mu.Unlock()
	close(v.done)
	if v.stop != nil && !v.good() {
		v.stop()
	}
}

func (v *verdict) otherwise(stop func()) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.stop = stop
	select {
	case <-v.done:
		if !v.good() {
			stop()
		}
	default:
	}
}

func (v *verdict) wait(ctx context.Context) error {
	select {
	case <-v.done:
		return nil
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}

// good reports whether the request could stay as it was. It must only be
// called after the end of the check.
func (v *verdict) good() bool { return v.err == nil && slices.Equal(v.before, v.after) }

// apply returns parts with those replaced that the check has changed.
func (v *verdict) apply(parts []llm.RequestPart) []llm.RequestPart {
	parts = slices.Clone(parts)
	for i, p := range parts {
		if at := slices.Index(v.before, p); at >= 0 && at < len(v.after) {
			parts[i] = v.after[at]
		}
	}
	return parts
}
