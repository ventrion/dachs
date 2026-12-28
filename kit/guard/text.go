package guard

import (
	"context"
	"errors"
	"slices"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
)

// corrections is how often the model may write another text for one request.
const corrections = 2

// Text checks everything the model writes for others to read: its answers, its
// reasoning, and the texts in structured output. The arguments of tools are the
// matter of [Args].
//
// While a response is streamed, each of its parts is held back until it is
// complete and was checked. If something is refused the run ends with a
// [*Refusal], and neither the conversation nor its listeners have the text. A
// check can also ask the model to write something else with [llm.Retryf], twice
// for each request.
//
// Agents that tools call have texts of their own, which their events bring to
// the listeners of this agent. Give them this option too, or use agent.Override
// to apply it to all agents.
func Text(checks ...Check) agent.Option {
	return option("Text", checks, func(s *agent.Setup, check Check) error {
		g := &textGuard{check: check, known: map[written]judged{}, held: map[int]bool{}, stop: func() {}}
		s.Last(func(s *agent.Setup) error { // others get to see only what was checked
			s.Surround(agent.Hooks{Event: g.event})
			return s.Apply(agent.Use(agent.Hooks{Request: g.request, Run: g.around}))
		})
		return nil
	})
}

// textGuard works in the goroutine of the run only.
type textGuard struct {
	check Check

	// open is set until a request has led to a response that was checked, and
	// before is the last response of the conversation from the time before it.
	open   bool
	before *llm.Response

	// The following is about the request that is being made.
	outputs    map[string]bool // names of the tools that deliver the output
	structured bool            // text is JSON
	known      map[written]judged
	held       map[int]bool // parts that are not complete, by index
	failed     error
	stop       func()
	repeated   bool // it comes from a workflow, which has stored what was checked
}

// written is a text to be checked.
type written struct {
	text       string
	structured bool // as JSON
}

// judged is the result of a check.
type judged struct {
	text string
	err  error
}

func (g *textGuard) begin(p *llm.Prompt, stop func()) {
	g.outputs, g.structured = map[string]bool{}, p.Output != nil
	for _, t := range p.Tools {
		if t.Output {
			g.outputs[t.Name] = true
		}
	}
	clear(g.known)
	clear(g.held)
	g.failed, g.stop, g.repeated = nil, stop, false
}

func (g *textGuard) request(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
	g.open, g.before = true, lastResponse(agent.RunFrom(ctx))
	for attempt := 0; ; attempt++ {
		within, cancel := context.WithCancelCause(ctx)
		stop := func() { cancel(errors.New("guard: the response is not used")) }
		if durable.In(ctx) {
			stop = func() {} // The step has to end the same way when it is repeated.
		}
		g.begin(p, stop)
		resp, err := next(within, p)
		cancel(nil)
		if err == nil && g.failed == nil {
			resp, err = g.response(ctx, resp)
		}
		if g.failed == nil {
			g.open = err != nil
			return resp, err
		}
		if _, ok := errors.AsType[*llm.RetryError](g.failed); !ok {
			return nil, g.failed
		}
		if attempt == corrections {
			return nil, &agent.RetriesError{Retries: corrections, Err: g.failed}
		}
		run := agent.RunFrom(ctx)
		run.Emit(&agent.ResponseRejected{Step: run.Step(), Reason: g.failed.Error()})
		run.Flush()
		p.Append(&llm.ContextPart{
			Source: "guard", Authority: llm.OperatorAuthority, Time: run.Runtime().Now(),
			Text: "You have answered this before, but the answer was not accepted, and nobody has seen it. Answer again, and take this into account: " + g.failed.Error(),
		})
	}
}

// response returns a response as it may be seen.
func (g *textGuard) response(ctx context.Context, r *llm.Response) (*llm.Response, error) {
	parts := slices.Clone(r.Parts)
	for i, p := range r.Parts {
		var err error
		if parts[i], err = g.part(ctx, p); err != nil {
			g.failed = err
			return nil, err
		}
	}
	if slices.Equal(parts, r.Parts) {
		return r, nil
	}
	r = new(*r.Unlinked())
	r.Parts = parts
	return r, nil
}

// part checks a part of a response. What comes back is the same part, or
// another one if something had to be changed. That one has nothing by which a
// provider could restore the original.
func (g *textGuard) part(ctx context.Context, p llm.ResponsePart) (llm.ResponsePart, error) {
	w := g.written(p)
	if w.text == "" {
		return p, nil
	}
	j, ok := g.known[w]
	if !ok {
		check := g.check.at
		if w.structured {
			check = g.check.inJSON
		}
		if j.text, j.err = check(ctx, AtText, w.text); j.err == nil {
			g.known[written{j.text, w.structured}] = judged{text: j.text}
		}
		g.known[w] = j
	}
	if j.err != nil || j.text == w.text {
		return p, j.err
	}
	switch p := p.(type) {
	case *llm.TextPart:
		return &llm.TextPart{Text: j.text}, nil
	case *llm.ThinkingPart:
		return &llm.ThinkingPart{Text: j.text}, nil
	case *llm.SpeechPart:
		return &llm.SpeechPart{Transcript: j.text, InterruptedAt: p.InterruptedAt}, nil
	case *llm.CompactionPart:
		return &llm.CompactionPart{Summary: j.text, Kept: p.Kept}, nil
	case *llm.ToolCallPart:
		return &llm.ToolCallPart{Tool: p.Tool, CallID: p.CallID, Args: j.text}, nil
	}
	return p, nil
}

// written returns the text in a part that has to be checked.
func (g *textGuard) written(p llm.ResponsePart) written {
	switch p := p.(type) {
	case *llm.TextPart:
		return written{p.Text, g.structured}
	case *llm.ThinkingPart:
		return written{text: p.Text}
	case *llm.SpeechPart:
		return written{text: p.Transcript}
	case *llm.CompactionPart:
		return written{text: p.Summary}
	case *llm.ToolCallPart:
		if g.outputs[p.Tool] {
			return written{p.Args, true}
		}
	}
	return written{}
}

// holds reports whether a part has to wait until it is complete.
func (g *textGuard) holds(p llm.ResponsePart) bool {
	switch p := p.(type) {
	case *llm.TextPart, *llm.ThinkingPart, *llm.SpeechPart, *llm.CompactionPart:
		return true
	case *llm.ToolCallPart:
		return g.outputs[p.Tool] || p.Tool == "" // a name can arrive later
	}
	return false
}

func (g *textGuard) event(ctx context.Context, ev agent.Event, next func(agent.Event)) {
	if ev, ok := ev.(*agent.RequestStarted); ok && !g.open { // somebody answers without asking the hook
		g.begin(ev.Prompt, func() {})
		g.repeated = durable.In(ctx)
	}
	if g.repeated {
		next(ev)
		return
	}
	switch ev := ev.(type) {
	case *llm.PartStart:
		if g.held[ev.Index] = g.holds(ev.Part); g.held[ev.Index] || g.failed != nil {
			return
		}
	case *llm.PartDelta:
		if g.held[ev.Index] || g.failed != nil {
			return
		}
	case *llm.PartEnd:
		if g.failed != nil {
			return
		}
		if !g.held[ev.Index] {
			break
		}
		delete(g.held, ev.Index)
		part, err := g.part(ctx, ev.Part)
		if err != nil {
			g.failed = err
			g.stop()
			return
		}
		next(&llm.PartStart{Index: ev.Index, Part: part})
		next(&llm.PartEnd{Index: ev.Index, Part: part})
		return
	case *agent.ResponseRejected:
		if ev.Response != nil { // by a hook that sees responses before they were checked
			r := new(*ev.Response)
			r.Parts = g.passed(ctx, r.Parts)
			next(&agent.ResponseRejected{Step: ev.Step, Response: r, Reason: ev.Reason})
			return
		}
	}
	next(ev)
}

// passed returns the parts that may be seen.
func (g *textGuard) passed(ctx context.Context, parts []llm.ResponsePart) []llm.ResponsePart {
	var out []llm.ResponsePart
	for _, p := range parts {
		if p, err := g.part(ctx, p); err == nil {
			out = append(out, p)
		}
	}
	return out
}

// around checks what is left of a response if the run has ended while it was
// arriving, or because it has used up a limit. The agent adds it to the
// conversation without asking the hooks for requests.
func (g *textGuard) around(ctx context.Context, next func(context.Context) error) error {
	err := next(ctx)
	if r := lastResponse(agent.RunFrom(ctx)); g.open && r != nil && r != g.before {
		r.Parts = g.passed(ctx, r.Parts)
	}
	return err
}

// lastResponse returns the last message of the conversation if it is a response.
func lastResponse(run *agent.Run) *llm.Response {
	if h := run.Messages(); len(h) > 0 {
		r, _ := h[len(h)-1].(*llm.Response)
		return r
	}
	return nil
}
