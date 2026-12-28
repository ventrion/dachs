// Package limits keeps agents from going round in circles and from spending
// more than they should.
//
//	budget := &limits.Budgets{
//		Store: store,
//		List: []limits.Budget{
//			{Cost: 100, Per: limits.Day},
//			{Cost: 5, Per: limits.Day, Of: agentUser, Name: "user"},
//		},
//	}
//	a, err := agent.New[string](model,
//		agent.Limit(agent.Limits{Requests: 30, Cost: 1}),
//		limits.StopLoops(limits.Loops{}),
//		limits.Calls(limits.PerRun{Tools: map[string]int{"web_search": 5}}),
//		limits.WrapUp(limits.WrapUpConfig{}), // answer with what there is before the limit is hit
//		budget.Agent(),
//	)
//
// The limits themselves are part of package agent; see [agent.Limits].
package limits

import (
	"context"
	"crypto/sha256"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
)

// LoopKind is a way of going round in circles.
type LoopKind string

const (
	// SameResult is a call that was repeated although it always had the same result.
	SameResult LoopKind = "same_result"
	// SameCall is a call that was repeated, whatever its results.
	SameCall LoopKind = "same_call"
	// Alternating is two calls that were made in turn.
	Alternating LoopKind = "alternating"
	// SameText is a response that was given again.
	SameText LoopKind = "same_text"
	// Repetition is a passage that a single response repeats again and again.
	Repetition LoopKind = "repetition"
)

// Loop is what [StopLoops] has found.
type Loop struct {
	Kind LoopKind
	// Tools are the tools that were called.
	Tools []string
	// Count is how often it went round.
	Count int
	// Passage is the text that was repeated within a response.
	Passage string
}

// Message is what the model is told about the loop.
func (l Loop) Message() string {
	switch l.Kind {
	case SameResult:
		return fmt.Sprintf("Your last %d calls of %s had the same arguments and the same result. Another one will not change that. Try something else, or say what keeps you from going on.", l.Count, l.Tools[0])
	case SameCall:
		return fmt.Sprintf("You have made the same call of %s %d times. Try something else, or say what keeps you from going on.", l.Tools[0], l.Count)
	case Alternating:
		return fmt.Sprintf("You have made the same calls of %s and %s in turn, %d times. Try something else, or say what keeps you from going on.", l.Tools[0], l.Tools[1], l.Count)
	case SameText:
		return fmt.Sprintf("You have given the same answer %d times, and it was not accepted. Change it according to what you were told, or say what keeps you from it.", l.Count)
	}
	return "Your last response was stopped because it repeated the same passage over and over. Answer again without that."
}

// LoopError ends a run that is going round in circles.
type LoopError struct{ Loop Loop }

func (e *LoopError) Error() string {
	s := "the agent goes round in circles: " + strings.ReplaceAll(string(e.Loop.Kind), "_", " ")
	if len(e.Loop.Tools) > 0 {
		s += " of " + strings.Join(e.Loop.Tools, " and ")
	}
	return fmt.Sprintf("%s, %d times", s, e.Loop.Count)
}

// Loops configures [StopLoops]. A number that is zero has the default; a
// negative one turns the check off.
type Loops struct {
	// SameResult is how often in a row a call may have the same result. The
	// default is 3. Raise it for agents that wait for something by asking.
	SameResult int `json:"same_result,omitzero" description:"How often in a row a call may have the same result"`
	// SameCall is how often a call may be made within the window. The default is 5.
	SameCall int `json:"same_call,omitzero" description:"How often a call may be made within the window"`
	// Alternating is how often two calls may be made in turn. The default is 3.
	Alternating int `json:"alternating,omitzero" description:"How often two calls may be made in turn"`
	// SameText is how often in a row the same answer may be given. The default is 3.
	SameText int `json:"same_text,omitzero" description:"How often in a row the same answer may be given"`
	// Window is how many of the last calls are looked at. The default is 10.
	Window int `json:"window,omitzero" description:"How many of the last calls are looked at"`
	// Repeats is how often a response may repeat a passage of 20 to 2,000
	// characters before it is stopped. The default is 8, if the repetitions make
	// up at least 2,000 characters. It applies to text, thinking and arguments.
	Repeats int `json:"repeats,omitzero" description:"How often a response may repeat a passage"`
	// Found is called for every loop. By default, or if it returns nil, the
	// model is told; return the error it is given to end the run instead.
	Found func(ctx context.Context, l *LoopError) error `json:"-"`
}

// EndRun is a value for [Loops.Found] that ends the run at the first loop.
func EndRun(_ context.Context, l *LoopError) error { return l }

// StopLoops notices when a model repeats itself without getting anywhere, and
// tells it so. Only an exact repetition counts, which makes the check cheap and
// mistakes rare.
//
// To stop a response that repeats itself before it has reached its full length,
// responses are streamed.
func StopLoops(c Loops) agent.Option {
	for _, d := range []struct {
		field *int
		value int
	}{{&c.SameResult, 3}, {&c.SameCall, 5}, {&c.Alternating, 3}, {&c.SameText, 3}, {&c.Window, 10}, {&c.Repeats, 8}} {
		if *d.field == 0 {
			*d.field = d.value
		}
	}
	if c.Found == nil {
		c.Found = func(context.Context, *LoopError) error { return nil }
	}
	return func(s *agent.Setup) error {
		d := &loopDetector{Loops: c}
		hooks := agent.Hooks{Compose: d.compose}
		if c.Repeats > 0 {
			hooks.Request, hooks.Event = d.request, d.event
		}
		return s.Apply(agent.Use(hooks))
	}
}

type call struct{ tool, args, result string }

func (c call) same(o call) bool { return c.tool == o.tool && c.args == o.args }

type loopDetector struct {
	Loops
	calls   []call
	texts   []string
	watched map[int]*passages // by part
	stop    context.CancelCauseFunc
}

// compose looks at the last response together with the results of its calls.
func (d *loopDetector) compose(ctx context.Context, r *llm.Request) error {
	run := agent.RunFrom(ctx)
	h := run.Messages()
	if len(h) == 0 || run.Step() == 1 {
		return nil
	}
	resp, ok := h[len(h)-1].(*llm.Response)
	if !ok {
		return nil
	}
	results := map[string]string{}
	for _, p := range r.Parts {
		if p, ok := p.(*llm.ToolResultPart); ok {
			results[p.CallID] = fmt.Sprint(p.Outcome, p.Text)
			for _, f := range p.Files {
				results[p.CallID] += fmt.Sprintf(" %x", sha256.Sum256([]byte(f.URL+f.ID+string(f.Data))))
			}
		}
	}
	calls := resp.ToolCalls()
	for _, c := range calls {
		args := jsontext.Value(c.Args)
		if args.Canonicalize() != nil {
			args = jsontext.Value(c.Args)
		}
		d.calls = append(d.calls, call{c.Tool, string(args), results[c.CallID]})
	}
	if text := strings.ToLower(strings.Join(strings.Fields(resp.Text()), " ")); len(calls) == 0 && text != "" {
		d.texts = append(d.texts, text)
	} else {
		d.texts = nil
	}
	loop := d.find()
	if loop == nil {
		return nil
	}
	// It has to build up again before it is found another time.
	d.calls, d.texts = nil, nil
	if err := d.Found(ctx, &LoopError{*loop}); err != nil {
		return err
	}
	r.Parts = append(r.Parts, remark(ctx, "loops", loop.Message()))
	return nil
}

func remark(ctx context.Context, source, text string) *llm.ContextPart {
	return &llm.ContextPart{Source: source, Text: text, Authority: llm.OperatorAuthority, Time: agent.RunFrom(ctx).Runtime().Now()}
}

func (d *loopDetector) find() *Loop {
	if d.Window > 0 && len(d.calls) > d.Window {
		d.calls = slices.Delete(d.calls, 0, len(d.calls)-d.Window)
	}
	if n := len(d.calls); n > 0 {
		last := d.calls[n-1]
		same, unchanged, counting := 0, 0, true
		for _, c := range slices.Backward(d.calls) {
			if !c.same(last) {
				continue
			}
			same++
			if counting = counting && c.result == last.result; counting {
				unchanged++
			}
		}
		if d.SameResult > 0 && unchanged >= d.SameResult {
			return &Loop{Kind: SameResult, Tools: []string{last.tool}, Count: unchanged}
		}
		if d.Alternating > 0 && n >= 2 && !last.same(d.calls[n-2]) {
			length := 2
			for length < n && d.calls[n-1-length].same(d.calls[n+1-length]) {
				length++
			}
			if length/2 >= d.Alternating {
				return &Loop{Kind: Alternating, Tools: []string{d.calls[n-2].tool, last.tool}, Count: length / 2}
			}
		}
		if d.SameCall > 0 && same >= d.SameCall {
			return &Loop{Kind: SameCall, Tools: []string{last.tool}, Count: same}
		}
	}
	if n := len(d.texts); d.SameText > 0 && n >= d.SameText {
		last := d.texts[n-d.SameText:]
		if !slices.ContainsFunc(last, func(s string) bool { return s != last[0] }) {
			return &Loop{Kind: SameText, Count: d.SameText}
		}
	}
	return nil
}

// request stops a response that repeats itself and asks for another, once.
func (d *loopDetector) request(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
	for again := false; ; again = true {
		within, stop := context.WithCancelCause(ctx)
		d.watched, d.stop = map[int]*passages{}, stop
		resp, err := next(within, p)
		stop(nil)
		found, ok := errors.AsType[*LoopError](context.Cause(within))
		if !ok && err == nil {
			// It has not been streamed, or not as events of this run.
			found, ok = d.check(resp)
		}
		if !ok {
			return resp, err
		}
		if err := d.Found(ctx, found); err != nil {
			return nil, err
		}
		if again {
			return nil, found
		}
		run := agent.RunFrom(ctx)
		run.Emit(&agent.ResponseRejected{Step: run.Step(), Response: resp, Reason: found.Error()})
		run.Flush()
		p.Append(remark(ctx, "loops", found.Loop.Message()))
	}
}

func (d *loopDetector) event(_ context.Context, ev agent.Event, next func(agent.Event)) {
	next(ev)
	var w *passages
	switch ev := ev.(type) {
	case *llm.PartStart:
		w = &passages{}
		w.write(content(ev.Part))
		d.watched[ev.Index] = w
	case *llm.PartDelta:
		if w = d.watched[ev.Index]; w != nil {
			w.write(ev.Text + ev.Thinking + ev.Args)
		}
	}
	if w == nil || w.unchecked < 256 {
		return
	}
	if l := w.find(d.Repeats); l != nil {
		d.stop(&LoopError{*l})
	}
}

func (d *loopDetector) check(r *llm.Response) (*LoopError, bool) {
	for _, p := range r.Parts {
		w := &passages{}
		w.write(content(p))
		if l := w.find(d.Repeats); l != nil {
			return &LoopError{*l}, true
		}
	}
	return nil, false
}

func content(p llm.ResponsePart) string {
	switch p := p.(type) {
	case *llm.TextPart:
		return p.Text
	case *llm.ThinkingPart:
		return p.Text
	case *llm.ToolCallPart:
		return p.Args
	}
	return ""
}

const (
	shortest = 20   // Shorter passages are lines and other ornaments.
	longest  = 2000 // characters of a passage
	least    = 2000 // characters that the repetitions make up
	distinct = 8    // different bytes of a passage, so that rows of numbers do not count
)

// passages looks for repetitions at the end of a growing text.
type passages struct {
	tail      []byte
	unchecked int
}

func (w *passages) write(s string) {
	w.tail = append(w.tail, s...)
	w.unchecked += len(s)
}

func (w *passages) find(repeats int) *Loop {
	w.unchecked = 0
	keep := max(repeats*longest, least) + longest
	if len(w.tail) > 2*keep {
		w.tail = slices.Clone(w.tail[len(w.tail)-keep:])
	}
	n := len(w.tail)
	if n < least {
		return nil
	}
	for period := shortest; period <= longest && period*repeats <= n; period++ {
		if w.tail[n-1] != w.tail[n-1-period] {
			continue
		}
		run := period // how much of the end has this period
		for run < n && w.tail[n-1-run] == w.tail[n-1-run+period] {
			run++
		}
		if run < period*repeats || run < least {
			continue
		}
		passage := w.tail[n-period:]
		if ornament(passage) {
			return nil // A longer passage would consist of it.
		}
		return &Loop{Kind: Repetition, Count: run / period, Passage: strings.ToValidUTF8(string(passage), "")}
	}
	return nil
}

// ornament reports whether a passage uses few characters, or repeats something
// that is too short to count.
func ornament(p []byte) bool {
	used := map[byte]bool{}
	for _, c := range p {
		used[c] = true
	}
	if len(used) < distinct {
		return true
	}
	for period := 1; period < shortest && 2*period <= len(p); period++ {
		if slices.Equal(p[period:], p[:len(p)-period]) {
			return true
		}
	}
	return false
}
