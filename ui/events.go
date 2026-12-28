package ui

import (
	"errors"
	"iter"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
)

// End is the last event of a run.
type End struct {
	// Waiting are the calls the run waits for. The client has been told about
	// each of them.
	Waiting []agent.PendingCall
	// Err says why the run has failed. It is nil if it waits.
	Err error
	// Conversation is the conversation including this run.
	Conversation agent.Conversation
	Usage        llm.Usage // of this run
}

// EventKind implements [agent.Event].
func (*End) EventKind() string { return "end" }

// Events returns the events of a run in an order that a client can rely on, also
// if the run fails:
//
//   - every part of a response that has started ends;
//   - every tool call gets one [*agent.ToolFinished], unless it is in
//     [End.Waiting]. That includes calls of output tools, calls that were not
//     executed, and those that a failure has cut off, whose outcome is
//     [llm.Aborted]. Calls that were executed get [*agent.ToolStarted] before;
//   - the results of calls this turn has approved or denied arrive, although the
//     calls were part of an earlier run. Results the client has sent do not;
//   - the last event is an [*End].
//
// What [Options.Visibility] hides is left out. The agent.ResponseReceived,
// ResponseRejected, CallsPending, Nested and RequestStarted events are passed on
// as they are, so do not send them to a client without looking at them.
//
// Leaving the loop early cancels the run.
func (o *Options) Events[O any](t *Turn, s *agent.Stream[O]) iter.Seq[agent.Event] {
	return func(yield func(agent.Event) bool) {
		w := &walker{o: o, turn: t, run: s.Run(), yield: yield, outputs: map[string]bool{}, hidden: map[string]bool{}, sent: map[string]bool{}, open: map[int]*openPart{}, calls: map[string]*call{}}
		for _, m := range slices.Backward(t.Messages) {
			r, ok := m.(*llm.Request)
			if !ok {
				break
			}
			for _, p := range r.Parts {
				if r, ok := p.(*llm.ToolResultPart); ok {
					w.sent[r.CallID] = true
				}
			}
		}
		for ev := range s.Events() {
			if !w.event(ev) {
				return
			}
		}
		_, err := s.Result()
		w.end(err)
	}
}

type walker struct {
	o     *Options
	turn  *Turn
	run   *agent.Run
	yield func(agent.Event) bool

	outputs map[string]bool // names of output tools
	hidden  map[string]bool // IDs of private calls
	sent    map[string]bool // IDs of calls whose result the client has sent
	open    map[int]*openPart
	order   []string // IDs of calls without a result
	calls   map[string]*call
}

type openPart struct {
	part   llm.ResponsePart
	text   strings.Builder
	hidden bool
}

type call struct {
	part    *llm.ToolCallPart
	started bool
}

func (w *walker) visibility(tool, callID string) Visibility {
	if w.outputs[tool] {
		return Public
	}
	v := w.o.Sees(tool)
	if v == Public {
		return v
	}
	for _, t := range w.run.Tools() {
		if t.Name == tool && t.External {
			return Public
		}
	}
	if _, decided := w.turn.Answers[callID]; decided {
		return Redacted
	}
	return v
}

func (w *walker) event(ev agent.Event) bool {
	switch ev := ev.(type) {
	case *agent.OutputStarted:
		if ev.Tool != "" {
			w.outputs[ev.Tool] = true
		}
	case *llm.PartStart:
		p := &openPart{part: ev.Part}
		w.open[ev.Index] = p
		switch part := ev.Part.(type) {
		case *llm.TextPart:
			p.text.WriteString(part.Text)
		case *llm.ThinkingPart:
			p.text.WriteString(part.Text)
		case *llm.ToolCallPart:
			p.text.WriteString(part.Args)
			p.hidden = w.visibility(part.Tool, part.CallID) == Private
			w.hidden[part.CallID] = p.hidden
			w.order = append(w.order, part.CallID)
			w.calls[part.CallID] = &call{part: part}
		case *llm.NativeCallPart:
			p.text.WriteString(part.Args)
			p.hidden = w.visibility(part.Tool, part.CallID) == Private
		case *llm.NativeResultPart:
			p.hidden = w.visibility(part.Tool, part.CallID) == Private
			if !p.hidden {
				return w.yield(&llm.PartStart{Index: ev.Index, Part: w.redactNative(part)})
			}
		}
		if p.hidden {
			return true
		}
	case *llm.PartDelta:
		if p := w.open[ev.Index]; p != nil {
			p.text.WriteString(ev.Text + ev.Thinking + ev.Args)
			if p.hidden {
				return true
			}
		}
	case *llm.PartEnd:
		p := w.open[ev.Index]
		delete(w.open, ev.Index)
		if c, ok := ev.Part.(*llm.ToolCallPart); ok && w.calls[c.CallID] != nil {
			w.calls[c.CallID].part = c
		}
		if p != nil && p.hidden {
			return true
		}
		if r, ok := ev.Part.(*llm.NativeResultPart); ok {
			return w.yield(&llm.PartEnd{Index: ev.Index, Part: w.redactNative(r)})
		}
	case *agent.RequestStarted:
		if !w.settle(ev.Prompt.Messages) {
			return false
		}
	case *agent.ToolStarted:
		if !w.shown(ev.CallID, ev.Tool) {
			return true
		}
		if c := w.calls[ev.CallID]; c != nil {
			c.started = true
		}
	case *agent.ToolFinished:
		if !w.shown(ev.Result.CallID, ev.Result.Tool) {
			w.finished(ev.Result.CallID)
			return true
		}
		return w.finish(ev)
	case *agent.Nested:
		if inner := w.nested(ev); inner != nil && !w.yield(inner) {
			return false
		}
	}
	return w.yield(ev)
}

func (w *walker) redactNative(p *llm.NativeResultPart) *llm.NativeResultPart {
	if w.visibility(p.Tool, p.CallID) == Public {
		return p
	}
	return &llm.NativeResultPart{Tool: p.Tool, CallID: p.CallID, Outcome: p.Outcome, Result: RedactedText}
}

// shown reports whether the client knows of a call. It does not know those that
// tools make with [agent.Run.Call].
func (w *walker) shown(callID, tool string) bool {
	if w.hidden[callID] || w.sent[callID] && w.calls[callID] == nil || w.visibility(tool, callID) == Private {
		return false
	}
	if _, ok := w.turn.Answers[callID]; ok {
		return true
	}
	last := w.run.Messages().LastResponse()
	return last != nil && slices.ContainsFunc(last.ToolCalls(), func(c *llm.ToolCallPart) bool { return c.CallID == callID })
}

func (w *walker) finished(callID string) {
	delete(w.calls, callID)
	w.order = slices.DeleteFunc(w.order, func(id string) bool { return id == callID })
}

func (w *walker) finish(ev *agent.ToolFinished) bool {
	r := ev.Result
	w.finished(r.CallID)
	if w.visibility(r.Tool, r.CallID) == Redacted {
		ev = &agent.ToolFinished{Duration: ev.Duration, Result: &llm.ToolResultPart{Tool: r.Tool, CallID: r.CallID, Outcome: r.Outcome, Text: RedactedText, Time: r.Time}}
	}
	return w.yield(ev)
}

// nested returns the event of an agent behind a tool that belongs to a call the
// user has decided about, under the ID the user knows. For others it is nil.
func (w *walker) nested(ev *agent.Nested) agent.Event {
	path, inner := ev.CallID, ev.Event
	for {
		n, ok := inner.(*agent.Nested)
		if !ok {
			break
		}
		path, inner = path+"/"+n.CallID, n.Event
	}
	switch inner := inner.(type) {
	case *agent.ToolStarted:
		if id := path + "/" + inner.CallID; w.decided(id) {
			return &agent.ToolStarted{CallID: id, Tool: inner.Tool, Args: inner.Args}
		}
	case *agent.ToolFinished:
		if id := path + "/" + inner.Result.CallID; w.decided(id) {
			r := *inner.Result
			r.CallID = id
			if w.visibility(r.Tool, id) != Public {
				r.Text, r.Files, r.Meta = RedactedText, nil, nil
			}
			return &agent.ToolFinished{Result: &r, Duration: inner.Duration}
		}
	}
	return nil
}

func (w *walker) decided(id string) bool { _, ok := w.turn.Answers[id]; return ok }

// settle announces results that are part of the conversation although no event
// has told of them.
func (w *walker) settle(h llm.History) bool {
	if len(w.order) == 0 {
		return true
	}
	results := map[string]*llm.ToolResultPart{}
	for _, m := range slices.Backward(h) {
		r, ok := m.(*llm.Request)
		if !ok {
			break // not every provider's IDs are unique, so earlier results could be of other calls
		}
		for _, p := range r.Parts {
			if r, ok := p.(*llm.ToolResultPart); ok {
				results[r.CallID] = r
			}
		}
	}
	for _, id := range slices.Clone(w.order) {
		if r := results[id]; r != nil && !w.conclude(r) {
			return false
		}
	}
	return true
}

func (w *walker) conclude(r *llm.ToolResultPart) bool {
	c := w.calls[r.CallID]
	if w.hidden[r.CallID] {
		w.finished(r.CallID)
		return true
	}
	if r.Outcome == llm.Succeeded && !c.started && !w.yield(&agent.ToolStarted{CallID: r.CallID, Tool: r.Tool, Args: c.part.Args}) {
		return false
	}
	return w.finish(&agent.ToolFinished{Result: r})
}

func (w *walker) end(err error) {
	end := &End{Err: err, Conversation: w.run.Conversation(), Usage: w.run.Usage()}
	if _, ok := errors.AsType[*agent.Paused](err); ok {
		end.Err, end.Waiting = nil, Waiting(end.Conversation)
	}
	indexes := make([]int, 0, len(w.open))
	for i, p := range w.open {
		if !p.hidden {
			indexes = append(indexes, i)
		}
	}
	slices.Sort(indexes)
	for _, i := range indexes {
		part := w.open[i].complete()
		if c, ok := part.(*llm.ToolCallPart); ok {
			w.calls[c.CallID].part = c
		}
		if !w.yield(&llm.PartEnd{Index: i, Part: part}) {
			return
		}
	}
	if !w.settle(end.Conversation.Messages) {
		return
	}
	for _, p := range end.Waiting {
		if _, streamed := w.calls[p.CallID]; streamed && !w.hidden[p.CallID] || w.decided(p.CallID) || !strings.Contains(p.CallID, "/") && !streamed {
			w.finished(p.CallID)
			continue
		}
		w.finished(p.CallID)
		part := &llm.ToolCallPart{Tool: p.Tool, CallID: p.CallID, Args: string(p.Args)}
		if !w.yield(&llm.PartStart{Part: part}) || !w.yield(&llm.PartEnd{Part: part}) {
			return
		}
	}
	for _, p := range end.Waiting { // the call to an agent that waits is still being executed
		outer, _, _ := strings.Cut(p.CallID, "/")
		w.finished(outer)
	}
	for _, id := range slices.Clone(w.order) {
		if !w.conclude(&llm.ToolResultPart{Tool: w.calls[id].part.Tool, CallID: id, Outcome: llm.Aborted, Text: llm.AbortedText}) {
			return
		}
	}
	w.yield(end)
}

// complete returns the part with everything that has arrived.
func (p *openPart) complete() llm.ResponsePart {
	switch part := p.part.(type) {
	case *llm.TextPart:
		c := *part
		c.Text = p.text.String()
		return &c
	case *llm.ThinkingPart:
		c := *part
		c.Text = p.text.String()
		return &c
	case *llm.ToolCallPart:
		c := *part
		c.Args = p.text.String()
		return &c
	case *llm.NativeCallPart:
		c := *part
		c.Args = p.text.String()
		return &c
	}
	return p.part
}
