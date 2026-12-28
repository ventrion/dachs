package llm

import (
	"errors"
	"iter"
	"slices"
	"strings"
	"time"
)

// StreamEvent is a step in the arrival of a [Response]: [*PartStart],
// [*PartDelta], [*PartEnd] or [*Finished].
type StreamEvent interface {
	EventKind() string
	streamEvent()
}

// PartStart announces a new part. Part is what is known of it so far.
type PartStart struct {
	Index int
	Part  ResponsePart
}

// PartDelta extends the part at Index. Exactly one of the other fields is set.
type PartDelta struct {
	Index    int
	Text     string // more text of a [TextPart]
	Thinking string // more text of a [ThinkingPart]
	Args     string // more arguments of a [ToolCallPart] or [NativeCallPart]
}

// PartEnd delivers the finished part at Index.
type PartEnd struct {
	Index int
	Part  ResponsePart
}

// Finished ends a stream with the assembled response.
type Finished struct{ Response *Response }

func (*PartStart) EventKind() string { return "part_start" }
func (*PartDelta) EventKind() string { return "part_delta" }
func (*PartEnd) EventKind() string   { return "part_end" }
func (*Finished) EventKind() string  { return "finished" }

func (*PartStart) streamEvent() {}
func (*PartDelta) streamEvent() {}
func (*PartEnd) streamEvent()   {}
func (*Finished) streamEvent()  {}

// Collect reads a stream to its end and returns the response.
func Collect(stream iter.Seq2[StreamEvent, error]) (*Response, error) {
	for ev, err := range stream {
		if err != nil {
			return nil, err
		}
		if f, ok := ev.(*Finished); ok {
			return f.Response, nil
		}
	}
	return nil, errors.New("llm: stream ended without a response")
}

// Replay returns the stream events of a response that is already complete.
func Replay(r *Response) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		for i, p := range r.Parts {
			if !yield(&PartStart{i, p}, nil) || !yield(&PartEnd{i, p}, nil) {
				return
			}
		}
		yield(&Finished{r}, nil)
	}
}

// Assembler builds a response from the fragments a provider streams and emits
// the matching events. Providers create one inside their iterator:
//
//	return func(yield func(llm.StreamEvent, error) bool) {
//		a := llm.NewAssembler(yield)
//		for chunk := range chunks {
//			if !a.Text("0", chunk.Text) {
//				return
//			}
//		}
//		a.Response.Usage = usage
//		a.Finish()
//	}
//
// Fragments that belong together share a key, which can be any string the
// provider uses to tell parts apart. Methods report whether the consumer still
// wants events; when one returns false the iterator must return.
type Assembler struct {
	// Response collects the parts. Set its other fields before calling Finish.
	Response *Response
	// Tags, when set, are the markers around reasoning that arrives as text.
	Tags [2]string

	yield   func(StreamEvent, error) bool
	start   time.Time
	stopped bool
	open    []openPart
	tags    map[string]*tagSplitter
}

type openPart struct {
	key   string
	index int
	part  ResponsePart
	text  *grower
	ended bool
}

// grower appends to a string of a part. Adding many small pieces with += would
// copy all of it every time.
type grower struct{ b strings.Builder }

func (g *grower) add(s *string, delta string) {
	if g.b.Len() == 0 {
		g.b.WriteString(*s)
	}
	g.b.WriteString(delta)
	*s = g.b.String()
}

// NewAssembler returns an assembler that emits events to yield.
func NewAssembler(yield func(StreamEvent, error) bool) *Assembler {
	return &Assembler{Response: &Response{}, yield: yield, start: time.Now()}
}

func (a *Assembler) emit(ev StreamEvent) bool {
	if !a.stopped && !a.yield(ev, nil) {
		a.stopped = true
	}
	return !a.stopped
}

func (a *Assembler) find(key string) *openPart {
	for i := range a.open {
		if a.open[i].key == key {
			return &a.open[i]
		}
	}
	return nil
}

// begin adds part under key and announces it. Text and thinking that came
// before are complete once something else starts.
func (a *Assembler) begin(key string, part ResponsePart) *openPart {
	for i := range a.open {
		switch a.open[i].part.(type) {
		case *TextPart, *ThinkingPart:
			a.end(&a.open[i])
		}
	}
	a.open = append(a.open, openPart{key: key, index: len(a.Response.Parts), part: part, text: &grower{}})
	a.Response.Parts = append(a.Response.Parts, part)
	o := &a.open[len(a.open)-1]
	a.emit(&PartStart{o.index, clonePart(part)})
	return o
}

func (a *Assembler) end(o *openPart) {
	if !o.ended {
		o.ended = true
		a.emit(&PartEnd{o.index, o.part})
	}
}

func clonePart(p ResponsePart) ResponsePart {
	switch p := p.(type) {
	case *TextPart:
		return new(*p)
	case *ThinkingPart:
		return new(*p)
	case *ToolCallPart:
		return new(*p)
	case *NativeCallPart:
		return new(*p)
	case *NativeResultPart:
		return new(*p)
	}
	return p
}

// Text appends text to the text part with the given key.
func (a *Assembler) Text(key, delta string) bool {
	if a.Tags[0] == "" {
		return a.text(key, delta)
	}
	t := a.tags[key]
	if t == nil {
		if a.tags == nil {
			a.tags = map[string]*tagSplitter{}
		}
		t = &tagSplitter{open: a.Tags[0], close: a.Tags[1]}
		a.tags[key] = t
	}
	thinking, text := t.push(delta)
	if thinking != "" {
		a.Thinking(key+"/thinking", thinking)
	}
	return a.text(key, text)
}

func (a *Assembler) text(key, delta string) bool {
	if delta == "" {
		return !a.stopped
	}
	o := a.find(key)
	if o == nil {
		o = a.begin(key, &TextPart{})
	}
	p, ok := o.part.(*TextPart)
	if !ok || o.ended { // the provider resumed an earlier part
		o.key += "/ended"
		return a.text(key, delta)
	}
	o.text.add(&p.Text, delta)
	return a.emit(&PartDelta{Index: o.index, Text: delta})
}

// Thinking appends reasoning to the thinking part with the given key.
func (a *Assembler) Thinking(key, delta string) bool {
	if delta == "" {
		return !a.stopped
	}
	o := a.find(key)
	if o == nil {
		o = a.begin(key, &ThinkingPart{})
	}
	p, ok := o.part.(*ThinkingPart)
	if !ok || o.ended {
		o.key += "/ended"
		return a.Thinking(key, delta)
	}
	o.text.add(&p.Text, delta)
	return a.emit(&PartDelta{Index: o.index, Thinking: delta})
}

// ToolCall adds a fragment of a function call. Tool and callID are needed only
// the first time.
func (a *Assembler) ToolCall(key, tool, callID, args string) bool {
	o := a.find(key)
	if o == nil {
		o = a.begin(key, &ToolCallPart{Tool: tool, CallID: callID})
	}
	p := o.part.(*ToolCallPart)
	if p.Tool == "" {
		p.Tool = tool
	}
	if p.CallID == "" {
		p.CallID = callID
	}
	if args == "" {
		return !a.stopped
	}
	o.text.add(&p.Args, args)
	return a.emit(&PartDelta{Index: o.index, Args: args})
}

// NativeCall adds a fragment of a call to a tool the provider runs.
func (a *Assembler) NativeCall(key, tool, callID, args string) bool {
	o := a.find(key)
	if o == nil {
		o = a.begin(key, &NativeCallPart{Tool: tool, CallID: callID})
	}
	if args == "" {
		return !a.stopped
	}
	o.text.add(&o.part.(*NativeCallPart).Args, args)
	return a.emit(&PartDelta{Index: o.index, Args: args})
}

// Part adds a part that arrived in one piece.
func (a *Assembler) Part(key string, part ResponsePart) bool {
	a.end(a.begin(key, part))
	return !a.stopped
}

// Update lets the caller change the part with the given key in place, for
// example to add a signature or citations. If there is no such part, create
// makes one; with a nil create nothing happens.
func (a *Assembler) Update(key string, create func() ResponsePart, change func(ResponsePart)) bool {
	o := a.find(key)
	if o == nil {
		if create == nil {
			return !a.stopped
		}
		o = a.begin(key, create())
	}
	change(o.part)
	o.text = &grower{} // the text may be another now
	return !a.stopped
}

// End completes the part with the given key.
func (a *Assembler) End(key string) bool {
	if o := a.find(key); o != nil {
		a.end(o)
	}
	return !a.stopped
}

// Finish completes all parts and emits the response.
func (a *Assembler) Finish() {
	for key, t := range a.tags {
		thinking, text := t.flush()
		if thinking != "" {
			a.Thinking(key+"/thinking", thinking)
		}
		a.text(key, text)
	}
	for i := range a.open {
		a.end(&a.open[i])
	}
	if a.Response.Time.IsZero() {
		a.Response.Time = a.start
	}
	if a.Response.Duration == 0 {
		a.Response.Duration = time.Since(a.start)
	}
	a.emit(&Finished{a.Response})
}

// Fail ends the stream with an error.
func (a *Assembler) Fail(err error) {
	if !a.stopped {
		a.stopped = true
		a.yield(nil, err)
	}
}

// Stopped reports whether the consumer has stopped listening.
func (a *Assembler) Stopped() bool { return a.stopped }

// tagSplitter separates reasoning wrapped in tags from the text after it. It
// only recognises a tag at the very start, so that text that merely mentions
// the tag stays text.
type tagSplitter struct {
	open, close string
	buf         string
	state       int  // 0 before the tag, 1 inside, 2 after
	skip        bool // drop line breaks that directly follow a tag
}

func (t *tagSplitter) trim() {
	if t.skip {
		t.buf = strings.TrimLeft(t.buf, "\r\n")
		t.skip = t.buf == ""
	}
}

func (t *tagSplitter) push(delta string) (thinking, text string) {
	t.buf += delta
	t.trim()
	if t.state == 0 {
		trimmed := strings.TrimLeft(t.buf, " \t\r\n")
		switch {
		case strings.HasPrefix(trimmed, t.open):
			t.state, t.buf, t.skip = 1, trimmed[len(t.open):], true
			t.trim()
		case strings.HasPrefix(t.open, trimmed):
			return "", "" // may still become the tag
		default:
			t.state = 2
		}
	}
	if t.state == 1 {
		if before, after, ok := strings.Cut(t.buf, t.close); ok {
			t.state, t.buf, t.skip = 2, after, true
			t.trim()
			thinking = before
		} else {
			keep := partialSuffix(t.buf, t.close)
			thinking, t.buf = t.buf[:len(t.buf)-keep], t.buf[len(t.buf)-keep:]
			return thinking, ""
		}
	}
	text, t.buf = t.buf, ""
	return thinking, text
}

func (t *tagSplitter) flush() (thinking, text string) {
	rest := t.buf
	t.buf = ""
	if t.state == 1 {
		return rest, ""
	}
	return "", rest
}

// partialSuffix returns the length of the longest suffix of s that is a proper prefix of tag.
func partialSuffix(s, tag string) int {
	for n := min(len(s), len(tag)-1); n > 0; n-- {
		if strings.HasSuffix(s, tag[:n]) {
			return n
		}
	}
	return 0
}

// SplitThinking separates reasoning wrapped in tags from the text that follows it.
func SplitThinking(text string, tags [2]string) (thinking, rest string) {
	if tags[0] == "" {
		return "", text
	}
	t := &tagSplitter{open: tags[0], close: tags[1]}
	thinking, rest = t.push(text)
	a, b := t.flush()
	return thinking + a, rest + b
}

// Partial follows a stream and keeps the response as far as it has arrived,
// which is what remains of a stream that is interrupted.
type Partial struct {
	parts []ResponsePart
	texts []*grower
}

// Add applies an event.
func (p *Partial) Add(ev StreamEvent) {
	switch ev := ev.(type) {
	case *PartStart:
		for len(p.parts) <= ev.Index {
			p.parts, p.texts = append(p.parts, nil), append(p.texts, nil)
		}
		p.parts[ev.Index], p.texts[ev.Index] = clonePart(ev.Part), &grower{}
	case *PartDelta:
		if ev.Index >= len(p.parts) {
			return
		}
		text := p.texts[ev.Index]
		switch part := p.parts[ev.Index].(type) {
		case *TextPart:
			text.add(&part.Text, ev.Text)
		case *ThinkingPart:
			text.add(&part.Text, ev.Thinking)
		case *ToolCallPart:
			text.add(&part.Args, ev.Args)
		case *NativeCallPart:
			text.add(&part.Args, ev.Args)
		}
	case *PartEnd:
		if ev.Index < len(p.parts) {
			p.parts[ev.Index] = ev.Part
		}
	case *Finished:
		p.parts, p.texts = ev.Response.Parts, nil
		for range p.parts {
			p.texts = append(p.texts, &grower{})
		}
	}
}

// Response returns what has arrived, marked as interrupted. It returns nil if
// nothing has.
func (p *Partial) Response() *Response {
	parts := slices.DeleteFunc(slices.Clone(p.parts), func(p ResponsePart) bool { return p == nil })
	if len(parts) == 0 {
		return nil
	}
	return &Response{Parts: parts, State: Interrupted}
}
