package realtime

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
)

// Spoken takes the place of what a person has said if there is no transcript.
const Spoken = "(The person said something. There is no transcript.)"

// entry is a message at the end of the conversation that can still change. The
// session gives entries to the agent, in their order, once they are settled.
type entry struct {
	request  *llm.Request
	response *response

	// For what the person said: its ID, and until when to wait for the transcript.
	item  string
	until time.Time
}

// response is what the model says or does.
type response struct {
	conn     Conn
	message  *llm.Response
	index    map[string]int // of the parts, by item
	speeches []*speech
	calls    []*call
	hasty    bool // it began before what it answers was part of the conversation
	done     bool // the model has finished
	cut      bool // the person has not heard everything
	played   bool // for audio that does not pass through the session
	told     bool // the application knows how much was heard
}

type call struct {
	response  *response
	id        string // that the provider has given it
	part      *llm.ToolCallPart
	result    *llm.ToolResultPart
	cancel    context.CancelFunc // once it is running
	cancelled bool               // the model does not want the result
}

func (e *entry) waits() bool { return time.Now().Before(e.until) }

// messages returns copies of the messages of an entry, or nothing if there is
// nothing to remember. Calls without a result count as aborted if final is set.
func (e *entry) messages(final bool) []llm.Message {
	if e.response == nil {
		r := *e.request
		if e.item != "" {
			u := *r.Parts[0].(*llm.UserPart)
			if len(u.Content) == 0 || u.Content[0] == llm.Content(llm.Text("")) {
				u.Content = append([]llm.Content{llm.Text(Spoken)}, u.Content[min(1, len(u.Content)):]...)
			}
			r.Parts = []llm.RequestPart{&u}
		}
		return []llm.Message{&r}
	}
	m := *e.response.message
	m.Parts = nil
	for _, p := range e.response.message.Parts {
		switch q := p.(type) {
		case *llm.SpeechPart:
			if q.Transcript == "" && q.Audio == nil {
				continue // nothing of it was heard
			}
			c := *q
			p = &c
		case *llm.TextPart:
			if q.Text == "" {
				continue
			}
			c := *q
			p = &c
		}
		m.Parts = append(m.Parts, p)
	}
	if len(m.Parts) == 0 {
		return nil
	}
	results := &llm.Request{Time: time.Now()}
	for _, c := range e.response.calls {
		switch {
		case c.result != nil:
			results.Parts = append(results.Parts, c.result)
		case final:
			results.Parts = append(results.Parts, aborted(c.part))
		}
	}
	if len(results.Parts) == 0 {
		return []llm.Message{&m}
	}
	return []llm.Message{&m, results}
}

func aborted(c *llm.ToolCallPart) *llm.ToolResultPart {
	return &llm.ToolResultPart{Tool: c.Tool, CallID: c.CallID, Outcome: llm.Aborted, Text: llm.AbortedText, Time: time.Now()}
}

// conversation returns all messages up to now.
func (l *live) conversation() llm.History {
	h := l.run.Messages()
	for _, e := range l.entries {
		h = append(h, e.messages(false)...)
	}
	return h
}

// record gives the agent the entries that are settled, and the first n in any
// case. The last response is held back, because the run ends with it if nothing
// follows.
func (l *live) record(n int) {
	for i, e := range l.entries {
		all := i < n
		settled := e.response == nil && !e.waits()
		if r := e.response; r != nil {
			heard := l.heard(r) // once, because the audio is being played
			if r.done && !r.told && (all || heard) {
				l.tell(r)
			}
			settled = r.done && (r.cut || heard) && !slices.ContainsFunc(r.calls, func(c *call) bool { return c.result == nil }) &&
				(i < len(l.entries)-1 || len(r.calls) > 0)
		}
		if !all && !settled {
			// Later ones have to wait, but the application can be told.
			for _, e := range l.entries[i+1:] {
				if r := e.response; r != nil && r.done && !r.told && l.heard(r) {
					l.tell(r)
				}
			}
			l.entries = l.entries[i:]
			return
		}
		messages := e.messages(true)
		l.run.Record(messages...)
		if len(messages) > 0 && e.response != nil {
			l.emit(&agent.ResponseReceived{Step: l.run.Step(), Response: messages[0].(*llm.Response)})
		}
	}
	l.entries = nil
}

func (l *live) tell(r *response) {
	r.told = true
	var texts []string
	for _, p := range r.message.Parts {
		text := ""
		switch p := p.(type) {
		case *llm.SpeechPart:
			text = p.Transcript
		case *llm.TextPart:
			text = p.Text
		}
		if text = strings.TrimSpace(text); text != "" {
			texts = append(texts, text)
		}
	}
	if len(texts) > 0 || r.cut {
		l.emit(&Said{Text: strings.Join(texts, " "), Interrupted: r.cut})
	}
}

// heard reports whether the model has finished and everything has been heard.
func (l *live) heard(r *response) bool {
	if !r.done {
		return false
	}
	if l.remote() && !r.played && l.entries[len(l.entries)-1].response == r && len(r.speeches) > 0 {
		return false // the provider still plays it, as far as the session knows
	}
	return !slices.ContainsFunc(r.speeches, func(s *speech) bool {
		heard, total := l.play.heard(s)
		return heard < total
	})
}

// remote reports whether the audio does not pass through the session.
func (l *live) remote() bool {
	if l.conn == nil {
		return false
	}
	_, _, ok := l.conn.Formats()
	return !ok
}

// cut reduces a response to what has been heard of it.
func (l *live) cut(r *response) []Cut {
	var cuts []Cut
	r.cut = true
	r.message.State = llm.Interrupted
	for _, s := range r.speeches {
		heard, total := l.play.heard(s)
		if _, _, here := r.conn.Formats(); total == 0 && here && l.play.read() {
			s.part.Transcript = "" // the words have come before the audio
			continue
		}
		if heard == total && r.done || total == 0 {
			continue // or it is only known what the provider will say about it
		}
		at := l.opts.Format.Duration(heard)
		s.part.InterruptedAt = at
		s.part.Transcript = cutText(s.part.Transcript, heard, total)
		s.kept = s.kept[:min(heard, len(s.kept))]
		if s.part.Audio != nil {
			s.part.Audio = wav(l.opts.Format, s.kept)
		}
		cuts = append(cuts, Cut{Item: s.item, Heard: at})
	}
	l.tell(r)
	return cuts
}

// cutText returns the words that fit into the part of the audio that was heard.
// Providers do not say when each word is spoken, so this is an estimate.
func cutText(text string, heard, total int) string {
	runes := utf8.RuneCountInString(text)
	keep := int(int64(runes) * int64(heard) / int64(max(1, total)))
	if keep >= runes {
		return text
	}
	end := 0
	for i, r := range text {
		if unicode.IsSpace(r) {
			end = i
		}
		if keep--; keep < 0 {
			break
		}
	}
	return text[:end]
}

// truncated applies what the provider says about audio it has played itself.
func (l *live) truncated(s *Signal) {
	for _, e := range l.entries {
		if e.response == nil {
			continue
		}
		for _, p := range e.response.speeches {
			if p.item == s.Item && p.part.InterruptedAt == 0 {
				p.part.InterruptedAt = s.Offset
				if s.Offset == 0 {
					p.part.Transcript = ""
				}
				e.response.message.State, e.response.cut = llm.Interrupted, true
			}
		}
	}
}

// turn adds what the person has said.
func (l *live) turn(s *Signal) {
	l.turning = false
	now := time.Now()
	part := &llm.UserPart{Time: now}
	e := &entry{item: s.Item, request: &llm.Request{Parts: []llm.RequestPart{part}, Time: now}}
	if !l.opts.NoTranscript {
		e.until = now.Add(transcriptWait)
	}
	if l.opts.KeepAudio {
		part.Content = []llm.Content{llm.Text("")}
		if audio := l.mic.take(l.speechAt, l.speechEnd); len(audio) > 0 {
			part.Content = append(part.Content, wav(l.opts.Format, audio))
		}
		l.speechAt, l.speechEnd = 0, 0
	}
	if r := l.current; r != nil && r.hasty { // it answers this turn
		r.hasty = false
		i := slices.IndexFunc(l.entries, func(e *entry) bool { return e.response == r })
		l.entries = slices.Insert(l.entries, i, e)
	} else {
		l.entries = append(l.entries, e)
		if s.Responds {
			l.asked, l.owed = true, time.Time{}
		}
	}
	if early := l.early; early != nil && early.Item == s.Item {
		l.early = nil
		l.understood(early)
	}
}

func (l *live) transcript(s *Signal) {
	if s.Err != nil {
		l.trouble(s.Err)
	}
	l.emit(&Heard{Text: strings.TrimSpace(s.Text), Final: s.Final})
	l.understood(s)
	if s.Response == nil {
		return
	}
	// The tokens of the model that writes the transcripts have another price.
	u := s.Response.Usage
	l.price(s.Response)
	kept := llm.Usage{Cost: s.Response.Usage.Cost, Details: map[string]int{}}
	for name, n := range map[string]int{"tokens": u.TotalTokens(), "audio_tokens": u.InputAudioTokens, "seconds": u.Details["audio_seconds"]} {
		if n > 0 {
			kept.Details["transcription_"+name] = n
		}
	}
	if err := l.run.Spend(kept); err != nil {
		l.failure = err
	}
}

// understood puts a transcript into the history.
func (l *live) understood(s *Signal) {
	text := strings.TrimSpace(s.Text)
	i := slices.IndexFunc(l.entries, func(e *entry) bool { return e.item == s.Item && e.item != "" })
	if i < 0 {
		l.early = s // or it is too late for the history
		return
	}
	e := l.entries[i]
	if s.Final {
		e.until = time.Time{}
		if text == "" && s.Err == nil { // it was only a noise
			l.entries = slices.Delete(l.entries, i, i+1)
			return
		}
	}
	part := e.request.Parts[0].(*llm.UserPart)
	content := []llm.Content{llm.Text(text)}
	if len(part.Content) > 1 {
		content = append(content, part.Content[1:]...)
	}
	part.Content = content
}

// respond begins a response.
func (l *live) respond(s *Signal) {
	if l.current != nil { // its end got lost
		l.current.message.State = llm.Interrupted
		l.end(l.current)
	}
	l.asked, l.owed = false, time.Time{}
	l.current = &response{conn: l.conn, hasty: l.turning, message: &llm.Response{Time: time.Now(), Model: l.model.Info().Name, Provider: l.model.Info().Provider}, index: map[string]int{}}
	l.entries = append(l.entries, &entry{response: l.current})
}

// piece adds to the current response.
func (l *live) piece(r *response, s *Signal) {
	m := r.message
	if s.Kind == Part {
		i, part := len(m.Parts), s.Part
		if c, ok := part.(*llm.ToolCallPart); ok {
			id := c.CallID
			c = l.unique(c)
			part = c
			r.calls = append(r.calls, &call{response: r, id: id, part: c})
		}
		m.Parts = append(m.Parts, part)
		l.emit(&llm.PartStart{Index: i, Part: part})
		l.emit(&llm.PartEnd{Index: i, Part: part})
		return
	}
	if r.cut {
		return // the provider had not noticed yet
	}
	key := s.Item
	if s.Kind == Text {
		key = "text " + key
	}
	i, ok := r.index[key]
	if !ok {
		i = len(m.Parts)
		r.index[key] = i
		// The parts do not say what the provider calls them, because these names
		// mean nothing outside of this connection, not even to its other APIs.
		var part, begin llm.ResponsePart = &llm.TextPart{}, &llm.TextPart{}
		if s.Kind != Text {
			p := &llm.SpeechPart{}
			r.speeches = append(r.speeches, &speech{item: s.Item, part: p})
			part, begin = p, &llm.SpeechPart{}
		}
		m.Parts = append(m.Parts, part)
		l.emit(&llm.PartStart{Index: i, Part: begin})
	}
	switch p := m.Parts[i].(type) {
	case *llm.TextPart:
		p.Text += s.Text
	case *llm.SpeechPart:
		p.Transcript += s.Text
		if s.Kind == Speech {
			audio := s.Audio
			if l.voice != nil {
				audio = l.voice.convert(audio)
			}
			l.speak(r.speeches[slices.IndexFunc(r.speeches, func(s *speech) bool { return s.part == p })], audio)
		}
	}
	if s.Text != "" {
		l.emit(&llm.PartDelta{Index: i, Text: s.Text})
	}
}

// unique returns the call, or a copy with another ID if one in the conversation
// has it already. Not all providers take care of that, but results and decisions
// belong to one call only.
func (l *live) unique(c *llm.ToolCallPart) *llm.ToolCallPart {
	id := c.CallID
	for n := 2; id == "" || l.used[id]; n++ {
		id = fmt.Sprintf("%s-%d", cmp.Or(c.CallID, "call"), n)
	}
	l.used[id] = true
	if id == c.CallID {
		return c
	}
	if l.names == nil {
		l.names = map[string]string{}
	}
	l.names[id] = c.CallID
	c = new(*c)
	c.CallID = id
	return c
}

// speak hands audio in the format of the session to the player.
func (l *live) speak(s *speech, audio []byte) {
	if l.opts.KeepAudio {
		s.kept = append(s.kept, audio...)
	}
	if dropped := l.play.add(s, audio); dropped > 0 {
		l.emit(&Dropped{Audio: dropped})
	}
}

// end closes the current response.
func (l *live) end(r *response) {
	if l.voice != nil {
		rest := l.voice.finish() // nothing of it must get into the next response
		if len(r.speeches) > 0 && !r.cut {
			l.speak(r.speeches[len(r.speeches)-1], rest)
		}
	}
	r.done, l.current = true, nil
	for i, p := range r.message.Parts {
		switch p := p.(type) {
		case *llm.TextPart:
			c := *p
			l.emit(&llm.PartEnd{Index: i, Part: &c})
		case *llm.SpeechPart:
			c := *p
			l.emit(&llm.PartEnd{Index: i, Part: &c})
		}
	}
	for _, s := range r.speeches {
		if len(s.kept) > 0 {
			s.part.Audio = wav(l.opts.Format, s.kept)
		}
	}
}

// responded completes a response and starts its tool calls.
func (l *live) responded(ctx context.Context, s *Signal) {
	r, m := l.current, l.current.message
	if from := s.Response; from != nil {
		parts, state := m.Parts, m.State
		*m = *from
		m.Parts = parts
		m.Time, m.State = time.Now(), cmp.Or(state, from.State)
		if m.Model == "" {
			m.Model = l.model.Info().Name
		}
		m.Provider = l.model.Info().Provider
	}
	l.end(r)
	l.price(m)
	if err := l.run.Spend(m.Usage); err != nil {
		l.failure = err
		return
	}
	if s.Err != nil {
		// The next one can succeed, unless it is a matter of the account.
		if hopeless(s.Err) && !errors.Is(s.Err, llm.ErrInvalidRequest) {
			l.failure = s.Err
			return
		}
		l.trouble(s.Err)
	}
	l.begin(ctx, r)
}

// breakOff ends the current response, of which the rest will not come because
// the connection has ended. remote says that it goes on without the session.
func (l *live) breakOff(ctx context.Context, r *response, remote bool) {
	r.message.State = llm.Interrupted
	if len(r.calls) == 0 && !r.cut && !remote {
		// The person still waits for an answer, or for the rest of it.
		if l.play.withdraw(r.speeches) && !slices.ContainsFunc(r.message.Parts, func(p llm.ResponsePart) bool { _, ok := p.(*llm.TextPart); return ok }) {
			l.cut(r) // and the model must not believe that it has said something
		}
		l.asked = true
	}
	l.end(r)
	l.begin(ctx, r)
}

// begin starts the tool calls of a response.
func (l *live) begin(ctx context.Context, r *response) {
	for _, c := range r.calls {
		if slices.ContainsFunc(l.prompt.Tools, func(t llm.ToolSpec) bool { return t.Output && t.Name == c.part.Tool }) {
			// The agent deals with a response that has the output, including
			// the other calls in it.
			i := slices.IndexFunc(l.entries, func(e *entry) bool { return e.response == r })
			l.output = l.entries[i]
			return
		}
	}
	l.queue = append(l.queue, r.calls...)
	l.launch(ctx)
}

// price puts a price on a response. If there is none, the application is told
// once, because limits on the cost do not work then.
func (l *live) price(r *llm.Response) {
	if l.opts.Prices == nil || r.Usage.Cost != 0 {
		return
	}
	if c, err := l.opts.Prices.Of(r); err == nil {
		r.Usage.Cost = c.Total
	} else if !l.unpriced {
		l.unpriced = true
		l.trouble(err)
	}
}

// hopeless reports whether an error will come again.
func hopeless(err error) bool {
	for _, kind := range []error{llm.ErrAuth, llm.ErrNotFound, llm.ErrInvalidRequest, llm.ErrUnsupported, llm.ErrQuota, llm.ErrContextTooLong} {
		if errors.Is(err, kind) {
			return true
		}
	}
	return false
}

// unusable reports whether the error of a [Conn] is about what it was given. If
// it is about the connection, Receive will say so, and the session restores it.
func unusable(err error) bool {
	return errors.Is(err, llm.ErrUnsupported) || errors.Is(err, llm.ErrInvalidRequest)
}

// replaced reports whether something has been added, though not exactly what
// was meant.
func replaced(err error) bool { _, ok := errors.AsType[*replacedError](err); return ok }

// unreadable is what the model gets in place of a file that it cannot take.
func unreadable(f *llm.File) string {
	return "(There is a file here that you cannot read: " + cmp.Or(f.Name, f.MediaType, "of an unknown type") + ".)"
}

// legible returns a result as the model can take it. read returns a file as it is
// needed, or an error; then there is a note instead. The error is about the last
// file for which that was so.
func legible(r *llm.ToolResultPart, read func(*llm.File) (*llm.File, error)) (*llm.ToolResultPart, error) {
	if len(r.Files) == 0 {
		return r, nil
	}
	r = new(*r)
	files := r.Files
	r.Files = nil
	var failed error
	for _, f := range files {
		if g, err := read(f); err == nil {
			r.Files = append(r.Files, g)
		} else {
			r.Text, failed = strings.TrimPrefix(r.Text+"\n"+unreadable(f), "\n"), err
		}
	}
	return r, failed
}

func llmUnsupported(format string, args ...any) error { return llm.Unsupportedf(format, args...) }
