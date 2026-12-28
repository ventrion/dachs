package realtime

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/url"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

type object = map[string]any

// dialect says how a service uses the protocol of OpenAI's Realtime API.
type dialect struct {
	// session returns the fields of the session that follow from the prompt,
	// if update is set only those that can be changed later.
	session func(p *llm.Prompt, update bool) (object, error)
	model   string
	// transcriber is the model for transcripts, for their price.
	transcriber string
	hears       Format
	speaks      Format
	remote      bool // the audio does not pass by here
	images      bool
	recordings  bool // as messages
	system      bool // messages from the application's author
	// forgets is set if the model does not get the result of a call any more
	// once it has responded to something else.
	forgets bool
	// truncates is set if the model can be told how much of an item was heard.
	truncates bool
	// commitAsks is set if the model responds to every turn that ends, without
	// being asked, and must not hear anything while it responds.
	commitAsks bool
	// clean, if it is set, removes from a transcript what is not spoken. The
	// text may not be complete yet.
	clean func(text string, complete bool) string
	// idle is set if the connection has to be kept open with empty audio.
	idle bool
	// life is how long the provider lets a connection last.
	life time.Duration
}

// wire is a connection to a service that uses that protocol.
type wire struct {
	*socket
	dialect
	turns Turns
	born  time.Time

	// The rest up to mu belongs to the goroutine that receives.
	ready   []*Signal
	backlog [][]byte                   // received while the session was set up
	texts   map[string]*transcriptText // of the model
	heard   map[string]string          // the transcripts of the person that are not complete
	ignored map[string]bool            // turns in which nobody spoke
	calls   map[string]bool            // that have been passed on
	told    bool                       // that it is expiring
	billed  int                        // seconds

	mu       sync.Mutex
	busy     bool // the model is responding
	asked    bool // it has been asked to respond, but has not begun
	again    bool // it has to be asked again after that
	adding   bool // but not at the moment, because more is on its way
	unseen   int  // items it may not have seen when it began to respond
	missed   int  // of these, when the present response began
	tries    int
	skip     bool                     // the person has interrupted the present response
	stop     bool                     // or the one that has been asked for
	speaking bool                     // the person is, and the provider stops the model by itself
	yielded  int                      // how many times it has, without a call of Interrupt since
	items    map[string]time.Duration // the audio of each item
	turn     time.Duration            // of audio since the last commit
	voiced   bool                     // it has speech
	unsure   bool                     // whether the turn that was committed last has
	last     time.Time                // when audio was sent

	// The calls of this connection, which are true once the model has responded
	// to something else, and whether there is something else.
	open        map[string]bool
	interjected bool

	// Audio that waits for the end of the response, and how much of it is a
	// complete turn.
	held      []byte
	committed int
}

// transcriptText collects the pieces of a text.
type transcriptText struct {
	raw  string
	sent int // bytes of the cleaned text
}

func connectWire(ctx context.Context, client *httpx.Client, target string, query url.Values, c *Config, d dialect) (*wire, error) {
	ctx, cancel := context.WithTimeout(ctx, setupTimeout)
	defer cancel()
	session, err := d.session(c.Prompt, false)
	if err != nil {
		return nil, err
	}
	history, err := d.seeds(c.Prompt, c.Restores)
	if d.remote && c.Lost != nil { // the call knows the rest
		history, err = d.requestItems(c.Unsent, false, true)
	}
	if err != nil {
		return nil, err
	}
	s, err := dial(ctx, client, target, query, c.Prompt.Settings.Headers, d.model)
	if err != nil {
		return nil, err
	}
	w := &wire{socket: s, dialect: d, turns: c.Turns, born: time.Now(), last: time.Now(),
		texts: map[string]*transcriptText{}, heard: map[string]string{}, ignored: map[string]bool{}, calls: map[string]bool{}, items: map[string]time.Duration{}, open: map[string]bool{}}
	if err := w.setup(ctx, session, history); err != nil {
		s.Close()
		return nil, err
	}
	s.keepAlive(w.beat)
	return w, nil
}

func (w *wire) setup(ctx context.Context, session object, history []object) error {
	if !w.remote {
		if err := w.expect(ctx, "session.created"); err != nil {
			return err
		}
	}
	if err := w.send(ctx, object{"type": "session.update", "session": session}); err != nil {
		return err
	}
	if err := w.expect(ctx, "session.updated"); err != nil {
		return err
	}
	// The provider confirms every item. It must not have to wait until somebody
	// reads that before it can take the next one.
	sent := make(chan struct{})
	var wg sync.WaitGroup
	wg.Go(func() {
		for {
			select {
			case data := <-w.incoming:
				w.backlog = append(w.backlog, data)
			case <-sent:
				return
			}
		}
	})
	defer wg.Wait()
	defer close(sent)
	for _, item := range history {
		if err := w.item(ctx, item); err != nil {
			return err
		}
	}
	return nil
}

func (w *wire) expect(ctx context.Context, kind string) error {
	for {
		data, err := w.receive(ctx)
		if err != nil {
			if ctx.Err() != nil {
				err = &llm.APIError{Provider: w.client.Provider, Model: w.name, Kind: llm.ErrTimeout, Message: "no answer while setting up the session"}
			}
			return w.refused(err)
		}
		var ev wireEvent
		jsonx.Unmarshal(data, &ev) // a strange event is dealt with later
		switch ev.Type {
		case kind:
			return nil
		case "error":
			return w.failure(ev.Error)
		}
		w.backlog = append(w.backlog, data)
	}
}

func (w *wire) beat(ctx context.Context) {
	w.mu.Lock()
	quiet := w.idle && time.Since(w.last) >= pingEvery
	w.mu.Unlock()
	if quiet {
		w.send(ctx, object{"type": "input_audio_buffer.append", "audio": ""})
	}
}

func (w *wire) Formats() (hears, speaks Format, ok bool) { return w.hears, w.speaks, !w.remote }

func (w *wire) Audio(ctx context.Context, audio []byte) error {
	w.mu.Lock()
	w.turn += w.hears.Duration(len(audio))
	w.last = time.Now()
	hold := w.commitAsks && w.turns.Manual && (w.busy || w.asked)
	if hold {
		w.held = append(w.held, audio...)
	}
	w.mu.Unlock()
	if hold {
		return nil
	}
	return w.append(ctx, audio)
}

func (w *wire) append(ctx context.Context, audio []byte) error {
	return w.send(ctx, object{"type": "input_audio_buffer.append", "audio": base64.StdEncoding.EncodeToString(audio)})
}

func (w *wire) Commit(ctx context.Context) error {
	w.mu.Lock()
	turn := w.turn
	w.turn = 0
	hold := w.commitAsks && len(w.held) > 0
	if hold {
		w.committed = len(w.held)
	}
	w.mu.Unlock()
	switch {
	case turn < 100*time.Millisecond && !w.remote:
		return fmt.Errorf("%s: %w: there is no speech to respond to", w.client.Provider, llm.ErrInvalidRequest)
	case hold:
		return nil
	}
	return w.commit(ctx)
}

func (w *wire) commit(ctx context.Context) error {
	if err := w.send(ctx, object{"type": "input_audio_buffer.commit"}); err != nil {
		return err
	}
	if !w.commitAsks {
		return w.ask(ctx)
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.voiced {
		w.voiced, w.asked = false, true
		return nil
	}
	// The model does not answer silence, but it can also be that the news of the
	// speech is still on its way.
	w.unsure = true
	time.AfterFunc(unsureFor, func() {
		w.mu.Lock()
		silent := w.unsure
		w.unsure = false
		w.mu.Unlock()
		if silent {
			w.ask(w.ctx)
		}
	})
	return nil
}

func (w *wire) Add(ctx context.Context, parts []llm.RequestPart, respond bool) error {
	parts, unreadable := w.adapt(parts)
	items, err := w.requestItems(parts, false, false)
	if err != nil {
		return err
	}
	// The present response may already take in some of this.
	w.mu.Lock()
	later := respond && (w.busy || w.asked)
	w.again, w.adding = w.again || later, true
	w.mu.Unlock()
	for _, item := range items {
		if err = w.item(ctx, item); err != nil {
			break
		}
	}
	w.mu.Lock()
	w.adding = false
	w.mu.Unlock()
	switch {
	case err != nil:
		return err
	case respond && !later:
		err = w.ask(ctx)
	default:
		err = w.next(ctx)
	}
	if err != nil {
		return err
	}
	return unreadable
}

// adapt returns the parts with results in the form in which the model gets them,
// and a replacedError if that is without some of their files.
func (w *wire) adapt(parts []llm.RequestPart) (_ []llm.RequestPart, unreadable error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	parts = slices.Clone(parts)
	for i, p := range parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			p, err := legible(p, w.readable)
			if err != nil {
				unreadable = &replacedError{err}
			}
			parts[i] = p
			late, ours := w.open[p.CallID]
			switch {
			case late && w.forgets:
				parts[i] = resultText(p)
			case !ours: // the call came through another connection, and is in the history of this one
				p = new(*p)
				p.CallID = shortID(p.CallID)
				parts[i] = p
			}
		case *llm.UserPart:
			w.interjected = true
		}
	}
	return parts, unreadable
}

// resultText is the message that takes the place of a result which the model
// cannot be given as such.
func resultText(r *llm.ToolResultPart) *llm.UserPart {
	u := &llm.UserPart{Content: []llm.Content{llm.Text("The tool " + r.Tool + " that you called has returned:\n" + r.Text)}, Time: r.Time}
	for _, f := range r.Files {
		u.Content = append(u.Content, f)
	}
	return u
}

func (w *wire) item(ctx context.Context, item object) error {
	w.mu.Lock()
	w.unseen++
	w.mu.Unlock()
	return w.send(ctx, object{"type": "conversation.item.create", "item": item})
}

func (w *wire) Show(ctx context.Context, image *llm.File) error {
	return w.Add(ctx, []llm.RequestPart{&llm.UserPart{Content: []llm.Content{image}}}, false)
}

// ask has the model respond. It can only do one thing at a time, so it is asked
// after the present response if there is one.
func (w *wire) ask(ctx context.Context) error {
	w.mu.Lock()
	if w.busy || w.asked {
		w.again = true
		w.mu.Unlock()
		return nil
	}
	w.asked = true
	w.mu.Unlock()
	return w.send(ctx, object{"type": "response.create"})
}

func (w *wire) Interrupt(ctx context.Context, heard []Cut) error {
	w.mu.Lock()
	cancel := false
	if w.yielded > 0 {
		w.yielded-- // there may be another response by now, which goes on
	} else {
		cancel = w.busy && !w.skip
		w.skip, w.stop, w.again = w.busy, w.asked, false
	}
	var cuts []Cut
	for _, c := range heard {
		if d, ok := w.items[c.Item]; ok && w.truncates && !w.remote {
			cuts = append(cuts, Cut{c.Item, min(c.Heard, d)})
			delete(w.items, c.Item) // once is enough
		}
	}
	w.mu.Unlock()
	if cancel {
		if err := w.send(ctx, object{"type": "response.cancel"}); err != nil {
			return err
		}
	}
	if w.remote {
		// The provider knows itself how much it has played.
		return w.send(ctx, object{"type": "output_audio_buffer.clear"})
	}
	for _, c := range cuts {
		if err := w.send(ctx, object{"type": "conversation.item.truncate", "item_id": c.Item, "content_index": 0, "audio_end_ms": c.Heard.Milliseconds()}); err != nil {
			return err
		}
	}
	return nil
}

func (w *wire) Update(ctx context.Context, p *llm.Prompt) error {
	session, err := w.session(p, true)
	if err != nil {
		return err
	}
	return w.send(ctx, object{"type": "session.update", "session": session})
}

// Events

type wireEvent struct {
	Type       string         `json:"type"`
	ItemID     string         `json:"item_id"`
	CallID     string         `json:"call_id"`
	Name       string         `json:"name"`
	Arguments  string         `json:"arguments"`
	Delta      string         `json:"delta"`
	Text       string         `json:"text"`
	Transcript string         `json:"transcript"`
	Status     string         `json:"status"`
	Start      float64        `json:"audio_start_ms"`
	End        float64        `json:"audio_end_ms"`
	Item       wireItem       `json:"item"`
	Response   wireResponse   `json:"response"`
	Usage      *wireUsage     `json:"usage"`
	Error      jsontext.Value `json:"error"`
	Message    string         `json:"message"`
}

type wireItem struct {
	ID        string `json:"id"`
	Type      string `json:"type"`
	Status    string `json:"status"`
	Role      string `json:"role"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	Content   []struct {
		Type string `json:"type"`
	} `json:"content"`
}

type wireResponse struct {
	ID      string         `json:"id"`
	Status  string         `json:"status"`
	Details jsontext.Value `json:"status_details"`
	Output  []wireItem     `json:"output"`
	Usage   *wireUsage     `json:"usage"`
}

type wireUsage struct {
	Input        int     `json:"input_tokens"`
	Output       int     `json:"output_tokens"`
	Seconds      float64 `json:"seconds"`
	Billable     int     `json:"billable_audio_seconds"` // since the conversation began
	InputDetails struct {
		Cached        int `json:"cached_tokens"`
		Audio         int `json:"audio_tokens"`
		Image         int `json:"image_tokens"`
		CachedDetails struct {
			Audio int `json:"audio_tokens"`
			Image int `json:"image_tokens"`
		} `json:"cached_tokens_details"`
	} `json:"input_token_details"`
	OutputDetails struct {
		Audio     int `json:"audio_tokens"`
		Reasoning int `json:"reasoning_tokens"`
	} `json:"output_token_details"`
}

func (w *wire) Receive(ctx context.Context) (*Signal, error) {
	for {
		if len(w.ready) > 0 {
			s := w.ready[0]
			w.ready = w.ready[1:]
			return s, nil
		}
		var data []byte
		if len(w.backlog) > 0 {
			data, w.backlog = w.backlog[0], w.backlog[1:]
		} else {
			until, cancel := ctx, context.CancelFunc(func() {})
			if w.life > 0 && !w.told {
				until, cancel = context.WithDeadline(ctx, w.born.Add(w.life-renewBefore))
			}
			var err error
			data, err = w.receive(until)
			cancel()
			if err != nil {
				if errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil {
					w.told = true
					return &Signal{Kind: Expiring}, nil
				}
				if w.remote && closed(err) {
					err = io.EOF // the call has ended
				}
				return nil, err
			}
		}
		if err := w.event(ctx, data); err != nil {
			return nil, err
		}
	}
}

func (w *wire) signal(s ...*Signal) { w.ready = append(w.ready, s...) }

// event turns an event of the provider into signals. An error ends the connection.
func (w *wire) event(ctx context.Context, data []byte) error {
	var ev wireEvent
	if err := jsonx.Unmarshal(data, &ev); err != nil {
		w.signal(w.unreadable(data, err))
		var kind struct {
			Type string `json:"type"`
		}
		if jsonx.Unmarshal(data, &kind); kind.Type != "response.done" {
			return nil
		}
		ev = wireEvent{Type: kind.Type} // the next response must not wait for this one
	}
	w.mu.Lock()
	skip := w.skip
	w.mu.Unlock()
	switch ev.Type {
	case "input_audio_buffer.speech_started":
		w.mu.Lock()
		w.voiced = true
		if w.unsure {
			w.unsure, w.voiced, w.asked = false, false, true
		}
		if !w.turns.Uninterrupted && !w.turns.Manual {
			w.speaking, w.again = true, false
			w.skip, w.stop = w.busy, w.asked
			w.yielded++
		}
		w.mu.Unlock()
		if w.turns.Manual {
			return nil // some services say so all the same
		}
		w.signal(&Signal{Kind: SpeechBegins, Offset: milliseconds(ev.Start)})
	case "input_audio_buffer.speech_stopped":
		if w.turns.Manual {
			return nil
		}
		w.mu.Lock()
		w.speaking = false
		w.mu.Unlock()
		w.signal(&Signal{Kind: SpeechEnds, Offset: milliseconds(ev.End)})
	case "input_audio_buffer.timeout_triggered":
		w.ignored[ev.ItemID] = true
	case "input_audio_buffer.committed":
		w.mu.Lock()
		w.turn, w.interjected = 0, true
		w.mu.Unlock()
		if !w.ignored[ev.ItemID] {
			w.signal(&Signal{Kind: TurnTaken, Item: ev.ItemID, Responds: true})
		}
	case "conversation.item.added", "conversation.item.created":
		// What the person and the model say is announced like this, too.
		i := ev.Item
		spoken := len(i.Content) > 0 && i.Content[0].Type == "input_audio"
		if i.Type == "function_call_output" || (i.Role == "system" || i.Role == "user") && !spoken && !w.ignored[i.ID] {
			w.mu.Lock()
			w.unseen = max(0, w.unseen-1)
			w.mu.Unlock()
		}
	case "conversation.item.truncated":
		if w.remote {
			w.signal(&Signal{Kind: Truncated, Item: ev.ItemID, Offset: milliseconds(ev.End)})
		}
	case "output_audio_buffer.stopped", "output_audio_buffer.cleared":
		w.signal(&Signal{Kind: Played})

	case "conversation.item.input_audio_transcription.delta":
		w.transcript(ev.ItemID, w.heard[ev.ItemID]+ev.Delta, false, nil)
	case "conversation.item.input_audio_transcription.updated":
		w.transcript(ev.ItemID, ev.Transcript, false, nil)
	case "conversation.item.input_audio_transcription.completed":
		w.transcript(ev.ItemID, ev.Transcript, ev.Status != "in_progress", nil)
		if ev.Usage != nil && len(w.ready) > 0 {
			w.ready[len(w.ready)-1].Response = &llm.Response{Provider: w.client.Provider, Model: w.transcriber, Usage: w.usage(ev.Usage)}
		}
	case "conversation.item.input_audio_transcription.failed":
		w.transcript(ev.ItemID, w.heard[ev.ItemID], true, fmt.Errorf("no transcript: %w", w.failure(ev.Error)))

	case "response.created":
		w.mu.Lock()
		w.busy, w.asked, w.missed, w.tries = true, false, w.unseen, 0
		if w.unseen == 0 {
			w.again = false // it has everything it was to respond to
		}
		if w.interjected {
			for id := range w.open {
				w.open[id] = true
			}
			w.interjected = false
		}
		cancel := w.stop
		w.skip, w.stop = cancel, false
		w.mu.Unlock()
		w.signal(&Signal{Kind: ResponseBegins})
		if cancel {
			return w.send(ctx, object{"type": "response.cancel"})
		}
	case "response.output_audio.delta", "response.audio.delta":
		audio, err := base64.StdEncoding.DecodeString(ev.Delta)
		if err != nil {
			w.signal(w.unreadable(data, err))
		} else if !skip && !w.remote {
			w.mu.Lock()
			w.items[ev.ItemID] += w.speaks.Duration(len(audio))
			w.mu.Unlock()
			w.signal(&Signal{Kind: Speech, Item: ev.ItemID, Audio: audio})
		}
	case "response.output_audio_transcript.delta", "response.audio_transcript.delta":
		w.say(SpeechText, ev.ItemID, w.text(ev.ItemID).raw+ev.Delta, false, skip)
	case "response.output_audio_transcript.done", "response.audio_transcript.done":
		w.say(SpeechText, ev.ItemID, ev.Transcript, true, skip)
	case "response.output_text.delta", "response.text.delta":
		w.say(Text, ev.ItemID, w.text(ev.ItemID).raw+ev.Delta, false, skip)
	case "response.output_text.done", "response.text.done":
		w.say(Text, ev.ItemID, ev.Text, true, skip)
	case "response.function_call_arguments.done":
		w.call(wireItem{ID: ev.ItemID, CallID: ev.CallID, Name: ev.Name, Arguments: ev.Arguments}, skip)
	case "response.output_item.done":
		if ev.Item.Type == "function_call" && ev.Item.Status != "incomplete" {
			w.call(ev.Item, skip)
		}
	case "response.done":
		return w.done(ctx, &ev, skip)

	case "error":
		return w.problem(ctx, ev.Error)
	case "warning":
		w.signal(&Signal{Kind: Problem, Err: fmt.Errorf("%s: %s", w.client.Provider, ev.Message)})
	}
	return nil
}

func milliseconds(ms float64) time.Duration { return time.Duration(ms * float64(time.Millisecond)) }

func (w *wire) text(item string) *transcriptText {
	t := w.texts[item]
	if t == nil {
		t = &transcriptText{}
		w.texts[item] = t
	}
	return t
}

// transcript passes on what the person has said.
func (w *wire) transcript(item, text string, final bool, err error) {
	if w.ignored[item] {
		return
	}
	w.heard[item] = text
	if final {
		delete(w.heard, item)
	}
	w.signal(&Signal{Kind: Transcript, Item: item, Text: text, Final: final, Err: err})
}

// say passes on what is new in a text of the model.
func (w *wire) say(kind SignalKind, item, text string, complete, skip bool) {
	t := w.text(item)
	t.raw = text
	if w.clean != nil {
		text = w.clean(text, complete)
	}
	if len(text) > t.sent && !skip {
		w.signal(&Signal{Kind: kind, Item: item, Text: text[t.sent:]})
		t.sent = len(text)
	}
	if complete {
		t.raw = "" // but remember that it was sent
	}
}

func (w *wire) call(i wireItem, skip bool) {
	if i.Name == "" || i.CallID == "" || w.calls[i.CallID] || skip {
		return
	}
	w.calls[i.CallID] = true
	w.mu.Lock()
	w.open[i.CallID] = false
	w.mu.Unlock()
	w.signal(&Signal{Kind: Part, Item: i.ID, Part: &llm.ToolCallPart{Tool: i.Name, CallID: i.CallID, Args: cmp.Or(i.Arguments, "{}")}})
}

func (w *wire) done(ctx context.Context, ev *wireEvent, skip bool) error {
	for _, i := range ev.Response.Output {
		if i.Type == "function_call" && i.Status != "incomplete" && i.Status != "in_progress" {
			w.call(i, skip)
		}
	}
	clear(w.texts)
	// The ID is not where other APIs of the provider would take it for theirs.
	r := &llm.Response{FinishReason: llm.FinishStop, Model: w.name, Details: map[string]any{"realtime_id": ev.Response.ID}}
	var details struct {
		Reason string         `json:"reason"`
		Error  jsontext.Value `json:"error"`
	}
	jsonx.Unmarshal(ev.Response.Details, &details) // some services have something else here
	s := &Signal{Kind: ResponseEnds, Response: r}
	switch ev.Response.Status {
	case "cancelled":
		r.State = llm.Interrupted
	case "incomplete":
		r.FinishReason = llm.FinishLength
		if details.Reason == "content_filter" {
			r.FinishReason = llm.FinishContentFilter
		}
	case "failed":
		r.FinishReason = llm.FinishError
		s.Err = w.failure(details.Error)
	}
	if slices.ContainsFunc(w.ready, func(s *Signal) bool { return s.Kind == Part }) || slices.ContainsFunc(ev.Response.Output, func(i wireItem) bool { return i.Type == "function_call" }) {
		r.FinishReason = llm.FinishToolCalls
	}
	for _, u := range []*wireUsage{ev.Response.Usage, ev.Usage} {
		if u != nil && *u != (wireUsage{}) {
			r.Usage = w.usage(u)
			break
		}
	}
	w.signal(s)

	w.mu.Lock()
	w.busy, w.skip = false, false
	w.mu.Unlock()
	return w.next(ctx)
}

// next does what had to wait for the end of a response.
func (w *wire) next(ctx context.Context) error {
	w.mu.Lock()
	if n := w.committed; !w.busy && !w.asked && len(w.held) > 0 {
		audio := w.held
		if n > 0 {
			audio, w.held, w.committed, w.again = audio[:n], audio[n:], 0, false
			w.voiced = true // or the person would not have ended the turn
		} else {
			w.held = nil
		}
		w.mu.Unlock()
		for piece := range slices.Chunk(audio, w.hears.Bytes(time.Second)) {
			if err := w.append(ctx, piece); err != nil {
				return err
			}
		}
		if n > 0 {
			return w.commit(ctx)
		}
		w.mu.Lock()
	}
	again := w.again && !w.adding && !w.busy && !w.asked && !w.speaking
	if again {
		w.again = false
	}
	w.mu.Unlock()
	if !again {
		return nil
	}
	return w.ask(ctx)
}

// problem deals with an error event, which can be about anything that was sent.
func (w *wire) problem(ctx context.Context, body jsontext.Value) error {
	err := w.failure(body)
	switch err.Code {
	case "conversation_already_has_active_response":
		// The model has begun to respond to what the person said at the moment
		// it was asked to respond to something else.
		w.mu.Lock()
		if w.asked || w.missed > 0 {
			w.again = true
		}
		w.asked, w.missed = false, 0
		w.tries++
		if w.tries > 3 {
			w.again = false
		}
		w.mu.Unlock()
		return w.next(ctx)
	case "response_cancel_not_active":
		return nil // it was faster
	case "session_expired", "max_duration":
		err.Kind = nil // it can go on with another connection
		return err
	}
	var about struct {
		Param string `json:"param"`
	}
	jsonx.Unmarshal(body, &about)
	w.mu.Lock()
	w.asked, w.stop = false, false
	if strings.HasPrefix(about.Param, "item") { // which it has refused
		w.unseen = max(0, w.unseen-1)
	}
	w.mu.Unlock()
	w.signal(&Signal{Kind: Problem, Err: err})
	return nil
}

func (w *wire) failure(body jsontext.Value) *llm.APIError {
	e := &llm.APIError{Provider: w.client.Provider, Model: w.name, Body: slices.Clone(body)}
	var kind struct {
		Type string `json:"type"`
		Code string `json:"code"`
	}
	jsonx.Unmarshal(body, &kind)
	switch cmp.Or(kind.Code, kind.Type) {
	case "authentication_error", "invalid_api_key", "permission_error":
		e.Kind = llm.ErrAuth
	case "rate_limit_error", "rate_limit_exceeded":
		e.Kind = llm.ErrRateLimited
	case "server_error", "api_error", "overloaded_error":
		e.Kind = llm.ErrOverloaded
	default:
		if kind.Type == "invalid_request_error" {
			e.Kind = llm.ErrInvalidRequest
		}
	}
	httpx.Describe(e, body)
	if kind.Code != "" {
		e.Code = kind.Code
	}
	if e.Message == "" {
		e.Message = "unknown error"
	}
	return e
}

func (w *wire) usage(u *wireUsage) llm.Usage {
	details := map[string]int{}
	// These names are the ones of package pricing.
	for name, n := range map[string]int{
		"input_image_tokens": u.InputDetails.Image, "cache_image_read_tokens": u.InputDetails.CachedDetails.Image,
		"cache_audio_read_tokens": u.InputDetails.CachedDetails.Audio,
		"audio_seconds":           int(math.Ceil(u.Seconds)) + max(0, u.Billable-w.billed),
	} {
		if n > 0 {
			details[name] = n
		}
	}
	w.billed = max(w.billed, u.Billable)
	return llm.Usage{
		InputTokens: u.Input, CacheReadTokens: u.InputDetails.Cached, InputAudioTokens: u.InputDetails.Audio,
		OutputTokens: u.Output, OutputAudioTokens: u.OutputDetails.Audio, ThinkingTokens: u.OutputDetails.Reasoning,
		Details: details,
	}
}

// Items

// seeds returns the conversation so far as items. If lenient is set, notes take
// the place of files that the model cannot read.
func (d *dialect) seeds(p *llm.Prompt, lenient bool) ([]object, error) {
	var out []object
	_, turns := p.Turns(llm.TurnOptions{SystemInHistory: d.system})
	for _, t := range turns {
		if t.Response == nil {
			items, err := d.requestItems(t.Parts, true, lenient)
			if err != nil {
				return nil, err
			}
			out = append(out, items...)
			continue
		}
		for _, p := range t.Response.Parts {
			text := ""
			switch p := p.(type) {
			case *llm.TextPart:
				text = p.Text
			case *llm.SpeechPart:
				text = p.Transcript
			case *llm.ToolCallPart:
				out = append(out, object{"type": "function_call", "name": p.Tool, "call_id": shortID(p.CallID), "arguments": cmp.Or(p.Args, "{}")})
			}
			if text != "" {
				out = append(out, object{"type": "message", "role": "assistant", "content": []object{{"type": "output_text", "text": text}}})
			}
		}
	}
	return out, nil
}

// requestItems returns what is sent for parts of a request. In the history, the
// recording of a turn is left out if there is a transcript beside it, or if
// [Spoken] has to do because the model takes no recordings.
func (d *dialect) requestItems(parts []llm.RequestPart, history, lenient bool) ([]object, error) {
	var out []object
	for _, p := range requestParts(parts, d.system) {
		switch p := p.(type) {
		case *llm.SystemPart:
			out = append(out, object{"type": "message", "role": "system", "content": []object{{"type": "input_text", "text": p.Text}}})
		case *llm.UserPart:
			content, err := d.content(p.Content, history, lenient)
			if err != nil {
				return nil, err
			}
			if len(content) > 0 {
				out = append(out, object{"type": "message", "role": "user", "content": content})
			}
		case *llm.ToolResultPart:
			p, _ = legible(p, d.readable)
			id := p.CallID
			if history {
				id = shortID(id)
			}
			out = append(out, object{"type": "function_call_output", "call_id": id, "output": p.Text})
			if len(p.Files) > 0 {
				files := []llm.Content{llm.Text("The files that " + p.Tool + " has returned:")}
				for _, f := range p.Files {
					files = append(files, f)
				}
				content, err := d.content(files, history, true)
				if err != nil {
					return nil, err
				}
				out = append(out, object{"type": "message", "role": "user", "content": content})
			}
		}
	}
	return out, nil
}

// requestParts reduces what follows a response as [llm.Prompt.Turns] does.
func requestParts(parts []llm.RequestPart, system bool) []llm.RequestPart {
	p := &llm.Prompt{Messages: llm.History{&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{}}}, &llm.Request{Parts: parts}}}
	var out []llm.RequestPart
	_, turns := p.Turns(llm.TurnOptions{SystemInHistory: system})
	for _, t := range turns {
		out = append(out, t.Parts...)
	}
	return out
}

func (d *dialect) content(content []llm.Content, history, lenient bool) ([]object, error) {
	var out []object
	recording := slices.ContainsFunc(content, func(c llm.Content) bool { f, ok := c.(*llm.File); return ok && f.IsAudio() })
	transcribed := slices.ContainsFunc(content, func(c llm.Content) bool { t, ok := c.(llm.Text); return ok && t != "" && t != Spoken })
	for _, c := range content {
		switch c := c.(type) {
		case llm.Text:
			if c != "" && !(c == Spoken && recording && d.recordings) {
				out = append(out, object{"type": "input_text", "text": string(c)})
			}
		case *llm.File:
			if c.IsAudio() && history && (transcribed || len(out) > 0 && !d.recordings) {
				continue
			}
			f, err := d.file(c)
			switch {
			case err != nil && lenient:
				f = object{"type": "input_text", "text": unreadable(c)}
			case err != nil:
				return nil, err
			}
			out = append(out, f)
		}
	}
	return out, nil
}

// file returns a file in the form in which the model gets it.
func (d *dialect) file(f *llm.File) (object, error) {
	switch {
	case f.IsImage() && d.images:
		address := f.URL
		if len(f.Data) > 0 {
			address = f.DataURL()
		}
		if address == "" {
			return nil, llmUnsupported("images that are neither data nor a URL")
		}
		return object{"type": "input_image", "image_url": address}, nil
	case f.IsAudio() && d.recordings:
		audio, err := unwav(f, d.hears)
		if err != nil {
			return nil, err
		}
		return object{"type": "input_audio", "audio": base64.StdEncoding.EncodeToString(audio)}, nil
	case f.IsText() && len(f.Data) > 0:
		return object{"type": "input_text", "text": string(f.Data)}, nil
	}
	return nil, llmUnsupported("%s as input of this realtime model", cmp.Or(f.MediaType, "a file"))
}

func (d *dialect) readable(f *llm.File) (*llm.File, error) {
	_, err := d.file(f)
	return f, err
}

// shortID fits an ID of another provider into the 32 characters that are allowed.
func shortID(id string) string {
	if len(id) <= 32 {
		return id
	}
	sum := sha256.Sum256([]byte(id))
	return hex.EncodeToString(sum[:16])
}

// Settings that the dialects have in common.

func functions(p *llm.Prompt) []object {
	out := []object{}
	for _, t := range p.Tools {
		f := object{"type": "function", "name": t.Name, "parameters": t.Parameters}
		if d := t.Description; d != "" || t.Returns != nil {
			if t.Returns != nil {
				d = strings.TrimSpace(d + "\n\nReturns JSON with this schema: " + string(jsonx.MustMarshal(t.Returns)))
			}
			f["description"] = d
		}
		out = append(out, f)
	}
	return out
}

// instructions returns the system prompt, which can begin in the messages.
func instructions(p *llm.Prompt) string {
	system, _ := p.Turns(llm.TurnOptions{})
	return (&llm.Prompt{Instructions: system}).SystemText()
}

func noNativeTools(p *llm.Prompt) error {
	if len(p.NativeTools) > 0 {
		return llmUnsupported("the native tool %s in this realtime model", p.NativeTools[0].NativeKind())
	}
	return nil
}

// detection returns the setting for turns, which is nil if there is none.
func detection(t Turns) (any, error) {
	if t.Manual {
		return nil, nil
	}
	d := object{"type": "server_vad", "create_response": true, "interrupt_response": !t.Uninterrupted}
	if t.Semantic {
		if t.Silence != 0 || t.Lead != 0 || t.Idle != 0 {
			return nil, llmUnsupported("Turns.Semantic together with Silence, Lead or Idle")
		}
		d["type"] = "semantic_vad"
		if t.Sensitivity != "" {
			d["eagerness"] = t.Sensitivity
		}
		return d, nil
	}
	if threshold, ok := map[string]float64{"low": 0.7, "medium": 0.5, "high": 0.3}[t.Sensitivity]; ok {
		d["threshold"] = threshold
	}
	for name, v := range map[string]time.Duration{"prefix_padding_ms": t.Lead, "silence_duration_ms": t.Silence, "idle_timeout_ms": t.Idle} {
		if v > 0 {
			d[name] = v.Milliseconds()
		}
	}
	return d, nil
}

// merge adds the fields of llm.Settings.Body to those of the session.
func merge(session, extra object) object {
	for k, v := range extra {
		if inner, ok := v.(object); ok {
			if old, ok := session[k].(object); ok {
				v = merge(maps.Clone(old), inner)
			}
		}
		session[k] = v
	}
	return session
}

func wireFormat(f Format) object {
	switch f.Encoding {
	case MuLaw:
		return object{"type": "audio/pcmu"}
	case ALaw:
		return object{"type": "audio/pcma"}
	}
	return object{"type": "audio/pcm", "rate": f.Rate}
}

func base(client string, fallback string) string {
	return strings.TrimSuffix(cmp.Or(client, fallback), "/")
}
