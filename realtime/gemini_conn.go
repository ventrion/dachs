package realtime

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"
	"uuid"

	"github.com/coder/websocket"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

const (
	geminiAudio = "audio/pcm;rate=16000"
	// patience is how long a message waits for a response that does not begin.
	patience = 5 * time.Second
	// silentFor is how long Gemini is left without a message. After two minutes
	// it ends the conversation.
	silentFor = time.Minute
	// shownFor is how long an image that was shown is added to what is typed.
	shownFor = 10 * time.Second
)

var (
	geminiHears  = Format{PCM, 16000}
	geminiSpeaks = Format{PCM, 24000}
)

// gemini is a connection to the Live API.
//
// Whatever is typed while the model speaks would cut it off, so it has to wait.
// Gemini has no message to stop the model, either: the rest of a response that
// nobody wants to hear is thrown away.
type gemini struct {
	*socket
	model      Gemini
	turns      Turns
	async      bool // the model goes on while tools run
	background bool // it also thinks at that time
	writes     bool // it does not speak
	silent     bool // nobody wants transcripts of the person

	mu    sync.Mutex // also held while sending, except for audio and images, to keep the order
	ready []*Signal

	queue   []outgoing
	phase   phase
	pending time.Time       // when the model was asked for the response that has not begun
	skip    bool            // the person does not want to hear the present response
	skipped time.Time       // if that has not begun, since when
	cut     bool            // the present response was interrupted
	ours    time.Time       // when we sent what may have interrupted it
	yielded int             // signals after which the session calls Interrupt for nothing
	calls   map[string]bool // without a result yet
	handle  string          // with which another connection can go on, while nothing has happened since
	shown   object          // the last image
	shownAt time.Time

	// The turns of the person. Gemini tells when they speak only with its
	// latest models. With others, it takes the first words of the transcript.
	notices bool
	open    bool // the last one is not part of the conversation yet
	turn    int  // its number
	text    string
	final   bool

	responding bool // the session knows that the model does
	response   int  // its number
	usage      llm.Usage

	last    time.Time     // when something was sent
	sent    time.Duration // of audio
	rested  time.Duration // of audio that was sent when the model finished last
	spoken  time.Duration // of audio since the last Commit
	talking bool          // the person does, by the count of Turns.Manual
}

type phase int

const (
	idle phase = iota
	generating
	generated // all of the response is there, and Gemini waits until it has been heard
)

// outgoing waits until the model has finished.
type outgoing struct {
	turns []object
	ask   bool
	// For Turns.Manual, what the person says while the model speaks, and
	// whether they have finished.
	audio []byte
	ended bool
}

func (g *gemini) Formats() (hears, speaks Format, ok bool) { return geminiHears, geminiSpeaks, true }

// tell sends a message with a single field, as all of them have.
func (g *gemini) tell(ctx context.Context, kind string, v any) error {
	g.last = time.Now()
	return g.send(ctx, object{kind: v})
}

func (g *gemini) resumable() string {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.handle
}

func (g *gemini) beat(ctx context.Context) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if time.Since(g.last) > silentFor && !g.writes {
		g.tell(ctx, "realtimeInput", object{"audio": geminiSound(make([]byte, geminiHears.Bytes(100*time.Millisecond)))})
	}
}

func geminiSound(audio []byte) object {
	return object{"mimeType": geminiAudio, "data": base64.StdEncoding.EncodeToString(audio)}
}

// Sending

func (g *gemini) Audio(ctx context.Context, audio []byte) error {
	g.mu.Lock()
	g.last = time.Now()
	g.sent += geminiHears.Duration(len(audio))
	if g.turns.Manual {
		g.spoken += geminiHears.Duration(len(audio))
		if !g.talking {
			defer g.mu.Unlock()
			q := g.unfinished()
			if q == nil {
				g.queue = append(g.queue, outgoing{})
				q = &g.queue[len(g.queue)-1]
			}
			q.audio = append(q.audio, audio...)
			return g.release(ctx)
		}
	}
	g.mu.Unlock()
	return g.send(ctx, object{"realtimeInput": object{"audio": geminiSound(audio)}})
}

// unfinished returns the turn of the person that waits and has not ended, or nil.
// Something may have been typed since it began.
func (g *gemini) unfinished() *outgoing {
	for i, q := range slices.Backward(g.queue) {
		if q.audio != nil {
			if q.ended {
				return nil
			}
			return &g.queue[i]
		}
	}
	return nil
}

func (g *gemini) Commit(ctx context.Context) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	spoken := g.spoken
	g.spoken = 0
	if spoken < 100*time.Millisecond {
		return fmt.Errorf("%s: %w: there is no speech to respond to", g.client.Provider, llm.ErrInvalidRequest)
	}
	if q := g.unfinished(); q != nil {
		q.ended = true
		return g.release(ctx)
	}
	return g.finishTurn(ctx)
}

func (g *gemini) finishTurn(ctx context.Context) error {
	g.talking, g.pending = false, time.Now()
	g.begins()
	return g.tell(ctx, "realtimeInput", object{"activityEnd": object{}})
}

func (g *gemini) Show(ctx context.Context, image *llm.File) error {
	image, err := loadImage(ctx, image)
	if err != nil {
		return err
	}
	data := inline(image)
	g.mu.Lock()
	g.last, g.shown, g.shownAt = time.Now(), data, time.Now()
	g.mu.Unlock()
	return g.send(ctx, object{"realtimeInput": object{"video": data}})
}

func (g *gemini) Add(ctx context.Context, parts []llm.RequestPart, respond bool) error {
	return g.add(ctx, parts, respond, false)
}

// add is Add. If lenient is set, notes take the place of files that the model
// cannot read, as they always do in the results of tools.
func (g *gemini) add(ctx context.Context, parts []llm.RequestPart, respond, lenient bool) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	var rest []llm.RequestPart
	var results []*llm.ToolResultPart
	var unreadable error
	for _, p := range parts {
		r, ok := p.(*llm.ToolResultPart)
		if !ok {
			rest = append(rest, p)
			continue
		}
		_, ours := g.calls[r.CallID]
		r, err := legible(r, func(f *llm.File) (*llm.File, error) {
			if ours && (!f.IsImage() || !geminiTraitsOf(g.name).files) {
				return nil, llmUnsupported("%s as the result of a tool with %s", cmp.Or(f.MediaType, "a file"), g.name)
			}
			return g.model.readable(ctx, f)
		})
		if err != nil {
			unreadable = &replacedError{err}
		}
		if ours {
			results = append(results, r)
		} else { // the call came through another connection
			rest = append(rest, resultText(r))
		}
	}
	turns := []object{}
	for _, p := range requestParts(rest, false) {
		if u, ok := p.(*llm.UserPart); ok {
			content, err := g.model.parts(ctx, u.Content, false, lenient)
			if err != nil {
				return err
			}
			if len(content) > 0 {
				turns = append(turns, object{"role": "user", "parts": content})
			}
		}
	}
	if err := g.answer(ctx, results); err != nil {
		return err
	}
	switch {
	case len(turns) == 0 && (!respond || len(results) > 0): // the model responds to results by itself
		return unreadable
	case len(turns) == 0 && g.phase == idle: // the session knows that no response is on its way
		g.pending = time.Time{}
	case respond && g.shown != nil:
		// Gemini often answers without looking at what it was shown just before.
		if time.Since(g.shownAt) < shownFor {
			last := turns[len(turns)-1]
			last["parts"] = append([]object{{"inlineData": g.shown}}, last["parts"].([]object)...)
		}
		g.shown = nil
	}
	g.queue = append(g.queue, outgoing{turns: turns, ask: respond && !g.talking})
	if err := g.release(ctx); err != nil {
		return err
	}
	return unreadable
}

// answer gives the model the results of its calls. Their files are images.
func (g *gemini) answer(ctx context.Context, results []*llm.ToolResultPart) error {
	if len(results) == 0 {
		return nil
	}
	responses := []object{}
	for _, r := range results {
		f := object{"id": r.CallID, "name": r.Tool, "response": geminiResult(r)}
		var files []object
		for _, file := range r.Files {
			files = append(files, object{"inlineData": inline(file)})
		}
		if len(files) > 0 {
			f["parts"] = files
		}
		if g.async && !g.background {
			f["scheduling"] = "INTERRUPT"
			g.ours = time.Now()
		}
		delete(g.calls, r.CallID)
		responses = append(responses, f)
	}
	g.handle = ""
	if g.async || g.phase != generating {
		g.pending = time.Now()
	}
	return g.tell(ctx, "toolResponse", object{"functionResponses": responses})
}

// waits reports whether the model waits for a tool.
func (g *gemini) waits() bool { return !g.async && len(g.calls) > 0 }

// busy reports whether a message would cut off the model.
func (g *gemini) busy() bool {
	return time.Since(g.pending) < patience || !g.skip && (g.phase == generating || g.waits())
}

// release sends what has waited, one question at a time.
func (g *gemini) release(ctx context.Context) error {
	for len(g.queue) > 0 && !g.busy() {
		q := g.queue[0]
		g.queue = g.queue[1:]
		if err := g.put(ctx, q); err != nil {
			return err
		}
	}
	if wait := patience - time.Since(g.pending); len(g.queue) > 0 && wait > 0 {
		time.AfterFunc(wait, func() {
			g.mu.Lock()
			defer g.mu.Unlock()
			g.release(g.ctx)
		})
	}
	return nil
}

func (g *gemini) put(ctx context.Context, q outgoing) error {
	g.handle, g.ours = "", time.Now()
	if q.audio != nil {
		g.talking = true
		if err := g.tell(ctx, "realtimeInput", object{"activityStart": object{}}); err != nil {
			return err
		}
		for piece := range slices.Chunk(q.audio, geminiHears.Bytes(time.Second)) {
			if err := g.tell(ctx, "realtimeInput", object{"audio": geminiSound(piece)}); err != nil {
				return err
			}
		}
		if q.ended {
			return g.finishTurn(ctx)
		}
		return nil
	}
	message := object{"turnComplete": q.ask}
	if len(q.turns) > 0 {
		message["turns"] = q.turns
	}
	if q.ask {
		g.pending = time.Now()
	}
	return g.tell(ctx, "clientContent", message)
}

func (g *gemini) Interrupt(ctx context.Context, _ []Cut) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.yielded > 0 {
		g.yielded--
		return nil
	}
	for i := range g.queue {
		g.queue[i].ask = false
	}
	if time.Since(g.pending) < patience || g.phase == generating && !g.waits() {
		g.skip, g.skipped, g.pending = true, time.Now(), time.Time{}
	}
	return g.release(ctx)
}

func (g *gemini) Update(ctx context.Context, p *llm.Prompt) error {
	if !geminiTraitsOf(g.name).updatable {
		return llmUnsupported("changing a conversation with %s", g.name)
	}
	tools, err := g.model.tools(p, g.background)
	if err != nil {
		return err
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.tell(ctx, "contextUpdate", object{
		"systemInstruction": object{"parts": []object{{"text": instructions(p)}}}, "tools": object{"tools": tools},
	})
}

// Receiving

type geminiMessage struct {
	Content *geminiContent `json:"serverContent"`
	Call    *struct {
		Calls []struct {
			ID   string         `json:"id"`
			Name string         `json:"name"`
			Args jsontext.Value `json:"args"`
		} `json:"functionCalls"`
	} `json:"toolCall"`
	Cancelled *struct {
		IDs []string `json:"ids"`
	} `json:"toolCallCancellation"`
	Usage      *geminiUsage `json:"usageMetadata"`
	GoAway     *struct{}    `json:"goAway"`
	Resumption *struct {
		Handle    string `json:"newHandle"`
		Resumable bool   `json:"resumable"`
	} `json:"sessionResumptionUpdate"`
	Activity *struct {
		Type   string `json:"type"`
		Offset string `json:"audioOffset"`
	} `json:"voiceActivity"`
}

type geminiContent struct {
	Turn struct {
		Parts []struct {
			Text    string `json:"text"`
			Thought bool   `json:"thought"`
			Inline  struct {
				Data []byte `json:"data"`
			} `json:"inlineData"`
		} `json:"parts"`
	} `json:"modelTurn"`
	Input struct {
		Text     string `json:"text"`
		Finished bool   `json:"finished"`
	} `json:"inputTranscription"`
	Output struct {
		Text string `json:"text"`
	} `json:"outputTranscription"`
	Interrupted bool   `json:"interrupted"`
	Generated   bool   `json:"generationComplete"`
	Complete    bool   `json:"turnComplete"`
	Reason      string `json:"turnCompleteReason"`
	Status      string `json:"interactionStatus"`
	Grounding   *struct {
		Queries []string `json:"webSearchQueries"`
		Chunks  []struct {
			Web struct {
				URL   string `json:"uri"`
				Title string `json:"title"`
			} `json:"web"`
		} `json:"groundingChunks"`
	} `json:"groundingMetadata"`
}

type geminiUsage struct {
	Prompt   int `json:"promptTokenCount"`
	Tools    int `json:"toolUsePromptTokenCount"`
	Cached   int `json:"cachedContentTokenCount"`
	Response int `json:"responseTokenCount"`
	Thoughts int `json:"thoughtsTokenCount"`

	PromptDetails   []geminiTokens `json:"promptTokensDetails"`
	CacheDetails    []geminiTokens `json:"cacheTokensDetails"`
	ResponseDetails []geminiTokens `json:"responseTokensDetails"`
}

type geminiTokens struct {
	Modality string `json:"modality"`
	Count    int    `json:"tokenCount"`
}

func (u *geminiUsage) usage() llm.Usage {
	of := func(tokens []geminiTokens, modality string) (n int) {
		for _, t := range tokens {
			if t.Modality == modality {
				n += t.Count
			}
		}
		return n
	}
	out := llm.Usage{
		InputTokens: u.Prompt + u.Tools, CacheReadTokens: u.Cached, InputAudioTokens: of(u.PromptDetails, "AUDIO"),
		OutputTokens: u.Response + u.Thoughts, ThinkingTokens: u.Thoughts, OutputAudioTokens: of(u.ResponseDetails, "AUDIO"),
		Details: map[string]int{},
	}
	for name, n := range map[string]int{"input_image_tokens": of(u.PromptDetails, "IMAGE") + of(u.PromptDetails, "VIDEO"),
		"cache_audio_read_tokens": of(u.CacheDetails, "AUDIO"), "tool_use_prompt_tokens": u.Tools} {
		if n > 0 {
			out.Details[name] = n
		}
	}
	return out
}

func (g *gemini) Receive(ctx context.Context) (*Signal, error) {
	for {
		g.mu.Lock()
		if len(g.ready) > 0 {
			defer g.mu.Unlock()
			s := g.ready[0]
			g.ready = g.ready[1:]
			return s, nil
		}
		g.mu.Unlock()
		data, err := g.receive(ctx)
		if c, ok := errors.AsType[websocket.CloseError](err); ok && c.Code == websocket.StatusInvalidFramePayloadData {
			return nil, g.refused(err) // it did not like what it was sent
		}
		if err != nil {
			return nil, err
		}
		g.mu.Lock()
		var m geminiMessage
		if err = jsonx.Unmarshal(data, &m); err != nil {
			g.ready = append(g.ready, g.unreadable(data, err))
			var end struct {
				Content struct {
					Complete bool `json:"turnComplete"`
				} `json:"serverContent"`
			}
			jsonx.Unmarshal(data, &end)
			m = geminiMessage{Content: &geminiContent{Complete: end.Content.Complete}} // or else the session would wait for it
		}
		err = g.message(ctx, &m)
		g.mu.Unlock()
		if err != nil {
			return nil, err
		}
	}
}

func (g *gemini) signal(s Signal) { g.ready = append(g.ready, &s) }

func (g *gemini) message(ctx context.Context, m *geminiMessage) error {
	if m.GoAway != nil {
		g.signal(Signal{Kind: Expiring})
	}
	if a := m.Activity; a != nil && !g.turns.Manual {
		if err := g.activity(ctx, a.Type, a.Offset); err != nil {
			return err
		}
	}
	if m.Cancelled != nil {
		for _, id := range m.Cancelled.IDs {
			delete(g.calls, id)
		}
		g.cut = true // by something new that the person says
		g.signal(Signal{Kind: CallsCancelled, Calls: m.Cancelled.IDs})
	}
	if m.Usage != nil {
		g.usage = g.usage.Add(m.Usage.usage())
	}
	if m.Content != nil {
		g.content(m.Content)
	}
	if m.Call != nil && len(m.Call.Calls) > 0 {
		wanted := g.begin()
		var unwanted []*llm.ToolResultPart
		for _, c := range m.Call.Calls {
			call := &llm.ToolCallPart{Tool: c.Name, CallID: c.ID, Args: cmp.Or(string(c.Args), "{}")}
			g.calls[c.ID] = true
			if wanted {
				g.signal(Signal{Kind: Part, Part: call})
			} else {
				unwanted = append(unwanted, aborted(call))
			}
		}
		if wanted {
			// The session runs the tools when the response has ended. If the
			// model goes on, that is another one.
			g.end(llm.FinishToolCalls)
		} else if err := g.answer(ctx, unwanted); err != nil {
			return err
		}
	}
	if r := m.Resumption; r != nil {
		g.handle = ""
		if r.Resumable {
			g.handle = r.Handle
		}
	}
	return g.release(ctx)
}

// activity deals with the beginning and the end of speech.
func (g *gemini) activity(ctx context.Context, kind, offset string) error {
	at, _ := time.ParseDuration(offset)
	switch kind {
	case "ACTIVITY_START":
		g.notices = true
		g.begins()
		g.signal(Signal{Kind: SpeechBegins, Offset: at})
		if g.phase == idle {
			g.skip = false
		}
		if g.turns.Uninterrupted {
			return nil
		}
		// The model has stopped, so what was typed can go before what is said.
		g.pending = time.Time{}
		g.yielded++
		for _, q := range g.queue {
			q.ask = false
			if err := g.put(ctx, q); err != nil {
				return err
			}
		}
		g.queue, g.ours = nil, time.Time{}
	case "ACTIVITY_END":
		g.signal(Signal{Kind: SpeechEnds, Offset: at})
		g.taken()
		g.pending = time.Now()
	}
	return nil
}

func (g *gemini) content(c *geminiContent) {
	if c.Input.Text != "" || c.Input.Finished {
		g.heard(c.Input.Text, c.Input.Finished)
	}
	if c.Interrupted {
		g.handle, g.cut = "", true
		if !g.own() && !g.skip {
			g.yielded++
			g.signal(Signal{Kind: Interrupted})
		}
	}
	for _, p := range c.Turn.Parts {
		switch {
		case p.Thought:
			g.begin()
		case len(p.Inline.Data) > 0 && g.begin():
			g.signal(Signal{Kind: Speech, Item: g.item(), Audio: p.Inline.Data})
		case p.Text != "" && g.writes && g.begin():
			g.signal(Signal{Kind: Text, Item: g.item(), Text: p.Text})
		}
	}
	if c.Output.Text != "" && g.begin() {
		kind := SpeechText
		if g.writes {
			kind = Text
		}
		g.signal(Signal{Kind: kind, Item: g.item(), Text: c.Output.Text})
	}
	if m := c.Grounding; m != nil && len(m.Queries)+len(m.Chunks) > 0 && g.begin() {
		sources := []object{}
		for _, c := range m.Chunks {
			sources = append(sources, object{"url": c.Web.URL, "title": c.Web.Title})
		}
		id := "call_" + uuid.NewV7().String()
		g.signal(Signal{Kind: Part, Part: &llm.NativeCallPart{Tool: native.KindWebSearch, CallID: id, Args: string(jsonx.MustMarshal(object{"queries": m.Queries}))}})
		g.signal(Signal{Kind: Part, Part: &llm.NativeResultPart{Tool: native.KindWebSearch, CallID: id, Result: object{"sources": sources}}})
	}
	if c.Generated && g.phase == generating {
		g.phase = generated
	}
	if c.Complete {
		g.complete(c)
	}
}

// own reports whether an interruption is due to what we have sent. If it is by
// the person after all, the transcript tells.
func (g *gemini) own() bool { return time.Since(g.ours) < unsureFor }

// complete deals with the end of what the model does at a stretch.
func (g *gemini) complete(c *geminiContent) {
	nothing := g.phase == idle && !g.skip && !g.cut
	if nothing && !g.pending.IsZero() {
		g.begin() // so that the session does not wait
	}
	if nothing {
		g.pending = time.Time{}
	}
	if g.turns.Manual {
		g.taken()
	}
	if !g.cut || g.own() { // or else the person is saying something new
		g.transcribed()
	}
	if g.responding {
		g.end(llm.FinishStop)
	}
	if c.Status == "IN_PROGRESS" || g.cut && g.own() { // it goes on, or responds to what we have sent
		g.pending = time.Now()
	}
	g.phase, g.skip, g.cut, g.rested = idle, false, false, g.sent
}

// begin notes that the model responds, and reports whether that is wanted.
func (g *gemini) begin() bool {
	g.handle = ""
	unasked := g.phase == idle && g.pending.IsZero() && !g.open && len(g.calls) == 0
	if g.phase == idle {
		if time.Since(g.skipped) > patience { // that one never came
			g.skip = false
		}
		g.phase = generating
		if !g.skip {
			g.pending = time.Time{}
		}
	}
	if g.skip {
		return false
	}
	if unasked && !g.notices && !g.turns.Manual {
		g.begins() // somebody must have spoken
	}
	g.taken()
	if !g.responding {
		g.responding = true
		g.response++
		g.signal(Signal{Kind: ResponseBegins})
	}
	return true
}

func (g *gemini) item() string { return fmt.Sprint("response ", g.response) }

func (g *gemini) end(reason llm.FinishReason) {
	g.signal(Signal{Kind: ResponseEnds, Response: &llm.Response{Model: g.name, FinishReason: reason, Usage: g.usage}})
	g.responding, g.usage = false, llm.Usage{}
}

// heard adds to the transcript of what the person says, which comes at any time.
func (g *gemini) heard(text string, finished bool) {
	switch {
	case g.turns.Manual:
		g.taken()
	case !g.notices && !g.open && (g.phase == idle || g.cut && !g.own()):
		g.begins()
		g.pending = time.Now()
		if !g.turns.Uninterrupted {
			g.yielded++
		}
		// The speech is over by now. When it has begun is anybody's guess.
		g.signal(Signal{Kind: SpeechBegins, Offset: max(time.Millisecond, g.rested, g.sent-10*time.Second)})
		g.signal(Signal{Kind: SpeechEnds})
	}
	if g.turn == 0 || g.silent {
		return
	}
	g.text += text
	g.final = finished || g.waits()
	g.signal(Signal{Kind: Transcript, Item: g.said(), Text: g.text, Final: g.final})
}

func (g *gemini) said() string { return fmt.Sprint("turn ", g.turn) }

// begins opens another turn of the person.
func (g *gemini) begins() {
	g.transcribed()
	g.turn++
	g.open, g.text, g.final, g.handle = true, "", false, ""
}

// taken says that the last turn is part of the conversation.
func (g *gemini) taken() {
	if g.open {
		g.open = false
		g.signal(Signal{Kind: TurnTaken, Item: g.said(), Responds: true})
	}
}

// transcribed says that nothing will be added to the last transcript.
func (g *gemini) transcribed() {
	if g.text != "" && !g.final {
		g.final = true
		g.signal(Signal{Kind: Transcript, Item: g.said(), Text: g.text, Final: true})
	}
}
