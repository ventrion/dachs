package realtime

import (
	"context"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

const (
	// startTimeout is how long Twilio may take to say which call it is about.
	startTimeout = 10 * time.Second
	// playTimeout is how much longer than expected the other side may take to
	// play the last words.
	playTimeout = 2 * time.Second
	// maxLineMessage has room for an image.
	maxLineMessage = 8 << 20
)

// Line is a connection to somebody in a browser or on the telephone, for
// [Session.Join].
type Line struct {
	// CallID is Twilio's ID of the call.
	CallID string
	// Params are what the <Parameter> elements of Twilio's <Stream> say.
	Params map[string]string

	// Message gets the text messages of a browser that Join does not know, for
	// example the click on a button that approves a tool call. If it is nil,
	// such a message is an error. Set it before the call of Join, which ends
	// with its error.
	Message func(ctx context.Context, message jsontext.Value) error

	ws     *websocket.Conn
	stream string // Twilio's ID of the stream, or empty for a browser

	sending sync.Mutex    // held while sending, for the order of clear and audio
	wake    chan struct{} // receives a value when clear is set

	mu      sync.Mutex
	flushes int  // how many times the player has thrown away its audio
	clear   bool // the other side has to do the same
	sent    bool // audio, since it did that last
	marks   int
	pending []mark    // audio that Twilio has not played yet
	end     time.Time // when a browser will have played everything
}

// mark is a message that Twilio returns when it has played what came before it.
type mark struct {
	name  string
	lasts time.Duration
}

// AcceptTwilio accepts the WebSocket of a telephone call from Twilio, which
// connects to the address in the TwiML that has answered the call:
//
//	<Response><Connect><Stream url="wss://example.com/call"/></Connect></Response>
//
// Everybody can connect to that address. To tell Twilio from others, put a
// secret into a <Parameter> of the stream and compare it with Params, or check
// that CallID is a call that has just been answered.
//
// The keys that the caller presses are given to the model as text. To save the
// conversion of the audio, use a [Format] with [MuLaw] for the session.
func AcceptTwilio(w http.ResponseWriter, r *http.Request) (*Line, error) {
	l, err := accept(w, r, nil)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(r.Context(), startTimeout)
	defer cancel()
	for {
		_, data, err := l.ws.Read(ctx)
		if err != nil {
			return nil, fmt.Errorf("realtime: waiting for the start of the call: %w", err)
		}
		var m twilioMessage
		if err := jsonx.Unmarshal(data, &m); err != nil {
			l.ws.Close(websocket.StatusUnsupportedData, "")
			return nil, fmt.Errorf("realtime: this is not Twilio: %w", err)
		}
		if m.Event == "start" {
			l.stream, l.CallID, l.Params = m.Stream, m.Start.Call, m.Start.Params
			return l, nil
		}
	}
}

// AcceptBrowser accepts a WebSocket that a page has opened. Pages from other
// hosts are turned away, unless the host is among the origins, which can be
// patterns such as "*.example.com".
//
// Binary messages in both directions are audio in the format of the session,
// which is what an AudioContext with a sampleRate of 24000 needs, apart from the
// conversion between 16-bit integers and floating-point numbers. The page plays
// the audio as it comes, and throws away what it has not played yet when it
// gets the message {"clear": true}. Everything else it is sent comes from
// [Line.Send]. The page can send JSON objects with these fields:
//
//	{"text": "What is this?"}                a message, to be answered
//	{"image": "data:image/jpeg;base64,…"}    a frame of a video
//	{"text": "…", "image": "data:…"}         a message with an image
//	{"commit": true}                         ends the turn, see [Session.Commit]
//	{"interrupt": true}                      see [Session.Interrupt]
//
// The others go to Line.Message.
func AcceptBrowser(w http.ResponseWriter, r *http.Request, origins ...string) (*Line, error) {
	return accept(w, r, origins)
}

func accept(w http.ResponseWriter, r *http.Request, origins []string) (*Line, error) {
	ws, err := websocket.Accept(w, r, &websocket.AcceptOptions{OriginPatterns: origins})
	if err != nil {
		return nil, fmt.Errorf("realtime: %w", err)
	}
	ws.SetReadLimit(maxLineMessage)
	return &Line{ws: ws, wake: make(chan struct{}, 1)}, nil
}

// Close ends the connection. It is only needed if there is no session to join.
func (l *Line) Close() error { return l.ws.Close(websocket.StatusNormalClosure, "") }

// Send sends a value as JSON to a browser, such as what somebody has said, to
// be shown on the page.
func (l *Line) Send(ctx context.Context, v any) error {
	if l.stream != "" {
		return llmUnsupported("messages to a telephone")
	}
	return l.send(ctx, v)
}

func (l *Line) send(ctx context.Context, v any) error {
	data, err := jsonx.Marshal(v)
	if err != nil {
		return fmt.Errorf("realtime: %w", err)
	}
	return l.write(ctx, websocket.MessageText, data)
}

func (l *Line) write(ctx context.Context, kind websocket.MessageType, data []byte) error {
	ctx, cancel := context.WithTimeout(ctx, writeTimeout)
	defer cancel()
	if err := l.ws.Write(ctx, kind, data); err != nil {
		return fmt.Errorf("realtime: %w", err)
	}
	return nil
}

// play sends audio, unless it has been thrown away by now. flushes is how many
// times that had happened when it was read.
func (l *Line) play(ctx context.Context, flushes int, audio []byte, lasts time.Duration) error {
	l.sending.Lock()
	defer l.sending.Unlock()
	if err := l.cleared(ctx); err != nil {
		return err
	}
	l.mu.Lock()
	stale := flushes != l.flushes
	l.sent = l.sent || !stale
	l.marks++
	name := fmt.Sprint(l.marks)
	if now := time.Now(); !stale && l.stream == "" {
		if l.end.Before(now) {
			l.end = now
		}
		l.end = l.end.Add(lasts)
	} else if !stale {
		l.pending = append(l.pending, mark{name, lasts})
	}
	l.mu.Unlock()
	if stale {
		return nil
	}
	if l.stream == "" {
		return l.write(ctx, websocket.MessageBinary, audio)
	}
	media := object{"event": "media", "streamSid": l.stream, "media": object{"payload": base64.StdEncoding.EncodeToString(audio)}}
	if err := l.send(ctx, media); err != nil {
		return err
	}
	return l.send(ctx, object{"event": "mark", "streamSid": l.stream, "mark": object{"name": name}})
}

// cleared tells the other side to throw away its audio, if it has to. The
// caller holds sending.
func (l *Line) cleared(ctx context.Context) error {
	l.mu.Lock()
	clear := l.clear
	l.clear = false
	l.mu.Unlock()
	switch {
	case !clear:
		return nil
	case l.stream == "":
		return l.send(ctx, object{"clear": true})
	}
	return l.send(ctx, object{"event": "clear", "streamSid": l.stream})
}

// flushed notes that the player has thrown away its audio.
func (l *Line) flushed(flushes int) {
	l.mu.Lock()
	l.clear, l.sent = l.clear || l.sent, false
	l.flushes, l.pending, l.end = flushes, nil, time.Time{}
	l.mu.Unlock()
	select {
	case l.wake <- struct{}{}:
	default:
	}
}

// played notes that Twilio has returned a mark. It also does that with those of
// audio that was thrown away, which are not in the list any more.
func (l *Line) played(name string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	for i, m := range l.pending {
		if m.name == name {
			l.pending = l.pending[i+1:]
			return
		}
	}
}

func (l *Line) unplayed() (d time.Duration) {
	l.mu.Lock()
	defer l.mu.Unlock()
	for _, m := range l.pending {
		d += m.lasts
	}
	return max(d, time.Until(l.end))
}

// drain waits until everything has been played.
func (l *Line) drain(ctx context.Context) {
	left := l.unplayed()
	timeout := time.After(left + playTimeout)
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	for ; left > 0; left = l.unplayed() {
		select {
		case <-tick.C:
		case <-timeout:
			return
		case <-ctx.Done():
			return
		}
	}
}

type twilioMessage struct {
	Event  string `json:"event"`
	Stream string `json:"streamSid"`
	Start  struct {
		Call   string            `json:"callSid"`
		Params map[string]string `json:"customParameters"`
	} `json:"start"`
	Media struct {
		Payload []byte `json:"payload"`
	} `json:"media"`
	Mark struct {
		Name string `json:"name"`
	} `json:"mark"`
	Key struct {
		Digit string `json:"digit"`
	} `json:"dtmf"`
}

// Join connects the session with somebody in a browser or on the telephone. It
// carries the audio in both directions, stops what is being played when they
// interrupt the model, and returns when either side has ended, after ending the
// other. If it was the session, they still hear the rest of what the model has
// said. The error is that of the side that has ended; hanging up is none.
//
// A session can only be joined by one line, and nothing else must read from it.
// [Options.Unplayed] is not needed.
func (s *Session[O]) Join(ctx context.Context, line *Line) error { return s.live.join(ctx, line) }

func (l *live) join(ctx context.Context, line *Line) error {
	if !l.play.join(line) {
		return errors.New("realtime: somebody has joined the session already")
	}
	here := l.opts.Format
	there := here
	if line.stream != "" {
		there = Format{Encoding: MuLaw}.complete()
	}
	present, leave := context.WithCancel(ctx) // until the line ends
	defer leave()
	var wg sync.WaitGroup
	var gone atomic.Bool // the line has ended first
	silent := make(chan struct{})
	wg.Go(func() {
		defer close(silent)
		defer line.Close() // which ends listen
		from := newConverter(here, there)
		b := make([]byte, here.Bytes(maxRead))
		for {
			n, flushes, err := l.play.take(b)
			if err != nil {
				line.drain(present)
				return
			}
			if line.play(ctx, flushes, from.convert(b[:n]), here.Duration(n)) != nil {
				gone.Store(true)
				return
			}
		}
	})
	wg.Go(func() {
		for {
			select {
			case <-line.wake:
				line.sending.Lock()
				line.cleared(ctx) // if that fails, so does listen
				line.sending.Unlock()
			case <-silent:
				return
			}
		}
	})
	err := l.listen(ctx, line, newConverter(there, here))
	leave()
	select {
	case <-l.play.over:
	default:
		gone.Store(true)
	}
	l.closed.Do(func() { close(l.closing) })
	<-l.done
	wg.Wait()
	if !gone.Load() {
		return l.err
	}
	return err
}

// listen deals with what comes from the other side until it has ended.
func (l *live) listen(ctx context.Context, line *Line, to *converter) error {
	for {
		kind, data, err := line.ws.Read(ctx)
		if c, ok := errors.AsType[websocket.CloseError](err); ok && (closed(err) || c.Code == websocket.StatusNoStatusRcvd) {
			return nil
		}
		if err != nil {
			if ctx.Err() != nil {
				return context.Cause(ctx)
			}
			return fmt.Errorf("realtime: the connection was lost: %w", err)
		}
		audio := data
		switch {
		case line.stream != "":
			var m twilioMessage
			if err := jsonx.Unmarshal(data, &m); err != nil {
				return fmt.Errorf("realtime: %w", err)
			}
			audio = m.Media.Payload
			switch m.Event {
			case "mark":
				line.played(m.Mark.Name)
			case "dtmf":
				l.tried(l.send(ctx, []llm.Content{llm.Text("The caller pressed " + m.Key.Digit + " on their keypad.")}, true))
			case "stop":
				return nil
			}
		case kind == websocket.MessageText:
			audio = nil
			if err := l.command(ctx, line, data); err != nil {
				return err
			}
		}
		if audio = to.convert(audio); len(audio) > 0 {
			if _, err := l.mic.Write(audio); err != nil && !errors.Is(err, io.ErrClosedPipe) {
				return err
			}
		}
	}
}

// command deals with a text message of a browser.
func (l *live) command(ctx context.Context, line *Line, data []byte) error {
	var m struct {
		Text      string `json:"text"`
		Image     string `json:"image"`
		Commit    bool   `json:"commit"`
		Interrupt bool   `json:"interrupt"`
	}
	if err := jsonx.Unmarshal(data, &m); err != nil {
		return fmt.Errorf("realtime: %w", err)
	}
	var image *llm.File
	if m.Image != "" {
		image = llm.FileURL(m.Image)
		if len(image.Data) == 0 || !image.IsImage() { // fetching something for a stranger would not be safe
			return errors.New("realtime: the browser has sent an image that is not a data: URL")
		}
	}
	switch {
	case m.Interrupt:
		l.tried(l.do(ctx, l.hush))
	case m.Commit:
		l.tried(l.do(ctx, l.commit))
	case m.Text != "" && image != nil:
		l.tried(l.send(ctx, []llm.Content{llm.Text(m.Text), image}, true))
	case m.Text != "":
		l.tried(l.send(ctx, []llm.Content{llm.Text(m.Text)}, true))
	case image != nil:
		l.tried(l.show(ctx, image))
	case line.Message != nil:
		return line.Message(ctx, data)
	default:
		return fmt.Errorf("realtime: the browser has sent a message that nobody understands: %.100s", data)
	}
	return nil
}

// tried reports what has failed on behalf of the other side. The session goes on.
func (l *live) tried(err error) {
	if err != nil && !errors.Is(err, io.ErrClosedPipe) && !errors.Is(err, context.Canceled) {
		l.trouble(err)
	}
}
