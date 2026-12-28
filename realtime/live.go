package realtime

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"iter"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

const (
	// transcriptWait is how long a transcript may take after the turn it is of.
	transcriptWait = 30 * time.Second
	// responseWait is how long the provider may take to respond to speech by
	// itself before the session asks for a response it still needs.
	responseWait = 2 * time.Second
	// stableAfter is how long a connection has to last to count as restored.
	stableAfter = 30 * time.Second
	// hangUpTimeout is how long the end of a session may be delayed by the
	// provider ending the call.
	hangUpTimeout = 5 * time.Second
)

// live is the engine of a session. A Request hook of the agent's run holds the
// conversation: it runs loop on the goroutine of the run and does not return
// until the session ends or the agent has to prepare another step.
type live struct {
	events    events
	play      *player
	mic       microphone
	approvals approvals

	ready     chan struct{} // closed when the conversation has started
	done      chan struct{} // closed when everything has stopped
	err       error         // set before done
	closing   chan struct{} // closed by Close
	closed    sync.Once
	submitted atomic.Bool // a tool has ended the run

	signals chan received
	results chan finished
	dialed  chan dialed
	work    context.Context // of the goroutines the session starts
	stop    context.CancelFunc
	wire    context.Context // for sending; also ends with Close, so that a slow network cannot delay it
	wg      sync.WaitGroup

	info struct { // of the model, for the agent
		sync.Mutex
		llm.Info
		model Model
	}

	// The rest is the state. It belongs to the goroutine of the run, and to a
	// method of the Session while that waits for something to happen: whoever has
	// put a value into the channel may use it.
	state  chan struct{}
	nudged chan struct{} // receives a value when a method has changed something
	mine   bool          // the goroutine of the run has it; for that one only

	ctx      context.Context // of the run
	run      *agent.Run
	opts     Options
	model    Model
	prompt   *llm.Prompt
	used     map[string]bool // IDs of tool calls in the conversation
	incoming *llm.Request    // what the agent has prepared for the model
	before   llm.History     // the conversation without that

	conn      Conn              // nil while there is none
	names     map[string]string // the IDs it knows for calls that have another one here
	voice     *converter        // from the format in which it speaks
	since     time.Time
	losses    int // of connections, one shortly after the other
	dialing   bool
	expiring  bool
	unsent    []llm.RequestPart // to be added once there is a connection
	speaking  bool              // the person is
	speechAt  time.Duration     // where in the audio that began
	speechEnd time.Duration
	turning   bool      // what they have said is not part of the conversation yet
	committed bool      // the person has finished while there was no connection
	asked     bool      // a response is due
	owed      time.Time // since when a response has to be asked for that speech has postponed

	entries []*entry  // the end of the conversation, which can still change
	current *response // the one the model is working on
	early   *Signal   // a transcript of a turn that is not there yet

	unpriced bool // that a price is not known has been said

	queue     []*call // tool calls to be started
	running   int
	exclusive bool              // the running one is
	held      []llm.RequestPart // results that wait for the next step of the agent

	restep  bool   // the agent has to prepare another step
	mail    bool   // because somebody has a message for the model
	learned bool   // a result is of interest for that, like that of a search for tools
	output  *entry // a response that calls an output tool
	over    bool   // the session ends
	ended   bool   // it has ended
	halted  bool   // and nothing runs any more
	hungUp  bool   // because Close was called
	failure error
}

type received struct {
	conn   Conn
	signal *Signal
	err    error
}

type finished struct {
	call   *call
	result *llm.ToolResultPart
	err    error
}

type dialed struct {
	conn      Conn
	err       error
	prompt    *llm.Prompt // that it was given
	cause     error
	started   time.Time
	switching *switching
}

// switching is a call of [Session.Switch].
type switching struct {
	ctx    context.Context
	before Model
	result chan error
}

func newLive(m Model) *live {
	l := &live{
		model: m,
		ready: make(chan struct{}), done: make(chan struct{}), closing: make(chan struct{}),
		signals: make(chan received, 64), results: make(chan finished), dialed: make(chan dialed),
		state: make(chan struct{}, 1), nudged: make(chan struct{}, 1),
	}
	l.setModel(m)
	l.mic.sending = make(chan struct{}, 1)
	l.events.cond.L = &l.events.mu
	l.events.announce = l.approvals.announce
	l.approvals = approvals{waiting: map[string]bool{}, announced: map[string]bool{}, given: agent.Decisions{}, changed: make(chan struct{})}
	return l
}

var errSubmitted = errors.New("a tool has submitted the output")

// options returns what makes a run of an agent a session.
func (l *live) options() agent.Option {
	return agent.Options(
		agent.Model(placeholder{l}),
		agent.Attach(llm.Text("")), // a run needs something to start with; history removes it
		agent.Use(agent.Hooks{
			Run: func(ctx context.Context, next func(context.Context) error) error {
				err := next(ctx)
				l.take()
				defer l.leave()
				if l.prompt != nil && !l.ended { // the agent has its output, or could not prepare the next step
					l.failure = err
					if last, _ := l.finish(); last != nil && len(last.Parts) > 0 {
						l.run.Record(last)
					}
				}
				if errors.Is(err, errSubmitted) {
					return nil
				}
				return err
			},
			History: l.history,
			Request: l.request,
			Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
				v, err := next(ctx, c)
				if len(agent.RunFrom(ctx).Effects().Output) > 0 {
					l.submitted.Store(true)
				}
				return v, err
			},
			Paused: l.approvals.paused,
		}),
	)
}

// placeholder stands for the realtime model in the agent.
type placeholder struct{ live *live }

func (p placeholder) Info() llm.Info {
	p.live.info.Lock()
	defer p.live.info.Unlock()
	info := p.live.info.Info
	info.Profile.Tools, info.Profile.ParallelTool, info.Profile.SystemInHistory = true, true, true
	return info
}

func (p placeholder) Generate(context.Context, *llm.Prompt) (*llm.Response, error) {
	return nil, llmUnsupported("a request outside of the conversation")
}

func (p placeholder) Stream(ctx context.Context, prompt *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) { _, err := p.Generate(ctx, prompt); yield(nil, err) }
}

// started reports whether there has been a conversation.
func (l *live) started() bool {
	select {
	case <-l.ready:
		return true
	default:
		return false
	}
}

// stopped is called when the run has ended.
func (l *live) stopped() {
	l.take()
	if l.stop != nil && !l.halted {
		l.halt()
	}
	l.ended = true
	l.leave()
	l.events.end()
	close(l.done)
}

// take waits until the goroutine of the run has the state. It keeps it while the
// agent prepares a step, and otherwise gives it back with leave.
func (l *live) take() {
	if !l.mine {
		l.state <- struct{}{}
		l.mine = true
	}
}

func (l *live) leave() {
	if l.mine {
		l.mine = false
		<-l.state
	}
}

// do calls fn with the state of the session, for one of its methods. The context
// of the caller only limits the waiting; fn gets that of the run.
func (l *live) do(ctx context.Context, fn func(context.Context) error) error {
	select {
	case l.state <- struct{}{}:
	case <-ctx.Done():
		return context.Cause(ctx)
	}
	defer func() {
		<-l.state
		select {
		case l.nudged <- struct{}{}:
		default:
		}
	}()
	if l.ended {
		return io.ErrClosedPipe
	}
	return fn(l.ctx)
}

// look returns the conversation, also while the session ends. That fails only
// if the agent waits for the caller in the middle of a step.
func (l *live) look() (llm.History, bool) {
	stuck := make(chan struct{})
	stop := context.AfterFunc(l.work, func() { time.AfterFunc(2*hangUpTimeout, func() { close(stuck) }) })
	defer stop()
	select {
	case l.state <- struct{}{}:
	case <-stuck:
		return nil, false
	}
	defer func() { <-l.state }()
	return l.conversation(), true
}

// history is a hook that sees the conversation before each step. The end of the
// conversation is kept by the session until it is settled, so what the agent
// adds has to go there, too. The empty responses that ended the last steps go.
func (l *live) history(_ context.Context, h llm.History) (llm.History, error) {
	l.take() // until the loop goes on
	l.incoming = nil
	if n := len(h); n > 0 {
		if r, ok := h[n-1].(*llm.Request); ok { // it follows the response of the last step
			l.incoming, h = r, h[:n-1]
		}
	}
	h = slices.DeleteFunc(slices.Clone(h), func(m llm.Message) bool {
		r, ok := m.(*llm.Response)
		return ok && r.State == llm.Suspended && len(r.Parts) == 0
	})
	l.before = h
	return h, nil
}

// informed returns what hooks have added to the conversation since then, such
// as a new value of an agent.State.
func (l *live) informed() []llm.RequestPart {
	h, n := l.run.Messages(), len(l.before)
	if len(h) == 0 || len(h) < n {
		return nil
	}
	r, ok := h[len(h)-1].(*llm.Request)
	if !ok {
		return nil
	}
	known := 0
	if len(h) == n { // they are part of the last request
		if r, ok := l.before[n-1].(*llm.Request); ok {
			known = len(r.Parts)
		}
	}
	return r.Parts[min(known, len(r.Parts)):]
}

// arrived returns what the agent has prepared, without the empty text that
// started the run, and whether it asks for a response.
func (l *live) arrived() (parts []llm.RequestPart, question bool) {
	if l.incoming == nil {
		return nil, false
	}
	for _, p := range l.incoming.Parts {
		switch u := p.(type) {
		case *llm.UserPart:
			content := slices.DeleteFunc(slices.Clone(u.Content), func(c llm.Content) bool { return c == llm.Content(llm.Text("")) })
			if len(content) == 0 {
				continue
			}
			p, question = &llm.UserPart{Content: content, Time: u.Time}, true
		case *llm.ToolResultPart, *llm.RetryPart:
			question = true
		}
		parts = append(parts, p)
	}
	// Answers follow the calls, which are in the history of the run, and the rest
	// what has happened since.
	answers, rest := *l.incoming, *l.incoming
	answers.Parts, rest.Parts = nil, nil
	for _, p := range parts {
		if isAnswer(p) {
			answers.Parts = append(answers.Parts, p)
		} else {
			rest.Parts = append(rest.Parts, p)
		}
	}
	if len(answers.Parts) > 0 {
		l.entries = slices.Insert(l.entries, 0, &entry{request: &answers})
	}
	if len(rest.Parts) > 0 {
		l.entries = append(l.entries, &entry{request: &rest})
	}
	l.incoming = nil
	return parts, question
}

func isAnswer(p llm.RequestPart) bool {
	switch p.(type) {
	case *llm.ToolResultPart, *llm.RetryPart:
		return true
	}
	return false
}

// request is the hook that takes the place of requests to the model.
func (l *live) request(ctx context.Context, p *llm.Prompt, _ agent.RequestFunc) (*llm.Response, error) {
	l.take()
	l.ctx = ctx
	if l.ended {
		return nil, cmp.Or(l.failure, errors.New("realtime: the session ended before the model could respond"))
	}
	l.run = agent.RunFrom(ctx)
	switch {
	case p.Output != nil:
		return nil, llmUnsupported("structured output other than through tools; use llm.OutputTool")
	case p.WantsImage:
		return nil, llmUnsupported("output of images")
	case p.ToolChoice.Mode == llm.ChooseRequired:
		return nil, llmUnsupported("a tool choice of required, because it would hold for the whole conversation")
	}
	p = choose(p)
	if l.prompt == nil {
		if err := l.start(ctx, p); err != nil {
			return nil, err
		}
	} else {
		l.resume(ctx, p)
	}
	return l.loop(ctx)
}

// choose leaves out the tools that the model may not call.
func choose(p *llm.Prompt) *llm.Prompt {
	if p.ToolChoice.Mode != llm.ChooseNone && len(p.ToolChoice.Names) == 0 {
		return p
	}
	q := *p
	q.Tools = nil
	for _, t := range p.Tools {
		if slices.Contains(p.ToolChoice.Names, t.Name) {
			q.Tools = append(q.Tools, t)
		}
	}
	return &q
}

func (l *live) start(ctx context.Context, p *llm.Prompt) error {
	if o := llm.OptionsOf[*Options](p.Settings); o != nil {
		l.opts = *o
	}
	if err := l.opts.complete(); err != nil {
		return err
	}
	l.prompt = p
	l.play = newPlayer(&l.opts)
	l.mic.format, l.mic.keep = l.opts.Format, l.opts.KeepAudio
	l.work, l.stop = context.WithCancel(ctx)
	wire, hangUp := context.WithCancel(l.work)
	l.wire = wire
	l.wg.Go(func() {
		defer hangUp()
		select {
		case <-l.closing:
		case <-l.work.Done():
		}
	})
	l.used = map[string]bool{}
	for _, m := range p.Messages {
		if r, ok := m.(*llm.Response); ok {
			for _, c := range r.ToolCalls() {
				l.used[c.CallID] = true
			}
		}
	}
	l.mic.ctx, l.mic.cancel = context.WithCancel(l.wire)
	_, question := l.arrived()
	question = question || unanswered(p.Messages)
	conn, err := l.model.Connect(ctx, l.config())
	if err != nil {
		return err
	}
	l.use(conn)
	if err := l.run.Spend(llm.Usage{Requests: 1}); err != nil {
		return err
	}
	if question {
		l.add(nil, true)
	}
	close(l.ready)
	return nil
}

func unanswered(h llm.History) bool {
	if len(h) == 0 {
		return false
	}
	r, ok := h[len(h)-1].(*llm.Request)
	return ok && slices.ContainsFunc(r.Parts, func(p llm.RequestPart) bool { _, ok := p.(*llm.UserPart); return ok })
}

// resume goes on after the agent has prepared another step.
func (l *live) resume(ctx context.Context, p *llm.Prompt) {
	before := l.prompt
	l.prompt = p
	parts, question := l.arrived()
	parts = slices.Concat(l.held, l.informed(), parts)
	question = question || len(l.held) > 0 || l.mail
	l.held, l.output, l.mail = nil, nil, false
	if l.update(ctx, before) {
		l.deliver(parts, question)
	} else {
		l.asked = l.asked || question // and it learns the rest from the history
	}
}

// update tells the model how the prompt has changed. If that is only possible
// by connecting again, it does so and returns false.
func (l *live) update(ctx context.Context, before *llm.Prompt) bool {
	p := l.prompt
	if l.conn == nil || before.SystemText() == p.SystemText() && reflect.DeepEqual(before.Tools, p.Tools) &&
		reflect.DeepEqual(before.NativeTools, p.NativeTools) {
		return true
	}
	err := l.conn.Update(l.wire, p)
	if errors.Is(err, llm.ErrUnsupported) {
		l.redial(ctx, nil, false, nil)
		return false
	}
	if unusable(err) {
		l.trouble(err)
	}
	return true
}

func (l *live) config() *Config {
	p := *l.prompt
	p.Messages = l.conversation()
	return &Config{Options: l.opts, Prompt: &p}
}

func (l *live) use(conn Conn) {
	l.conn, l.voice, l.since = conn, nil, time.Now()
	if _, speaks, ok := conn.Formats(); ok {
		l.voice = newConverter(speaks, l.opts.Format)
	}
	l.mic.use(conn)
	l.wg.Go(l.mic.flush)
	l.wg.Go(func() {
		for {
			s, err := conn.Receive(l.work)
			select {
			case l.signals <- received{conn, s, err}:
			case <-l.work.Done():
				return
			}
			if err != nil {
				return
			}
		}
	})
}

// loop holds the conversation until the session ends or the agent has to
// prepare another step, for which it returns an empty response.
func (l *live) loop(ctx context.Context) (*llm.Response, error) {
	timer := time.NewTimer(time.Hour)
	defer timer.Stop()
	for {
		l.play.settle(false)
		l.record(0)
		l.run.Flush()
		l.collect()
		switch {
		case l.failure != nil || l.over:
			defer l.leave()
			return l.finish()
		case l.submitted.Load() && l.idle():
			l.over = true
			defer l.leave()
			return l.finish()
		case l.output != nil && l.idle() && !l.transcribing(l.outputAt()):
			l.record(l.outputAt())
			out := l.entries[0].response // what has happened since stays behind it
			l.entries = l.entries[1:]
			l.asked = false
			out.told = true
			// If that is the end, the run only waits for work in the background,
			// which can use the session.
			defer l.leave()
			return (&entry{response: out}).messages(false)[0].(*llm.Response), nil
		case l.restep && l.idle() && l.output == nil && !(l.learned && l.transcribing(l.learnedAt())):
			l.restep = false
			if l.learned { // it has to be in the history
				l.record(l.learnedAt())
				l.learned = false
			}
			return &llm.Response{State: llm.Suspended}, nil
		case l.expiring && l.conn != nil && l.quiet():
			l.redial(ctx, nil, true, nil)
		}

		// Some things happen without a signal: audio is played, transcripts do
		// not come, tools have events to deliver, nobody speaks.
		switch {
		case l.running > 0 || len(l.entries) > 0 || !l.owed.IsZero():
			timer.Reset(100 * time.Millisecond)
		case l.opts.KeepAudio:
			timer.Reset(time.Second)
		default:
			timer.Reset(time.Hour)
		}
		if !l.speaking && l.speechEnd == 0 && !l.opts.Turns.Manual {
			l.mic.quiet()
		}
		l.leave()
		happened := l.wait(ctx, timer.C)
		l.take()
		happened()
	}
}

// wait returns what has to be done because of the next thing that happens.
func (l *live) wait(ctx context.Context, tick <-chan time.Time) func() {
	select {
	case <-ctx.Done():
		return func() { l.failure = context.Cause(ctx) }
	case <-l.closing:
		return func() { l.over, l.hungUp = true, true }
	case r := <-l.signals:
		return func() {
			switch {
			case r.conn != l.conn: // it has been replaced
			case r.err != nil:
				l.lost(ctx, r.err)
			default:
				l.signal(ctx, r.signal)
			}
		}
	case r := <-l.results:
		return func() { l.finished(ctx, r) }
	case d := <-l.dialed:
		return func() { l.connected(ctx, d) }
	case <-l.nudged:
	case <-l.play.progress:
	case <-l.run.Changed():
	case <-tick:
		return func() {
			if !l.owed.IsZero() && !l.speaking && l.current == nil && time.Since(l.owed) > responseWait {
				l.owed = time.Time{}
				l.deliver(nil, true)
			}
		}
	}
	return func() {}
}

// idle reports whether no tool is running.
func (l *live) idle() bool { return l.running == 0 && len(l.queue) == 0 }

// outputAt returns the index of the entry whose response has the output.
func (l *live) outputAt() int {
	return slices.IndexFunc(l.entries, func(e *entry) bool { return e == l.output })
}

// learnedAt returns the end of the entries that have results which the agent
// has to know before it prepares another step.
func (l *live) learnedAt() int {
	for i, e := range slices.Backward(l.entries) {
		if e.response != nil && slices.ContainsFunc(e.response.calls, func(c *call) bool { return c.result != nil && len(c.result.Meta) > 0 }) {
			return i + 1
		}
	}
	return 0 // they are in the history already
}

// quiet reports whether nobody speaks or is about to, and no tool is running.
func (l *live) quiet() bool {
	return l.idle() && !l.speaking && !l.asked && l.current == nil && !slices.ContainsFunc(l.entries, func(e *entry) bool {
		return e.waits() || e.response != nil && !e.response.cut && !l.heard(e.response)
	})
}

// collect looks for messages that were queued with the run, such as the result
// of background work. The agent gives them to the model in its next step.
func (l *live) collect() {
	some := false
	for _, m := range l.run.Queued() {
		some = some || !m.Idle || l.quiet() && l.run.Promote(m.ID)
	}
	switch {
	case !some:
	case l.idle() || l.output != nil:
		l.restep, l.mail = true, true
	default:
		// There is no step before the tools have returned, which can take long,
		// above all if somebody has to approve them.
		for _, m := range l.run.Deliver() {
			m.Request.Time = time.Now()
			l.entries = append(l.entries, &entry{request: m.Request})
			l.deliver(m.Request.Parts, true)
		}
	}
}

func (l *live) emit(ev agent.Event) { l.run.Emit(ev) }

func (l *live) trouble(err error) { l.emit(&Trouble{Err: err}) }

// transcribing reports whether a transcript is still expected for one of the
// first n entries.
func (l *live) transcribing(n int) bool {
	return slices.ContainsFunc(l.entries[:n], func(e *entry) bool { return e.request != nil && e.waits() })
}

func (l *live) signal(ctx context.Context, s *Signal) {
	switch s.Kind {
	case SpeechBegins:
		if l.speechEnd == 0 || s.Offset > l.speechEnd+3*time.Second { // or else it goes on
			l.speechAt = s.Offset
		}
		l.speaking, l.turning, l.speechEnd = true, true, 0
		if l.current != nil {
			l.current.hasty = false
		}
		if s.Offset == 0 && l.opts.KeepAudio {
			l.speechAt = max(0, l.mic.now()-500*time.Millisecond)
		}
		l.emit(&SpeechStarted{})
		if !l.opts.Turns.Uninterrupted {
			if l.asked { // if the speech turns out to be nothing, the question is still open
				l.owed = time.Now()
			}
			if err := l.interrupt(true); err != nil {
				l.trouble(err)
			}
		}
	case SpeechEnds:
		l.speaking, l.speechEnd = false, s.Offset
		if !l.owed.IsZero() {
			l.owed = time.Now()
		}
		l.emit(&SpeechStopped{})
	case TurnTaken:
		l.turn(s)
	case Transcript:
		l.transcript(s)
	case ResponseBegins:
		l.respond(s)
	case Speech, SpeechText, Text, Part, ResponseEnds:
		if l.current == nil {
			l.respond(s)
		}
		if s.Kind == ResponseEnds {
			l.responded(ctx, s)
		} else {
			l.piece(l.current, s)
		}
	case CallsCancelled:
		for _, e := range l.entries {
			if e.response == nil {
				continue
			}
			for _, c := range e.response.calls {
				if slices.Contains(s.Calls, c.id) && c.result == nil {
					c.cancelled = true
					if c.cancel != nil {
						c.cancel()
					}
				}
			}
		}
	case Interrupted:
		if err := l.interrupt(true); err != nil {
			l.trouble(err)
		}
	case Truncated:
		l.truncated(s)
	case Played:
		for _, e := range l.entries {
			if e.response != nil && e.response.done {
				e.response.played = true
			}
		}
	case Expiring:
		l.expiring = true
	case Problem:
		l.trouble(s.Err)
	}
}

// add adds to the conversation of the model. If there is no connection, that
// happens when there is one again.
func (l *live) add(parts []llm.RequestPart, respond bool) error {
	asked, owed := l.asked, l.owed
	if respond && l.speaking { // the model must not talk over the person
		l.owed, respond = time.Now(), false
	}
	l.asked = l.asked || respond
	if l.conn == nil {
		l.unsent = append(l.unsent, parts...)
		return nil
	}
	if len(parts) == 0 && !respond {
		return nil
	}
	err := l.conn.Add(l.wire, l.known(parts), respond)
	if r, ok := errors.AsType[*replacedError](err); ok {
		l.trouble(r.err)
		return nil
	}
	switch {
	case unusable(err):
		l.asked, l.owed = asked, owed
		return err
	case err != nil:
		l.unsent = append(l.unsent, parts...)
	}
	return nil
}

// replacedError is returned by a [Conn] that has added something, but not
// exactly what it was given.
type replacedError struct{ err error }

func (e *replacedError) Error() string { return e.err.Error() }

// deliver is add for what does not come from a method of the session, so that
// there is nobody to return an error to.
func (l *live) deliver(parts []llm.RequestPart, respond bool) {
	if l.add(parts, respond) == nil {
		return
	}
	// The model cannot take one of the parts. The others have to arrive, above
	// all the results of its calls, because it waits for them.
	var answers []llm.RequestPart
	some := false
	for _, p := range parts {
		if isAnswer(p) {
			answers = append(answers, p)
		} else if err := l.add([]llm.RequestPart{p}, false); err != nil {
			l.trouble(err)
		} else {
			some = true
		}
	}
	if err := l.add(answers, respond && (some || len(answers) > 0)); err != nil {
		l.trouble(err)
	}
}

// known returns the parts with the IDs of calls that the connection knows.
func (l *live) known(parts []llm.RequestPart) []llm.RequestPart {
	if len(l.names) == 0 {
		return parts
	}
	parts = slices.Clone(parts)
	for i, p := range parts {
		if r, ok := p.(*llm.ToolResultPart); ok && l.names[r.CallID] != "" {
			r = new(*r)
			r.CallID = l.names[r.CallID]
			parts[i] = r
		}
	}
	return parts
}

// loader is a [Model] that has to be given images with their data.
type loader interface {
	load(ctx context.Context, content []llm.Content) ([]llm.Content, error)
}

// load gets what the model does not get itself. Nothing else has to wait for
// that, as it happens before the session is involved.
func (l *live) load(ctx context.Context, content []llm.Content) ([]llm.Content, error) {
	l.info.Lock()
	m, ok := l.info.model.(loader)
	l.info.Unlock()
	if !ok {
		return content, nil
	}
	return m.load(ctx, content)
}

func (l *live) send(ctx context.Context, content []llm.Content, respond bool) error {
	if len(content) == 0 {
		return errors.New("realtime: nothing to send")
	}
	loaded, err := l.load(ctx, content)
	if err != nil {
		return err
	}
	return l.do(ctx, func(context.Context) error {
		now := time.Now()
		if err := l.add([]llm.RequestPart{&llm.UserPart{Content: loaded, Time: now}}, respond); err != nil {
			return err
		}
		l.entries = append(l.entries, &entry{request: &llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: content, Time: now}}, Time: now}})
		return nil
	})
}

func (l *live) commit(context.Context) error {
	if !l.opts.Turns.Manual {
		return errors.New("realtime: Commit needs the option Turns.Manual")
	}
	if l.conn == nil {
		l.committed = true
		return nil
	}
	l.mic.flush() // the audio comes first
	if err := l.conn.Commit(l.wire); unusable(err) {
		return err
	}
	l.asked = true
	return nil
}

func (l *live) show(ctx context.Context, image *llm.File) error {
	loaded, err := l.load(ctx, []llm.Content{image})
	if err != nil {
		return err
	}
	return l.do(ctx, func(context.Context) error {
		if l.conn == nil {
			return nil
		}
		return l.conn.Show(l.wire, loaded[0].(*llm.File))
	})
}

// hush is what the application calls to stop the model.
func (l *live) hush(context.Context) error {
	l.owed = time.Time{}
	return l.interrupt(false)
}

// interrupt stops the model and cuts what it has said to what has been heard.
// The model is told if there is something to stop, or if always is set.
func (l *live) interrupt(always bool) error {
	l.play.flush()
	var cuts []Cut
	any := l.asked || always
	for _, e := range l.entries {
		if r := e.response; r != nil && !r.cut && !l.heard(r) {
			any = true
			if c := l.cut(r); r.conn == l.conn {
				cuts = append(cuts, c...)
			}
		}
	}
	l.asked = false
	if !any || l.conn == nil {
		return nil
	}
	if err := l.conn.Interrupt(l.wire, cuts); unusable(err) {
		return err
	}
	return nil
}

// launch starts tool calls, as far as they can run at the same time.
func (l *live) launch(ctx context.Context) {
	tools := l.run.Tools()
	for len(l.queue) > 0 {
		c := l.queue[0]
		if c.cancelled {
			c.result, l.queue = aborted(c.part), l.queue[1:]
			continue
		}
		i := slices.IndexFunc(tools, func(t tool.Tool) bool { return t.Name == c.part.Tool })
		exclusive := i >= 0 && tools[i].Exclusive
		if l.running > 0 && (exclusive || l.exclusive) {
			return
		}
		l.queue = l.queue[1:]
		l.running++
		l.exclusive = exclusive
		work, cancel := context.WithCancel(ctx)
		c.cancel = cancel
		l.wg.Go(func() {
			defer cancel()
			result, err := l.perform(work, c.part)
			l.results <- finished{c, result, err}
		})
	}
}

func (l *live) perform(ctx context.Context, c *llm.ToolCallPart) (*llm.ToolResultPart, error) {
	for {
		result, err := l.run.Perform(ctx, c)
		paused, ok := errors.AsType[*agent.Paused](err)
		if !ok {
			return result, err
		}
		if err := l.approvals.wait(ctx, paused.Calls); err != nil {
			return nil, err
		}
	}
}

// finished deals with the result of a tool.
func (l *live) finished(ctx context.Context, f finished) {
	l.running--
	c := f.call
	if f.err != nil && !c.cancelled {
		l.failure = f.err
		return
	}
	c.result = f.result
	if c.cancelled {
		c.result = aborted(c.part)
	}
	l.learned = l.learned || len(c.result.Meta) > 0
	if !c.cancelled {
		rest := slices.ContainsFunc(c.response.calls, func(c *call) bool { return c.result == nil })
		switch {
		case !rest && l.idle():
			// As in any run, the agent prepares the next step after tools have
			// run. The model gets the result together with what is new.
			l.held = append(l.held, c.result)
			l.restep = true
		default:
			l.deliver([]llm.RequestPart{c.result}, !rest)
		}
	}
	l.launch(ctx)
}

// lost deals with the end of a connection.
func (l *live) lost(ctx context.Context, err error) {
	if errors.Is(err, io.EOF) {
		l.over = true
		return
	}
	if time.Since(l.since) > stableAfter {
		l.losses = 0
	}
	l.losses++
	if l.opts.Reconnects < 0 || hopeless(err) || l.losses > l.opts.Reconnects {
		l.failure = fmt.Errorf("realtime: the connection was lost: %w", err)
		return
	}
	l.redial(ctx, err, true, nil)
}

// redial replaces the connection. same says that the provider may continue the
// conversation it has; otherwise it learns it from the history. s is set if it is
// for [Session.Switch].
func (l *live) redial(ctx context.Context, cause error, same bool, s *switching) {
	old, remote := l.conn, l.remote()
	if r := l.current; r != nil {
		l.breakOff(ctx, r, remote)
	}
	if old != nil {
		l.wg.Go(func() { old.Close() })
	}
	l.conn, l.expiring, l.speaking, l.turning = nil, false, false, false
	l.mic.use(nil)
	for _, e := range l.entries {
		e.until = time.Time{} // no more transcripts will come
	}
	config := l.config()
	config.Restores = s == nil
	if same {
		config.Lost, config.Unsent = old, l.known(slices.Concat(l.unsent, l.held))
	}
	if !same || !remote { // or else the call at the provider goes on
		l.names = nil
	}
	// What waits to be sent is part of the history now.
	l.asked = l.asked || len(l.held) > 0 || !l.owed.IsZero()
	l.unsent, l.held, l.owed = nil, nil, time.Time{}
	l.dialing = true
	model, started := l.model, time.Now()
	ctx, cancel := context.WithCancel(l.work)
	stop := func() bool { return true }
	if s != nil {
		stop = context.AfterFunc(s.ctx, cancel)
	}
	l.wg.Go(func() {
		defer cancel()
		defer stop()
		conn, err := model.Connect(ctx, config)
		for try := 1; err != nil && !hopeless(err) && try < l.opts.Reconnects && ctx.Err() == nil; try++ {
			select {
			case <-time.After(min(5*time.Second, 125*time.Millisecond<<min(try, 6))):
				conn, err = model.Connect(ctx, config)
			case <-ctx.Done():
			}
		}
		select {
		case l.dialed <- dialed{conn, err, config.Prompt, cause, started, s}:
		case <-l.work.Done():
			if err == nil {
				conn.Close()
			}
		}
	})
}

func (l *live) connected(ctx context.Context, d dialed) {
	l.dialing = false
	if s := d.switching; s != nil {
		if d.err == nil && s.ctx.Err() != nil { // the caller has been told that it has failed
			d.err = context.Cause(s.ctx)
			l.wg.Go(func() { d.conn.Close() })
		}
		if d.err != nil {
			l.setModel(s.before)
			l.redial(ctx, nil, false, nil)
		}
		s.result <- d.err
	} else if d.err != nil {
		l.failure = fmt.Errorf("realtime: restoring the connection: %w", d.err)
	}
	if d.err != nil {
		return
	}
	l.use(d.conn)
	l.emit(&Reconnected{Err: d.cause, After: time.Since(d.started)})
	if err := l.run.Spend(llm.Usage{Requests: 1}); err != nil {
		l.failure = err
		return
	}
	if !l.update(ctx, d.prompt) {
		return
	}
	unsent := l.unsent
	l.unsent = nil
	l.deliver(unsent, l.asked)
	if l.committed {
		l.committed = false
		if err := l.commit(ctx); err != nil {
			l.trouble(err)
		}
	}
}

// change implements [Session.Switch].
func (l *live) change(ctx context.Context, m Model) error {
	if m == nil {
		return errors.New("realtime: no model")
	}
	s := &switching{ctx: ctx, result: make(chan error, 1)}
	err := l.do(ctx, func(ctx context.Context) error {
		if l.dialing {
			return errors.New("realtime: the session is connecting already")
		}
		s.before = l.model
		l.setModel(m)
		l.redial(ctx, nil, false, s)
		return nil
	})
	if err != nil {
		return err
	}
	select {
	case err := <-s.result:
		return err
	case <-ctx.Done():
		return context.Cause(ctx)
	case <-l.work.Done():
		return io.ErrClosedPipe
	}
}

func (l *live) setModel(m Model) {
	l.model = m
	l.info.Lock()
	defer l.info.Unlock()
	l.info.Info, l.info.model = m.Info(), m
}

// halt stops everything the session has started.
func (l *live) halt() {
	l.halted = true
	l.mic.end()
	if l.conn != nil {
		closed := make(chan struct{})
		l.wg.Go(func() { l.conn.Close(); close(closed) })
		for open := true; open; {
			select {
			case <-l.signals: // the connection cannot be closed while something waits to be received
			case <-closed:
				open = false
			}
		}
	}
	if call, ok := l.model.(interface{ hangUp(context.Context) error }); ok && l.started() {
		ctx, cancel := context.WithTimeout(context.WithoutCancel(l.work), hangUpTimeout)
		if err := call.hangUp(ctx); err != nil {
			l.trouble(err)
		}
		cancel()
	}
	l.stop()
	for l.running > 0 {
		l.leave() // they can look at the conversation
		f := <-l.results
		l.take()
		l.running--
		if f.err == nil && !f.call.cancelled {
			f.call.result = f.result
		}
	}
	l.wg.Wait()
	l.play.end()
}

// finish ends the session and returns the last response of the run.
func (l *live) finish() (*llm.Response, error) {
	l.ended = true
	if l.hungUp || l.failure != nil { // nobody listens any more
		l.play.flush()
		for _, e := range l.entries {
			if r := e.response; r != nil && !r.cut && !l.heard(r) {
				l.cut(r)
			}
		}
	}
	for _, e := range l.entries {
		if e.response != nil {
			for _, c := range e.response.calls {
				if c.cancel != nil {
					c.cancel()
				}
			}
		}
	}
	l.halt()
	if r := l.current; r != nil {
		r.message.State = llm.Interrupted
		l.end(r)
	}
	if l.failure != nil {
		l.record(len(l.entries))
		return nil, l.failure
	}
	if l.submitted.Load() {
		l.record(len(l.entries))
		return nil, errSubmitted
	}

	// What the model said last is the output, if that can be text.
	last := &llm.Response{}
	if n := len(l.entries); n > 0 && l.entries[n-1].response != nil && len(l.entries[n-1].response.calls) == 0 {
		if m := l.entries[n-1].messages(true); len(m) > 0 {
			if r := l.entries[n-1].response; !r.told {
				l.tell(r)
			}
			last, l.entries = m[0].(*llm.Response), l.entries[:n-1]
		}
	}
	l.record(len(l.entries))
	if l.prompt.NeedsTool {
		return nil, errors.New("realtime: the session ended before the model gave its output")
	}
	return last, nil
}
