package acp

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonrpc"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/kit/plan"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// Agent is an agent outside of this program. Set Command or Connect; everything
// else is optional.
//
// The connection is made when it is needed for the first time, shared by all
// threads, and made again for new threads after it was lost. Call Close in the
// end. Do not change the fields after the first use.
type Agent struct {
	// Command starts the agent. It serves as a template from which a new process
	// is started for every connection, so a context given to exec.CommandContext
	// has no effect. As usual, a nil Env passes on all environment variables of
	// this program. If Stderr is nil, its last lines are part of errors.
	Command *exec.Cmd
	// Connect makes the connection in any other way. The context ends with the
	// connection.
	Connect func(ctx context.Context) (io.ReadWriteCloser, error)

	// Workspace is where the agent reads and writes files and runs commands, as
	// far as it leaves that to this program. Most agents also work on their own.
	// By default nothing of this is offered to it.
	Workspace workspace.Workspace
	// Permit answers when the agent asks for permission. It returns the ID of one
	// of the options, or "" to reject the call. An error ends the turn. It is
	// called while [Thread.Stream] or [Thread.Run] is running, maybe several
	// times at once, with a context that has the values of theirs. Without
	// Permit everything is rejected.
	Permit func(ctx context.Context, p *Permission) (option string, err error)

	// Login is the ID of the way to log in that is used if the agent requires a
	// login. Without it the error says which ones there are.
	Login string
	// Name and Version tell the agent what program this is.
	Name, Version string
	// MaxBytes limits the size of a message, and how much is kept of a turn. The
	// default is 64 MiB.
	MaxBytes int

	mu     sync.Mutex
	link   *link // the current one
	closed bool
	links  sync.WaitGroup
}

// ThreadOptions say how a thread begins.
type ThreadOptions struct {
	// Dir is the absolute path of the directory to work in. By default it is that
	// of [Agent.Workspace], or the current one of this program.
	Dir string
	// Dirs are further directories that belong to the project.
	Dirs []string
	// ID continues an earlier thread, if the agent keeps them.
	ID string
	// Instructions are added to those the agent has.
	Instructions string
	// Servers are MCP servers for the agent to use.
	Servers []MCPServer
	// Settings chooses values for settings of the agent, by their IDs: its model,
	// for example. A wrong one is an error that lists what there is. If the agent
	// has modes and no settings, the setting is called "mode".
	Settings map[string]string
}

// Thread is a conversation with an [Agent]. The agent remembers it.
type Thread struct {
	// ID identifies the thread, to continue it later with [ThreadOptions].
	ID string

	agent *Agent
	link  *link

	mu        sync.Mutex
	turn      *clientTurn // the current one
	err       error       // why the thread cannot be used any more
	terminals map[string]*terminal
	next      int // number of terminals so far
}

// Update is something the agent does. One of the fields is set.
type Update struct {
	Text    string    // a piece of what it says
	Thought string    // a piece of what it thinks
	File    *llm.File // something it shows
	// Call is a tool call as it is now, when it has begun or changed.
	Call *ToolCall
	Plan *plan.Plan
	// Usage says how full the context of the agent is.
	Usage *Usage
	// Stop is why the turn has ended, such as [EndTurn]. This is the last update.
	Stop string
}

// EventKind implements [agent.Event]. Updates are events of the run that has
// called the agent as a tool.
func (*Update) EventKind() string { return "acp_update" }

// Usage is what an agent tells about its context.
type Usage struct {
	Tokens int // in use
	Window int // how many there can be
	// Cost is that of the whole thread, or 0 if it is not known.
	Cost     float64
	Currency string // such as USD
}

// Reply is the result of a turn.
type Reply struct {
	// Text is what the agent has said after its last tool call.
	Text string
	// Stop is why the turn has ended, such as [EndTurn].
	Stop string
}

// Permission is a question of an agent whether it may do something.
type Permission struct {
	Thread  *Thread
	Call    ToolCall
	Options []PermissionOption
}

// PermissionOption is a possible answer.
type PermissionOption struct {
	ID   string `json:"optionId"`
	Name string `json:"name"`
	Kind string `json:"kind"` // such as [AllowOnce]
}

// Allow returns the ID of the option that allows only this call, or "" if there
// is none, which rejects it.
func (p *Permission) Allow() string { return p.option(AllowOnce) }

func (p *Permission) option(kind string) string {
	for _, o := range p.Options {
		if o.Kind == kind {
			return o.ID
		}
	}
	return ""
}

// Close ends all threads and the connection. The program gets some seconds to
// end by itself.
func (a *Agent) Close() error {
	a.mu.Lock()
	a.closed = true
	l := a.link
	a.mu.Unlock()
	if l != nil {
		l.stop()
	}
	a.links.Wait()
	return nil
}

// connect returns the connection, and makes one if necessary.
func (a *Agent) connect(ctx context.Context) (*link, error) {
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return nil, errors.New("the agent was closed")
	}
	if a.link == nil || a.link.ctx.Err() != nil {
		l := &link{agent: a, ready: make(chan struct{}), ended: make(chan struct{}), threads: map[string]*Thread{}}
		l.ctx, l.cancel = context.WithCancel(context.Background()) // others may use it after ctx is done
		a.link = l
		a.links.Go(l.run)
	}
	l := a.link
	a.mu.Unlock()
	select {
	case <-l.ready:
		return l, l.err
	case <-ctx.Done():
		return nil, context.Cause(ctx)
	}
}

// Open begins a thread, or continues one.
func (a *Agent) Open(ctx context.Context, o ThreadOptions) (*Thread, error) {
	t, err := a.open(ctx, o)
	if err != nil {
		return nil, fmt.Errorf("acp: opening a thread: %w", err)
	}
	return t, nil
}

func (a *Agent) open(ctx context.Context, o ThreadOptions) (*Thread, error) {
	l, err := a.connect(ctx)
	if err != nil {
		return nil, err
	}
	if _, err := l.thread(o.ID); err == nil {
		return nil, fmt.Errorf("the thread %s is already open", o.ID)
	}
	method, in, err := l.request(ctx, &o)
	if err != nil {
		return nil, err
	}
	var out sessionResponse
	err = l.call(ctx, method, in, &out)
	if e, ok := errors.AsType[*jsonrpc.Error](err); ok && e.Code == codeLogin {
		if err := l.login(ctx); err != nil {
			return nil, err
		}
		err = l.call(ctx, method, in, &out)
	}
	if err != nil {
		return nil, err
	}
	t := &Thread{ID: cmp.Or(o.ID, out.SessionID), agent: a, link: l, terminals: map[string]*terminal{}}
	l.mu.Lock()
	taken := t.ID == "" || l.threads[t.ID] != nil
	if !taken {
		l.threads[t.ID] = t
	}
	l.mu.Unlock()
	if taken {
		return nil, fmt.Errorf("the ID %q is empty or in use", t.ID)
	}
	if err := t.choose(ctx, &out, o.Settings); err != nil {
		t.Close()
		return nil, err
	}
	return t, nil
}

// request returns the request that opens a thread. What the agent does not
// support is refused.
func (l *link) request(ctx context.Context, o *ThreadOptions) (method string, in *sessionRequest, err error) {
	can := &l.info.AgentCapabilities
	in = &sessionRequest{SessionID: o.ID, Dir: o.Dir, Dirs: o.Dirs, MCPServers: []mcpServer{}}
	if in.Dir == "" && l.agent.Workspace != nil {
		info, err := l.agent.Workspace.Info(ctx)
		if err != nil {
			return "", nil, err
		}
		in.Dir = info.Dir
	} else if in.Dir == "" {
		if in.Dir, err = os.Getwd(); err != nil {
			return "", nil, err
		}
	}
	for _, dir := range append([]string{in.Dir}, o.Dirs...) {
		if !filepath.IsAbs(dir) && !strings.HasPrefix(dir, "/") {
			return "", nil, fmt.Errorf("%q is not an absolute path", dir)
		}
	}
	switch {
	case o.ID == "":
		method = "session/new"
	case can.Session.Resume != nil:
		method = "session/resume"
	case can.LoadSession:
		method = "session/load"
	default:
		return "", nil, llm.Unsupportedf("the agent cannot continue threads")
	}
	if len(o.Dirs) > 0 && can.Session.AdditionalDirectories == nil {
		return "", nil, llm.Unsupportedf("the agent cannot work in several directories")
	}
	if o.Instructions != "" {
		if can.Session.SystemPrompt == nil {
			return "", nil, llm.Unsupportedf("the agent does not take instructions")
		}
		in.SystemPrompt = &systemPrompt{Mode: "append", Content: []block{textBlock(o.Instructions)}}
	}
	for _, s := range o.Servers {
		m := mcpServer{Name: s.Name}
		if s.URL == "" {
			args, env := append([]string{}, s.Args...), pairs(s.Env)
			m.Command, m.Args, m.Env = s.Command, &args, &env
		} else {
			headers := pairs(s.Header)
			m.URL, m.Headers, m.Type = s.URL, &headers, "http"
			if s.SSE {
				m.Type = "sse"
			}
			if s.SSE && !can.MCP.SSE || !s.SSE && !can.MCP.HTTP {
				return "", nil, llm.Unsupportedf("the agent cannot use the MCP server %s: it does not know the transport %s", s.Name, m.Type)
			}
		}
		in.MCPServers = append(in.MCPServers, m)
	}
	return method, in, nil
}

func pairs(m map[string]string) []nameValue {
	out := []nameValue{}
	for _, name := range slices.Sorted(maps.Keys(m)) {
		out = append(out, nameValue{name, m[name]})
	}
	return out
}

func (l *link) login(ctx context.Context) error {
	id := l.agent.Login
	if id == "" {
		var ways []string
		for _, m := range l.info.AuthMethods {
			ways = append(ways, fmt.Sprintf("%q (%s)", m.ID, m.Name))
		}
		return fmt.Errorf("%w; the agent offers: %s", ErrLoginRequired, cmp.Or(strings.Join(ways, ", "), "nothing"))
	}
	if err := l.call(ctx, "authenticate", map[string]string{"methodId": id}, nil); err != nil {
		return fmt.Errorf("logging in: %w", err)
	}
	return nil
}

// choose sets the settings, in the order in which the agent has them: what can
// be chosen for one may depend on those before it.
func (t *Thread) choose(ctx context.Context, state *sessionResponse, want map[string]string) error {
	left := maps.Clone(want)
	if mode, ok := left["mode"]; ok && len(state.Options) == 0 && state.Modes != nil {
		if err := t.link.call(ctx, "session/set_mode", map[string]string{"sessionId": t.ID, "modeId": mode}, nil); err != nil {
			return fmt.Errorf("the mode %q: %w; there are: %s", mode, err, state.Modes)
		}
		delete(left, "mode")
	}
	for len(left) > 0 {
		i := slices.IndexFunc(state.Options, func(o configOption) bool { _, ok := left[o.ID]; return ok })
		if i < 0 {
			var ids []string
			for _, o := range state.Options {
				ids = append(ids, o.ID)
			}
			return fmt.Errorf("the agent has no setting %q; there are: %s", slices.Sorted(maps.Keys(left))[0], cmp.Or(strings.Join(ids, ", "), "none"))
		}
		o := &state.Options[i]
		in := map[string]string{"sessionId": t.ID, "configId": o.ID, "value": left[o.ID]}
		if !slices.Contains(o.values(), left[o.ID]) {
			return fmt.Errorf("the setting %q has no value %q; there are: %s", o.ID, left[o.ID], strings.Join(o.values(), ", "))
		}
		delete(left, o.ID)
		var out sessionResponse
		if err := t.link.call(ctx, "session/set_config_option", in, &out); err != nil {
			return fmt.Errorf("the setting %q: %w", in["configId"], err)
		}
		state.Options = out.Options
	}
	return nil
}

func (m *modes) String() string {
	var ids []string
	for _, x := range m.Available {
		ids = append(ids, x.ID)
	}
	return strings.Join(ids, ", ")
}

func (o *configOption) values() []string {
	var out []string
	for _, v := range o.Options {
		if v.Group == "" {
			out = append(out, v.Value)
		}
		for _, v := range v.Options {
			out = append(out, v.Value)
		}
	}
	return out
}

// Close ends the thread. An agent that keeps threads can still continue it.
func (t *Thread) Close() error {
	t.mu.Lock()
	busy := t.turn != nil
	closed := t.err != nil
	if !busy {
		t.err = cmp.Or(t.err, errors.New("the thread was closed"))
	}
	t.mu.Unlock()
	if busy {
		return errors.New("acp: closing a thread that is in use")
	}
	l := t.link
	l.mu.Lock()
	delete(l.threads, t.ID)
	l.mu.Unlock()
	t.release()
	if closed || l.info.AgentCapabilities.Session.Close == nil || l.ctx.Err() != nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(l.ctx, giveUp)
	defer cancel()
	if err := l.call(ctx, "session/close", sessionID{t.ID}, nil); err != nil {
		return fmt.Errorf("acp: closing a thread: %w", err)
	}
	return nil
}

// clientTurn is the work of the agent on one prompt.
type clientTurn struct {
	ctx    context.Context
	cancel context.CancelCauseFunc
	limit  int
	news   chan struct{} // has an element if something was added to queue

	// The mutex of the thread protects the following.
	queue  []*Update
	queued int // size of the messages in queue
	calls  map[string]*ToolCall
	kept   int // size of calls
}

// Stream sends a message to the agent and returns what it does. The last update
// says why it has stopped. Leaving the loop, or the end of ctx, cancels the
// turn: Stream then waits a few seconds for the agent to stop, and if it does
// not, the thread cannot be used any more. There can only be one turn at a time.
func (t *Thread) Stream(ctx context.Context, prompt string, more ...llm.Content) iter.Seq2[*Update, error] {
	return func(yield func(*Update, error) bool) {
		if err := t.stream(ctx, prompt, more, yield); err != nil {
			yield(nil, fmt.Errorf("acp: %w", err))
		}
	}
}

// stream returns an error unless the caller does not want to hear more.
func (t *Thread) stream(ctx context.Context, prompt string, more []llm.Content, yield func(*Update, error) bool) error {
	in := struct {
		sessionID
		Prompt []block `json:"prompt"`
	}{sessionID: sessionID{t.ID}}
	var err error
	if in.Prompt, err = t.link.blocks(prompt, more); err != nil {
		return err
	}
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	turn := &clientTurn{limit: cmp.Or(t.agent.MaxBytes, defaultMaxBytes), news: make(chan struct{}, 1), calls: map[string]*ToolCall{}}
	turn.ctx, turn.cancel = context.WithCancelCause(ctx)
	defer turn.cancel(nil)
	t.mu.Lock()
	if err = t.err; err == nil && t.turn != nil {
		err = errors.New("the agent is still busy with the last prompt")
	}
	if err == nil {
		t.turn = turn
	}
	t.mu.Unlock()
	if err != nil {
		return err
	}
	defer func() {
		t.mu.Lock()
		t.turn = nil
		t.mu.Unlock()
	}()

	var out struct {
		Stop string `json:"stopReason"`
	}
	answer := make(chan error, 1)
	late, abandon := context.WithCancel(context.WithoutCancel(ctx)) // the agent answers after a cancellation too
	var asking sync.WaitGroup
	defer asking.Wait()
	defer abandon()
	asking.Go(func() { answer <- t.link.call(late, "session/prompt", &in, &out) })

	// stop cancels the turn and waits for its end.
	stop := func() {
		turn.cancel(nil) // for questions that are open
		ctx, cancel := context.WithTimeout(late, giveUp)
		defer cancel()
		if t.link.conn.Notify(ctx, "session/cancel", sessionID{t.ID}) == nil {
			select {
			case <-answer:
				return
			case <-ctx.Done():
			}
		}
		t.mu.Lock()
		t.err = errors.New("the agent did not stop when it was told to")
		t.mu.Unlock()
	}
	for {
		var ended bool
		select {
		case <-turn.news:
		case err = <-answer:
			ended = true // and everything that was sent before is in the queue
		case <-turn.ctx.Done():
			stop()
			return context.Cause(turn.ctx)
		}
		t.mu.Lock()
		queue := turn.queue
		turn.queue, turn.queued = nil, 0
		t.mu.Unlock()
		for _, u := range queue {
			if !yield(u, nil) {
				if !ended {
					stop()
				}
				return nil
			}
		}
		if ended && turn.ctx.Err() != nil {
			return context.Cause(turn.ctx)
		} else if ended && err != nil {
			return err
		} else if ended {
			yield(&Update{Stop: out.Stop}, nil)
			return nil
		}
	}
}

// blocks returns a prompt in the form of the protocol.
func (l *link) blocks(prompt string, more []llm.Content) ([]block, error) {
	can := &l.info.AgentCapabilities.Prompt
	var out []block
	for _, c := range append([]llm.Content{llm.Text(prompt)}, more...) {
		if f, ok := c.(*llm.File); ok && len(f.Data) == 0 && f.URL == "" {
			return nil, llm.Unsupportedf("the agent cannot get %s, which has neither data nor a URL", f.Label())
		}
		b, ok := toBlock(c)
		if !ok {
			continue // empty text
		}
		if b.Type == "image" && !can.Image || b.Type == "audio" && !can.Audio || b.Type == "resource" && !can.EmbeddedContext {
			return nil, llm.Unsupportedf("the agent does not understand %s", c.(*llm.File).Label())
		}
		out = append(out, b)
	}
	if len(out) == 0 {
		return nil, errors.New("the prompt is empty")
	}
	return out, nil
}

// Run sends a message to the agent and waits until it has done its work.
func (t *Thread) Run(ctx context.Context, prompt string, more ...llm.Content) (*Reply, error) {
	return t.run(ctx, prompt, more, func(*Update) {})
}

func (t *Thread) run(ctx context.Context, prompt string, more []llm.Content, seen func(*Update)) (*Reply, error) {
	limit := cmp.Or(t.agent.MaxBytes, defaultMaxBytes)
	var text strings.Builder
	last, out := "", &Reply{}
	calls := map[string]bool{}
	for u, err := range t.Stream(ctx, prompt, more...) {
		if err != nil {
			return nil, err
		}
		seen(u)
		if u.Call != nil && !calls[u.Call.ID] {
			calls[u.Call.ID] = true
			if strings.TrimSpace(text.String()) != "" {
				last = text.String()
			}
			text.Reset()
		}
		if text.WriteString(u.Text); text.Len() > limit {
			return nil, errors.New("acp: the agent says too much")
		}
		out.Stop = u.Stop
	}
	if out.Text = text.String(); strings.TrimSpace(out.Text) == "" {
		out.Text = last
	}
	return out, nil
}

// push takes an update from the agent.
func (t *Thread) push(size int, m *sessionUpdate) {
	t.mu.Lock()
	defer t.mu.Unlock()
	turn := t.turn
	if turn == nil {
		return // such as the repetition of what was said before
	}
	u := &Update{}
	switch m.Update {
	case "agent_message_chunk", "agent_thought_chunk":
		c, ok := m.block().shown()
		switch {
		case !ok:
			return
		case c.File != nil:
			u.File = c.File
		case m.Update == "agent_message_chunk":
			u.Text = c.Text
		default:
			u.Thought = c.Text
		}
	case "tool_call", "tool_call_update":
		if m.ID == "" {
			return
		}
		u.Call = turn.call(m.toolCall())
	case "plan", "plan_update":
		if u.Plan = m.plan(); u.Plan == nil {
			return
		}
	case "usage_update":
		u.Usage = &Usage{Tokens: m.Used, Window: m.Size, Cost: m.Cost.Amount, Currency: m.Cost.Currency}
	default:
		return
	}
	turn.queue = append(turn.queue, u)
	if turn.queued += size; turn.queued > turn.limit || turn.kept > turn.limit {
		turn.cancel(errors.New("the agent sends more than can be kept"))
	}
	select {
	case turn.news <- struct{}{}:
	default:
	}
}

// call brings a tool call up to date and returns a copy.
func (t *clientTurn) call(m *toolCall) *ToolCall {
	c := &ToolCall{ID: m.ID, Kind: Other, Status: Pending}
	if old := t.calls[m.ID]; old != nil {
		t.kept -= old.size()
		*c = *old
	}
	c.apply(m)
	t.calls[m.ID] = c
	t.kept += c.size()
	return new(*c)
}

// size returns about how much memory a call takes.
func (c *ToolCall) size() int {
	n := 200 + len(c.ID) + len(c.Title) + len(c.Name) + len(c.Input) + len(c.Output) + 50*len(c.Locations)
	for _, x := range c.Content {
		n += 100 + len(x.Text)
		if x.File != nil {
			n += len(x.File.Data)
		}
		if x.Diff != nil {
			n += len(x.Diff.Old) + len(x.Diff.New)
		}
	}
	return n
}

// Tool returns a tool with which an agent of this module can give work to a.
// Every call begins a new thread, which ends with it, and returns
// [Reply.Text]. What happens meanwhile are events of type [*Update].
//
// The work of a does not count towards the limits of the run. If a asks for a
// permission, that goes to [Agent.Permit], where agent.RunFrom(ctx) is the run;
// the run cannot pause for it.
func (a *Agent) Tool(name, description string, o ThreadOptions, opts ...tool.Option) tool.Tool {
	return tool.New(name, description, func(ctx context.Context, in struct {
		Prompt string `json:"prompt" description:"The complete task. The agent does not see this conversation."`
	}) (tool.Result, error) {
		t, err := a.Open(ctx, o)
		if err != nil {
			return tool.Result{}, err
		}
		defer t.Close()
		run := agent.RunFrom(ctx)
		reply, err := t.run(ctx, in.Prompt, nil, func(u *Update) {
			if run != nil {
				run.Emit(u)
			}
		})
		if e, ok := errors.AsType[*jsonrpc.Error](err); ok {
			return tool.Result{}, llm.Failf("The agent has failed: %s", e.Message)
		}
		if err != nil {
			return tool.Result{}, err
		}
		out := tool.Result{Value: reply.Text, Meta: map[string]any{"thread": t.ID, "stop": reply.Stop}}
		switch reply.Stop {
		case EndTurn:
			if reply.Text == "" {
				out.Value = "The agent has finished without saying anything."
			}
		case Refusal, Cancelled:
			out.Failed = true
			fallthrough
		default: // a limit; what there is may still be useful
			out.Value = strings.TrimSpace(fmt.Sprintf("%s\n\n[The agent has stopped early: %s]", reply.Text, reply.Stop))
		}
		return out, nil
	}, opts...)
}

const defaultMaxBytes = 64 << 20

// link is a connection to an agent.
type link struct {
	agent  *Agent
	ctx    context.Context
	cancel context.CancelFunc
	ready  chan struct{} // closed when err and info are known
	err    error
	info   initializeResponse
	conn   *jsonrpc.Conn
	hangUp func() // closes the direction to the agent
	// wait and kill are for the program, if there is one.
	wait   func() error
	kill   func()
	stderr *tail
	ended  chan struct{} // closed when nothing is left of it
	last   string        // what the program has said in the end; known when ended is closed

	mu      sync.Mutex
	threads map[string]*Thread
	work    sync.WaitGroup // terminals
}

// run makes the connection and serves it until it ends.
func (l *link) run() {
	defer close(l.ended)
	defer l.cancel()
	r, w, err := l.dial()
	if err != nil {
		l.err = fmt.Errorf("connecting to the agent: %w", err)
		close(l.ready)
		return
	}
	l.conn = jsonrpc.New(r, w, l.handle)
	l.conn.MaxBytes = l.agent.MaxBytes
	l.hangUp = sync.OnceFunc(func() { w.Close() })
	var setup sync.WaitGroup
	setup.Go(func() {
		if err = l.initialize(); err == nil {
			close(l.ready)
			return
		}
		l.cancel()
	})
	l.conn.Serve(l.ctx)
	l.cancel()
	setup.Wait()
	l.hangUp()
	if l.wait != nil {
		t := time.AfterFunc(giveUp, l.kill)
		l.wait()
		t.Stop()
	}
	l.work.Wait()
	if l.stderr != nil {
		l.last = strings.TrimSpace(l.stderr.text())
	}
	if err != nil {
		if l.last != "" {
			err = fmt.Errorf("%w\n%s", err, l.last)
		}
		l.err = fmt.Errorf("connecting to the agent: %w", err)
		close(l.ready)
	}
}

// dial connects to the agent.
func (l *link) dial() (r io.ReadCloser, w io.WriteCloser, err error) {
	a := l.agent
	if (a.Command == nil) == (a.Connect == nil) {
		return nil, nil, errors.New("exactly one of Command and Connect has to be set")
	}
	if a.Connect != nil {
		conn, err := a.Connect(l.ctx)
		if err != nil {
			return nil, nil, err
		}
		return conn, conn, nil
	}
	c := a.Command
	cmd := &exec.Cmd{ // since a Cmd can be started only once
		Path: c.Path, Args: c.Args, Env: c.Env, Dir: c.Dir, Err: c.Err,
		Stderr: c.Stderr, ExtraFiles: c.ExtraFiles, SysProcAttr: c.SysProcAttr, WaitDelay: cmp.Or(c.WaitDelay, time.Second),
	}
	if cmd.Stderr == nil {
		l.stderr = &tail{limit: 4 << 10}
		cmd.Stderr = l.stderr
	}
	if w, err = cmd.StdinPipe(); err != nil {
		return nil, nil, err
	}
	if r, err = cmd.StdoutPipe(); err != nil {
		return nil, nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, nil, err
	}
	l.wait, l.kill = cmd.Wait, func() { cmd.Process.Kill() }
	return r, w, nil
}

func (l *link) initialize() error {
	ctx, cancel := context.WithTimeoutCause(l.ctx, time.Minute, errors.New("the agent does not answer"))
	defer cancel()
	a := l.agent
	in := initializeRequest{ProtocolVersion: protocolVersion, ClientInfo: &implementation{Name: cmp.Or(a.Name, "dachs"), Version: cmp.Or(a.Version, "0")}}
	if a.Workspace != nil {
		info, err := a.Workspace.Info(ctx)
		if err != nil {
			return err
		}
		can := &in.ClientCapabilities
		can.FS.Read, can.FS.Write, can.Terminal = true, true, len(info.Shell) > 0
	}
	if err := l.conn.Call(ctx, "initialize", &in, &l.info); err != nil {
		return err
	}
	if v := l.info.ProtocolVersion; v != protocolVersion {
		return llm.Unsupportedf("the agent speaks version %d of the protocol, and not %d", v, protocolVersion)
	}
	return nil
}

// stop ends the connection. The program ends when its input does, or is killed.
func (l *link) stop() {
	select {
	case <-l.ready:
		if l.err != nil {
			return
		}
		l.hangUp()
	default:
		l.cancel()
	}
	t := time.NewTimer(giveUp)
	defer t.Stop()
	select {
	case <-l.ended:
	case <-t.C:
		l.cancel()
		if l.kill != nil {
			l.kill()
		}
	}
}

// call sends a request. If the connection was lost, the error says what the
// program has said about that.
func (l *link) call(ctx context.Context, method string, in, out any) error {
	err := l.conn.Call(ctx, method, in, out)
	if !errors.Is(err, jsonrpc.ErrClosed) {
		return err
	}
	select {
	case <-l.ended:
	case <-ctx.Done():
		return err
	}
	if l.last != "" {
		return fmt.Errorf("%w\n%s", err, l.last)
	}
	return err
}

// sessionUpdate has the fields of all kinds of updates.
type sessionUpdate struct {
	Update string `json:"sessionUpdate"`
	ID     string `json:"toolCallId"`
	Title  string `json:"title"`
	Name   string `json:"name"`
	Kind   string `json:"kind"`
	Status string `json:"status"`
	// Content is a block, or a list of things to show with a tool call.
	Content   jsontext.Value `json:"content"`
	Locations []Location     `json:"locations"`
	Input     jsontext.Value `json:"rawInput"`
	Output    jsontext.Value `json:"rawOutput"`

	Entries []planEntry `json:"entries"`
	Plan    *struct {
		Entries []planEntry `json:"entries"`
	} `json:"plan"`

	Used int `json:"used"`
	Size int `json:"size"`
	Cost struct {
		Amount   float64 `json:"amount"`
		Currency string  `json:"currency"`
	} `json:"cost"`
}

type planEntry struct {
	Content string `json:"content"`
	Status  string `json:"status"`
}

func (u *sessionUpdate) block() *block {
	b := &block{}
	jsonx.Unmarshal(u.Content, b) // what is wrong is not shown
	return b
}

func (u *sessionUpdate) toolCall() *toolCall {
	c := &toolCall{ID: u.ID, Title: u.Title, Name: u.Name, Kind: u.Kind, Status: u.Status, Locations: u.Locations, Input: u.Input, Output: u.Output}
	jsonx.Unmarshal(u.Content, &c.Content)
	return c
}

func (u *sessionUpdate) plan() *plan.Plan {
	entries := u.Entries
	if u.Plan != nil {
		entries = u.Plan.Entries
	}
	if entries == nil {
		return nil // a plan in another form
	}
	p := &plan.Plan{}
	for i, e := range entries {
		status := map[string]plan.Status{InProgress: plan.Doing, Completed: plan.Done}[e.Status]
		p.Tasks = append(p.Tasks, plan.Task{ID: i + 1, Text: e.Content, Status: cmp.Or(status, plan.Open)})
	}
	return p
}
