package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"sync"
	"uuid"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Run is a run in progress, as seen by tools, hooks and instructions. Get it
// with [RunFrom]. Its methods are safe for concurrent use.
type Run struct {
	*runState
	effects *Effects // set in the run that a tool call sees; guarded by mu
}

type runState struct {
	id             string
	conversationID string
	agent          string
	userID         string
	prompt         string
	parent         *Run
	runtime        Runtime
	limits         Limits
	ctx            context.Context
	cancel         context.CancelCauseFunc

	wake chan struct{} // signalled when the fields below change

	mu       sync.Mutex
	step     int
	own      llm.Usage // of this run alone
	total    llm.Usage // including agents called by its tools
	model    llm.Model
	tools    []tool.Tool
	messages llm.History
	meta     map[string]any
	values   map[any]any
	events   []Event
	queue    []queued
	cleanups []func()
	early    map[string]bool // messages a repeated run has got before they were queued again
	times    map[string]int  // how often a message was queued, by its content
	taskErr  error
	ended    bool // the model is not asked again
	closed   bool // all events have been delivered
	final    any  // the output, once ended

	listening bool         // somebody wants events
	typ       reflect.Type // of the output
	tasks     group
	submit    func(ctx context.Context, v any) error
	call      func(ctx context.Context, name, args string) (any, error)
	perform   func(ctx context.Context, call *llm.ToolCallPart) (*llm.ToolResultPart, error)
	flush     func()
	before    llm.Usage // of earlier runs of the conversation

	// What belongs to the conversation, but is not in messages yet.
	answers []llm.RequestPart // to the calls of the last response
	taken   []queued          // from the queue, for the next request
	pending []PendingCall     // calls that need a decision
	output  jsontext.Value    // for Conversation.Output

	reserved []*llm.Usage // for requests that are being made
}

type queued struct {
	id      string
	parts   []llm.RequestPart
	idle    bool
	leaving bool // it is being delivered
}

type runKey struct{}

// RunFrom returns the run a context belongs to, or nil outside of a run.
func RunFrom(ctx context.Context) *Run {
	r, _ := ctx.Value(runKey{}).(*Run)
	return r
}

// ID identifies the run.
func (r *Run) ID() string { return r.identify(&r.id) }

// ConversationID identifies the conversation, which can span many runs.
func (r *Run) ConversationID() string { return r.identify(&r.conversationID) }

func (r *Run) identify(id *string) string {
	r.mu.Lock()
	defer r.mu.Unlock()
	if *id == "" {
		*id = r.runtime.NewID()
	}
	return *id
}

// Detach returns a context for work that goes on after the run ctx belongs to,
// such as an agent that is started in the background. It has the values of ctx,
// but it does not end with the run, and an agent run with it is on its own: its
// usage does not count towards the limits of the run it was started from, and
// it does not know the user ID.
func Detach(ctx context.Context) context.Context {
	ctx = context.WithValue(ctx, runKey{}, (*Run)(nil))
	return context.WithoutCancel(context.WithValue(ctx, nestedResumeKey{}, (*nestedResume)(nil)))
}

// Agent returns the name of the agent.
func (r *Run) Agent() string { return r.agent }

// UserID returns the ID given with the option [UserID].
func (r *Run) UserID() string { return r.userID }

// Prompt returns the text the run was started with.
func (r *Run) Prompt() string { return r.prompt }

// Parent returns the run whose tool started this one, or nil.
func (r *Run) Parent() *Run { return r.parent }

// Limits returns the limits of the run.
func (r *Run) Limits() Limits { return r.limits }

// Runtime returns the environment the run uses.
func (r *Run) Runtime() Runtime { return r.runtime }

// Step returns the number of the current model request, starting at 1.
func (r *Run) Step() int { return locked(r, &r.step) }

// Model returns the model of the current step.
func (r *Run) Model() llm.Model { return locked(r, &r.model) }

// Usage returns what the run has consumed so far, including the runs of agents
// its tools have called.
func (r *Run) Usage() llm.Usage { return locked(r, &r.total) }

// Output returns the output of the run once there is one, which is when a Run
// hook gets control back. The value is of the type the agent delivers.
func (r *Run) Output() (v any, ok bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.final, r.ended && r.final != nil
}

func locked[T any](r *Run, v *T) T {
	r.mu.Lock()
	defer r.mu.Unlock()
	return *v
}

// Messages returns the conversation so far.
func (r *Run) Messages() llm.History {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.messages)
}

// Tools returns the tools of the current step, including those the model does not
// see because they are deferred or hidden.
func (r *Run) Tools() []tool.Tool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.tools)
}

// Meta returns the values attached with the option [Meta] and [Run.SetMeta].
func (r *Run) Meta() map[string]any {
	r.mu.Lock()
	defer r.mu.Unlock()
	return maps.Clone(r.meta)
}

// SetMeta attaches a value to the run. It is available from the result.
func (r *Run) SetMeta(key string, value any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.meta == nil {
		r.meta = map[string]any{}
	}
	r.meta[key] = value
	if r.effects != nil {
		if r.effects.Meta == nil {
			r.effects.Meta = map[string]any{}
		}
		r.effects.Meta[key] = value
	}
}

// Value returns the value stored under key, creating it with init if there is
// none. It lets cooperating options share state for the length of a run. As
// with context values, use a private type for the key.
func (r *Run) Value(key any, init func() any) any {
	r.mu.Lock()
	defer r.mu.Unlock()
	if v, ok := r.values[key]; ok {
		return v
	}
	if init == nil {
		return nil
	}
	if r.values == nil {
		r.values = map[any]any{}
	}
	v := init()
	r.values[key] = v
	return v
}

// Emit adds an event to the run's stream. Events of a single goroutine keep
// their order.
func (r *Run) Emit(ev Event) {
	r.mu.Lock()
	if !r.closed && r.listening {
		r.events = append(r.events, ev)
	}
	r.mu.Unlock()
	r.signal()
}

func (r *Run) signal() {
	select {
	case r.wake <- struct{}{}:
	default:
	}
}

// ErrRunEnded is returned when something is asked of a run that is over.
var ErrRunEnded = errors.New("agent: the run has ended")

// Steer adds content to the next request, redirecting the model while it is
// working. If the model was about to finish, it gets another turn. The ID
// identifies the message in [*MessageDelivered] and [Run.Withdraw].
func (r *Run) Steer(content ...llm.Content) (id string, err error) {
	return r.enqueue(false, &llm.UserPart{Content: content})
}

// FollowUp adds content that the model gets once it is done with everything
// else.
func (r *Run) FollowUp(content ...llm.Content) (id string, err error) {
	return r.enqueue(true, &llm.UserPart{Content: content})
}

// Enqueue is like [Run.Steer] for any kind of request part, such as an
// [llm.ContextPart] with the result of background work.
func (r *Run) Enqueue(parts ...llm.RequestPart) (id string, err error) {
	return r.enqueue(false, parts...)
}

func (r *Run) enqueue(idle bool, parts ...llm.RequestPart) (string, error) {
	id, err := r.messageID(idle, parts)
	if err != nil {
		return "", err
	}
	return r.enqueueAs(id, idle, parts)
}

// messageID returns an ID for a message. If the run may be repeated, the same
// message gets the same ID again, whenever that is.
func (r *Run) messageID(idle bool, parts []llm.RequestPart) (string, error) {
	if _, ok := r.runtime.(defaultRuntime); ok {
		return uuid.NewV7().String(), nil
	}
	var m struct {
		Parts []map[string]jsontext.Value `json:"parts"`
		Idle  bool                        `json:"idle"`
	}
	if err := jsonx.Convert(&llm.Request{Parts: parts}, &m); err != nil {
		return "", fmt.Errorf("agent: encoding a message: %w", err)
	}
	m.Idle = idle
	for _, p := range m.Parts {
		delete(p, "time")
	}
	sum := sha256.Sum256(jsonx.MustMarshal(m))
	id := hex.EncodeToString(sum[:12])
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.times == nil {
		r.times = map[string]int{}
	}
	r.times[id]++
	return fmt.Sprintf("%s-%d", id, r.times[id]), nil
}

func (r *Run) enqueueAs(id string, idle bool, parts []llm.RequestPart) (string, error) {
	r.mu.Lock()
	defer r.signal()
	defer r.mu.Unlock()
	if r.ended {
		return "", ErrRunEnded
	}
	if r.early[id] {
		delete(r.early, id)
		return id, nil
	}
	r.queue = append(r.queue, queued{id: id, parts: parts, idle: idle})
	if r.effects != nil {
		r.effects.Messages = append(r.effects.Messages, QueuedMessage{id, &llm.Request{Parts: parts}, idle})
	}
	return id, nil
}

// Withdraw removes a queued message. It returns false if the message has been
// delivered already.
func (r *Run) Withdraw(id string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	n := len(r.queue)
	r.queue = slices.DeleteFunc(r.queue, func(q queued) bool { return q.id == id && !q.leaving })
	return len(r.queue) < n
}

// Promote turns a message queued with [Run.FollowUp] into one that is
// delivered with the next request.
func (r *Run) Promote(id string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range r.queue {
		if r.queue[i].id == id {
			r.queue[i].idle = false
			return true
		}
	}
	return false
}

// waiting returns the queued messages; those for an idle model only if idle is
// set. They stay in the queue until they are taken.
func (r *Run) waiting(idle bool) []QueuedMessage {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []QueuedMessage
	for i, q := range r.queue {
		if idle || !q.idle {
			r.queue[i].leaving = true
			out = append(out, QueuedMessage{q.id, &llm.Request{Parts: q.parts}, q.idle})
		}
	}
	return out
}

// take removes messages from the queue, or has them ignored if they arrive
// later.
func (r *Run) take(messages []QueuedMessage) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, m := range messages {
		r.taken = append(r.taken, queued{id: m.ID, parts: m.Request.Parts, idle: m.Idle})
		n := len(r.queue)
		r.queue = slices.DeleteFunc(r.queue, func(q queued) bool { return q.id == m.ID })
		if len(r.queue) == n {
			if r.early == nil {
				r.early = map[string]bool{}
			}
			r.early[m.ID] = true
		}
	}
}

// Go runs fn in the background. The run does not end before fn has returned,
// so fn can deliver its result with [Run.Enqueue] and the model will see it. If
// the run pauses, it sees the result when the conversation is resumed.
// The context has the values of ctx and is cancelled when the run fails, not
// when the calling tool returns. An error from fn fails the run.
func (r *Run) Go(ctx context.Context, fn func(ctx context.Context) error) error {
	if err := r.runtime.Background(ctx); err != nil {
		return err
	}
	r.mu.Lock()
	ended, base := r.ended, r.ctx
	if !ended {
		r.tasks.reserve()
	}
	r.mu.Unlock()
	if ended {
		return ErrRunEnded
	}
	ctx, cancel := context.WithCancelCause(context.WithoutCancel(ctx))
	stop := context.AfterFunc(base, func() { cancel(context.Cause(base)) })
	r.tasks.launch(ctx, func() {
		defer func() { stop(); cancel(nil) }()
		if err := fn(ctx); err != nil {
			r.mu.Lock()
			defer r.mu.Unlock()
			if r.taskErr == nil {
				r.taskErr = fmt.Errorf("background task: %w", err)
			}
		}
	})
	return nil
}

// Cleanup has fn called when the run has ended or paused, after all its tools
// and background tasks have returned. The function added last is called first.
func (r *Run) Cleanup(fn func()) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.cleanups = append(r.cleanups, fn)
}

func (r *Run) cleanUp() {
	r.mu.Lock()
	list := r.cleanups
	r.cleanups = nil
	r.mu.Unlock()
	for _, fn := range slices.Backward(list) {
		fn()
	}
}

// Cancel ends the run. Its error wraps cause.
func (r *Run) Cancel(cause error) {
	if cause == nil {
		cause = context.Canceled
	}
	r.cancel(cause)
}

// SubmitOutput ends the run with v as its output, once the tool that calls it
// and the other tools of the same response have returned. It saves the model
// from copying data the tool already has. v must have the agent's output type
// and is passed through the output validators, whose error is returned.
func (r *Run) SubmitOutput(ctx context.Context, v any) error {
	submit := locked(r, &r.submit)
	if submit == nil {
		return ErrRunEnded
	}
	if err := submit(ctx, v); err != nil || r.effects == nil {
		return err
	}
	data, err := jsonx.Marshal(v)
	if err != nil {
		return fmt.Errorf("agent: encoding the output: %w", err)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.effects.Output = data
	return nil
}

// Effects are the changes a tool call has made to its run, apart from
// returning a result: what it did with [Run.Steer], [Run.FollowUp],
// [Run.Enqueue], [Run.SetMeta] and [Run.SubmitOutput], and the usage of the
// agents it called. A Tool hook that stores results, to skip calls when a run
// is repeated, has to store them too.
type Effects struct {
	Messages []QueuedMessage `json:"messages,omitempty"`
	Meta     map[string]any  `json:"meta,omitempty"`
	Output   jsontext.Value  `json:"output,omitzero"`
	Usage    llm.Usage       `json:"usage,omitzero"`
}

// QueuedMessage is content that waits for the next request.
type QueuedMessage struct {
	ID      string       `json:"id"`
	Request *llm.Request `json:"request"` // only its parts are used
	Idle    bool         `json:"idle,omitzero"`
}

// Effects returns what the current tool call has done to the run so far. It is
// empty outside of tool calls.
func (r *Run) Effects() Effects {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.effects == nil {
		return Effects{}
	}
	return Effects{slices.Clone(r.effects.Messages), maps.Clone(r.effects.Meta), r.effects.Output, r.effects.Usage}
}

// Apply repeats the effects of a tool call.
func (r *Run) Apply(ctx context.Context, e Effects) error {
	for _, m := range e.Messages {
		if _, err := r.enqueueAs(m.ID, m.Idle, m.Request.Parts); err != nil {
			return err
		}
	}
	for k, v := range e.Meta {
		r.SetMeta(k, v)
	}
	r.spendNested(e.Usage)
	if e.Output == nil {
		return nil
	}
	v, err := r.decodeOutput(e.Output)
	if err != nil {
		return err
	}
	return r.SubmitOutput(ctx, v)
}

func (r *Run) decodeOutput(data jsontext.Value) (any, error) {
	v := reflect.New(r.typ)
	if err := jsonx.Unmarshal(data, v.Interface()); err != nil {
		return nil, fmt.Errorf("agent: decoding a stored output: %w", err)
	}
	return v.Elem().Interface(), nil
}

// Call calls another tool of the agent, the same way a call by the model is
// made: arguments are validated, hooks run, limits apply, and errors such as
// tool.AskApproval are returned to the caller. args is a JSON object.
func (r *Run) Call(ctx context.Context, name string, args string) (any, error) {
	call := locked(r, &r.call)
	if call == nil {
		return nil, ErrRunEnded
	}
	return call(ctx, name, args)
}

// The following methods are for Request hooks that hold a conversation with the
// model themselves instead of calling next, as package realtime does.

// Perform executes a call the model made and returns what to answer it. Like
// calls in a normal response it can need a decision, which has to come from a
// Paused hook. An error means that the run should end.
func (r *Run) Perform(ctx context.Context, call *llm.ToolCallPart) (*llm.ToolResultPart, error) {
	perform := locked(r, &r.perform)
	if perform == nil {
		return nil, ErrRunEnded
	}
	return perform(ctx, call)
}

// Conversation returns the conversation with what has happened so far. After it
// has called next, a Run hook gets what the run leaves behind, however it has
// ended.
func (r *Run) Conversation() Conversation {
	id := r.ConversationID()
	r.mu.Lock()
	defer r.mu.Unlock()
	c := Conversation{ID: id, Messages: slices.Clone(r.messages), Usage: r.before.Add(r.total), Pending: slices.Clone(r.pending), Output: r.output}
	if m := r.answered(); m != nil {
		c.Messages = append(c.Messages, m)
	}
	for _, q := range slices.Concat(r.taken, r.queue) {
		c.Queued = append(c.Queued, QueuedMessage{ID: q.id, Request: &llm.Request{Parts: q.parts}, Idle: q.idle})
	}
	return c
}

// answered returns the answers as a message, or nil if there are none.
func (r *Run) answered() llm.Message {
	if len(r.answers) == 0 {
		return nil
	}
	m := &llm.Request{Parts: slices.Clone(r.answers), State: llm.Interrupted, RunID: r.id, ConversationID: r.conversationID}
	if p, ok := r.answers[len(r.answers)-1].(*llm.ToolResultPart); ok {
		m.Time = p.Time
	}
	return m
}

// settle has the conversation reflect that the run has failed or paused.
func (r *Run) settle() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if m := r.answered(); m != nil {
		r.messages = append(r.messages, m)
	}
	r.queue = slices.Concat(r.taken, r.queue)
	r.answers, r.taken = nil, nil
	r.ended = true // what comes now would be lost
}

// proceed adds a message with everything that was open.
func (r *Run) proceed(m *llm.Request) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.messages = append(r.messages, m)
	r.answers, r.taken, r.pending, r.output = nil, nil, nil, nil
}

// wait notes what remains open when the run fails or pauses now.
func (r *Run) wait(pending []PendingCall, output jsontext.Value) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.pending, r.output = pending, output
}

// reopen makes h the conversation, whose last response has got some answers.
func (r *Run) reopen(h llm.History, answers []llm.RequestPart) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.messages, r.answers = slices.Clone(h), answers
}

// Record adds messages to the conversation.
func (r *Run) Record(messages ...llm.Message) {
	for _, m := range messages {
		switch m := m.(type) {
		case *llm.Request:
			m.RunID, m.ConversationID = r.ID(), r.ConversationID()
		case *llm.Response:
			m.RunID, m.ConversationID = r.ID(), r.ConversationID()
		}
		r.addMessage(m)
	}
}

// Spend counts usage towards the limits, and returns an error if one is reached.
func (r *Run) Spend(u llm.Usage) error {
	r.spend(u)
	return r.Allow(llm.Usage{})
}

// Flush delivers events given to [Run.Emit]. That happens by itself, except
// while a hook blocks the run. Only call it from the goroutine of the hook.
func (r *Run) Flush() {
	if flush := locked(r, &r.flush); flush != nil {
		flush()
	}
}

// Changed returns a channel that receives a value after there was something new
// to [Run.Flush] or in the queue. It may also receive one without a reason.
func (r *Run) Changed() <-chan struct{} { return r.wake }

// Deliver takes the messages from the queue that wait for the next request, for
// a hook that passes them on to the model itself instead of returning. It also
// has to [Run.Record] them. Those for an idle model stay in the queue.
func (r *Run) Deliver() []QueuedMessage {
	r.mu.Lock()
	var out []QueuedMessage
	r.queue = slices.DeleteFunc(r.queue, func(q queued) bool {
		if !q.idle {
			out = append(out, QueuedMessage{q.id, &llm.Request{Parts: q.parts}, false})
		}
		return !q.idle
	})
	r.mu.Unlock()
	for _, m := range out {
		r.Emit(&MessageDelivered{ID: m.ID, Parts: m.Request.Parts})
	}
	return out
}

// Queued returns the messages that wait to be delivered with the next request.
// A hook that blocks the run has to return for that. Those for an idle model
// stay in the queue unless they are promoted; see [Run.Promote].
func (r *Run) Queued() []QueuedMessage {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []QueuedMessage
	for _, q := range r.queue {
		out = append(out, QueuedMessage{q.id, &llm.Request{Parts: q.parts}, q.idle})
	}
	return out
}

func (r *Run) nextStep()                 { r.mu.Lock(); r.step++; r.mu.Unlock() }
func (r *Run) setModel(m llm.Model)      { r.mu.Lock(); r.model = m; r.mu.Unlock() }
func (r *Run) setTools(t []tool.Tool)    { r.mu.Lock(); r.tools = t; r.mu.Unlock() }
func (r *Run) setMessages(h llm.History) { r.mu.Lock(); r.messages = slices.Clone(h); r.mu.Unlock() }

// rewrite has the model see other arguments in one of its calls.
func (r *Run) rewrite(call *llm.ToolCallPart, stub string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i, m := range slices.Backward(r.messages) {
		resp, ok := m.(*llm.Response)
		if !ok {
			continue
		}
		if at := slices.Index(resp.Parts, llm.ResponsePart(call)); at >= 0 {
			// The response is known to others already, so it is replaced.
			resp, call = new(*resp), new(*call)
			call.Stub = stub
			resp.Parts = slices.Clone(resp.Parts)
			resp.Parts[at] = call
			r.messages[i] = resp
			return
		}
	}
}

func (r *Run) addMessage(m llm.Message) {
	r.mu.Lock()
	r.messages = append(r.messages, m)
	r.mu.Unlock()
}
func (r *Run) hasEvents() bool { r.mu.Lock(); defer r.mu.Unlock(); return len(r.events) > 0 }
func (r *Run) hasQueued() bool { r.mu.Lock(); defer r.mu.Unlock(); return len(r.queue) > 0 }

// spend adds usage to the run and to the runs that led to it.
func (r *Run) spend(u llm.Usage) {
	r.mu.Lock()
	r.own = r.own.Add(u)
	r.total = r.total.Add(u)
	r.mu.Unlock()
	r.parent.spendNested(u)
}

// spendNested adds what an agent called by a tool of the run has used.
func (r *Run) spendNested(u llm.Usage) {
	for ; r != nil; r = r.parent {
		r.mu.Lock()
		r.total = r.total.Add(u)
		if r.effects != nil {
			r.effects.Usage = r.effects.Usage.Add(u)
		}
		r.mu.Unlock()
	}
}
