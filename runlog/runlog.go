// Package runlog keeps a record of what agents do: each run with its steps and
// tool calls, as they happen. It shows afterwards what a run has done, and after
// a crash which calls may or may not have taken effect.
//
//	log := &runlog.Log{Store: store}
//	a, err := agent.New[string](model, log.Record(), …)
//
// A run that was interrupted can go on in another process:
//
//	c, unknown, err := log.Recover(ctx, runID)
//	// unknown has the calls of which nobody can say whether they have worked
//	r, err := a.Run(ctx, "", agent.Continue(c))
//
// This is for programs that want to decide themselves what to do after a crash.
// To have runs continue by themselves, use package durable; to keep the
// conversations with a user, package chat. All three can be combined.
package runlog

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

// ErrNotFound means that there is no record of the run.
var ErrNotFound = errors.New("runlog: not found")

// Status says how far something has got.
type Status string

const (
	// Running also is the status of what was interrupted by a crash.
	Running Status = "running"
	// Paused runs wait for a decision; see [agent.Paused].
	Paused Status = "paused"
	Done   Status = "done"
	Failed Status = "failed"
)

// Run is the record of a run.
type Run struct {
	ID             string `json:"id"`
	Agent          string `json:"agent,omitzero"`
	ConversationID string `json:"conversation_id,omitzero"`
	UserID         string `json:"user_id,omitzero"`
	// Parent is the run whose tool has started this one.
	Parent string `json:"parent,omitzero"`

	Status  Status    `json:"status"`
	Error   string    `json:"error,omitzero"`
	Started time.Time `json:"started"`
	Ended   time.Time `json:"ended,omitzero"`
	Usage   llm.Usage `json:"usage,omitzero"`
}

// Step is the record of a request to the model.
type Step struct {
	Number  int       `json:"number"` // from 1
	Model   string    `json:"model,omitzero"`
	Status  Status    `json:"status"`
	Error   string    `json:"error,omitzero"`
	Started time.Time `json:"started"`
	Ended   time.Time `json:"ended,omitzero"`
	Usage   llm.Usage `json:"usage,omitzero"`
}

// Call is the record of a tool call that has begun.
type Call struct {
	ID   string         `json:"id"`
	Step int            `json:"step"`
	Tool string         `json:"tool"`
	Kind tool.Kind      `json:"kind,omitzero"`
	Args jsontext.Value `json:"args,omitzero"`

	Status Status `json:"status"`
	// Error is why the call has failed. It may have had an effect all the same.
	Error string `json:"error,omitzero"`
	// Result is what the model was told.
	Result *llm.ToolResultPart `json:"result,omitzero"`
	// Notes are what the tool had to say about its effects; see [Note].
	Notes   []string  `json:"notes,omitempty"`
	Started time.Time `json:"started"`
	Ended   time.Time `json:"ended,omitzero"`
}

// Log keeps the records in a store.
type Log struct {
	Store store.Store
}

func (l *Log) chats() *chat.Store { return &chat.Store{Data: l.Store} }

func owner(id string) string { return store.Key("runlog", id) }

func runKey(id string) string { return store.Key("runlog", "runs", id) }
func stepKey(id string, n int) string {
	return store.Key("runlog", "steps", id, fmt.Sprintf("%06d", n))
}
func callKey(id, callID string) string { return store.Key("runlog", "calls", id, callID) }

// Indexes, whose items have no value.
func byParent(parent, id string) string     { return store.Key("runlog", "children", parent, id) }
func byConversation(conv, id string) string { return store.Key("runlog", "conversations", conv, id) }

// Record records the runs of an agent. If something cannot be written, the run
// fails, since otherwise nobody could rely on the log.
func (l *Log) Record() agent.Option {
	return func(s *agent.Setup) error {
		r := &recorder{log: l}
		return s.Apply(
			agent.Use(agent.Hooks{Run: r.run, Request: r.request}),
			// What other options prevent was no call, so this comes after them.
			func(s *agent.Setup) error {
				s.Last(agent.Use(agent.Hooks{Tool: r.tool}))
				return nil
			},
		)
	}
}

// recorder records one run.
type recorder struct {
	log *Log

	mu   sync.Mutex // guards the following
	chat *chat.Chat
	step int // whose response was saved
}

// put changes a record. Doing it again has the same result.
func put[T any](ctx context.Context, l *Log, name, key string, change func(v *T, exists bool)) error {
	_, err := durable.Step(ctx, "log "+name, func(ctx context.Context) (struct{}, error) {
		_, err := store.Update(ctx, l.Store, key, func(v *T, exists bool) error { change(v, exists); return nil })
		return struct{}{}, err
	})
	if err != nil {
		return fmt.Errorf("runlog: %w", err)
	}
	return nil
}

func (r *recorder) run(ctx context.Context, next func(context.Context) error) error {
	run := agent.RunFrom(ctx)
	err := put(ctx, r.log, "run", runKey(run.ID()), func(v *Run, exists bool) {
		if exists {
			return
		}
		*v = Run{ID: run.ID(), Agent: run.Agent(), ConversationID: run.ConversationID(), UserID: run.UserID(), Status: Running, Started: time.Now()}
		if p := run.Parent(); p != nil {
			v.Parent = p.ID()
		}
	})
	if err != nil {
		return err
	}
	for _, key := range r.index(run) {
		if err := put(ctx, r.log, "index "+key, key, func(*struct{}, bool) {}); err != nil {
			return err
		}
	}
	runErr := next(ctx)
	ctx = context.WithoutCancel(ctx)
	saveErr := r.save(ctx, run.Conversation(), "end")
	err = put(ctx, r.log, "end", runKey(run.ID()), func(v *Run, _ bool) {
		v.Status, v.Error, v.Ended, v.Usage = Done, "", time.Now(), run.Usage()
		if _, ok := errors.AsType[*agent.Paused](runErr); ok {
			v.Status = Paused
		} else if runErr != nil {
			v.Status, v.Error = Failed, runErr.Error()
		}
	})
	return errors.Join(runErr, saveErr, err)
}

func (r *recorder) index(run *agent.Run) []string {
	keys := []string{byConversation(run.ConversationID(), run.ID())}
	if p := run.Parent(); p != nil {
		keys = append(keys, byParent(p.ID(), run.ID()))
	}
	return keys
}

// save saves the conversation so far.
func (r *recorder) save(ctx context.Context, c agent.Conversation, name string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.saveLocked(ctx, c, name)
}

func (r *recorder) saveLocked(ctx context.Context, c agent.Conversation, name string) error {
	run := agent.RunFrom(ctx)
	c.ID = run.ID() // the record of the run has the other one
	_, err := durable.Step(ctx, "log conversation "+name, func(ctx context.Context) (struct{}, error) {
		chats := r.log.chats()
		if r.chat == nil {
			r.chat = chat.New(owner(run.ID()), run.ID())
		}
		r.chat.Conversation = c
		err := chats.Save(ctx, r.chat)
		if errors.Is(err, chat.ErrConflict) { // it was saved before a workflow was interrupted
			if r.chat, err = chats.Load(ctx, owner(run.ID()), run.ID()); err == nil {
				r.chat.Conversation = c
				err = chats.Save(ctx, r.chat)
			}
		}
		return struct{}{}, err
	})
	if err != nil {
		return fmt.Errorf("runlog: %w", err)
	}
	return nil
}

func (r *recorder) request(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
	run := agent.RunFrom(ctx)
	n := run.Step()
	name := fmt.Sprint(n)
	if err := r.save(ctx, run.Conversation(), name); err != nil {
		return nil, err
	}
	err := put(ctx, r.log, "step "+name, stepKey(run.ID(), n), func(v *Step, exists bool) {
		if !exists {
			*v = Step{Number: n, Status: Running, Started: time.Now()}
			if m := run.Model(); m != nil {
				v.Model = m.Info().ID()
			}
		}
	})
	if err != nil {
		return nil, err
	}
	resp, reqErr := next(ctx, p)
	err = put(context.WithoutCancel(ctx), r.log, "step "+name+" end", stepKey(run.ID(), n), func(v *Step, _ bool) {
		v.Status, v.Ended = Done, time.Now()
		if reqErr != nil {
			v.Status, v.Error = Failed, reqErr.Error()
		}
		if resp != nil {
			v.Usage = resp.Usage
		}
	})
	if reqErr != nil {
		return resp, reqErr
	}
	return resp, err
}

type noteKey struct{}

func (r *recorder) tool(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	run := agent.RunFrom(ctx)
	if err := r.saveResponse(ctx, run); err != nil {
		return nil, err
	}
	key := callKey(run.ID(), c.ID)
	err := put(ctx, r.log, "call "+c.ID, key, func(v *Call, exists bool) {
		// A call is repeated if it was interrupted, or approved after it began.
		v.ID, v.Step, v.Tool, v.Kind, v.Args = c.ID, run.Step(), c.Tool.Name, c.Tool.Kind, c.Args
		v.Status, v.Error, v.Ended = Running, "", time.Time{}
		v.Result, v.Notes = nil, nil // the ID may have been used in an earlier step
		if !exists {
			v.Started = time.Now()
		}
	})
	if err != nil {
		return nil, err
	}
	value, toolErr := next(context.WithValue(ctx, noteKey{}, func(ctx context.Context, text string) error {
		_, err := store.Update(ctx, r.log.Store, key, func(v *Call, _ bool) error { v.Notes = append(v.Notes, text); return nil })
		return err
	}), c)
	err = put(context.WithoutCancel(ctx), r.log, "call "+c.ID+" end", key, func(v *Call, _ bool) {
		v.Ended = time.Now()
		switch {
		case paused(toolErr):
			v.Status = Paused
		case toolErr != nil:
			v.Status, v.Error = Failed, toolErr.Error()
		default:
			v.Status = Done
			if res, text, err := tool.Render(value); err == nil {
				v.Result = &llm.ToolResultPart{Tool: c.Tool.Name, CallID: c.ID, Text: text, Files: res.Files, Meta: res.Meta, Time: v.Ended}
				if res.Failed {
					v.Status, v.Error, v.Result.Outcome = Failed, text, llm.Failed
				}
			}
		}
	})
	if toolErr != nil {
		return nil, toolErr
	}
	return value, err
}

func paused(err error) bool {
	if _, ok := errors.AsType[*tool.PauseError](err); ok {
		return true
	}
	_, ok := errors.AsType[*agent.Paused](err)
	return ok
}

// saveResponse saves the conversation with the response whose calls are about to
// be executed, once.
func (r *recorder) saveResponse(ctx context.Context, run *agent.Run) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if n := run.Step(); n != r.step || n == 0 {
		if err := r.saveLocked(ctx, run.Conversation(), fmt.Sprintf("%d calls", n)); err != nil {
			return err
		}
		r.step = n
	}
	return nil
}

// Note adds a remark to the record of the tool call that ctx belongs to, such as
// the number of an order right after it was placed. After a crash it tells how
// far the call has got. Without a log it does nothing.
func Note(ctx context.Context, text string) error {
	if add, ok := ctx.Value(noteKey{}).(func(context.Context, string) error); ok {
		return add(ctx, text)
	}
	return nil
}

func load[T any](ctx context.Context, l *Log, key string) (T, error) {
	v, _, err := store.Load[T](ctx, l.Store, key)
	if errors.Is(err, store.ErrNotFound) {
		err = ErrNotFound
	}
	return v, err
}

func list[T any](ctx context.Context, l *Log, prefix string) ([]T, error) {
	var all []T
	for it, err := range l.Store.List(ctx, store.Query{Prefix: prefix + "/"}) {
		if err != nil {
			return nil, err
		}
		v, err := load[T](ctx, l, it.Key)
		if errors.Is(err, ErrNotFound) {
			continue
		} else if err != nil {
			return nil, err
		}
		all = append(all, v)
	}
	return all, nil
}

// Run returns the record of a run, or [ErrNotFound].
func (l *Log) Run(ctx context.Context, id string) (Run, error) { return load[Run](ctx, l, runKey(id)) }

// Steps returns the requests of a run to its model.
func (l *Log) Steps(ctx context.Context, id string) ([]Step, error) {
	return list[Step](ctx, l, store.Key("runlog", "steps", id))
}

// Calls returns the tool calls of a run in the order they began, including those
// that tools have made themselves with [agent.Run.Call].
func (l *Log) Calls(ctx context.Context, id string) ([]Call, error) {
	calls, err := list[Call](ctx, l, store.Key("runlog", "calls", id))
	slices.SortStableFunc(calls, func(a, b Call) int { return cmp.Or(a.Step-b.Step, a.Started.Compare(b.Started)) })
	return calls, err
}

// Filter selects runs. All fields that are set must match.
type Filter struct {
	ConversationID string
	Parent         string
	Agent          string
	UserID         string
	Status         Status
}

// Runs returns the records of runs, the oldest first. It is fast for the runs of
// a conversation or a parent and reads all others.
func (l *Log) Runs(ctx context.Context, f Filter) ([]Run, error) {
	var (
		runs []Run
		err  error
	)
	switch {
	case f.Parent != "":
		runs, err = l.indexed(ctx, store.Key("runlog", "children", f.Parent))
	case f.ConversationID != "":
		runs, err = l.indexed(ctx, store.Key("runlog", "conversations", f.ConversationID))
	default:
		runs, err = list[Run](ctx, l, store.Key("runlog", "runs"))
	}
	if err != nil {
		return nil, err
	}
	differs := func(want, got string) bool { return want != "" && want != got }
	runs = slices.DeleteFunc(runs, func(r Run) bool {
		return differs(f.ConversationID, r.ConversationID) || differs(f.Parent, r.Parent) || differs(f.Agent, r.Agent) ||
			differs(f.UserID, r.UserID) || differs(string(f.Status), string(r.Status))
	})
	slices.SortStableFunc(runs, func(a, b Run) int { return cmp.Or(a.Started.Compare(b.Started), strings.Compare(a.ID, b.ID)) })
	return runs, nil
}

func (l *Log) indexed(ctx context.Context, prefix string) ([]Run, error) {
	var runs []Run
	for it, err := range l.Store.List(ctx, store.Query{Prefix: prefix + "/", KeysOnly: true}) {
		if err != nil {
			return nil, err
		}
		names := store.Names(it.Key)
		r, err := l.Run(ctx, names[len(names)-1])
		if errors.Is(err, ErrNotFound) {
			continue
		} else if err != nil {
			return nil, err
		}
		runs = append(runs, r)
	}
	return runs, nil
}

const textUnknown = "The program was interrupted during this call. It is unknown whether the call has taken effect. Find out before you repeat it."

// Recover returns the conversation of a run up to where it was interrupted, for
// [agent.Continue]. Without a new prompt, the run goes on from there:
//
//   - Tool calls that had ended keep their result.
//   - Calls that had not begun, and those of a harmless [tool.Kind], are executed.
//   - Of the others nobody knows whether they have taken effect. They are not
//     repeated. The model is told so, and they are returned as unknown. If you
//     can find out what has become of them, call [Log.Settle] and then Recover
//     again.
//
// The files and other things that tools have changed are as the interrupted run
// has left them. To begin at an earlier point, or to try something else, shorten
// the messages of the conversation.
func (l *Log) Recover(ctx context.Context, id string) (c agent.Conversation, unknown []Call, err error) {
	saved, err := l.chats().Load(ctx, owner(id), id)
	if errors.Is(err, chat.ErrNotFound) {
		return c, nil, ErrNotFound
	} else if err != nil {
		return c, nil, err
	}
	c = saved.Conversation
	run, err := l.Run(ctx, id)
	if err != nil {
		return c, nil, err
	}
	c.ID = run.ConversationID
	if len(c.Messages) == 0 || run.Status == Paused {
		return c, nil, nil
	}
	// The response with the open calls can be followed by results from before the
	// run, when it has resumed another one.
	before, results := len(c.Messages)-1, &llm.Request{State: llm.Interrupted}
	if r, ok := c.Messages[before].(*llm.Request); ok && r.State == llm.Interrupted && before > 0 {
		before--
		results = new(*r)
	}
	resp, ok := c.Messages[before].(*llm.Response)
	if !ok {
		return c, nil, nil
	}
	answered := map[string]bool{}
	for _, p := range results.Parts {
		if p, ok := p.(*llm.ToolResultPart); ok {
			answered[p.CallID] = true
		}
	}
	calls, err := l.Calls(ctx, id)
	if err != nil {
		return c, nil, err
	}
	results.Parts = slices.Clone(results.Parts)
	for _, open := range resp.ToolCalls() {
		if answered[open.CallID] {
			continue
		}
		// IDs of calls can be used again in a later step, and then the last one counts.
		i := slices.IndexFunc(calls, func(c Call) bool { return c.ID == open.CallID })
		if i < 0 || calls[i].Tool != open.Tool {
			continue
		}
		part := &llm.ToolResultPart{Tool: open.Tool, CallID: open.CallID, Time: calls[i].Ended}
		switch call := calls[i]; {
		case call.Result != nil:
			part = call.Result
		case call.Status == Failed:
			part.Outcome, part.Text = llm.Failed, call.Error
		case call.Status == Paused || call.Kind.Harmless():
			continue
		default:
			part.Outcome, part.Text = llm.Failed, textUnknown
			if len(call.Notes) > 0 {
				part.Text += " It had noted: " + strings.Join(call.Notes, "; ")
			}
			unknown = append(unknown, call)
		}
		results.Parts = append(results.Parts, part)
		c.Pending = slices.DeleteFunc(c.Pending, func(p agent.PendingCall) bool { return p.CallID == open.CallID })
	}
	if len(results.Parts) > 0 {
		c.Messages = append(slices.Clone(c.Messages[:before+1]), results)
	}
	return c, unknown, nil
}

// Settle records what has become of a call that was interrupted. The result is
// what the model is told; see [tool.Render].
func (l *Log) Settle(ctx context.Context, id, callID string, result any) error {
	res, text, err := tool.Render(result)
	if err != nil {
		return err
	}
	_, err = store.Update(ctx, l.Store, callKey(id, callID), func(c *Call, exists bool) error {
		if !exists {
			return ErrNotFound
		}
		c.Status, c.Ended = Done, time.Now()
		c.Result = &llm.ToolResultPart{Tool: c.Tool, CallID: callID, Text: text, Files: res.Files, Meta: res.Meta, Time: c.Ended}
		if res.Failed {
			c.Status, c.Result.Outcome = Failed, llm.Failed
		}
		return nil
	})
	return err
}

// Delete deletes everything about a run. Messages that nothing else refers to
// are deleted by [chat.Store.Sweep], with a chat.Store that has the same store as
// Data.
func (l *Log) Delete(ctx context.Context, id string) error {
	r, err := l.Run(ctx, id)
	if err != nil {
		return err
	}
	if err := l.chats().Delete(ctx, owner(id), id); err != nil && !errors.Is(err, chat.ErrNotFound) {
		return err
	}
	keys := []string{byConversation(r.ConversationID, id)}
	if r.Parent != "" {
		keys = append(keys, byParent(r.Parent, id))
	}
	for _, prefix := range []string{"steps", "calls"} {
		for it, err := range l.Store.List(ctx, store.Query{Prefix: store.Key("runlog", prefix, id) + "/", KeysOnly: true}) {
			if err != nil {
				return err
			}
			keys = append(keys, it.Key)
		}
	}
	for _, key := range append(keys, runKey(id)) { // the run last, so that this can be repeated
		if err := l.Store.Delete(ctx, key, store.Any); err != nil && !errors.Is(err, store.ErrNotFound) {
			return err
		}
	}
	return nil
}

// Prune deletes all runs that ended longer than age ago and returns their
// number. Interrupted and paused runs are kept.
func (l *Log) Prune(ctx context.Context, age time.Duration) (int, error) {
	runs, err := l.Runs(ctx, Filter{})
	if err != nil {
		return 0, err
	}
	n := 0
	for _, r := range runs {
		if (r.Status == Done || r.Status == Failed) && time.Since(r.Ended) > age {
			if err := l.Delete(ctx, r.ID); err != nil {
				return n, err
			}
			n++
		}
	}
	return n, nil
}
