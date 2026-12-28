package team

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

// Status is how far a [Task] is.
type Status string

// The states of a task.
const (
	Running Status = "running"
	// Asking means that the agent waits for an answer of the one that gave the task.
	Asking Status = "asking"
	// Blocked means that a person has to approve what the agent wants to do.
	Blocked Status = "blocked"
	Done    Status = "done"
	Failed  Status = "failed"
	Stopped Status = "stopped"
)

// Task is a piece of work given to an agent.
type Task struct {
	ID string `json:"id"`
	// ConversationID is that of the agent that gave the task.
	ConversationID string `json:"conversation_id"`
	Agent          string `json:"agent"`
	Model          string `json:"model,omitzero"` // the name of a [Choice]
	Text           string `json:"text"`
	Status         Status `json:"status"`
	// Output is the answer of the agent, what it asks, what it needs approval
	// for, or why it has failed.
	Output  string    `json:"output,omitzero"`
	Started time.Time `json:"started"`
	Ended   time.Time `json:"ended,omitzero"`
	Usage   llm.Usage `json:"usage,omitzero"`
	// Conversation is that of the agent, as far as it had come when it last
	// stopped working.
	Conversation agent.Conversation `json:"conversation"`

	Turns  int  `json:"turns"`           // how often the agent was set to work
	Unread bool `json:"unread,omitzero"` // the giver has not been told about Output

	revision string // in the store
}

// TaskChanged is the event for a task that has started or stopped. The task comes
// without its conversation.
type TaskChanged struct{ Task Task }

// EventKind implements [agent.Event].
func (*TaskChanged) EventKind() string { return "task_changed" }

// Desk keeps the tasks of [Delegate], so that a model can go back to them in later
// runs of the conversation. The zero value keeps them in memory.
//
// A desk is safe for concurrent use. Several processes can share a store, but
// only one at a time should work on a conversation. A task whose process has
// died counts as stopped and can be continued.
type Desk struct {
	// Store is where to keep the tasks.
	Store store.Store
	// Changed is called when a task has started or stopped. With
	// [Manage.Detach], use it to run the agent again when Task.Unread is set: a
	// run without a prompt is enough for it to read the news.
	Changed func(ctx context.Context, t Task)

	mu     sync.Mutex
	memory store.Memory
	jobs   map[string]*job
	runs   map[string]*agent.Run // by conversation
	paused map[string]time.Time  // conversations with nothing but this desk to keep their tasks
	closed bool
}

// job is a task that is being worked on.
type job struct {
	task Task // does not change
	wake chan struct{}
	over chan struct{} // closed when everything is done

	mu      sync.Mutex
	cancel  context.CancelCauseFunc // once the work has begun
	stopped bool
	run     *agent.Run        // of the worker, once there is one
	early   []llm.RequestPart // messages from before that
	waiting bool              // the call that gave the task waits for the result
	result  *Task
	err     error // ends the run
}

var errStopped = errors.New("team: the task was stopped")

func (d *Desk) store() store.Store {
	if d.Store != nil {
		return d.Store
	}
	return &d.memory
}

func key(conversation, id string) string { return store.Key("task", conversation, id) }

// Tasks returns the tasks given in a conversation, the oldest first.
func (d *Desk) Tasks(ctx context.Context, conversationID string) ([]Task, error) {
	var tasks []Task
	for item, err := range d.store().List(ctx, store.Query{Prefix: key(conversationID, "")}) {
		if err != nil {
			return nil, fmt.Errorf("team: listing tasks: %w", err)
		}
		var t Task
		if err := jsonx.Unmarshal(item.Value, &t); err != nil {
			return nil, fmt.Errorf("team: reading a task: %w", err)
		}
		t.revision = item.Revision
		tasks = append(tasks, d.seen(t))
	}
	slices.SortStableFunc(tasks, func(a, b Task) int { return cmp.Or(a.Started.Compare(b.Started), cmp.Compare(a.ID, b.ID)) })
	return tasks, nil
}

func (d *Desk) task(ctx context.Context, conversationID, id string) (Task, error) {
	t, revision, err := store.Load[Task](ctx, d.store(), key(conversationID, id))
	if err != nil {
		return t, err
	}
	t.revision = revision
	return d.seen(t), nil
}

// seen corrects the state of a task whose process has died.
func (d *Desk) seen(t Task) Task {
	if t.Status == Running && d.job(t) == nil {
		t.Status, t.Output = Stopped, "The work was interrupted."
	}
	return t
}

func (d *Desk) job(t Task) *job {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.jobs[key(t.ConversationID, t.ID)]
}

func (d *Desk) save(ctx context.Context, t *Task) (err error) {
	// What has been done must not be lost because somebody has lost patience.
	t.revision, err = store.Save(context.WithoutCancel(ctx), d.store(), key(t.ConversationID, t.ID), *t, store.Any)
	if err != nil {
		return fmt.Errorf("team: keeping a task: %w", err)
	}
	return nil
}

func (d *Desk) changed(ctx context.Context, run *agent.Run, t Task) {
	t.Conversation = agent.Conversation{}
	if run != nil {
		run.Emit(&TaskChanged{t})
	}
	if d.Changed != nil {
		d.Changed(ctx, t)
	}
}

// Stop ends the work on a task. It does nothing if nobody works on it.
func (d *Desk) Stop(t Task) bool {
	j := d.job(t)
	if j != nil {
		j.stop()
	}
	return j != nil
}

// Send gives the agent that works on a task a message of the user. It returns
// false if nobody works on it.
func (d *Desk) Send(t Task, content ...llm.Content) bool {
	j := d.job(t)
	return j != nil && j.send(&llm.UserPart{Content: content})
}

// Background lets the delegating agent go on without waiting for a task. It
// returns false if it does not wait for it.
func (d *Desk) Background(t Task) bool {
	j := d.job(t)
	return j != nil && j.let()
}

// Forget stops the tasks of a conversation and deletes them.
func (d *Desk) Forget(ctx context.Context, conversationID string) error {
	tasks, err := d.Tasks(ctx, conversationID)
	if err != nil {
		return err
	}
	for _, t := range tasks {
		if j := d.job(t); j != nil {
			j.stop()
			select {
			case <-j.over:
			case <-ctx.Done():
				return context.Cause(ctx)
			}
		}
		if err := d.store().Delete(ctx, key(conversationID, t.ID), store.Any); err != nil {
			return fmt.Errorf("team: deleting a task: %w", err)
		}
	}
	return nil
}

// Close stops all work and waits until it has ended. The desk takes no more
// tasks after that.
func (d *Desk) Close() {
	d.mu.Lock()
	d.closed = true
	jobs := slices.Collect(maps.Values(d.jobs))
	d.mu.Unlock()
	for _, j := range jobs {
		j.stop()
	}
	for _, j := range jobs {
		<-j.over
	}
}

// serve is the Run hook of the delegating agent. While it runs, it gets the
// results of its conversation; if the desk belongs to it alone, the tasks are
// forgotten afterwards.
func (d *Desk) serve(ctx context.Context, own bool, next func(context.Context) error) error {
	run := agent.RunFrom(ctx)
	id := run.ConversationID()
	d.mu.Lock()
	if d.runs == nil {
		d.runs = map[string]*agent.Run{}
	}
	d.runs[id] = run
	d.mu.Unlock()
	tasks, err := d.Tasks(ctx, id)
	if err != nil {
		return err
	}
	for _, t := range tasks {
		if t.Unread {
			if err := d.report(ctx, t); err != nil {
				return err
			}
		}
	}
	err = next(ctx)
	d.mu.Lock()
	if d.runs[id] == run {
		delete(d.runs, id)
	}
	d.mu.Unlock()
	if !own {
		return err
	}
	now, forget := time.Now(), []string{id}
	d.mu.Lock()
	delete(d.paused, id)
	for id, since := range d.paused { // most likely they are never resumed
		if now.Sub(since) > 24*time.Hour {
			delete(d.paused, id)
			forget = append(forget, id)
		}
	}
	if _, ok := errors.AsType[*agent.Paused](err); ok {
		if d.paused == nil {
			d.paused = map[string]time.Time{}
		}
		d.paused[id], forget = now, forget[1:]
	}
	d.mu.Unlock()
	for _, id := range forget {
		err = errors.Join(err, d.Forget(context.WithoutCancel(ctx), id))
	}
	return err
}

// report tells the delegating agent about a task that has stopped, now or in the
// next run of the conversation. The agent may react at once, so everything has
// to be in its place before that.
func (d *Desk) report(ctx context.Context, t Task) error {
	d.mu.Lock()
	run := d.runs[t.ConversationID]
	d.mu.Unlock()
	if run != nil {
		if _, err := run.Enqueue(&llm.ContextPart{Source: "task", Key: t.ID, Text: t.report(), Time: run.Runtime().Now()}); err == nil {
			t.Unread = false
			_, err := store.Save(ctx, d.store(), key(t.ConversationID, t.ID), t, t.revision)
			if err != nil && !errors.Is(err, store.ErrConflict) { // the agent has already done something with it
				return fmt.Errorf("team: keeping a task: %w", err)
			}
		} // else the run has just ended
	}
	d.changed(ctx, run, t)
	return nil
}

// report is what the delegating agent reads.
func (t Task) report() string {
	about := fmt.Sprintf("%s (%s, %q)", t.ID, t.Agent, short(t.Text, 80))
	switch t.Status {
	case Done:
		return "Task " + about + " is done. The answer:\n\n" + t.Output
	case Asking:
		return "In task " + about + " the agent asks:\n\n" + t.Output + "\n\nAnswer with " + messageTool + ". The work goes on when you do."
	case Blocked:
		return "Task " + about + " cannot go on. " + t.Output + " Call " + messageTool + " without a message to have the user asked."
	}
	return "Task " + about + " is not finished. " + t.Output
}

func short(text string, n int) string {
	text = strings.Join(strings.Fields(text), " ")
	if r := []rune(text); len(r) > n {
		return string(r[:n]) + "…"
	}
	return text
}

// begin registers a job.
func (d *Desk) begin(t Task, most int, waiting bool) (*job, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, llm.Failf("No more tasks are accepted.")
	}
	busy := 0
	for _, j := range d.jobs {
		if j.task.ConversationID == t.ConversationID {
			busy++
		}
		if j.task.ConversationID == t.ConversationID && j.task.ID == t.ID {
			return nil, llm.Failf("The agent is already working on task %s.", t.ID)
		}
	}
	if busy >= most {
		return nil, llm.Failf("%d tasks are being worked on, and there cannot be more. Wait until one is done.", busy)
	}
	if d.jobs == nil {
		d.jobs = map[string]*job{}
	}
	j := &job{task: t, wake: make(chan struct{}, 1), over: make(chan struct{}), waiting: waiting}
	d.jobs[key(t.ConversationID, t.ID)] = j
	return j, nil
}

// end lets somebody else work on the task of a job.
func (d *Desk) end(j *job) {
	d.mu.Lock()
	defer d.mu.Unlock()
	delete(d.jobs, key(j.task.ConversationID, j.task.ID))
}

// finish records the result of a job and reports whether somebody waits for it.
func (j *job) finish(t Task, err error) bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.result, j.err = &t, err
	return j.waiting
}

// leave says that all is done.
func (j *job) leave() {
	close(j.over)
	j.signal()
}

func (j *job) signal() {
	select {
	case j.wake <- struct{}{}:
	default:
	}
}

// let ends the waiting for a job, unless its result is there.
func (j *job) let() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	if !j.waiting || j.result != nil {
		return false
	}
	j.waiting = false
	j.signal()
	return true
}

// settled reports whether the call that gave the task has to wait no longer.
func (j *job) settled() bool {
	select {
	case <-j.over:
		return true
	default:
	}
	j.mu.Lock()
	defer j.mu.Unlock()
	return !j.waiting
}

func (j *job) stop() {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.stopped = true
	if j.cancel != nil {
		j.cancel(errStopped)
	}
}

func (j *job) begun(cancel context.CancelCauseFunc) {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.cancel = cancel
	if j.stopped {
		cancel(errStopped)
	}
}

// running connects a job with the run of its worker.
func (j *job) running(run *agent.Run) error {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.run = run
	for _, p := range j.early {
		if _, err := run.Enqueue(p); err != nil {
			return err
		}
	}
	j.early = nil
	return nil
}

func (j *job) send(p llm.RequestPart) bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.result != nil {
		return false
	}
	if j.run == nil {
		j.early = append(j.early, p)
		return true
	}
	_, err := j.run.Enqueue(p)
	return err == nil
}
