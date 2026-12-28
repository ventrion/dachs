package team

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

// Manage lets a model look after its tasks. It can have them done in the
// background, check on them, send messages to the agents, answer what they ask,
// have them go on after they have finished, and stop them.
type Manage struct {
	// Max is how many tasks can be worked on at the same time. The default is 8.
	Max int
	// After moves a task to the background when the model has waited for it that
	// long. Zero means never.
	After time.Duration
	// Desk keeps the tasks, so that the model can go back to them in later runs
	// of the conversation. By default they are forgotten when the run has ended,
	// or a day after it has paused.
	Desk *Desk
	// Detach lets the run end while tasks are being worked on. The results are
	// delivered in the next run of the conversation; see [Desk.Changed]. What
	// such tasks use does not count towards the limits of the run, so give the
	// members limits of their own.
	Detach bool
}

const (
	checkTool   = "check_tasks"
	messageTool = "message_task"
	stopTool    = "stop_task"
	askTool     = "ask_back"
)

func (l *lead) managing() []tool.Set {
	return []tool.Set{
		tool.New(checkTool, "Shows how far your tasks are.", l.check, tool.OfKind(tool.Reads)),
		tool.New(messageTool, "Sends the agent of a task a message: an answer, a correction, a further request. An agent that has finished goes on in the background with it.", l.message),
		tool.New(stopTool, "Stops the work on a task.", l.stop),
	}
}

// askBack is a tool of the members.
var askBack = tool.New(askTool, "Asks the agent that has given you the task. Use it if you lack something you cannot find out or decide yourself. Your work is interrupted until the answer is there.", func(_ context.Context, in struct {
	Question string `json:"question"`
}) (string, error) {
	return "", tool.AskUser(map[string]any{"question": in.Question})
}, tool.OfKind(tool.Thinks))

func taskID(names ...string) string {
	sum := sha256.Sum256([]byte(strings.Join(names, "\x00")))
	return hex.EncodeToString(sum[:4])
}

// give starts a new task.
func (l *lead) give(ctx context.Context, run *agent.Run, w worker, in taskArgs) (any, error) {
	conv := run.ConversationID()
	names := []string{conv, tool.CallFrom(ctx).ID}
	for {
		t, err := l.Manage.Desk.task(ctx, conv, taskID(names...))
		if err == nil && t.Status == Blocked { // the call has been waiting for an approval
			return l.start(ctx, run, w, t, "", []agent.Option{agent.Resume(t.Conversation, nil)}, how{waiting: true, attached: true})
		}
		if errors.Is(err, store.ErrNotFound) || err == nil && durable.In(ctx) {
			break
		}
		if err != nil {
			return nil, err
		}
		names = append(names, "again") // some providers use the IDs of calls more than once
	}
	t := Task{ID: taskID(names...), ConversationID: conv, Agent: in.Agent, Model: in.Model, Text: in.Task, Started: run.Runtime().Now()}
	return l.start(ctx, run, w, t, w.prompt(in.Task), nil, how{waiting: !in.Background, attached: !l.Manage.Detach})
}

// how a task is started.
type how struct {
	waiting  bool // for the result
	attached bool // the run does not end before the task
}

func (l *lead) start(ctx context.Context, run *agent.Run, w worker, t Task, prompt string, opts []agent.Option, how how) (any, error) {
	d := l.Manage.Desk
	if !how.attached && durable.In(ctx) {
		return nil, fmt.Errorf("team: a task of a workflow cannot outlast the run: %w", llm.ErrUnsupported)
	}
	t.Status, t.Output, t.Ended, t.Unread = Running, "", time.Time{}, false
	t.Turns++
	j, err := d.begin(t, l.Manage.Max, how.waiting)
	if err != nil {
		return nil, err
	}
	if err := d.save(ctx, &t); err != nil {
		d.end(j)
		j.leave()
		return nil, err
	}
	d.changed(ctx, run, t)

	w.opts = append(slices.Clip(w.opts), opts...)
	work := func(ctx context.Context) error {
		ctx, cancel := context.WithCancelCause(ctx)
		defer cancel(nil)
		j.begun(cancel)
		return l.work(ctx, run, w, j, prompt)
	}
	if how.attached {
		if err := run.Go(ctx, work); err != nil {
			d.end(j)
			j.leave()
			return nil, err
		}
	} else {
		w.opts = append(w.opts, agent.Author(giver(run)), agent.UserID(run.UserID()))
		go work(agent.Detach(ctx)) // Desk.Close waits for it
	}
	if !how.waiting {
		return fmt.Sprintf("%s works on it in the background. The ID of the task is %s.", t.Agent, t.ID), nil
	}
	return l.await(ctx, run, w, j)
}

func giver(run *agent.Run) string {
	if name := run.Agent(); name != "" {
		return "agent " + name
	}
	return "another agent"
}

// await waits for a job on behalf of a call.
func (l *lead) await(ctx context.Context, run *agent.Run, w worker, j *job) (any, error) {
	if after := l.Manage.After; after > 0 && !durable.In(ctx) {
		defer time.AfterFunc(after, func() { j.let() }).Stop()
	}
	if err := run.Runtime().Wait(ctx, j.wake, j.settled); err != nil {
		j.let()
		return nil, err
	}
	j.mu.Lock()
	t, err, waiting := j.result, j.err, j.waiting
	j.mu.Unlock()
	switch {
	case !waiting:
		return fmt.Sprintf("This takes longer. %s goes on in the background, and the result arrives as a message. The ID of the task is %s.", j.task.Agent, j.task.ID), nil
	case err != nil:
		return nil, err
	case t.Status == Blocked:
		// Pause the way the agent has, so that this run pauses as well.
		res, err := w.agent.Nested(ctx, "", append(slices.Clip(w.opts), agent.Tools(askBack), agent.Resume(t.Conversation, nil))...)
		if err != nil {
			return nil, err
		}
		return res.Output, nil
	}
	return tool.Result{Value: t.report(), Failed: t.Status == Failed || t.Status == Stopped}, nil
}

// outcome is what the work on a task has led to.
type outcome struct {
	Status       Status             `json:"status"`
	Output       string             `json:"output"`
	Usage        llm.Usage          `json:"usage,omitzero"`
	Conversation agent.Conversation `json:"conversation"`
}

// work runs the agent and hands over the result. Its error ends the run.
func (l *lead) work(ctx context.Context, run *agent.Run, w worker, j *job, prompt string) error {
	d, t := l.Manage.Desk, j.task
	defer j.leave()
	now := run.Runtime().Now
	o, err := durable.Step(ctx, fmt.Sprintf("task %s %d", t.ID, t.Turns), func(ctx context.Context) (outcome, error) {
		res, err := w.agent.Nested(ctx, prompt, append(slices.Clip(w.opts), agent.Tools(askBack), agent.Use(agent.Hooks{
			Run: func(ctx context.Context, next func(context.Context) error) error {
				if err := j.running(agent.RunFrom(ctx)); err != nil {
					return err
				}
				return next(ctx)
			},
		}))...)
		return l.outcome(ctx, run, res, err)
	})
	t.Status, t.Output, t.Usage, t.Conversation, t.Ended = o.Status, o.Output, t.Usage.Add(o.Usage), o.Conversation, now()
	if err != nil {
		t.Status, t.Output, t.Conversation = Failed, "The agent has failed.", j.task.Conversation
	}
	waited := j.finish(t, err)
	t.Unread = !waited && err == nil && t.Status != Stopped
	serr := d.save(ctx, &t)
	d.end(j)
	ctx = context.WithoutCancel(ctx)
	switch {
	case serr != nil:
		return errors.Join(err, serr)
	case t.Unread:
		return d.report(ctx, t)
	}
	d.changed(ctx, run, t)
	if waited {
		return nil // the call returns the error
	}
	return err
}

func (l *lead) outcome(ctx context.Context, run *agent.Run, res *agent.Result[any], err error) (outcome, error) {
	if err == nil {
		_, text, err := tool.Render(res.Output)
		return outcome{Done, text, res.Usage, res.Conversation}, err
	}
	if p, ok := errors.AsType[*agent.Paused](err); ok {
		o := outcome{Blocked, "", p.Usage, p.Conversation}
		var questions, calls []string
		for _, c := range p.Conversation.Pending {
			if c.Tool == askTool && c.Nested == nil {
				questions = append(questions, fmt.Sprint(c.Meta["question"]))
			}
		}
		for _, c := range p.Calls {
			calls = append(calls, fmt.Sprintf("%s %s", c.Tool, short(string(c.Args), 200)))
		}
		if o.Output = "The user has to decide about: " + strings.Join(calls, "; ") + "."; len(questions) > 0 {
			o.Status, o.Output = Asking, strings.Join(questions, "\n")
		}
		return o, nil
	}
	e, _ := errors.AsType[*agent.RunError](err)
	if e == nil {
		return outcome{}, err
	}
	if ctx.Err() != nil {
		if durable.In(ctx) && context.Cause(ctx) != errStopped {
			return outcome{}, err // the work goes on here when the workflow is repeated
		}
		return outcome{Stopped, unfinished("The work was stopped.", e.Conversation), e.Usage, e.Conversation}, nil
	}
	if reason, conv := l.failure(ctx, attachedTo(ctx, run), err); reason != "" {
		return outcome{Failed, unfinished(reason, conv), e.Usage, conv}, nil
	}
	return outcome{}, err
}

// attachedTo returns run if ctx belongs to it, and nil for detached work.
func attachedTo(ctx context.Context, run *agent.Run) *agent.Run {
	if agent.RunFrom(ctx) == nil {
		return nil
	}
	return run
}

type taskRef struct {
	TaskID string `json:"task_id"`
}

func (l *lead) find(ctx context.Context, id string) (*agent.Run, Task, error) {
	run := agent.RunFrom(ctx)
	t, err := l.Manage.Desk.task(ctx, run.ConversationID(), id)
	if errors.Is(err, store.ErrNotFound) {
		return run, t, llm.Failf("There is no task %q in this conversation.", id)
	}
	return run, t, err
}

func (l *lead) message(ctx context.Context, in struct {
	taskRef
	Message string `json:"message,omitzero" description:"Leave it out only to have the user asked for an approval the task is waiting for"`
}) (any, error) {
	run, t, err := l.find(ctx, in.TaskID)
	if err != nil {
		return nil, err
	}
	empty := strings.TrimSpace(in.Message) == ""
	if empty && t.Status != Blocked {
		return nil, llm.Retryf("There is no message.")
	}
	if t.Status == Running {
		j := l.Manage.Desk.job(t)
		if j != nil && j.send(&llm.UserPart{Author: giver(run), Content: []llm.Content{llm.Text(in.Message)}, Time: run.Runtime().Now()}) {
			return "The agent reads it before its next step.", nil
		}
		return nil, llm.Failf("The agent has just stopped working. Its result arrives now; send the message again if it is still needed.")
	}
	w, err := l.worker(run, t.Agent, t.Model)
	if err != nil {
		return nil, err
	}
	how := how{attached: !l.Manage.Detach}
	var opts []agent.Option
	switch {
	case empty:
		how.waiting, how.attached = true, true
		opts = append(opts, agent.Resume(t.Conversation, nil))
	case t.Status == Asking:
		answers := agent.Decisions{}
		for _, c := range t.Conversation.Pending {
			if c.Tool == askTool && c.Nested == nil {
				answers[c.CallID] = agent.Answer(in.Message)
			}
		}
		opts = append(opts, agent.Resume(t.Conversation, answers))
		in.Message = ""
	case len(t.Conversation.Messages) == 0: // interrupted before anything was kept
		in.Message = w.prompt(t.Text) + "\n\n" + in.Message
	default:
		opts = append(opts, agent.Continue(t.Conversation))
	}
	return l.start(ctx, run, w, t, in.Message, opts, how)
}

func (l *lead) stop(ctx context.Context, in taskRef) (string, error) {
	_, t, err := l.find(ctx, in.TaskID)
	if err != nil {
		return "", err
	}
	switch d := l.Manage.Desk; t.Status {
	case Running:
		d.Stop(t)
	case Asking, Blocked:
		t.Status, t.Output, t.Unread = Stopped, "The work was stopped.", false
		if err := d.save(ctx, &t); err != nil {
			return "", err
		}
		d.changed(ctx, agent.RunFrom(ctx), t)
	default:
		return "Nobody is working on it any more.", nil
	}
	return "Stopped.", nil
}

// view is what the model sees of a task.
type view struct {
	TaskID string `json:"task_id"`
	Agent  string `json:"agent"`
	Task   string `json:"task"`
	Status Status `json:"status"`
	// These are about work in progress.
	Time  string   `json:"time,omitzero"`
	Steps int      `json:"steps,omitzero"`
	Doing []string `json:"doing,omitempty"`
	Said  string   `json:"said,omitzero"`

	Output string `json:"output,omitzero"`
}

func (l *lead) check(ctx context.Context, in struct {
	TaskID string `json:"task_id,omitzero" description:"Shows everything about this task, including its answer. Otherwise you get an overview of all tasks"`
}) ([]view, error) {
	// How far a task is can be different when a workflow is repeated.
	return durable.Step(ctx, "check", func(ctx context.Context) ([]view, error) {
		run, d := agent.RunFrom(ctx), l.Manage.Desk
		var tasks []Task
		var err error
		if in.TaskID == "" {
			tasks, err = d.Tasks(ctx, run.ConversationID())
		} else {
			tasks = make([]Task, 1)
			_, tasks[0], err = l.find(ctx, in.TaskID)
		}
		views := []view{}
		for _, t := range tasks {
			v := view{TaskID: t.ID, Agent: t.Agent, Task: short(t.Text, 80), Status: t.Status}
			if in.TaskID != "" {
				v.Task, v.Output = t.Text, t.Output
			}
			if j := d.job(t); j != nil {
				v.Time = run.Runtime().Now().Sub(t.Started).Round(time.Second).String()
				j.mu.Lock()
				worker := j.run
				j.mu.Unlock()
				if worker != nil {
					v.Steps = worker.Step()
					if r := worker.Messages().LastResponse(); r != nil {
						v.Said = short(r.Text(), 300)
						for _, c := range r.ToolCalls() {
							v.Doing = append(v.Doing, c.Tool+" "+short(c.Args, 100))
						}
					}
				}
			}
			views = append(views, v)
		}
		return views, err
	})
}
