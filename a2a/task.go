package a2a

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"
	"time"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/ui"
)

// What a server keeps in the store. The keys go on with the owner and the ID of
// the task.
const (
	taskPrefix  = "a2a-task" // Task
	leasePrefix = "a2a-live" // lease, while a server works on the task
	pushPrefix  = "a2a-push" // []Push

	contextPrefix = "a2a-context" // current, with the ID of the context instead
)

// current is the last task of a conversation, which has one at a time.
type current struct {
	Task string `json:"task"`
}

const (
	beat     = 10 * time.Second // how often a server says that it is alive
	lifetime = time.Minute      // without a beat
	poll     = time.Second      // how often the store is asked about the tasks of other servers
)

const outputID = "output"

var (
	errCanceled = errors.New("the task was canceled")
	errStopped  = errors.New("the server has stopped")
	errLost     = errors.New("another server has taken over the task")
)

// lease says that a server is working on a task. There is none in the first
// seconds.
type lease struct {
	Until time.Time `json:"until"`
	// Cancel is when somebody asked another server to stop the work.
	Cancel time.Time `json:"cancel,omitzero"`
}

func now() time.Time { return time.Now().UTC().Truncate(time.Millisecond) }

func ended(t *Task) error {
	return failure(CodeUnsupported, map[string]string{"taskId": t.ID, "state": string(t.Status.State)},
		"The task has ended; send a message with its context ID, but without a task ID, to go on")
}

func busy(id string) error {
	return failure(CodeUnsupported, map[string]string{"taskId": id}, "The agent is still working on the task %s; wait for it, or cancel it", id)
}

// received refuses a message that a client has sent again, because it has not
// seen the answer for example. If it was about what the task waited for then,
// it is not about what it waits for now.
func received(id string) error {
	return invalid("message.messageId", "The message %s has been received already; ask for the task to see what has become of it", id)
}

// has reports whether a message is part of the task.
func (t *Task) has(id string) bool {
	return slices.ContainsFunc(t.History, func(m Message) bool { return m.ID == id })
}

// find returns the work on a task in this process, or nil.
func (s *Server) find(owner, id string) *work {
	s.mu.Lock()
	defer s.mu.Unlock()
	if w := s.running[store.Key(owner, id)]; w != nil && w.begun {
		return w
	}
	return nil
}

// load returns a task. If the server that has worked on it is gone, it has
// failed.
func (s *Server) load(ctx context.Context, owner, id string) (*Task, string, error) {
	if id == "" || len(id) > 256 {
		return nil, "", notFound(id)
	}
	for {
		if w := s.find(owner, id); w != nil {
			t := w.snapshot()
			return &t, "", nil
		}
		t, revision, err := store.Load[Task](ctx, s.tasks, store.Key(taskPrefix, owner, id))
		if errors.Is(err, store.ErrNotFound) {
			return nil, "", notFound(id)
		}
		if err != nil || t.Status.State != Working || time.Since(t.Status.Time) < lifetime {
			return &t, revision, err
		}
		live, _, err := store.Load[lease](ctx, s.tasks, store.Key(leasePrefix, owner, id))
		if err == nil && time.Now().Before(live.Until) {
			return &t, revision, nil
		}
		if err != nil && !errors.Is(err, store.ErrNotFound) {
			return nil, "", err
		}
		err = s.finish(ctx, owner, &t, revision, Failed, "The agent has stopped working on this task.")
		if !errors.Is(err, store.ErrConflict) { // otherwise it has just ended
			return &t, "", err
		}
	}
}

// finish ends a task that nobody is working on.
func (s *Server) finish(ctx context.Context, owner string, t *Task, revision string, state State, text string) error {
	u := &StatusUpdate{TaskID: t.ID, ContextID: t.ContextID, Status: Status{State: state, Time: now()}}
	if text != "" {
		u.Status.Message = said(t, Part{Text: text})
	}
	update := &Update{Status: u}
	all := tracker{task: *t}
	all.apply(update)
	*t = all.task
	if _, err := store.Save(ctx, s.tasks, store.Key(taskPrefix, owner, t.ID), t, revision); err != nil {
		return err
	}
	if s.o.Push {
		s.background(func() { s.notify(owner, t.ID, update, map[string]bool{}) })
	}
	return nil
}

// said returns a message of the agent about a task.
func said(t *Task, parts ...Part) *Message {
	return &Message{ID: uuid.NewV7().String(), ContextID: t.ContextID, TaskID: t.ID, Role: RoleAgent, Parts: parts}
}

// watch follows a task on which another server is working.
func (s *Server) watch(ctx context.Context, owner string, t *Task) iter.Seq[*Update] {
	return func(yield func(*Update) bool) {
		if !yield(&Update{Task: t}) {
			return
		}
		for t.Status.State == Working {
			select {
			case <-time.After(poll):
			case <-ctx.Done():
				return
			}
			next, _, err := s.load(ctx, owner, t.ID)
			if err != nil {
				return
			}
			for _, a := range next.Artifacts {
				if !slices.ContainsFunc(t.Artifacts, func(old Artifact) bool { return old.ID == a.ID }) &&
					!yield(&Update{Artifact: &ArtifactUpdate{TaskID: t.ID, ContextID: t.ContextID, Artifact: a, Last: true}}) {
					return
				}
			}
			if (next.Status.State != t.Status.State || !next.Status.Time.Equal(t.Status.Time)) && !yield(&Update{Status: &StatusUpdate{TaskID: t.ID, ContextID: t.ContextID, Status: next.Status}}) {
				return
			}
			t = next
		}
	}
}

// work is what a server does for one message of a client.
type work struct {
	server *Server
	owner  string
	id     string   // of the task
	modes  []string // media types that the client accepts
	begun  bool     // whether others can see it; protected by the server's lock
	done   chan struct{}

	ctx      context.Context
	cancel   context.CancelCauseFunc
	started  time.Time
	options  []agent.Option
	revision string // of the task in the store
	fresh    bool   // whether the next text begins the output
	spoken   bool   // whether clients have seen a text as the output
	files    []*llm.File
	first    Task // as it was before the agent began

	mu      sync.Mutex
	tracker tracker
	log     []entry
	changed chan struct{} // closed when there is a new entry
}

// entry is an update, and how it is sent as a notification, if it is.
type entry struct{ update, push *Update }

// start begins to work on a message.
func (s *Server) start(c *call) (*Request, *work, error) {
	in := &Request{}
	if err := c.decode(in); err != nil {
		return nil, nil, err
	}
	if err := checkHistory(in.Config.History); err != nil {
		return nil, nil, err
	}
	content, err := s.content(&in.Message)
	if err != nil {
		return nil, nil, err
	}
	if in.Config.Push != nil {
		if err := s.checkPush(in.Config.Push); err != nil {
			return nil, nil, err
		}
	}
	w := &work{server: s, owner: c.owner, modes: in.Config.OutputModes, done: make(chan struct{}), changed: make(chan struct{}), fresh: true}
	if s.o.Run != nil {
		if w.options, err = s.o.Run(c.Request, in); err != nil {
			return nil, nil, err
		}
	}
	id := in.Message.TaskID
	if id == "" {
		id = uuid.NewV7().String()
	}
	if err := s.reserve(w, id); err != nil {
		return nil, nil, err
	}
	// The task goes on when the client has gone.
	w.ctx, w.cancel = context.WithCancelCause(context.WithoutCancel(c.Context()))
	if in.Message.TaskID != "" {
		err = w.resume(c.Context(), in, content)
	} else {
		err = w.create(c.Context(), in, content)
	}
	if err != nil {
		w.cancel(err)
		s.release(w)
		s.work.Done()
		return nil, nil, err
	}
	w.first = w.snapshot()
	s.mu.Lock()
	w.begun = true
	s.mu.Unlock()
	go w.run() // Shutdown waits for it
	return in, w, nil
}

// reserve makes room for the work on a task.
func (s *Server) reserve(w *work, id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	key := store.Key(w.owner, id)
	switch {
	case s.closed:
		return ui.Refuse(503, "The server is shutting down.")
	case s.running[key] != nil:
		return busy(id)
	case len(s.running) >= s.o.MaxRunning:
		return ui.Refuse(503, "The agent is busy. Try again later.")
	}
	w.id = id
	s.running[key] = w
	s.work.Add(1)
	return nil
}

// release lets others work on the task. What the store has of it counts now.
func (s *Server) release(w *work) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if key := store.Key(w.owner, w.id); s.running[key] == w {
		delete(s.running, key)
	}
}

// create begins a task.
func (w *work) create(ctx context.Context, in *Request, content []llm.Content) (err error) {
	s, contextID := w.server, in.Message.ContextID
	var (
		last                       current
		previous                   *Task
		lastRevision, taskRevision string
		c                          *chat.Chat
	)
	if contextID == "" {
		contextID = uuid.NewV7().String()
	} else {
		last, lastRevision, err = store.Load[current](ctx, s.tasks, store.Key(contextPrefix, w.owner, contextID))
		if err != nil && !errors.Is(err, store.ErrNotFound) {
			return err
		}
		if last.Task != "" {
			previous, taskRevision, err = s.load(ctx, w.owner, last.Task)
			switch {
			case isNotFound(err):
				previous = nil
			case err != nil:
				return err
			case previous.Status.State == Working:
				return busy(last.Task)
			}
		}
		// The conversation is read when nobody works on it any more.
		if c, err = s.chats.Load(ctx, w.owner, contextID); err != nil && !errors.Is(err, chat.ErrNotFound) {
			return err
		}
	}
	if c == nil {
		c = chat.New(w.owner, contextID)
		c.Title = title(content)
	}
	w.tracker.task = Task{ID: w.id, ContextID: c.ID}
	err = w.begin(ctx, in, c, nil, content)
	if err == nil {
		// Now that the task is there, whoever finds it in the conversation sees
		// that it goes on. Of several that come this far, one succeeds.
		_, err = store.Save(ctx, s.tasks, store.Key(contextPrefix, w.owner, c.ID), current{w.id}, lastRevision)
		if errors.Is(err, store.ErrConflict) {
			if last, _, err = store.Load[current](ctx, s.tasks, store.Key(contextPrefix, w.owner, c.ID)); err == nil {
				err = busy(last.Task)
			}
		}
	}
	if err != nil {
		ctx := context.WithoutCancel(ctx)
		s.tasks.Delete(ctx, store.Key(taskPrefix, w.owner, w.id), store.Any)
		s.tasks.Delete(ctx, store.Key(pushPrefix, w.owner, w.id), store.Any)
		return err
	}
	if previous != nil && previous.Status.State.Waiting() {
		s.finish(ctx, w.owner, previous, taskRevision, Canceled, "The conversation has gone on with another task.")
	}
	return nil
}

// resume goes on with a task that has waited for the client.
func (w *work) resume(ctx context.Context, in *Request, content []llm.Content) error {
	s, m := w.server, &in.Message
	t, revision, err := s.load(ctx, w.owner, w.id)
	switch {
	case err != nil:
		return err
	case m.ContextID != "" && m.ContextID != t.ContextID:
		return invalid("message.contextId", "The task belongs to another context")
	case t.Status.State.Final():
		return ended(t)
	case !t.Status.State.Waiting():
		return busy(w.id)
	case t.has(m.ID):
		return received(m.ID)
	}
	c, err := s.chats.Load(ctx, w.owner, t.ContextID)
	if err != nil && !errors.Is(err, chat.ErrNotFound) {
		return err
	}
	var waiting []agent.PendingCall
	if err == nil {
		waiting = ui.Waiting(c.Conversation)
	}
	// If it waits for something else by now, the message is not about that.
	same := slices.EqualFunc(waiting, t.Questions(), func(c agent.PendingCall, q Question) bool { return c.CallID == q.CallID })
	if len(waiting) == 0 || !same {
		s.finish(ctx, w.owner, t, revision, Canceled, "The conversation has gone on without this task.")
		return ended(t)
	}
	decisions, content, err := decide(waiting, m, content)
	if err != nil {
		return err
	}
	w.tracker.task, w.revision = *t, revision
	return w.begin(ctx, in, c, decisions, content)
}

// begin writes down that the work begins. Until then, nothing has changed for
// others.
func (w *work) begin(ctx context.Context, in *Request, c *chat.Chat, decisions agent.Decisions, content []llm.Content) error {
	t := &w.tracker.task
	m := in.Message
	m.TaskID, m.ContextID, m.Parts = t.ID, t.ContextID, withoutFiles(m.Parts)
	w.tracker.apply(&Update{Status: &StatusUpdate{Status: Status{State: Working, Time: now()}}})
	t.History = append(t.History, m)
	if in.Config.Push != nil {
		if _, err := w.server.addPush(ctx, w.owner, w.id, in.Config.Push); err != nil {
			return err
		}
	}
	w.started = t.Status.Time
	w.options = append(w.options, w.server.chats.Continue(c), agent.Decide(decisions), agent.Attach(content...))
	err := w.save(ctx, *t)
	if errors.Is(err, store.ErrConflict) {
		return busy(w.id)
	}
	return err
}

func (w *work) save(ctx context.Context, t Task) (err error) {
	w.revision, err = store.Save(ctx, w.server.tasks, store.Key(taskPrefix, w.owner, w.id), t, w.revision)
	return err
}

// run does the work.
func (w *work) run() {
	s := w.server
	defer s.work.Done()
	defer context.AfterFunc(s.ctx, func() { w.cancel(context.Cause(s.ctx)) })()
	defer w.cancel(nil)
	if s.o.Push {
		s.work.Go(w.push)
	}
	var side sync.WaitGroup
	side.Go(w.beat)

	stream := s.agent.Stream(w.ctx, "", w.options...)
	for ev := range stream.Events() {
		w.event(ev)
	}
	res, err := stream.Result()
	cause := context.Cause(w.ctx)
	if err != nil {
		w.drop() // only a complete output is a result
	}
	t := &w.tracker.task // only this goroutine changes it
	switch paused, isPaused := errors.AsType[*agent.Paused](err); {
	case err == nil:
		w.output(res)
		w.set(Completed, nil)
	case errors.Is(cause, errCanceled):
		w.set(Canceled, nil)
	case cause != nil:
		w.set(Failed, said(t, Part{Text: "The agent was stopped before it had finished."}))
	case isPaused:
		w.sendFiles(nil)
		w.set(InputRequired, said(t, w.questions(ui.Waiting(paused.Conversation))...))
	default:
		w.set(Failed, said(t, Part{Text: s.ui.Text(err)}))
	}
	close(w.done)
	side.Wait()
	s.tasks.Delete(context.WithoutCancel(w.ctx), store.Key(leasePrefix, w.owner, w.id), store.Any)
}

// beat tells other servers that this one is alive, and listens to them.
func (w *work) beat() {
	ticker := time.NewTicker(beat)
	defer ticker.Stop()
	for {
		select {
		case <-w.done:
			return
		case <-ticker.C:
		}
		l, err := store.Update(w.ctx, w.server.tasks, store.Key(leasePrefix, w.owner, w.id), func(l *lease, _ bool) error {
			l.Until = time.Now().Add(lifetime)
			return nil
		})
		if err == nil && l.Cancel.After(w.started) {
			w.cancel(errCanceled)
		}
	}
}

func (w *work) event(ev agent.Event) {
	switch ev := ev.(type) {
	case *llm.PartStart:
		if p, ok := ev.Part.(*llm.TextPart); ok {
			w.say(p.Text)
		}
	case *llm.PartDelta:
		w.say(ev.Text)
	case *agent.RequestStarted:
		w.fresh = true // if the last response has broken off
	case *agent.ResponseReceived:
		for _, p := range ev.Response.Parts {
			if p, ok := p.(*llm.FilePart); ok && p.File != nil && (p.File.Data != nil || p.File.URL != "") {
				w.files = append(w.files, p.File)
			}
		}
		if len(ev.Response.ToolCalls()) == 0 {
			w.fresh = true
			return
		}
		// What was said is not the output, but about what the agent does next.
		w.drop()
		if text := ev.Response.Text(); text != "" {
			w.set(Working, said(&w.tracker.task, Part{Text: text}))
		}
	}
}

// say sends a piece of the output, if that is text.
func (w *work) say(text string) {
	if text != "" && w.server.texts {
		w.publish(w.artifact(Artifact{ID: outputID, Parts: []Part{{Text: text}}}, !w.fresh, false), nil)
		w.fresh, w.spoken = false, true
	}
}

// drop takes back what was sent of the output. If there is another one, it
// replaces the old one for the clients.
func (w *work) drop() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.tracker.remove(outputID)
	w.fresh = true
}

func (w *work) artifact(a Artifact, more, last bool) *Update {
	return &Update{Artifact: &ArtifactUpdate{TaskID: w.id, ContextID: w.tracker.task.ContextID, Artifact: a, Append: more, Last: last}}
}

// output sends the result of the agent.
func (w *work) output(res *agent.Result[any]) {
	part, file := w.part(res.Output)
	all := w.artifact(Artifact{ID: outputID, Parts: []Part{part}}, false, true)
	i := slices.IndexFunc(w.tracker.task.Artifacts, func(a Artifact) bool { return a.ID == outputID })
	switch {
	case part.isText() && part.Text == "" && !w.spoken:
	case i >= 0 && part.isText() && w.tracker.task.Artifacts[i].Text() == part.Text: // the client has it
		w.publish(w.artifact(Artifact{ID: outputID, Parts: []Part{{}}}, true, true), all)
	default:
		w.publish(all, all)
	}
	w.sendFiles(file)
}

// sendFiles sends the files that the model has made, except for the output.
func (w *work) sendFiles(output *llm.File) {
	for _, f := range w.files {
		if output != nil && output.Equal(f) {
			continue
		}
		n := 1
		for _, a := range w.tracker.task.Artifacts {
			if a.ID != outputID {
				n++
			}
		}
		u := w.artifact(Artifact{ID: fmt.Sprintf("file-%d", n), Name: f.Name, Parts: []Part{FilePart(f)}}, false, true)
		w.publish(u, u)
	}
}

// part returns the output in a format that the client accepts, if possible, and
// the file that it is, if it is one.
func (w *work) part(output any) (Part, *llm.File) {
	switch v := output.(type) {
	case string:
		return Part{Text: v}, nil
	case *llm.File:
		if v != nil && (v.Data != nil || v.URL != "") {
			return FilePart(v), v
		}
	}
	data, err := jsonx.Marshal(output)
	if err != nil {
		w.server.ui.Text(err) // for the log
		data = []byte("null")
	}
	if len(w.modes) > 0 && !matches(w.modes, "application/json") && matches(w.modes, "text/plain") {
		return Part{Text: string(data)}, nil
	}
	return Part{Data: data, MediaType: "application/json"}, nil
}

// set changes the state of the task. It is saved before anybody is told, and
// unless the work goes on, the next message for the task can come right after.
func (w *work) set(state State, m *Message) {
	u := &Update{Status: &StatusUpdate{TaskID: w.id, ContextID: w.tracker.task.ContextID, Status: Status{State: state, Message: m, Time: now()}}}
	next := tracker{task: w.snapshot()}
	next.apply(u)
	ctx, cancel := context.WithTimeout(context.WithoutCancel(w.ctx), 30*time.Second)
	defer cancel()
	switch err := w.save(ctx, next.task); {
	case errors.Is(err, store.ErrConflict):
		w.cancel(errLost)
	case err != nil:
		w.server.ui.Text(err) // for the log
	}
	if state != Working {
		w.server.release(w)
	}
	w.publish(u, u)
}

// publish changes the task and tells everybody who follows it.
func (w *work) publish(u, push *Update) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.tracker.apply(u)
	w.log = append(w.log, entry{u, push})
	close(w.changed)
	w.changed = make(chan struct{})
}

func (w *work) snapshot() Task {
	t, _ := w.now()
	return t
}

// now returns the task as it is, and the length of the log.
func (w *work) now() (Task, int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.tracker.snapshot(), len(w.log)
}

// follow returns everything that happens to the task until the work ends. It
// begins with t, which is the task after the first n entries of the log.
func (w *work) follow(ctx context.Context, t *Task, n int) iter.Seq[*Update] {
	return func(yield func(*Update) bool) {
		if !yield(&Update{Task: t}) {
			return
		}
		for e := range w.entries(ctx, n) {
			if !yield(e.update) {
				return
			}
		}
	}
}

// entries returns the entries of the log from the index n on.
func (w *work) entries(ctx context.Context, n int) iter.Seq[entry] {
	return func(yield func(entry) bool) {
		for ended := false; ; {
			w.mu.Lock()
			news, changed := w.log[n:], w.changed
			w.mu.Unlock()
			for _, e := range news {
				if !yield(e) {
					return
				}
			}
			n += len(news)
			if ended {
				return
			}
			select {
			case <-changed:
			case <-w.done: // look once more
				ended = true
			case <-ctx.Done():
				return
			}
		}
	}
}

func title(content []llm.Content) string {
	for _, c := range content {
		if t, ok := c.(llm.Text); ok {
			line, _, _ := strings.Cut(strings.TrimSpace(string(t)), "\n")
			if r := []rune(line); len(r) > 60 {
				line = strings.TrimSpace(string(r[:60])) + "…"
			}
			return line
		}
	}
	return ""
}
