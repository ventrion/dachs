package a2a

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json/jsontext"
	"errors"
	"io"
	"iter"
	"mime"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/jsonrpc"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/ui"
)

// Options are the settings of a [Server]. The zero value serves everybody, keeps
// everything in memory, and accepts only text.
type Options struct {
	// Card describes the agent to clients. What is empty is filled in: the name
	// and the description from the agent, one skill that is the whole agent, and
	// this server as the only interface. Capabilities are those of the server,
	// apart from the extensions, which are up to Run.
	//
	// Clients can only send files whose types are among the InputModes of the card
	// or of a skill, such as "image/png" or "image/*". The default is text and
	// JSON.
	Card Card
	// URL is where clients reach the server, such as "https://example.com/agent".
	// By default it is derived from the request for the card, which is wrong
	// behind a proxy that speaks another protocol or changes the path.
	URL string

	// Chats keeps the conversations. The ID of a chat is that of the context.
	Chats *chat.Store
	// Tasks keeps the tasks. Several servers for the same agent can share it, and
	// Chats: each can answer for the tasks of the others.
	Tasks store.Store

	// Owner returns the user who sent the request, and refuses it with an error
	// made with [ui.Refuse] if there is none. A user cannot see or change the
	// tasks of others. Without this function, whoever knows the ID of a task or
	// context has access to it, and tasks can only be listed by context.
	Owner func(r *http.Request) (string, error)
	// Run returns further options for the run that a request starts. The request is
	// not to be trusted. An error made with [ui.Refuse] is shown to the client.
	Run func(r *http.Request, in *Request) ([]agent.Option, error)
	// AllowFile decides about files a client refers to by URL. The default is
	// [ui.PublicFile].
	AllowFile func(f *llm.File) bool
	// Visibility says what the client is told about a tool call that it is asked
	// to approve. Unless it is [ui.Public], the arguments are left out.
	Visibility func(tool string) ui.Visibility
	// ErrorText returns what the client is told about an error. By default that is
	// only the kind of problem. This is also the place to log errors.
	ErrorText func(err error) string

	// Push lets clients ask for notifications at a web address of their choice.
	Push bool
	// PushClient sends the notifications. The default one only accepts https, and
	// does not reach addresses in private networks. With another one, that is its
	// responsibility.
	PushClient *http.Client

	// MaxRunning is how many tasks the server works on at the same time. More are
	// refused. The default is 100.
	MaxRunning int
	// MaxBytes limits the size of a request. The default is 32 MiB.
	MaxBytes int64
	// KeepAlive is how long a stream may be silent before a comment is sent, so
	// that proxies do not close it. The default is 15 seconds; a negative value
	// turns it off.
	KeepAlive time.Duration
}

// Server is an [http.Handler] that offers an agent to others. Make it with [New]
// and call Shutdown in the end.
type Server struct {
	o     Options
	card  Card
	agent *agent.Agent[any]
	texts bool // whether the output is text, which can be sent while it is written
	ui    ui.Options
	chats *chat.Store
	tasks store.Store

	ctx  context.Context // ends when tasks have to stop
	stop context.CancelCauseFunc
	work sync.WaitGroup

	mu      sync.Mutex
	closed  bool
	running map[string]*work
}

// New returns a server for an agent. It answers requests for the card at
// [CardPath], and those of the protocol at every other path. To serve it below a
// path, use [http.StripPrefix].
func New[O any](a *agent.Agent[O], o Options) *Server {
	s := &Server{
		o: o, agent: a.Any(), texts: reflect.TypeFor[O]().Kind() == reflect.String,
		ui:    ui.Options{ErrorText: o.ErrorText, KeepAlive: o.KeepAlive, Visibility: o.Visibility},
		chats: o.Chats, tasks: o.Tasks, running: map[string]*work{},
	}
	if s.chats == nil {
		s.chats = &chat.Store{Data: &store.Memory{}}
	}
	if s.tasks == nil {
		s.tasks = &store.Memory{}
	}
	if s.o.AllowFile == nil {
		s.o.AllowFile = ui.PublicFile
	}
	if s.o.MaxRunning <= 0 {
		s.o.MaxRunning = 100
	}
	if s.o.MaxBytes <= 0 {
		s.o.MaxBytes = 32 << 20
	}
	s.ctx, s.stop = context.WithCancelCause(context.Background())

	s.card = o.Card
	c := &s.card
	c.Name = cmp.Or(c.Name, a.Name(), "Agent")
	c.Description = cmp.Or(c.Description, a.Description(), c.Name)
	c.Version = cmp.Or(c.Version, "1")
	c.Capabilities = Capabilities{Streaming: true, PushNotifications: o.Push, Extensions: c.Capabilities.Extensions}
	if len(c.InputModes) == 0 {
		c.InputModes = []string{"text/plain", "application/json"}
	}
	if len(c.OutputModes) == 0 {
		c.OutputModes = []string{"application/json"}
		if s.texts {
			c.OutputModes = []string{"text/plain"}
		}
	}
	if len(c.Skills) == 0 {
		id := strings.ToLower(strings.Join(strings.Fields(c.Name), "-"))
		c.Skills = []Skill{{ID: id, Name: c.Name, Description: c.Description, Tags: []string{id}}}
	}
	return s
}

// Shutdown waits until the agent has finished all tasks. New ones are refused.
// When ctx ends, the tasks that are left fail, and its error is returned. Call it
// before the method of the same name of [http.Server], which waits for clients
// that follow a task.
func (s *Server) Shutdown(ctx context.Context) error {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	done := make(chan struct{})
	go func() {
		s.work.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
	}
	s.stop(errStopped)
	<-done
	return ctx.Err()
}

// background calls fn in a goroutine that Shutdown waits for.
func (s *Server) background(fn func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.closed {
		s.work.Go(fn)
	}
}

// call is a request of a client.
type call struct {
	*http.Request
	owner   string
	message *jsonrpc.Message
}

// methods of the protocol. Those that return an iter.Seq[*Update] stream.
var methods = map[string]func(*Server, *call) (any, error){
	"SendMessage":                      (*Server).send,
	"SendStreamingMessage":             (*Server).stream,
	"GetTask":                          (*Server).get,
	"ListTasks":                        (*Server).list,
	"CancelTask":                       (*Server).cancel,
	"SubscribeToTask":                  (*Server).subscribe,
	"CreateTaskPushNotificationConfig": (*Server).createPush,
	"GetTaskPushNotificationConfig":    (*Server).getPush,
	"ListTaskPushNotificationConfigs":  (*Server).listPush,
	"DeleteTaskPushNotificationConfig": (*Server).deletePush,
	"GetExtendedAgentCard":             (*Server).extendedCard,
}

// ServeHTTP implements [http.Handler].
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if strings.HasSuffix(r.URL.Path, CardPath) {
		s.serveCard(w, r)
		return
	}
	m, err := s.read(w, r)
	var result any
	if err == nil {
		result, err = s.answer(r, m)
	}
	if updates, ok := result.(iter.Seq[*Update]); ok && err == nil {
		sse := s.ui.SSE(w)
		defer sse.Close()
		for u := range updates {
			if sse.Send(jsonrpc.Respond(m.ID, u, nil)) != nil {
				return
			}
		}
		return
	}
	status := http.StatusOK
	if e, ok := errors.AsType[*ui.Error](err); ok {
		status, err = cmp.Or(e.Status, http.StatusBadRequest), jsonrpc.Errorf(CodeRefused, "%s", s.ui.Text(err))
	} else if _, ok := errors.AsType[*jsonrpc.Error](err); !ok && err != nil {
		err = jsonrpc.Errorf(jsonrpc.CodeInternal, "%s", s.ui.Text(err))
	}
	ui.WriteJSON(w, status, jsonrpc.Respond(m.ID, result, err))
}

// read returns the message in a request. If there is an error, it is the one to
// answer it with.
func (s *Server) read(w http.ResponseWriter, r *http.Request) (*jsonrpc.Message, error) {
	none := &jsonrpc.Message{ID: jsontext.Value("null")}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		return none, ui.Refuse(http.StatusMethodNotAllowed, "Use POST.")
	}
	// Other types can be sent by any web site without the browser asking first.
	if t, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); t != "application/json" {
		return none, ui.Refuse(http.StatusUnsupportedMediaType, "The content type has to be application/json.")
	}
	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, s.o.MaxBytes))
	if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
		return none, ui.Refuse(http.StatusRequestEntityTooLarge, "The request is larger than %d bytes.", s.o.MaxBytes)
	} else if err != nil {
		return none, ui.Refuse(http.StatusBadRequest, "The request could not be read.")
	}
	m, failed := jsonrpc.Parse(data)
	if failed != nil {
		return m, failed
	}
	return m, nil
}

func (s *Server) answer(r *http.Request, m *jsonrpc.Message) (any, error) {
	if m.ID == nil || m.Method == "" {
		return nil, jsonrpc.Errorf(jsonrpc.CodeInvalidRequest, "Invalid request: a method and an ID are needed")
	}
	version := cmp.Or(r.Header.Get(versionHeader), r.URL.Query().Get(versionHeader), "0.3")
	if version != Version && !strings.HasPrefix(version, Version+".") {
		return nil, failure(CodeVersionNotSupported, map[string]string{"supportedVersions": Version},
			"Version %s of the protocol is not supported; send the header %s: %s", version, versionHeader, Version)
	}
	method := methods[m.Method]
	if method == nil {
		return nil, jsonrpc.Errorf(jsonrpc.CodeUnknownMethod, "Method not found: %s", m.Method)
	}
	c := &call{Request: r, message: m}
	if s.o.Owner != nil {
		var err error
		if c.owner, err = s.o.Owner(r); err != nil {
			return nil, err
		}
	}
	var used []string
	for _, h := range r.Header.Values(extensionsHeader) {
		for uri := range strings.SplitSeq(h, ",") {
			used = append(used, strings.TrimSpace(uri))
		}
	}
	for _, e := range s.card.Capabilities.Extensions {
		if e.Required && !slices.Contains(used, e.URI) {
			return nil, failure(CodeExtensionRequired, map[string]string{"extension": e.URI}, "The extension %s is required", e.URI)
		}
	}
	return method(s, c)
}

// decode reads the parameters of a call.
func (c *call) decode(v any) error {
	var all struct {
		Tenant string `json:"tenant"`
	}
	if err := c.message.Decode(&all); err != nil {
		return err
	}
	if all.Tenant != "" {
		return invalid("tenant", "This agent has no tenants")
	}
	return c.message.Decode(v)
}

func (s *Server) serveCard(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		ui.WriteJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "Use GET."})
		return
	}
	card, h := s.card, w.Header()
	h.Set("Cache-Control", "no-cache") // since the address depends on the request
	if len(card.Interfaces) == 0 {
		address := s.o.URL
		if address == "" {
			path, _, _ := strings.Cut(r.RequestURI, "?")
			scheme := "http://"
			if r.TLS != nil {
				scheme = "https://"
			}
			address = scheme + r.Host + strings.TrimSuffix(path, CardPath) + "/"
		} else {
			h.Set("Cache-Control", "max-age=300")
		}
		card.Interfaces = []Interface{{URL: address, Binding: binding, Version: Version}}
	}
	data, err := jsonx.Marshal(&card)
	if err != nil {
		s.ui.Fail(w, err)
		return
	}
	sum := sha256.Sum256(data)
	h.Set("Content-Type", "application/json")
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("ETag", `"`+hex.EncodeToString(sum[:8])+`"`)
	http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(data))
}

func (s *Server) extendedCard(*call) (any, error) {
	return nil, failure(CodeUnsupported, nil, "This agent has no extended card")
}

func (s *Server) send(c *call) (any, error) {
	in, w, err := s.start(c)
	if err != nil {
		return nil, err
	}
	if !in.Config.Async {
		select {
		case <-w.done:
		case <-c.Context().Done(): // the task goes on
			return nil, c.Context().Err()
		}
	}
	t := w.snapshot()
	return &Update{Task: shorten(&t, in.Config.History)}, nil
}

func (s *Server) stream(c *call) (any, error) {
	in, w, err := s.start(c)
	if err != nil {
		return nil, err
	}
	return w.follow(c.Context(), shorten(&w.first, in.Config.History), 0), nil
}

type taskParams struct {
	ID      string `json:"id"`
	History *int   `json:"historyLength"`
}

func (s *Server) get(c *call) (any, error) {
	var in taskParams
	if err := c.decode(&in); err != nil {
		return nil, err
	}
	if err := checkHistory(in.History); err != nil {
		return nil, err
	}
	t, _, err := s.load(c.Context(), c.owner, in.ID)
	if err != nil {
		return nil, err
	}
	return shorten(t, in.History), nil
}

func (s *Server) subscribe(c *call) (any, error) {
	var in taskParams
	if err := c.decode(&in); err != nil {
		return nil, err
	}
	if w := s.find(c.owner, in.ID); w != nil {
		t, n := w.now()
		return w.follow(c.Context(), &t, n), nil
	}
	t, _, err := s.load(c.Context(), c.owner, in.ID)
	if err != nil {
		return nil, err
	}
	if t.Status.State.Final() {
		return nil, ended(t)
	}
	return s.watch(c.Context(), c.owner, t), nil
}

func (s *Server) cancel(c *call) (any, error) {
	var in taskParams
	if err := c.decode(&in); err != nil {
		return nil, err
	}
	notCancelable := func(t *Task) error {
		return failure(CodeTaskNotCancelable, map[string]string{"taskId": t.ID, "state": string(t.Status.State)}, "The task has already ended")
	}
	ctx := c.Context()
	if w := s.find(c.owner, in.ID); w != nil {
		w.cancel(errCanceled)
		select {
		case <-w.done:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		t := w.snapshot()
		if t.Status.State != Canceled {
			return nil, notCancelable(&t)
		}
		return &t, nil
	}
	ctx, stop := context.WithTimeout(ctx, 3*beat)
	defer stop()
	asked := false
	for {
		t, revision, err := s.load(ctx, c.owner, in.ID)
		if err != nil {
			return nil, err
		}
		state := t.Status.State
		switch {
		case state == Canceled && asked:
			return t, nil
		case state.Final():
			return nil, notCancelable(t)
		case state.Waiting():
			err := s.finish(ctx, c.owner, t, revision, Canceled, "")
			if !errors.Is(err, store.ErrConflict) {
				return t, err
			}
			continue
		}
		// Another server works on it, and will notice.
		asked = true
		if _, err := store.Update(ctx, s.tasks, store.Key(leasePrefix, c.owner, in.ID), func(l *lease, _ bool) error {
			l.Cancel = time.Now()
			return nil
		}); err != nil {
			return nil, err
		}
		select {
		case <-time.After(poll):
		case <-ctx.Done():
			return t, c.Context().Err() // it may still stop later
		}
	}
}

type cursor struct {
	Time time.Time `json:"t"`
	ID   string    `json:"id"`
}

func (s *Server) list(c *call) (any, error) {
	in := struct {
		ContextID string    `json:"contextId"`
		State     State     `json:"status"`
		After     time.Time `json:"statusTimestampAfter"`
		Artifacts bool      `json:"includeArtifacts"`
		History   *int      `json:"historyLength"`
		PageSize  *int      `json:"pageSize"`
		PageToken string    `json:"pageToken"`
	}{}
	if err := c.decode(&in); err != nil {
		return nil, err
	}
	size := 50
	if in.PageSize != nil {
		size = *in.PageSize
	}
	if size < 1 || size > 100 {
		return nil, invalid("pageSize", "Must be between 1 and 100, got %d", size)
	}
	if in.State != "" && in.State != "TASK_STATE_UNSPECIFIED" && !slices.Contains(states, in.State) {
		return nil, invalid("status", "Unknown state %q", in.State)
	}
	if err := checkHistory(in.History); err != nil {
		return nil, err
	}
	var from cursor
	if in.PageToken != "" {
		data, err := base64.RawURLEncoding.DecodeString(in.PageToken)
		if err != nil || jsonx.Unmarshal(data, &from) != nil {
			return nil, invalid("pageToken", "Not a token of this server")
		}
	}
	if s.o.Owner == nil && in.ContextID == "" {
		return nil, failure(CodeUnsupported, nil, "Without users, only the tasks of a context can be listed; set contextId")
	}

	var found []cursor
	for item, err := range s.tasks.List(c.Context(), store.Query{Prefix: store.Key(taskPrefix, c.owner, "")}) {
		if err != nil {
			return nil, err
		}
		var t struct {
			ID        string `json:"id"`
			ContextID string `json:"contextId"`
			Status    struct {
				State State     `json:"state"`
				Time  time.Time `json:"timestamp"`
			} `json:"status"`
		}
		if err := jsonx.Unmarshal(item.Value, &t); err != nil {
			return nil, err
		}
		if in.ContextID != "" && t.ContextID != in.ContextID {
			continue
		}
		if t.Status.State == Working { // or not any more
			now, _, err := s.load(c.Context(), c.owner, t.ID)
			if isNotFound(err) {
				continue
			} else if err != nil {
				return nil, err
			}
			t.Status.State, t.Status.Time = now.Status.State, now.Status.Time
		}
		if (in.State == "" || in.State == "TASK_STATE_UNSPECIFIED" || t.Status.State == in.State) && !t.Status.Time.Before(in.After) {
			found = append(found, cursor{t.Status.Time, t.ID})
		}
	}
	order := func(a, b cursor) int { return cmp.Or(b.Time.Compare(a.Time), strings.Compare(b.ID, a.ID)) }
	slices.SortFunc(found, order)
	page := &Page{Tasks: []Task{}, Total: len(found), Size: size}
	if in.PageToken != "" {
		i, exact := slices.BinarySearchFunc(found, from, order)
		if exact {
			i++
		}
		found = found[i:]
	}
	none, bytes := 0, 0
	if in.History == nil {
		in.History = &none
	}
	for i, x := range found {
		t, _, err := s.load(c.Context(), c.owner, x.ID)
		if isNotFound(err) {
			continue
		} else if err != nil {
			return nil, err
		}
		if !in.Artifacts {
			t.Artifacts = nil
		}
		t = shorten(t, in.History)
		page.Tasks = append(page.Tasks, *t)
		bytes += t.size()
		if i+1 < len(found) && (len(page.Tasks) == size || bytes > 32<<20) {
			page.Next = base64.RawURLEncoding.EncodeToString(jsonx.MustMarshal(x))
			break
		}
	}
	return page, nil
}

// Sweep deletes tasks that ended before a time that long ago, or have been
// waiting since, and returns their number. The conversations stay in the store
// for chats. It reads all tasks, so call it rarely.
func (s *Server) Sweep(ctx context.Context, age time.Duration) (int, error) {
	n := 0
	for item, err := range s.tasks.List(ctx, store.Query{Prefix: store.Key(taskPrefix, "")}) {
		if err != nil {
			return n, err
		}
		var t Task
		if err := jsonx.Unmarshal(item.Value, &t); err != nil {
			return n, err
		}
		names := store.Names(item.Key)
		if time.Since(t.Status.Time) < age || len(names) != 3 {
			continue
		}
		owner, id := names[1], names[2]
		if t.Status.State == Working {
			if _, _, err := s.load(ctx, owner, id); err != nil && !isNotFound(err) { // it fails now if nobody works on it
				return n, err
			}
			continue
		}
		err := s.tasks.Delete(ctx, item.Key, item.Revision)
		if errors.Is(err, store.ErrConflict) {
			continue
		}
		for _, prefix := range []string{pushPrefix, leasePrefix} {
			if err == nil {
				err = s.tasks.Delete(ctx, store.Key(prefix, owner, id), store.Any)
			}
		}
		if err == nil {
			err = s.forget(ctx, store.Key(contextPrefix, owner, t.ContextID), id)
		}
		if err != nil {
			return n, err
		}
		n++
	}
	return n, nil
}

// forget deletes what says that a task is the last one of its conversation, if
// that is so.
func (s *Server) forget(ctx context.Context, key, id string) error {
	last, revision, err := store.Load[current](ctx, s.tasks, key)
	if err == nil && last.Task == id {
		err = s.tasks.Delete(ctx, key, revision)
	}
	if errors.Is(err, store.ErrNotFound) || errors.Is(err, store.ErrConflict) {
		return nil
	}
	return err
}

func checkHistory(n *int) error {
	if n != nil && *n < 0 {
		return invalid("historyLength", "Must not be negative, got %d", *n)
	}
	return nil
}

// shorten returns the task with at most n messages.
func shorten(t *Task, n *int) *Task {
	if n != nil && len(t.History) > *n {
		s := *t
		s.History = t.History[len(t.History)-*n:]
		return &s
	}
	return t
}
