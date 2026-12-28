package a2a

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"iter"
	"mime"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonrpc"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// Client talks to an agent. It is safe for concurrent use; do not change its
// fields after the first call.
//
// What an agent answers is an [*Error]. Other errors come from the connection.
type Client struct {
	// URL is the address of the agent, such as "https://example.com/agent". Its
	// card is at [CardPath] below that. A card at another address is fine as long
	// as the URL ends with ".json".
	//
	// The interface in the card has to be on the same host, because Header is sent
	// there. If it is not, look at the card and set Card.
	URL string
	// Card is the card of the agent if it is known already. It is not fetched then.
	Card *Card
	// Header is sent with every request, for example with Authorization.
	Header http.Header
	// HTTP is the client for the requests. The default one has no time limit, and
	// does not follow redirects to other hosts.
	HTTP *http.Client
	// MaxBytes limits the size of a response, of each update of a stream, and of
	// what a tool collects. The default is 32 MiB.
	MaxBytes int64

	// Answer is called by the tool of [Client.Tool] when the agent needs something
	// from its user, such as an approval. The question is in t.Status.Message, and
	// for agents of this module also in t.Questions(). An error ends the task.
	// Without this function, or if it returns nil, the model gets the question and
	// can answer it.
	Answer func(ctx context.Context, t *Task) (*Message, error)

	mu   sync.Mutex
	card *Card
}

var defaultClient = &http.Client{CheckRedirect: func(r *http.Request, via []*http.Request) error {
	if len(via) >= 5 || !sameHost(via[0].URL, r.URL) {
		return fmt.Errorf("a2a: the agent redirects to %s", r.URL.Host)
	}
	return nil
}}

// sameHost reports whether what is meant for a can be sent to b.
func sameHost(a, b *url.URL) bool {
	return a.Host == b.Host && (a.Scheme == b.Scheme || b.Scheme == "https")
}

// Describe fetches the card of the agent. The other methods do that when they
// need it, and use the same card until Describe is called again.
func (c *Client) Describe(ctx context.Context) (*Card, error) {
	if c.Card != nil {
		return c.Card, nil
	}
	address := c.URL
	if !strings.HasSuffix(address, ".json") {
		address = strings.TrimSuffix(address, "/") + CardPath
	}
	r, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
	if err != nil {
		return nil, fmt.Errorf("a2a: %w", err)
	}
	resp, err := c.do(r, "application/json")
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := c.readAll(resp)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, &Error{HTTPStatus: resp.StatusCode, Message: "there is no card at " + address}
	}
	card := &Card{}
	if err := jsonx.Unmarshal(data, card); err != nil {
		return nil, fmt.Errorf("a2a: the card of the agent is not valid: %w", err)
	}
	i, err := card.usable()
	if err != nil {
		return nil, err
	}
	if to, err := url.Parse(i.URL); err != nil || !sameHost(r.URL, to) {
		return nil, fmt.Errorf("a2a: the card of %s refers to another host (%s)", r.URL.Host, i.URL)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.card = card
	return card, nil
}

// usable returns the first interface that this package can talk to.
func (c *Card) usable() (*Interface, error) {
	for i, x := range c.Interfaces {
		if x.Binding == binding && (x.Version == Version || strings.HasPrefix(x.Version, Version+".")) {
			return &c.Interfaces[i], nil
		}
	}
	return nil, llm.Unsupportedf("a2a: the agent %q has no interface for JSON-RPC and version %s", c.Name, Version)
}

func (c *Client) known(ctx context.Context) (*Card, error) {
	c.mu.Lock()
	card := c.card
	c.mu.Unlock()
	if card != nil {
		return card, nil
	}
	return c.Describe(ctx)
}

func (c *Client) limit() int64 {
	if c.MaxBytes > 0 {
		return c.MaxBytes
	}
	return 32 << 20
}

func (c *Client) do(r *http.Request, accept string) (*http.Response, error) {
	for k, v := range c.Header {
		r.Header[http.CanonicalHeaderKey(k)] = v
	}
	r.Header.Set("Accept", accept)
	r.Header.Set(versionHeader, Version)
	if r.Header.Get("User-Agent") == "" {
		r.Header.Set("User-Agent", httpx.UserAgent)
	}
	client := c.HTTP
	if client == nil {
		client = defaultClient
	}
	resp, err := client.Do(r)
	if err != nil {
		return nil, fmt.Errorf("a2a: %w", err)
	}
	return resp, nil
}

func (c *Client) readAll(resp *http.Response) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(resp.Body, c.limit()+1))
	if err != nil {
		return nil, fmt.Errorf("a2a: %w", err)
	}
	if int64(len(data)) > c.limit() {
		return nil, fmt.Errorf("a2a: the answer is larger than %d bytes", c.limit())
	}
	return data, nil
}

// post sends a request. The response is an event stream, if there is one.
func (c *Client) post(ctx context.Context, method string, params any, accept string) (*http.Response, error) {
	card, err := c.known(ctx)
	if err != nil {
		return nil, err
	}
	to, err := card.usable()
	if err != nil {
		return nil, err
	}
	var object map[string]jsontext.Value
	if err := jsonx.Convert(params, &object); err != nil {
		return nil, fmt.Errorf("a2a: %w", err)
	}
	if to.TenantID != "" {
		object["tenant"] = jsonx.MustMarshal(to.TenantID)
	}
	body := jsonx.MustMarshal(&jsonrpc.Message{Version: "2.0", ID: jsontext.Value("1"), Method: method, Params: jsonx.MustMarshal(object)})
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, to.URL, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("a2a: %w", err)
	}
	r.Header.Set("Content-Type", "application/json")
	return c.do(r, accept)
}

// call sends a request and reads the answer into result.
func (c *Client) call(ctx context.Context, method string, params, result any) error {
	resp, err := c.post(ctx, method, params, "application/json")
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return c.answer(resp, result)
}

func (c *Client) answer(resp *http.Response, result any) error {
	data, err := c.readAll(resp)
	if err != nil {
		return err
	}
	return decode(resp.StatusCode, data, result)
}

// decode reads the result of a JSON-RPC message.
func decode(status int, data []byte, result any) error {
	m, invalid := jsonrpc.Parse(data)
	switch {
	case invalid == nil && m.Error != nil:
		return &Error{Code: m.Error.Code, HTTPStatus: status, Message: m.Error.Message}
	case status != http.StatusOK:
		return &Error{HTTPStatus: status, Message: http.StatusText(status)}
	case invalid != nil:
		return fmt.Errorf("a2a: the answer of the agent is not valid: %w", invalid)
	case m.Result == nil:
		return errors.New("a2a: the answer of the agent has no result")
	}
	if err := jsonx.Unmarshal(m.Result, result); err != nil {
		return fmt.Errorf("a2a: the answer of the agent is not valid: %w", err)
	}
	return nil
}

// complete returns a copy of a request with what every message needs.
func (in *Request) complete() *Request {
	out := *in
	out.Message.ID = cmp.Or(in.Message.ID, uuid.NewV7().String())
	out.Message.Role = cmp.Or(in.Message.Role, RoleUser)
	return &out
}

// Send gives a message to the agent and waits until it has finished or needs
// something, unless in.Config.Async is set. The answer is an update with a Task
// or, from agents that do not make a task out of it, a Message.
//
// If ctx ends, the agent goes on. See [Client.Cancel].
func (c *Client) Send(ctx context.Context, in *Request) (*Update, error) {
	u := &Update{}
	if err := c.call(ctx, "SendMessage", in.complete(), u); err != nil {
		return nil, err
	}
	if u.Task == nil && u.Message == nil {
		return nil, errors.New("a2a: the answer of the agent is neither a task nor a message")
	}
	return u, nil
}

// Stream is like [Client.Send] but returns everything that happens at once. The
// first update has the task as it is. The loop ends when the task does, or with
// an error. If the connection breaks off, see [Client.Subscribe].
func (c *Client) Stream(ctx context.Context, in *Request) iter.Seq2[*Update, error] {
	return c.stream(ctx, "SendStreamingMessage", in.complete())
}

// Subscribe follows a task that has not ended. The first update has the task as
// it is.
func (c *Client) Subscribe(ctx context.Context, id string) iter.Seq2[*Update, error] {
	return c.stream(ctx, "SubscribeToTask", taskID{ID: id})
}

type taskID struct {
	ID      string `json:"id"`
	History *int   `json:"historyLength,omitzero"`
}

func (c *Client) stream(ctx context.Context, method string, params any) iter.Seq2[*Update, error] {
	return func(yield func(*Update, error) bool) {
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		resp, err := c.post(ctx, method, params, "text/event-stream, application/json")
		if err != nil {
			yield(nil, err)
			return
		}
		defer resp.Body.Close()
		if t, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type")); t != "text/event-stream" || resp.StatusCode != http.StatusOK {
			u := &Update{} // an error, or an agent that has nothing to stream
			if err := c.answer(resp, u); err != nil {
				u = nil
				yield(u, err)
				return
			}
			yield(u, nil)
			return
		}
		body := &allowance{r: resp.Body, left: c.limit()}
		for ev, err := range httpx.SSE(body) {
			if err != nil {
				yield(nil, fmt.Errorf("a2a: the stream has broken off: %w", err))
				return
			}
			u := &Update{}
			if err := decode(http.StatusOK, ev.Data, u); err != nil {
				if body.err != nil { // this is only the first half of an update
					err = fmt.Errorf("a2a: the stream has broken off: %w", body.err)
				}
				yield(nil, err)
				return
			}
			if !yield(u, nil) {
				return
			}
			if u.Message != nil || u.state().Final() {
				return
			}
			body.left = c.limit()
		}
	}
}

// allowance is a reader that fails after a number of bytes. It remembers why it
// has failed.
type allowance struct {
	r    io.Reader
	left int64
	err  error
}

func (a *allowance) Read(p []byte) (int, error) {
	if a.left <= 0 {
		a.err = errors.New("an update is too large")
		return 0, a.err
	}
	n, err := a.r.Read(p[:min(int64(len(p)), a.left)])
	a.left -= int64(n)
	if err != nil && err != io.EOF {
		a.err = err
	}
	return n, err
}

// state returns the state of the task that an update tells about, or "".
func (u *Update) state() State {
	switch {
	case u.Task != nil:
		return u.Task.Status.State
	case u.Status != nil:
		return u.Status.Status.State
	}
	return ""
}

// Get returns a task.
func (c *Client) Get(ctx context.Context, id string) (*Task, error) {
	t := &Task{}
	if err := c.call(ctx, "GetTask", taskID{ID: id}, t); err != nil {
		return nil, err
	}
	return t, nil
}

// List returns the tasks of the user, those that have changed last first. For
// the next page, set q.PageToken to [Page].Next.
func (c *Client) List(ctx context.Context, q Query) (*Page, error) {
	p := &Page{}
	if err := c.call(ctx, "ListTasks", &q, p); err != nil {
		return nil, err
	}
	return p, nil
}

// Cancel stops the work on a task and returns it. It may not be over yet.
func (c *Client) Cancel(ctx context.Context, id string) (*Task, error) {
	t := &Task{}
	if err := c.call(ctx, "CancelTask", taskID{ID: id}, t); err != nil {
		return nil, err
	}
	return t, nil
}

// SetPush asks for notifications about the task p.TaskID. It returns p as the
// agent has stored it, with an ID.
func (c *Client) SetPush(ctx context.Context, p Push) (*Push, error) {
	out := &Push{}
	if err := c.call(ctx, "CreateTaskPushNotificationConfig", &p, out); err != nil {
		return nil, err
	}
	return out, nil
}

// Pushes returns the notifications that were asked for.
func (c *Client) Pushes(ctx context.Context, taskID string) ([]Push, error) {
	var out pushList
	if err := c.call(ctx, "ListTaskPushNotificationConfigs", pushParams{TaskID: taskID}, &out); err != nil {
		return nil, err
	}
	return out.Configs, nil
}

// DeletePush ends notifications.
func (c *Client) DeletePush(ctx context.Context, taskID, id string) error {
	return c.call(ctx, "DeleteTaskPushNotificationConfig", pushParams{TaskID: taskID, ID: id}, &struct{}{})
}

// Tool returns a tool with which an agent of this module can give work to the
// other one. The result is what the artifacts of the task contain. Everything
// that happens meanwhile is an event of type [*Update].
//
// [Card.String] makes a description, but look at it first: the model trusts what
// it says. If the run is cancelled, so is the task. The work of the other agent
// does not count towards the limits of the run.
func (c *Client) Tool(name, description string, opts ...tool.Option) tool.Tool {
	return tool.New(name, description, func(ctx context.Context, in struct {
		Message string `json:"message" description:"The complete task. The agent does not see this conversation."`
		Task    string `json:"task,omitzero" description:"Only to answer a question of the agent: the ID of the task, as it was given with the question"`
	}) (tool.Result, error) {
		run := agent.RunFrom(ctx)
		w := &errand{client: c, emit: func(u *Update) {
			if run != nil {
				run.Emit(u)
			}
		}}
		err := w.run(ctx, &Request{Message: Message{TaskID: in.Task, Parts: []Part{{Text: in.Message}}}})
		if e, ok := errors.AsType[*Error](err); ok {
			return tool.Result{}, llm.Failf("The agent has refused: %s", e.Message)
		}
		if err != nil {
			return tool.Result{}, err
		}
		var types []string
		if run != nil {
			types = run.Model().Info().Profile.InputTypes
		}
		return w.result(types), nil
	}, opts...)
}

// errand is a call of the tool.
type errand struct {
	client  *Client
	emit    func(*Update)
	tracker tracker
	message *Message // if the agent answers without a task
	size    int64
}

func (w *errand) run(ctx context.Context, in *Request) error {
	defer func() {
		if t := &w.tracker.task; ctx.Err() != nil && t.ID != "" && !t.Status.State.Final() {
			ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
			defer cancel()
			w.client.Cancel(ctx, t.ID) // if that fails, nothing can be done
		}
	}()
	for {
		if err := w.turn(ctx, in); err != nil {
			return err
		}
		t := w.tracker.snapshot()
		if w.message != nil || !t.Status.State.Waiting() || w.client.Answer == nil {
			return nil
		}
		reply, err := w.client.Answer(ctx, &t)
		if err != nil {
			w.client.Cancel(ctx, t.ID)
			return err
		}
		if reply == nil {
			return nil
		}
		in = &Request{Message: *reply}
		in.Message.TaskID, in.Message.ContextID = t.ID, t.ContextID
	}
}

// turn sends a message and waits until the agent has finished or needs
// something.
func (w *errand) turn(ctx context.Context, in *Request) error {
	card, err := w.client.known(ctx)
	if err != nil {
		return err
	}
	began := false
	if card.Capabilities.Streaming {
		for u, streamErr := range w.client.Stream(ctx, in) {
			if err = streamErr; err != nil {
				break
			}
			began = true
			if err := w.keep(u); err != nil {
				return err
			}
			if w.over() {
				return nil
			}
		}
	} else {
		var u *Update
		if u, err = w.client.Send(ctx, in); err == nil {
			began = true
			err = w.keep(u)
		}
	}
	if began && w.over() {
		return err
	}
	if !began || w.tracker.task.ID == "" {
		return cmp.Or(err, errors.New("a2a: the agent has not answered"))
	}

	// The connection has ended before the task.
	wait, failed := time.Second, 0
	for {
		select {
		case <-time.After(wait):
		case <-ctx.Done():
			return ctx.Err()
		}
		wait = min(2*wait, 15*time.Second)
		t, err := w.client.Get(ctx, w.tracker.task.ID)
		if err != nil {
			if failed++; failed == 5 {
				return err
			}
			continue
		}
		failed = 0
		if old := w.tracker.task.Status; t.Status.State != old.State || !t.Status.Time.Equal(old.Time) {
			if err := w.keep(&Update{Task: t}); err != nil {
				return err
			}
		}
		if w.over() {
			return nil
		}
	}
}

func (w *errand) over() bool {
	s := w.tracker.task.Status.State
	return w.message != nil || s.Final() || s.Waiting()
}

func (w *errand) keep(u *Update) error {
	switch {
	case u.Task != nil:
		w.size = int64(u.Task.size())
	case u.Artifact != nil:
		if !u.Artifact.Append {
			for _, a := range w.tracker.task.Artifacts {
				if a.ID == u.Artifact.Artifact.ID { // it is replaced
					w.size -= int64(a.size())
				}
			}
		}
		w.size += int64(u.Artifact.Artifact.size())
	case u.Status != nil && u.Status.Status.Message != nil:
		w.size += int64(u.Status.Status.Message.size())
	case u.Message != nil:
		w.message = u.Message
	}
	if w.size > w.client.limit() {
		return errors.New("a2a: the agent sends more than can be kept")
	}
	w.tracker.apply(u)
	w.emit(u)
	return nil
}

// result returns what the model gets to see. types are the media types of the
// files it can read.
func (w *errand) result(types []string) tool.Result {
	t := &w.tracker.task
	var out tool.Result
	if w.message != nil {
		out.Value, out.Files = readable(w.message.Parts, types)
		return out
	}
	out.Meta = map[string]any{"task": t.ID, "context": t.ContextID, "state": string(t.Status.State)}
	var texts []string
	for _, a := range t.Artifacts {
		text, files := readable(a.Parts, types)
		if text != "" {
			texts = append(texts, text)
		}
		out.Files = append(out.Files, files...)
	}
	message := t.Status.Message.Text()
	switch s := t.Status.State; {
	case s == Completed:
		if len(texts) == 0 {
			texts = append(texts, cmp.Or(message, "The agent has finished without a result."))
		}
	case s == InputRequired:
		texts = append(texts, "The agent has a question: "+message, "To answer it, call this tool again with task set to "+strconv.Quote(t.ID)+".")
	default:
		out.Failed = true
		why := map[State]string{Rejected: "The agent does not want to do this.", Canceled: "The task was canceled.", AuthRequired: "The agent needs to be authorized."}[s]
		texts = append(texts, strings.TrimSpace(cmp.Or(why, "The agent has failed.")+" "+message))
	}
	out.Value = strings.Join(texts, "\n\n")
	return out
}

// readable returns parts as text and files. Files that the model cannot read are
// only mentioned.
func readable(parts []Part, types []string) (string, []*llm.File) {
	var texts []string
	var files []*llm.File
	for _, p := range parts {
		f := p.File()
		switch {
		case p.Data != nil:
			texts = append(texts, string(p.Data))
		case f == nil:
			if p.Text != "" {
				texts = append(texts, p.Text)
			}
		case matchesPrefix(types, f.MediaType) && (f.URL == "" || ui.PublicFile(f)):
			files = append(files, f)
		case f.URL != "":
			texts = append(texts, fmt.Sprintf("[file %s: %s]", cmp.Or(f.Name, f.MediaType), f.URL))
		default:
			texts = append(texts, fmt.Sprintf("[file %s (%s) with %d bytes]", f.Label(), f.MediaType, len(f.Data)))
		}
	}
	return strings.Join(texts, "\n"), files
}

func matchesPrefix(types []string, mediaType string) bool {
	for _, t := range types {
		if mediaType != "" && strings.HasPrefix(mediaType, t) {
			return true
		}
	}
	return false
}
