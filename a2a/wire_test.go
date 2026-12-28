package a2a

import (
	"bufio"
	"context"
	"io"
	"maps"
	"net/http"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
)

// direct is a transport that calls a handler in this process, so that
// connections work with testing/synctest.
type direct struct {
	http.Handler
}

func (d direct) RoundTrip(r *http.Request) (*http.Response, error) {
	ctx, cancel := context.WithCancel(r.Context())
	in := r.Clone(ctx)
	in.Host, in.RequestURI = r.URL.Host, r.URL.RequestURI()
	if in.Body == nil {
		in.Body = http.NoBody
	}
	pr, pw := io.Pipe()
	w := &pipeWriter{header: http.Header{}, w: pw, ready: make(chan struct{})}
	go func() {
		d.ServeHTTP(w, in)
		w.WriteHeader(http.StatusOK)
		pw.Close()
	}()
	select {
	case <-w.ready:
	case <-ctx.Done():
		cancel()
		pr.Close()
		return nil, ctx.Err()
	}
	return &http.Response{StatusCode: w.status, Status: http.StatusText(w.status), Header: w.sent, Request: r, Body: &pipeBody{pr, cancel}}, nil
}

type pipeWriter struct {
	header, sent http.Header
	status       int
	w            io.Writer
	ready        chan struct{}
	once         sync.Once
}

func (w *pipeWriter) Header() http.Header { return w.header }
func (w *pipeWriter) Flush()              {}
func (w *pipeWriter) WriteHeader(status int) {
	w.once.Do(func() {
		w.status, w.sent = status, w.header.Clone()
		close(w.ready)
	})
}
func (w *pipeWriter) Write(p []byte) (int, error) {
	w.WriteHeader(http.StatusOK)
	return w.w.Write(p)
}

type pipeBody struct {
	*io.PipeReader
	cancel func()
}

func (b *pipeBody) Close() error {
	b.cancel()
	return b.PipeReader.Close()
}

// wire talks to a server with JSON that was written by hand after the
// specification.
type wire struct {
	t     *testing.T
	s     *Server
	user  string
	names map[string]string // values of placeholders such as $task
}

func serve[O any](t *testing.T, a *agent.Agent[O], o Options) *wire {
	s := New(a, o)
	t.Cleanup(func() {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		s.Shutdown(ctx)
	})
	return &wire{t: t, s: s, names: map[string]string{}}
}

// as returns a wire for a user, whom userOf recognizes.
func (w *wire) as(user string) *wire {
	c := *w
	c.user = user
	return &c
}

func (w *wire) request(ctx context.Context, body string) *http.Request {
	for k, v := range w.names {
		body = strings.ReplaceAll(body, `"`+k+`"`, `"`+v+`"`)
	}
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://agent.example.com/a2a", strings.NewReader(body))
	if err != nil {
		w.t.Fatal(err)
	}
	r.Header.Set("Content-Type", "application/json")
	r.Header.Set("A2A-Version", "1.0")
	if w.user != "" {
		r.Header.Set("Authorization", "Bearer "+w.user)
	}
	return r
}

func (w *wire) do(r *http.Request) *http.Response {
	w.t.Helper()
	resp, err := direct{w.s}.RoundTrip(r)
	if err != nil {
		w.t.Fatal(err)
	}
	w.t.Cleanup(func() { resp.Body.Close() })
	return resp
}

// call sends a request and compares the answer with want: a result, or an error
// in the form "! code message".
func (w *wire) call(method, params, want string) {
	w.t.Helper()
	resp := w.do(w.request(w.t.Context(), `{"jsonrpc":"2.0","id":1,"method":"`+method+`","params":`+params+`}`))
	data, _ := io.ReadAll(resp.Body)
	if resp.Header.Get("Content-Type") != "application/json" {
		w.t.Errorf("%s: the content type is %s", method, resp.Header.Get("Content-Type"))
	}
	w.compare(string(data), want)
}

func (w *wire) compare(got, want string) {
	w.t.Helper()
	want = strings.TrimSpace(want)
	if e, ok := strings.CutPrefix(want, "! "); ok {
		code, message, _ := strings.Cut(e, " ")
		want = `{"jsonrpc":"2.0","id":1,"error":{"code":` + code + `,"message":"` + message + `","data":"*"}}`
		if !strings.Contains(got, `"data"`) {
			want = strings.Replace(want, `,"data":"*"`, "", 1)
		}
	} else if !strings.HasPrefix(want, `{"jsonrpc"`) {
		want = `{"jsonrpc":"2.0","id":1,"result":` + want + `}`
	}
	var g, x any
	if err := jsonx.Unmarshal([]byte(got), &g); err != nil {
		w.t.Fatalf("%v: %s", err, got)
	}
	if err := jsonx.Unmarshal([]byte(want), &x); err != nil {
		w.t.Fatalf("%v: %s", err, want)
	}
	if !same(g, x, w.names) {
		w.t.Errorf("\n got %s\nwant %s", got, want)
	}
}

// flow is a response made of server-sent events.
type flow struct {
	w    *wire
	body io.ReadCloser
	r    *bufio.Reader
}

func (w *wire) open(ctx context.Context, method, params string) *flow {
	w.t.Helper()
	resp := w.do(w.request(ctx, `{"jsonrpc":"2.0","id":1,"method":"`+method+`","params":`+params+`}`))
	if got := resp.Header.Get("Content-Type"); got != "text/event-stream" || resp.StatusCode != 200 {
		data, _ := io.ReadAll(resp.Body)
		w.t.Fatalf("%s: got %s: %s", method, got, data)
	}
	return &flow{w: w, body: resp.Body, r: bufio.NewReader(resp.Body)}
}

func (f *flow) next() string {
	for {
		line, err := f.r.ReadString('\n')
		if err != nil {
			return ""
		}
		if data, ok := strings.CutPrefix(line, "data: "); ok {
			return data
		}
	}
}

// expect compares the next events with the lines of want.
func (f *flow) expect(want string) {
	f.w.t.Helper()
	for line := range strings.Lines(want) {
		if strings.TrimSpace(line) == "" {
			continue
		}
		got := f.next()
		if got == "" {
			f.w.t.Fatalf("the stream has ended before %s", line)
		}
		f.w.compare(got, line)
	}
}

func (f *flow) end() {
	f.w.t.Helper()
	if got := f.next(); got != "" {
		f.w.t.Errorf("the stream goes on with %s", got)
	}
}

// matches compares JSON. The string "*" stands for anything, and "$name" for a
// string that is always the same.
func same(got, want any, names map[string]string) bool {
	switch want := want.(type) {
	case map[string]any:
		g, ok := got.(map[string]any)
		if !ok || len(g) != len(want) {
			return false
		}
		for _, k := range slices.Sorted(maps.Keys(want)) {
			if x, ok := g[k]; !ok || !same(x, want[k], names) {
				return false
			}
		}
		return true
	case []any:
		g, ok := got.([]any)
		return ok && slices.EqualFunc(g, want, func(x, y any) bool { return same(x, y, names) })
	case string:
		s, isString := got.(string)
		switch {
		case want == "*":
			return got != nil
		case !isString:
			return false
		case !strings.HasPrefix(want, "$"):
			return s == want
		case names[want] == "":
			names[want] = s
		}
		return s != "" && names[want] == s
	}
	return got == want
}

// Shorthand for what most tests do.

func saying(text string) string {
	return `{"message":{"role":"ROLE_USER","parts":[{"text":"` + text + `"}],"messageId":"msg-uuid"}}`
}

func reply(task, parts string) string {
	return `{"message":{"role":"ROLE_USER","taskId":"` + task + `","parts":[` + parts + `],"messageId":"msg-2"}}`
}

func status(state string) string {
	return `{"statusUpdate":{"taskId":"$task","contextId":"$context","status":{"state":"` + state + `","timestamp":"*"}}}` + "\n"
}

func told(state, text string) string {
	return `{"statusUpdate":{"taskId":"$task","contextId":"$context","status":{"state":"` + state + `","timestamp":"*","message":{"messageId":"*","role":"ROLE_AGENT","taskId":"$task","contextId":"$context","parts":[{"text":"` + text + `"}]}}}}` + "\n"
}

// chunk is a piece of the output. more is true, false, last, or whole if there is
// only one.
func chunk(text, more string) string {
	flags := map[string]string{"first": ``, "more": `,"append":true`, "last": `,"append":true,"lastChunk":true`, "whole": `,"lastChunk":true`}[more]
	return `{"artifactUpdate":{"taskId":"$task","contextId":"$context","artifact":{"artifactId":"output","parts":[{"text":"` + text + `"}]}` + flags + `}}` + "\n"
}

// done is a task that has completed with a text after one message.
func done(question, text string) string {
	return `{"id":"$task","contextId":"$context","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"},
		"artifacts":[{"artifactId":"output","parts":[{"text":"` + text + `"}]}],
		"history":[{"messageId":"msg-uuid","contextId":"$context","taskId":"$task","role":"ROLE_USER","parts":[{"text":"` + question + `"}]}]}`
}

// started is the first event of a stream.
func started(question string) string {
	return `{"task":{"id":"$task","contextId":"$context","status":{"state":"TASK_STATE_WORKING","timestamp":"*"},"history":[{"messageId":"msg-uuid","contextId":"$context","taskId":"$task","role":"ROLE_USER","parts":[{"text":"` + question + `"}]}]}}` + "\n"
}
