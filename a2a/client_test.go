package a2a

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// remote is an agent whose answers were written by hand after the specification.
type remote struct {
	t       *testing.T
	card    string
	answers []string // JSON-RPC results, "! code message", "HTTP status body", or events in lines that begin with "data: "

	mu   sync.Mutex
	got  []string // method and parameters
	head http.Header
}

const (
	streaming = `{"name":"GeoSpatial Route Planner Agent","description":"Provides advanced route planning.","version":"1.2.0",
		"supportedInterfaces":[
			{"url":"https://georoute.example.com/a2a/grpc","protocolBinding":"GRPC","protocolVersion":"1.0"},
			{"url":"https://georoute.example.com/a2a/old","protocolBinding":"JSONRPC","protocolVersion":"0.3"},
			{"url":"https://georoute.example.com/a2a/v1","protocolBinding":"JSONRPC","protocolVersion":"1.0","tenant":"acme"}],
		"capabilities":{"streaming":true,"pushNotifications":true,"extendedAgentCard":true},
		"securitySchemes":{"google":{"openIdConnectSecurityScheme":{"openIdConnectUrl":"https://accounts.google.com/.well-known/openid-configuration"}}},
		"securityRequirements":[{"schemes":{"google":{"list":["openid","profile","email"]}}}],
		"defaultInputModes":["application/json","text/plain"],"defaultOutputModes":["application/json","image/png"],
		"skills":[{"id":"route-optimizer-traffic","name":"Traffic-Aware Route Optimizer","description":"Calculates the optimal driving route.","tags":["maps"]}],
		"signatures":[{"protected":"eyJ","signature":"QFdk"}]}`
	blocking = `{"name":"Simple","description":"","version":"1","capabilities":{},"supportedInterfaces":[{"url":"https://georoute.example.com/","protocolBinding":"JSONRPC","protocolVersion":"1.0"}],
		"defaultInputModes":["text/plain"],"defaultOutputModes":["text/plain"],"skills":[]}`
)

func (a *remote) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.head = r.Header
	if r.Method == "GET" {
		a.got = append(a.got, "GET "+r.URL.Path)
		io.WriteString(w, a.card)
		return
	}
	var in struct {
		ID     int            `json:"id"`
		Method string         `json:"method"`
		Params jsontext.Value `json:"params"`
	}
	data, _ := io.ReadAll(r.Body)
	if err := jsonx.Unmarshal(data, &in); err != nil || r.Header.Get("Content-Type") != "application/json" || r.Header.Get("A2A-Version") != "1.0" {
		a.t.Errorf("%v: %s, %v", err, data, r.Header)
	}
	a.got = append(a.got, in.Method+" "+string(in.Params))
	if len(a.answers) == 0 {
		a.t.Errorf("no answer for %s", data)
		w.WriteHeader(http.StatusTeapot)
		return
	}
	answer := a.answers[0]
	a.answers = a.answers[1:]
	if e, ok := strings.CutPrefix(answer, "! "); ok {
		code, message, _ := strings.Cut(e, " ")
		answer = fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"error":{"code":%s,"message":"%s"}}`, in.ID, code, message)
	} else if e, ok := strings.CutPrefix(answer, "HTTP "); ok {
		status := 0
		fmt.Sscan(e, &status)
		w.WriteHeader(status)
		answer = e[3:]
	} else if strings.Contains(answer, "data: ") {
		w.Header().Set("Content-Type", "text/event-stream")
		answer = strings.ReplaceAll(answer, "data: ", fmt.Sprintf(`data: {"jsonrpc":"2.0","id":%d,"result":`, in.ID))
		answer = strings.ReplaceAll(answer, "\n", "}\n\n")
	} else if strings.HasPrefix(answer, "{") {
		answer = fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"result":%s}`, in.ID, answer)
	}
	io.WriteString(w, answer)
}

func (a *remote) take() []string {
	a.mu.Lock()
	defer a.mu.Unlock()
	got := a.got
	a.got = nil
	return got
}

func dial(t *testing.T, card string, answers ...string) (*Client, *remote) {
	r := &remote{t: t, card: card, answers: answers}
	return &Client{URL: "https://georoute.example.com", HTTP: &http.Client{Transport: direct{r}}, Header: http.Header{"authorization": {"Bearer token"}}}, r
}

func plain(text string) *Request { return &Request{Message: Message{Parts: []Part{{Text: text}}}} }

func TestClientCard(t *testing.T) {
	c, r := dial(t, streaming, `{"id":"task-uuid","contextId":"context-uuid","status":{"state":"TASK_STATE_COMPLETED"}}`)
	card, err := c.Describe(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if got, want := card.String(), "Provides advanced route planning.\n- Traffic-Aware Route Optimizer: Calculates the optimal driving route."; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	if got := card.SecurityRequirements[0].Schemes["google"].List; !slices.Equal(got, []string{"openid", "profile", "email"}) || !card.Capabilities.ExtendedCard {
		t.Errorf("got %+v", card)
	}
	if _, err := c.Get(t.Context(), "task-uuid"); err != nil {
		t.Error(err)
	}
	if got := r.take(); fmt.Sprint(got) != `[GET /.well-known/agent-card.json GetTask {"id":"task-uuid","tenant":"acme"}]` || r.head.Get("Authorization") != "Bearer token" || r.head.Get("User-Agent") == "" {
		t.Errorf("got %q, %v", got, r.head)
	}

	for name, test := range map[string]struct{ url, card, want string }{
		"elsewhere": {"https://other.example.com", streaming, "refers to another host"},
		"downgrade": {"", strings.ReplaceAll(streaming, "https://georoute", "http://georoute"), "refers to another host"},
		"old":       {"", strings.ReplaceAll(streaming, `"1.0"`, `"0.3"`), "has no interface"},
		"broken":    {"", `<html>`, "not valid"},
		"large":     {"", strings.Repeat(" ", 100_000), "larger than"},
		"URL":       {"https://a b", "", "invalid"},
	} {
		c, _ := dial(t, test.card)
		if test.url != "" {
			c.URL = test.url
		}
		c.MaxBytes = 50_000
		if _, err := c.Get(t.Context(), "x"); err == nil || !strings.Contains(err.Error(), test.want) {
			t.Errorf("%s: %v", name, err)
		}
	}

	server := httptest.NewServer(http.NotFoundHandler())
	c = &Client{URL: server.URL + "/agent.json"}
	if _, err := c.Describe(t.Context()); err == nil || !strings.Contains(err.Error(), "status 404: there is no card at "+server.URL+"/agent.json") {
		t.Error(err)
	}
	server.Close()
	if _, err := c.Describe(t.Context()); err == nil {
		t.Error("the server is not there any more")
	}
	c.Card = card
	if got, err := c.Describe(t.Context()); got != card || err != nil {
		t.Errorf("got %v, %v", got, err)
	}
	c.Card = &Card{}
	if _, err := c.Get(t.Context(), "x"); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	c.Card = &Card{Interfaces: []Interface{{URL: ":", Binding: "JSONRPC", Version: "1.0.1"}}}
	if _, err := c.Get(t.Context(), "x"); err == nil {
		t.Error("the address is not valid")
	}
}

func TestRedirects(t *testing.T) {
	other := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { t.Error("the header was sent to another host") }))
	defer other.Close()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/there" + CardPath:
			http.Redirect(w, r, "/here", http.StatusFound)
		case "/here":
			io.WriteString(w, strings.ReplaceAll(blocking, "https://georoute.example.com", "http://"+r.Host))
		default:
			http.Redirect(w, r, other.URL, http.StatusTemporaryRedirect)
		}
	}))
	defer server.Close()
	c := &Client{URL: server.URL + "/there/", Header: http.Header{"X-Key": {"secret"}}}
	if _, err := c.Describe(t.Context()); err != nil {
		t.Error(err)
	}
	if _, err := c.Get(t.Context(), "x"); err == nil || !strings.Contains(err.Error(), "redirects to") {
		t.Error(err)
	}
}

func TestClientMethods(t *testing.T) {
	ctx := t.Context()
	c, r := dial(t, streaming,
		`{"task":{"id":"task-uuid","contextId":"context-uuid","status":{"state":"TASK_STATE_COMPLETED"},"artifacts":[{"artifactId":"artifact-uuid","name":"Weather Report","parts":[{"text":"Today will be sunny"},{"text":"with a high of 75°F"}]}]}}`,
		`{"message":{"messageId":"m","role":"ROLE_AGENT","parts":[{"text":"Hi!"}]}}`,
		`{"tasks":[{"id":"3f36680c","contextId":"c295ea44","status":{"state":"TASK_STATE_COMPLETED","timestamp":"2024-03-15T10:15:00Z"}}],"totalSize":5,"pageSize":10,"nextPageToken":""}`,
		`{"id":"task-uuid","status":{"state":"TASK_STATE_CANCELED"}}`,
		`{"id":"1","taskId":"task-uuid","url":"https://client.example.com/webhook"}`,
		`{"configs":[{"id":"1","taskId":"task-uuid","url":"https://client.example.com/webhook"}]}`,
		`{}`)
	u, err := c.Send(ctx, &Request{Message: Message{ID: "msg-uuid", Parts: []Part{{Text: "What is the weather today?"}}}, Config: Config{History: new(int), Async: true, OutputModes: []string{"text/plain"}}})
	if err != nil || u.Task.Text() != "Today will be sunny\nwith a high of 75°F" {
		t.Errorf("Send: %v, %v", u, err)
	}
	if u, err = c.Send(ctx, plain("Hi")); err != nil || u.Message.Text() != "Hi!" {
		t.Errorf("Send: %v, %v", u, err)
	}
	p, err := c.List(ctx, Query{ContextID: "c295ea44", PageSize: 10, After: time.Date(2024, 1, 2, 3, 4, 5, 0, time.UTC)})
	if err != nil || p.Total != 5 || !p.Tasks[0].Status.Time.Equal(time.Date(2024, 3, 15, 10, 15, 0, 0, time.UTC)) {
		t.Errorf("List: %+v, %v", p, err)
	}
	if x, err := c.Cancel(ctx, "task-uuid"); err != nil || x.Status.State != Canceled {
		t.Errorf("Cancel: %+v, %v", x, err)
	}
	if x, err := c.SetPush(ctx, Push{TaskID: "task-uuid", URL: "https://client.example.com/webhook", Auth: &Auth{"Bearer", "x"}}); err != nil || x.ID != "1" {
		t.Errorf("SetPush: %+v, %v", x, err)
	}
	if x, err := c.Pushes(ctx, "task-uuid"); err != nil || len(x) != 1 {
		t.Errorf("Pushes: %+v, %v", x, err)
	}
	if err := c.DeletePush(ctx, "task-uuid", "1"); err != nil {
		t.Errorf("DeletePush: %v", err)
	}
	got := r.take()[1:]
	if !strings.Contains(got[1], `"messageId":"0`) || !strings.Contains(got[1], `"role":"ROLE_USER"`) {
		t.Errorf("sent %s", got[1])
	}
	got[1] = ""
	want := `SendMessage {"configuration":{"acceptedOutputModes":["text/plain"],"historyLength":0,"returnImmediately":true},"message":{"messageId":"msg-uuid","role":"ROLE_USER","parts":[{"text":"What is the weather today?"}]},"tenant":"acme"}

ListTasks {"contextId":"c295ea44","pageSize":10,"statusTimestampAfter":"2024-01-02T03:04:05Z","tenant":"acme"}
CancelTask {"id":"task-uuid","tenant":"acme"}
CreateTaskPushNotificationConfig {"authentication":{"scheme":"Bearer","credentials":"x"},"taskId":"task-uuid","tenant":"acme","url":"https://client.example.com/webhook"}
ListTaskPushNotificationConfigs {"taskId":"task-uuid","tenant":"acme"}
DeleteTaskPushNotificationConfig {"id":"1","taskId":"task-uuid","tenant":"acme"}`
	if got := strings.Join(got, "\n"); got != want {
		t.Errorf("\n got %s\nwant %s", got, want)
	}
}

func TestClientErrors(t *testing.T) {
	for answer, want := range map[string]string{
		"! -32001 Task not found": "a2a: the agent answers: Task not found (code -32001)",
		"HTTP 401 Unauthorized":   "a2a: the agent answers with status 401: Unauthorized",
		"HTTP 503 {\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"code\":-32000,\"message\":\"Busy\"}}": "a2a: the agent answers: Busy (code -32000)",
		"Hello": "a2a: the answer of the agent is not valid: Parse error (code -32700)",
		"HTTP 200 {\"jsonrpc\":\"2.0\",\"id\":1}": "a2a: the answer of the agent has no result",
		`{"task":5}`:                 "a2a: the answer of the agent is not valid: json: ",
		`{}`:                         "a2a: the answer of the agent is neither a task nor a message",
		strings.Repeat(" ", 100_000): "a2a: the answer is larger than 10000 bytes",
	} {
		c, _ := dial(t, streaming, answer, answer)
		c.MaxBytes = 10_000
		if _, err := c.Send(t.Context(), plain("Hi")); err == nil || !strings.HasPrefix(err.Error(), want) {
			t.Errorf("Send: %v, want %s", err, want)
		}
		for u, err := range c.Stream(t.Context(), plain("Hi")) {
			if answer != "{}" && (err == nil || !strings.HasPrefix(err.Error(), want)) {
				t.Errorf("Stream: %v, %v, want %s", u, err, want)
			}
		}
	}
	c, _ := dial(t, streaming, "! -32001 Task not found")
	_, err := c.Get(t.Context(), "x")
	if e, ok := errors.AsType[*Error](err); !ok || e.Code != CodeTaskNotFound {
		t.Error(err)
	}
	c, _ = dial(t, streaming, "! 1 a", "! 1 b", "! 1 c", "! 1 d", "! 1 e")
	for i, err := range []error{
		func() error { _, err := c.List(t.Context(), Query{}); return err }(),
		func() error { _, err := c.Cancel(t.Context(), ""); return err }(),
		func() error { _, err := c.SetPush(t.Context(), Push{}); return err }(),
		func() error { _, err := c.Pushes(t.Context(), ""); return err }(),
		c.DeletePush(t.Context(), "", ""),
	} {
		if _, ok := errors.AsType[*Error](err); !ok {
			t.Errorf("%d: %v", i, err)
		}
	}
	if err := c.call(t.Context(), "X", Part{Data: jsontext.Value("{")}, nil); err == nil {
		t.Error("the parameters are not valid")
	}
	if err := c.call(t.Context(), "X", 5, nil); err == nil {
		t.Error("the parameters are not an object")
	}
}

// show writes an update down in short.
func (u *Update) show() string {
	switch {
	case u.Task != nil:
		return fmt.Sprintf("task %s %s %q", u.Task.ID, strings.TrimPrefix(string(u.Task.Status.State), "TASK_STATE_"), u.Task.Text())
	case u.Message != nil:
		return "message " + u.Message.Text()
	case u.Status != nil:
		return strings.TrimSpace(strings.TrimPrefix(string(u.Status.Status.State), "TASK_STATE_") + " " + u.Status.Status.Message.Text())
	case u.Artifact != nil:
		return fmt.Sprintf("%s %q %t %t", u.Artifact.Artifact.ID, u.Artifact.Artifact.Text(), u.Artifact.Append, u.Artifact.Last)
	}
	return "nothing"
}

const flowing = `data: {"task": {"id": "task-uuid", "contextId": "context-uuid", "status": {"state": "TASK_STATE_WORKING"}}}
data: {"artifactUpdate": {"taskId": "task-uuid", "contextId": "context-uuid", "artifact": {"artifactId": "a", "parts": [{"text": "# Climate "}]}}}
data: {"somethingNew": {}}
data: {"artifactUpdate": {"taskId": "task-uuid", "contextId": "context-uuid", "artifact": {"artifactId": "a", "parts": [{"text": "Change Report"}]}, "append": true, "lastChunk": true}}
`

func TestClientStream(t *testing.T) {
	end := `data: {"statusUpdate": {"taskId": "task-uuid", "contextId": "context-uuid", "status": {"state": "TASK_STATE_COMPLETED"}}}` + "\n"
	c, r := dial(t, streaming, ": hello\n"+flowing+end+end, flowing, `{"message":{"messageId":"m","role":"ROLE_AGENT","parts":[{"text":"Hi!"}]}}`, flowing)
	read := func(s func(func(*Update, error) bool)) string {
		var got []string
		for u, err := range s {
			if err != nil {
				got = append(got, err.Error())
				continue
			}
			got = append(got, u.show())
		}
		return strings.Join(got, "|")
	}
	const want = `task task-uuid WORKING ""|a "# Climate " false false|nothing|a "Change Report" true true`
	if got := read(c.Stream(t.Context(), plain("Write a report"))); got != want+"|COMPLETED" {
		t.Errorf("got %s", got)
	}
	if got := read(c.Subscribe(t.Context(), "task-uuid")); got != want {
		t.Errorf("got %s", got)
	}
	if got := read(c.Stream(t.Context(), plain("Hi"))); got != "message Hi!" {
		t.Errorf("got %s", got)
	}
	for range c.Stream(t.Context(), plain("Hi")) {
		break
	}
	if got := r.take(); r.head.Get("Accept") != "text/event-stream, application/json" || got[2] != `SubscribeToTask {"id":"task-uuid","tenant":"acme"}` {
		t.Errorf("sent %q, %v", got, r.head)
	}

	c, _ = dial(t, streaming, flowing+"data: "+strings.Repeat("x", 100_000)+"\n", strings.Replace(flowing, "data: {\"somethingNew\"", "data: x{", 1))
	c.MaxBytes = 5000
	if got := read(c.Stream(t.Context(), plain("Hi"))); got != want+"|a2a: the stream has broken off: an update is too large" {
		t.Errorf("got %s", got)
	}
	if got := read(c.Stream(t.Context(), plain("Hi"))); !strings.HasSuffix(got, "|a2a: the answer of the agent is not valid: Parse error (code -32700)") {
		t.Errorf("got %s", got)
	}
}

// use runs an agent that calls the tool with a message and returns what its model
// got to know, and the updates.
func use(ctx context.Context, t *testing.T, c *Client, args string) (string, []*llm.File, []string, error) {
	t.Helper()
	m := whole(agenttest.Call("planner", args), agenttest.Text("Done."))
	m.ModelInfo.Profile.InputTypes = []string{"image/"}
	a := build[string](t, m, agent.Tools(c.Tool("planner", "Plans routes.")))
	var updates []string
	_, err := a.Run(ctx, "Hi", agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if u, ok := ev.(*Update); ok {
			updates = append(updates, u.EventKind()+" "+u.show())
		}
	}))
	if err != nil {
		return "", nil, updates, err
	}
	h := m.Prompts()[1].Messages
	r := h[len(h)-1].(*llm.Request).Parts[0].(*llm.ToolResultPart)
	return string(r.Outcome) + ":" + r.Text, r.Files, updates, nil
}

func TestTool(t *testing.T) {
	task := func(state, rest string) string {
		return `{"task":{"id":"t","contextId":"c","status":{"state":"TASK_STATE_` + state + `","message":{"messageId":"m","role":"ROLE_AGENT","parts":[{"text":"Where to?"}]}}` + rest + `}}`
	}
	for name, test := range map[string]struct {
		card    string
		answers []string
		want    string
	}{
		"stream":   {streaming, []string{flowing + `data: {"statusUpdate":{"taskId":"task-uuid","contextId":"context-uuid","status":{"state":"TASK_STATE_COMPLETED"}}}` + "\n"}, ":# Climate Change Report"},
		"replaced": {streaming, []string{flowing + strings.Repeat(`data: {"artifactUpdate":{"artifact":{"artifactId":"a","parts":[{"text":"New."}]}}}`+"\n", 100) + `data: {"statusUpdate":{"status":{"state":"TASK_STATE_COMPLETED"}}}` + "\n"}, ":New."},
		"message":  {blocking, []string{`{"message":{"messageId":"m","role":"ROLE_AGENT","parts":[{"text":"Hi!"}]}}`}, ":Hi!"},
		"question": {blocking, []string{task("INPUT_REQUIRED", "")}, ":The agent has a question: Where to?\n\nTo answer it, call this tool again with task set to \"t\"."},
		"login":    {blocking, []string{task("AUTH_REQUIRED", "")}, "failed:The agent needs to be authorized. Where to?"},
		"failed":   {blocking, []string{task("FAILED", "")}, "failed:The agent has failed. Where to?"},
		"rejected": {blocking, []string{task("REJECTED", "")}, "failed:The agent does not want to do this. Where to?"},
		"canceled": {blocking, []string{task("CANCELED", "")}, "failed:The task was canceled. Where to?"},
		"status":   {blocking, []string{task("COMPLETED", "")}, ":Where to?"},
		"silence":  {blocking, []string{`{"task":{"id":"t","status":{"state":"TASK_STATE_COMPLETED"}}}`}, ":The agent has finished without a result."},
		"refused":  {blocking, []string{"! -32004 Not today"}, "failed:The agent has refused: Not today"},
		"files": {blocking, []string{task("COMPLETED", `,"artifacts":[{"artifactId":"1","parts":[{"text":"Here:"},{"data":{"a":[1,2]}},{"raw":"iVBORw0KGgo="},{"url":"https://example.com/a.png","mediaType":"image/png"}]},
			{"artifactId":"2","parts":[{"raw":"UEsDBA==","filename":"all.zip","mediaType":"application/zip"},{"url":"https://example.com/b.pdf","filename":"b.pdf"},{"url":"gs://bucket/c.png","mediaType":"image/png"},{"text":""}]}]`)},
			":Here:\n{\"a\":[1,2]}\n\n[file all.zip (application/zip) with 4 bytes]\n[file b.pdf: https://example.com/b.pdf]\n[file image/png: gs://bucket/c.png]"},
	} {
		t.Run(name, func(t *testing.T) {
			c, r := dial(t, test.card, test.answers...)
			c.MaxBytes = 10_000
			got, files, updates, err := use(t.Context(), t, c, `{"message":"Plan a route."}`)
			if got != test.want || err != nil {
				t.Errorf("\n got %q, %v\nwant %q", got, err, test.want)
			}
			if name == "files" && (len(files) != 2 || files[0].MediaType != "image/png" || files[1].URL != "https://example.com/a.png") {
				t.Errorf("the files are %v", files)
			}
			if sent := r.take(); !strings.Contains(sent[1], `"parts":[{"text":"Plan a route."}]`) {
				t.Errorf("sent %q", sent)
			}
			if name == "stream" && fmt.Sprint(updates) != `[a2a_update task task-uuid WORKING "" a2a_update a "# Climate " false false a2a_update nothing a2a_update a "Change Report" true true a2a_update COMPLETED]` {
				t.Errorf("the updates are %v", updates)
			}
		})
	}

	for name, test := range map[string]struct {
		card    string
		answers []string
		want    string
	}{
		"no card":  {`{}`, nil, "has no interface"},
		"nothing":  {streaming, []string{"data: {}\n"}, "has not answered"},
		"too much": {streaming, []string{flowing + strings.Repeat(`data: {"artifactUpdate":{"append":true,"artifact":{"artifactId":"a","parts":[{"text":"more"}]}}}`+"\n", 100)}, "sends more than can be kept"},
		"long":     {streaming, []string{`data: {"task":{"id":"t","status":{"state":"TASK_STATE_WORKING"}}}` + "\n" + strings.Repeat(`data: {"statusUpdate":{"status":{"state":"TASK_STATE_WORKING","message":{"parts":[{"text":"x"}]}}}}`+"\n", 100)}, "sends more than can be kept"},
		"empty":    {streaming, []string{flowing + many(100)}, "sends more than can be kept"},
		"large":    {blocking, []string{task("COMPLETED", `,"history":[{"parts":[`+strings.Repeat(`{},`, 60)+`{}]}]`)}, "sends more than can be kept"},
	} {
		t.Run(name, func(t *testing.T) {
			c, _ := dial(t, test.card, test.answers...)
			c.MaxBytes = 10_000
			if _, _, _, err := use(t.Context(), t, c, `{"message":"Plan a route."}`); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Errorf("got %v, want %s", err, test.want)
			}
		})
	}
}

func TestToolAnswers(t *testing.T) {
	const question = `{"task":{"id":"t","contextId":"c","status":{"state":"TASK_STATE_INPUT_REQUIRED","message":{"messageId":"m","role":"ROLE_AGENT","parts":[{"text":"Where to?"}]}}}}`
	const fine = `{"task":{"id":"t","contextId":"c","status":{"state":"TASK_STATE_COMPLETED"},"artifacts":[{"artifactId":"1","parts":[{"text":"Booked."}]}]}}`
	c, r := dial(t, blocking, question, fine)
	c.Answer = func(_ context.Context, t *Task) (*Message, error) {
		return &Message{Parts: []Part{{Text: "Answer to: " + t.Status.Message.Text()}}}, nil
	}
	if got, _, _, err := use(t.Context(), t, c, `{"message":"Book a flight."}`); got != ":Booked." || err != nil {
		t.Errorf("got %q, %v", got, err)
	}
	if sent := r.take(); !strings.Contains(sent[2], `"contextId":"c","taskId":"t","role":"ROLE_USER","parts":[{"text":"Answer to: Where to?"}]`) {
		t.Errorf("sent %q", sent)
	}

	// The model answers.
	c, r = dial(t, blocking, question)
	c.Answer = func(context.Context, *Task) (*Message, error) { return nil, nil }
	if got, _, _, err := use(t.Context(), t, c, `{"message":"To Rome.","task":"t"}`); !strings.Contains(got, "Where to?") || err != nil {
		t.Errorf("got %q, %v", got, err)
	}
	if sent := r.take(); !strings.Contains(sent[1], `"taskId":"t"`) {
		t.Errorf("sent %q", sent)
	}

	c, r = dial(t, blocking, question, `{"id":"t","status":{"state":"TASK_STATE_CANCELED"}}`)
	c.Answer = func(context.Context, *Task) (*Message, error) { return nil, errors.New("nobody is there") }
	if _, _, _, err := use(t.Context(), t, c, `{"message":"Book a flight."}`); err == nil || !strings.Contains(err.Error(), "nobody is there") {
		t.Error(err)
	}
	if sent := r.take(); sent[len(sent)-1] != `CancelTask {"id":"t"}` {
		t.Errorf("sent %q", sent)
	}
}

// many returns updates with artifacts that are empty.
func many(n int) string {
	var b strings.Builder
	for i := range n {
		fmt.Fprintf(&b, `data: {"artifactUpdate":{"artifact":{"artifactId":"%d","metadata":{"a":1},"parts":[]}}}`+"\n", i)
	}
	return b.String()
}

// The connection is not as reliable as the agent.
func TestToolReconnects(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const working = `{"id":"task-uuid","contextId":"context-uuid","status":{"state":"TASK_STATE_WORKING"}}`
		c, r := dial(t, streaming, flowing, "HTTP 502", working, `{"id":"task-uuid","contextId":"context-uuid","status":{"state":"TASK_STATE_COMPLETED"},"artifacts":[{"artifactId":"a","parts":[{"text":"All."}]}]}`)
		got, _, updates, err := use(t.Context(), t, c, `{"message":"Hi"}`)
		if got != ":All." || err != nil || len(updates) != 5 {
			t.Errorf("got %q, %v, %q", got, err, updates)
		}
		if n := len(r.take()); n != 5 {
			t.Errorf("there were %d requests", n)
		}

		c, _ = dial(t, streaming, flowing, "HTTP 502", "HTTP 502", "HTTP 502", "HTTP 502", "HTTP 502")
		if got, _, _, err := use(t.Context(), t, c, `{"message":"Hi"}`); got != "failed:The agent has refused: Bad Gateway" || err != nil {
			t.Errorf("got %q, %v", got, err)
		}

		// If the run ends, so does the task.
		ctx, cancel := context.WithTimeout(t.Context(), 1500*time.Millisecond)
		defer cancel()
		c, r = dial(t, streaming, flowing, working, `{"id":"task-uuid","status":{"state":"TASK_STATE_CANCELED"}}`)
		if _, _, _, err := use(ctx, t, c, `{"message":"Hi"}`); !errors.Is(err, context.DeadlineExceeded) {
			t.Error(err)
		}
		if sent := r.take(); sent[len(sent)-1] != `CancelTask {"id":"task-uuid","tenant":"acme"}` {
			t.Errorf("sent %q", sent)
		}

		c, _ = dial(t, streaming, flowing, `{"id":"task-uuid","status":{"state":"TASK_STATE_FAILED"},"history":[{"parts":[`+strings.Repeat(`{},`, 60)+`{}]}]}`)
		c.MaxBytes = 10_000
		if _, _, _, err := use(t.Context(), t, c, `{"message":"Hi"}`); err == nil || !strings.Contains(err.Error(), "more than can be kept") {
			t.Error(err)
		}
	})
}

// Client and server of this package together, over a real connection.
func TestBoth(t *testing.T) {
	m := whole(agenttest.Parts(&llm.TextPart{Text: "I ask first."}, agenttest.ToolCall("delete", `{"file":"a.txt"}`)), agenttest.Text("It is deleted."))
	s := New(remover(t, m), Options{Owner: userOf, Push: true})
	server := httptest.NewServer(s)
	defer server.Close()
	defer s.Shutdown(t.Context())
	c := &Client{URL: server.URL, Header: http.Header{"Authorization": {"Bearer alice"}}}
	c.Answer = func(_ context.Context, task *Task) (*Message, error) {
		q := task.Questions()
		if len(q) != 1 || q[0].Kind != tool.ForApproval || string(q[0].Args) != `{"file":"a.txt"}` {
			t.Errorf("the questions are %+v", q)
		}
		p, err := Answer{CallID: q[0].CallID, Approved: true}.Part()
		return &Message{Parts: []Part{p}}, err
	}
	got, _, updates, err := use(t.Context(), t, c, `{"message":"Clean up."}`)
	if got != ":It is deleted." || err != nil {
		t.Errorf("got %q, %v", got, err)
	}
	all := strings.Join(updates, "\n")
	for _, want := range []string{"WORKING", "INPUT_REQUIRED The agent wants to call delete", `"It is deleted."`, "COMPLETED"} {
		if !strings.Contains(all, want) {
			t.Errorf("%q is not among\n%s", want, all)
		}
	}

	p, err := c.List(t.Context(), Query{State: Completed, Artifacts: true, History: new(10)})
	if err != nil || len(p.Tasks) != 1 {
		t.Fatalf("%+v, %v", p, err)
	}
	id := p.Tasks[0].ID
	x, err := c.Get(t.Context(), id)
	if err != nil || x.Text() != "It is deleted." || len(x.History) != 4 || !x.Status.Time.Equal(p.Tasks[0].Status.Time) {
		t.Errorf("%+v, %v", x, err)
	}
	push, err := c.SetPush(t.Context(), Push{TaskID: id, URL: "https://example.com"})
	if err != nil {
		t.Fatal(err)
	}
	if all, err := c.Pushes(t.Context(), id); err != nil || len(all) != 1 || all[0] != *push {
		t.Errorf("%+v, %v", all, err)
	}
	if err := c.DeletePush(t.Context(), id, push.ID); err != nil {
		t.Error(err)
	}
	for u, err := range c.Subscribe(t.Context(), id) {
		if e, ok := errors.AsType[*Error](err); !ok || e.Code != CodeUnsupported {
			t.Errorf("%v, %v", u, err)
		}
	}
	if _, err := c.Cancel(t.Context(), id); err == nil || !strings.Contains(err.Error(), "already ended") {
		t.Error(err)
	}
	c = &Client{URL: server.URL}
	if _, err := c.Send(t.Context(), plain("Hi")); err == nil || !strings.Contains(err.Error(), "Who are you?") {
		t.Error(err)
	} else if e, ok := errors.AsType[*Error](err); !ok || e.HTTPStatus != http.StatusUnauthorized {
		t.Errorf("%#v", err)
	}
}
