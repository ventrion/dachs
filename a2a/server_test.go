package a2a

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

func build[O any](t *testing.T, m llm.Model, opts ...agent.Option) *agent.Agent[O] {
	t.Helper()
	a, err := agent.New[O](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// whole returns a script whose texts are not cut into pieces.
func whole(steps ...agenttest.Step) *agenttest.Model {
	m := agenttest.Script(steps...)
	m.Chunk = 1000
	return m
}

func TestCard(t *testing.T) {
	a := build[string](t, whole(), agent.Name("Route Planner"), agent.Description("Plans routes."))
	server := httptest.NewServer(http.StripPrefix("/agents/route", New(a, Options{Push: true})))
	defer server.Close()
	get := func(method string, h http.Header) *http.Response {
		r, _ := http.NewRequest(method, server.URL+"/agents/route/.well-known/agent-card.json", nil)
		r.Header = h
		resp, err := http.DefaultClient.Do(r)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { resp.Body.Close() })
		return resp
	}
	resp := get("GET", http.Header{})
	data, _ := io.ReadAll(resp.Body)
	want := `{"name":"Route Planner","description":"Plans routes.","version":"1",` +
		`"supportedInterfaces":[{"url":"` + server.URL + `/agents/route/","protocolBinding":"JSONRPC","protocolVersion":"1.0"}],` +
		`"capabilities":{"streaming":true,"pushNotifications":true},"defaultInputModes":["text/plain","application/json"],"defaultOutputModes":["text/plain"],` +
		`"skills":[{"id":"route-planner","name":"Route Planner","description":"Plans routes.","tags":["route-planner"]}]}`
	if string(data) != want || resp.Header.Get("Content-Type") != "application/json" || resp.Header.Get("Cache-Control") != "no-cache" {
		t.Errorf("\n got %s\nwant %s\n%v", data, want, resp.Header)
	}
	if again := get("GET", http.Header{"If-None-Match": {resp.Header.Get("Etag")}}); again.StatusCode != http.StatusNotModified {
		t.Errorf("a card that has not changed: %s", again.Status)
	}
	if resp := get("POST", http.Header{}); resp.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("POST: %s", resp.Status)
	}

	w := serve(t, build[int](t, whole()), Options{URL: "https://example.com/a2a", Card: Card{Version: "1.2.0", Provider: &Provider{"Example Inc.", "https://example.com"}}})
	rec := httptest.NewRecorder()
	w.s.ServeHTTP(rec, httptest.NewRequest("GET", "/.well-known/agent-card.json", nil))
	want = `{"name":"Agent","description":"Agent","version":"1.2.0",` +
		`"supportedInterfaces":[{"url":"https://example.com/a2a","protocolBinding":"JSONRPC","protocolVersion":"1.0"}],` +
		`"provider":{"organization":"Example Inc.","url":"https://example.com"},"capabilities":{"streaming":true},` +
		`"defaultInputModes":["text/plain","application/json"],"defaultOutputModes":["application/json"],` +
		`"skills":[{"id":"agent","name":"Agent","description":"Agent","tags":["agent"]}]}`
	if rec.Body.String() != want || rec.Header().Get("Cache-Control") != "max-age=300" {
		t.Errorf("\n got %s\nwant %s\n%v", rec.Body, want, rec.Header())
	}
}

func TestSend(t *testing.T) {
	m := whole(agenttest.Text("Today will be sunny with a high of 75°F"), agenttest.Text("Rain."))
	w := serve(t, build[string](t, m), Options{})
	w.call("SendMessage", saying("What is the weather today?"),
		`{"task":`+done("What is the weather today?", "Today will be sunny with a high of 75°F")+`}`)
	w.call("GetTask", `{"id":"$task"}`, done("What is the weather today?", "Today will be sunny with a high of 75°F"))
	w.call("GetTask", `{"id":"$task","historyLength":0}`, `{"id":"$task","contextId":"$context","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"},
		"artifacts":[{"artifactId":"output","parts":[{"text":"Today will be sunny with a high of 75°F"}]}]}`)

	// Another task of the same conversation.
	first := w.names["$task"]
	delete(w.names, "$task")
	w.call("SendMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"And tomorrow?"}],"messageId":"msg-uuid"}}`, `{"task":`+done("And tomorrow?", "Rain.")+`}`)
	if w.names["$task"] == first {
		t.Error("the task is the same")
	}
	if got := m.Prompts()[1].Messages; len(got) != 3 {
		t.Errorf("the second prompt has %d messages", len(got))
	}
	w.call("SendMessage", reply("$task", `{"text":"Thanks"}`), "! -32004 The task has ended; send a message with its context ID, but without a task ID, to go on")
}

func TestStream(t *testing.T) {
	m := agenttest.Script(agenttest.Text("# Climate Change Report"))
	w := serve(t, build[string](t, m), Options{})
	output := chunk("# Climat", "first") + chunk("e Change", "more") + chunk(" Report", "more") + chunk("", "last") + status("TASK_STATE_COMPLETED")
	f := w.open(t.Context(), "SendStreamingMessage", saying("Write a report"))
	f.expect(started("Write a report") + output)
	f.end()

	// With a tool, and somebody who comes later.
	clear(w.names)
	release := make(chan bool)
	m = agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		<-release
		if len(p.Messages) == 1 {
			return agenttest.Parts(&llm.TextPart{Text: "I look it up."}, agenttest.ToolCall("look", `{}`))(ctx, p)
		}
		return agenttest.Text("# Climate Change Report")(ctx, p)
	})
	a := build[string](t, m, agent.Tools(tool.New("look", "", func(context.Context, struct{}) (string, error) { return "warm", nil })))
	w = serve(t, a, Options{})
	f = w.open(t.Context(), "SendStreamingMessage", saying("Write a report"))
	f.expect(started("Write a report"))
	release <- true
	f.expect(chunk("I look i", "first") + chunk("t up.", "more") + told("TASK_STATE_WORKING", "I look it up."))
	late := w.open(t.Context(), "SubscribeToTask", `{"id":"$task"}`) // without what was taken back
	late.expect(`{"task":{"id":"$task","contextId":"$context","history":"*","status":"*"}}`)
	release <- true
	f.expect(output)
	f.end()
	late.expect(output)
	late.end()
	w.call("SubscribeToTask", `{"id":"$task"}`, "! -32004 The task has ended; send a message with its context ID, but without a task ID, to go on")
	w.call("GetTask", `{"id":"$task","historyLength":1}`, `{"id":"$task","contextId":"$context","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"},
		"artifacts":[{"artifactId":"output","parts":[{"text":"# Climate Change Report"}]}],
		"history":[{"messageId":"*","role":"ROLE_AGENT","taskId":"$task","contextId":"$context","parts":[{"text":"I look it up."}]}]}`)
}

// A validator can want another output, which replaces the first one.
func TestOutputThatIsReplaced(t *testing.T) {
	m := whole(agenttest.Text("Bad."), agenttest.Text("Good."))
	a := build[string](t, m, agent.CheckOutput(func(_ context.Context, s string) error {
		if s == "Bad." {
			return llm.Retryf("better")
		}
		return nil
	}))
	w := serve(t, a, Options{})
	w.call("SendMessage", saying("Hi"), `{"task":`+done("Hi", "Good.")+`}`)
}

func TestOtherOutputs(t *testing.T) {
	type ticket struct {
		Number string `json:"ticketNumber"`
	}
	call := agenttest.Call("final_result", `{"ticketNumber":"REQ12312"}`)
	task := func(artifacts string) string {
		return `{"task":{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"}` + artifacts + `}}`
	}
	w := serve(t, build[ticket](t, whole(call, call, call), agent.OutputMode(llm.OutputTool)), Options{})
	data := `,"artifacts":[{"artifactId":"output","parts":[{"data":{"ticketNumber":"REQ12312"},"mediaType":"application/json"}]}]`
	w.call("SendMessage", saying("Show a ticket"), task(data))
	clear(w.names)
	with := func(modes string) string {
		return strings.TrimSuffix(saying("Show a ticket"), "}") + `,"configuration":{"acceptedOutputModes":[` + modes + `]}}`
	}
	w.call("SendMessage", with(`"text/plain","image/png"`), task(`,"artifacts":[{"artifactId":"output","parts":[{"text":"{\"ticketNumber\":\"REQ12312\"}"}]}]`))
	clear(w.names)
	w.call("SendMessage", with(`"text/plain","application/*"`), task(data))

	image := &llm.File{Data: []byte("\x89PNG"), MediaType: "image/png", Name: "map.png"}
	m := whole(agenttest.Parts(&llm.FilePart{File: image}, &llm.TextPart{Text: "Here."}))
	w = serve(t, build[string](t, m), Options{})
	w.call("SendMessage", saying("Draw a map"), task(`,"artifacts":[{"artifactId":"output","parts":[{"text":"Here."}]},
		{"artifactId":"file-1","name":"map.png","parts":[{"raw":"iVBORw==","filename":"map.png","mediaType":"image/png"}]}]`))
	m = whole(agenttest.Parts(&llm.FilePart{File: image}))
	m.ModelInfo.Profile.ImageOutput = true
	w = serve(t, build[*llm.File](t, m, agent.Output(agent.Image())), Options{})
	w.call("SendMessage", saying("Draw a map"), task(`,"artifacts":[{"artifactId":"output","parts":[{"raw":"iVBORw==","filename":"map.png","mediaType":"image/png"}]}]`))
}

// What was sent before the agent asks is not lost, and what was only said on the
// way is not the output.
func TestOutputBeforePause(t *testing.T) {
	file := func(name string) *llm.FilePart {
		return &llm.FilePart{File: &llm.File{Data: []byte(name), MediaType: "image/png", Name: name}}
	}
	m := whole(agenttest.Parts(file("1"), &llm.TextPart{Text: "First this."}, agenttest.ToolCall("delete", `{"file":"a.txt"}`)),
		agenttest.Parts(file("2"), &llm.TextPart{Text: "Done."}))
	w := serve(t, remover(t, m), Options{})
	artifact := func(n, data string) string {
		return `{"artifactId":"file-` + n + `","name":"` + n + `","parts":[{"raw":"` + data + `","filename":"` + n + `","mediaType":"image/png"}]}`
	}
	w.call("SendMessage", saying("Hi"), `{"task":{"id":"$task","contextId":"$context","history":"*","status":"*","artifacts":[`+artifact("1", "MQ==")+`]}}`)
	w.call("SendMessage", reply("$task", `{"text":"yes"}`), `{"task":{"id":"$task","contextId":"$context","history":"*","status":"*","artifacts":[`+
		artifact("1", "MQ==")+`,{"artifactId":"output","parts":[{"text":"Done."}]},`+artifact("2", "Mg==")+`]}}`)
}

func TestInput(t *testing.T) {
	m := agenttest.Func(agenttest.Text("Fine."))
	w := serve(t, build[string](t, m), Options{Card: Card{InputModes: []string{"text/plain"}, Skills: []Skill{{InputModes: []string{"image/*"}}}}})
	w.call("SendMessage", `{"message":{"role":"ROLE_USER","messageId":"1","parts":[
		{"text":"Analyze this image and highlight any faces.","mediaType":"text/plain"},
		{"raw":"iVBORw0KGgo=","filename":"input_image.png","mediaType":"image/png"},
		{"url":"https://example.com/photo.jpg","mediaType":"image/jpeg"},
		{"data":{"color":"red"}}, {"text":""}]}}`,
		`{"task":{"id":"$task","contextId":"$context","status":"*","artifacts":"*","history":[
			{"messageId":"1","contextId":"$context","taskId":"$task","role":"ROLE_USER","parts":[
				{"text":"Analyze this image and highlight any faces.","mediaType":"text/plain"}, {"text":"[input_image.png]"},
				{"url":"https://example.com/photo.jpg","mediaType":"image/jpeg"}, {"data":{"color":"red"}}, {"text":""}]}]}}`)
	var got []string
	for _, p := range m.Prompts()[0].Messages[0].(*llm.Request).Parts {
		for _, c := range p.(*llm.UserPart).Content {
			switch c := c.(type) {
			case llm.Text:
				got = append(got, string(c))
			case *llm.File:
				got = append(got, c.MediaType+" "+c.Name+c.URL)
			}
		}
	}
	if want := `Analyze this image and highlight any faces.|image/png input_image.png|image/jpeg https://example.com/photo.jpg|{"color":"red"}`; strings.TrimSuffix(strings.Join(got, "|"), "|") != want {
		t.Errorf("the model got %q", got)
	}
	message := func(rest string) string { return `{"message":{"role":"ROLE_USER","messageId":"1",` + rest + `}}` }
	for params, want := range map[string]string{
		message(`"parts":[]`):                                                      "! -32602 Invalid parameters: message.parts: At least one part is required",
		message(`"parts":[{"text":" "}]`):                                          "! -32602 Invalid parameters: message.parts: There is no content",
		message(`"parts":[{"text":"a","data":1}]`):                                 "! -32602 Invalid parameters: message.parts: A part can only have one of text, raw, url and data",
		message(`"parts":[{"raw":"UEsDBA=="}]`):                                    "! -32005 Files of the type \\\"application/zip\\\" are not accepted",
		message(`"parts":[{"raw":"AA==","mediaType":";"}]`):                        "! -32005 Files of the type \\\";\\\" are not accepted",
		message(`"parts":[{"url":"gs://bucket/x.png","mediaType":"image/png"}]`):   "! -32602 Invalid parameters: message.parts: The file gs://bucket/x.png cannot be used",
		`{"message":{"role":"ROLE_AGENT","messageId":"1","parts":[{"text":"a"}]}}`: "! -32602 Invalid parameters: message.role: It has to be ROLE_USER",
		`{"message":{"role":"ROLE_USER","parts":[{"text":"a"}]}}`:                  "! -32602 Invalid parameters: message.messageId: It is missing",
		`{}`: "! -32602 Invalid parameters: message.messageId: It is missing",
		message(`"parts":[{"text":"a"}],"taskId":"nonexistent-task-id"`):                                                                "! -32001 Task not found",
		message(`"parts":[{"text":"a"}],"taskId":"` + strings.Repeat("x", 300) + `"`):                                                   "! -32001 Task not found",
		message(`"parts":[{"text":"a"}],"contextId":"` + strings.Repeat("x", 300) + `"`):                                                "! -32602 Invalid parameters: message.contextId: It is too long",
		`{"tenant":"acme","message":{}}`:                                                                                                "! -32602 Invalid parameters: tenant: This agent has no tenants",
		strings.TrimSuffix(saying("Hi"), "}") + `,"configuration":{"historyLength":-1}}`:                                                "! -32602 Invalid parameters: historyLength: Must not be negative, got -1",
		strings.TrimSuffix(saying("Hi"), "}") + `,"configuration":{"taskPushNotificationConfig":{"url":"https://client.example.com"}}}`: "! -32003 Push notifications are not supported",
	} {
		w.call("SendMessage", params, want)
	}
	// The format of the details.
	w.call("SendMessage", message(`"parts":[]`), `{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"Invalid parameters: message.parts: At least one part is required",
		"data":[{"@type":"type.googleapis.com/google.rpc.BadRequest","fieldViolations":[{"field":"message.parts","description":"At least one part is required"}]}]}}`)
	w.call("GetTask", `{"id":"nonexistent-task-id"}`, `{"jsonrpc":"2.0","id":1,"error":{"code":-32001,"message":"Task not found",
		"data":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"TASK_NOT_FOUND","domain":"a2a-protocol.org","metadata":{"taskId":"nonexistent-task-id"}}]}}`)
}

func TestProtocolErrors(t *testing.T) {
	a := build[string](t, agenttest.Func(agenttest.Text("Fine.")))
	var logged []error
	w := serve(t, a, Options{
		MaxBytes: 1000,
		Card:     Card{Capabilities: Capabilities{Extensions: []Extension{{URI: "https://example.com/ext/v1", Required: true}, {URI: "urn:optional"}}}},
		Owner: func(r *http.Request) (string, error) {
			switch r.Header.Get("Authorization") {
			case "Bearer broken":
				return "", errors.New("the database has the password 123")
			case "":
				return "", ui.Refuse(http.StatusUnauthorized, "Who are you?")
			}
			return "alice", nil
		},
		ErrorText: func(err error) string { logged = append(logged, err); return (&ui.Options{}).Text(err) },
	}).as("alice")
	rpc := func(method string) string { return `{"jsonrpc":"2.0","id":1,"method":"` + method + `","params":{}}` }
	for name, test := range map[string]struct {
		change func(*http.Request)
		body   string
		status int
		want   string
	}{
		"parse":      {nil, `{"jsonrpc": "2.0", "id"`, 200, `{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}`},
		"batch":      {nil, `[` + rpc("GetTask") + `]`, 200, `{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid request: not an object"}}`},
		"no ID":      {nil, `{"jsonrpc":"2.0","method":"GetTask"}`, 200, `{"jsonrpc":"2.0","error":{"code":-32600,"message":"Invalid request: a method and an ID are needed"}}`},
		"method":     {nil, rpc("tasks/get"), 200, "! -32601 Method not found: tasks/get"},
		"params":     {nil, `{"jsonrpc":"2.0","id":1,"method":"GetTask","params":[1]}`, 200, `{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"*"}}`},
		"field":      {nil, `{"jsonrpc":"2.0","id":1,"method":"GetTask","params":{"id":5}}`, 200, `{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"*"}}`},
		"old":        {func(r *http.Request) { r.Header.Del("A2A-Version") }, rpc("GetTask"), 200, "! -32009 Version 0.3 of the protocol is not supported; send the header A2A-Version: 1.0"},
		"future":     {func(r *http.Request) { r.Header.Set("A2A-Version", "1.1") }, rpc("GetTask"), 200, "! -32009 Version 1.1 of the protocol is not supported; send the header A2A-Version: 1.0"},
		"patch":      {func(r *http.Request) { r.Header.Set("A2A-Version", "1.0.3") }, rpc("GetTask"), 200, "! -32001 Task not found"},
		"query":      {func(r *http.Request) { r.Header.Del("A2A-Version"); r.URL.RawQuery = "A2A-Version=1.0" }, rpc("GetTask"), 200, "! -32001 Task not found"},
		"extension":  {func(r *http.Request) { r.Header.Del("A2A-Extensions") }, rpc("GetTask"), 200, "! -32008 The extension https://example.com/ext/v1 is required"},
		"GET":        {func(r *http.Request) { r.Method = "GET" }, "", 405, `{"jsonrpc":"2.0","id":null,"error":{"code":-32000,"message":"Use POST."}}`},
		"form":       {func(r *http.Request) { r.Header.Set("Content-Type", "text/plain") }, rpc("GetTask"), 415, `{"jsonrpc":"2.0","id":null,"error":{"code":-32000,"message":"The content type has to be application/json."}}`},
		"size":       {nil, strings.Repeat(" ", 2000), 413, `{"jsonrpc":"2.0","id":null,"error":{"code":-32000,"message":"The request is larger than 1000 bytes."}}`},
		"broken off": {func(r *http.Request) { r.Body = io.NopCloser(io.MultiReader(strings.NewReader("{"), failing{})) }, "", 400, `{"jsonrpc":"2.0","id":null,"error":{"code":-32000,"message":"The request could not be read."}}`},
		"nobody":     {func(r *http.Request) { r.Header.Del("Authorization") }, rpc("GetTask"), 401, "! -32000 Who are you?"},
		"database":   {func(r *http.Request) { r.Header.Set("Authorization", "Bearer broken") }, rpc("GetTask"), 200, "! -32603 Something went wrong."},
		"extended":   {nil, rpc("GetExtendedAgentCard"), 200, "! -32004 This agent has no extended card"},
		"push":       {nil, rpc("ListTaskPushNotificationConfigs"), 200, "! -32003 Push notifications are not supported"},
		"push get":   {nil, rpc("GetTaskPushNotificationConfig"), 200, "! -32003 Push notifications are not supported"},
		"push new":   {nil, rpc("CreateTaskPushNotificationConfig"), 200, "! -32003 Push notifications are not supported"},
		"no task":    {nil, rpc("CancelTask"), 200, "! -32001 Task not found"},
		"no stream":  {nil, rpc("SubscribeToTask"), 200, "! -32001 Task not found"},
	} {
		t.Run(name, func(t *testing.T) {
			r := w.request(t.Context(), test.body)
			r.Header.Set("A2A-Extensions", "urn:x, https://example.com/ext/v1")
			if test.change != nil {
				test.change(r)
			}
			resp := w.do(r)
			data, _ := io.ReadAll(resp.Body)
			if resp.StatusCode != test.status {
				t.Errorf("the status is %d, want %d", resp.StatusCode, test.status)
			}
			c := *w
			c.t = t
			c.compare(string(data), test.want)
		})
	}
	if !strings.Contains(errors.Join(logged...).Error(), "the password 123") {
		t.Errorf("logged %v", logged)
	}
}

type failing struct{}

func (failing) Read([]byte) (int, error) { return 0, errors.New("broken") }

// remover is an agent that wants to delete something and asks before.
func remover(t *testing.T, m llm.Model) *agent.Agent[string] {
	return build[string](t, m, agent.Tools(
		tool.New("delete", "", func(_ context.Context, in struct {
			File string `json:"file"`
		}) (string, error) {
			return "Deleted " + in.File + ".", nil
		}, tool.NeedsApproval()),
		tool.External[struct {
			Name string `json:"name"`
		}]("lookup", ""),
		tool.New("login", "", func(context.Context, struct{}) (string, error) {
			return "", tool.AskUser(map[string]any{"message": "Who are you?"})
		}),
	), ask.User(ask.Config{}))
}

// results returns what the model got to know about its last calls.
func results(m *agenttest.Model) string {
	prompts := m.Prompts()
	var out []string
	h := prompts[len(prompts)-1].Messages
	for _, p := range h[len(h)-1].(*llm.Request).Parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			out = append(out, string(p.Outcome)+":"+p.Text)
		case *llm.UserPart:
			for _, c := range p.Content {
				if text, ok := c.(llm.Text); ok {
					out = append(out, "user:"+string(text))
				}
			}
		}
	}
	return strings.Join(out, "|")
}

func TestApproval(t *testing.T) {
	for name, test := range map[string]struct{ answer, want string }{
		"yes":    {`{"text":"Yes."}`, ":Deleted a.txt."},
		"no":     {`{"text":"deny"}`, "denied:"},
		"data":   {`{"data":{"callId":"call_delete","approved":true}}`, ":Deleted a.txt."},
		"reason": {`{"data":{"callId":"call_delete","reason":"I need it."}}`, "denied:I need it."},
		"other":  {`{"text":"yes, but later"}`, "denied:The user has sent a message instead of deciding about this call.|user:yes, but later"},
		"both":   {`{"data":{"callId":"call_delete","approved":true}},{"text":"And then?"}`, ":Deleted a.txt.|user:And then?"},
	} {
		t.Run(name, func(t *testing.T) {
			m := whole(agenttest.Call("delete", `{"file":"a.txt"}`), agenttest.Text("Done."))
			w := serve(t, remover(t, m), Options{})
			w.call("SendMessage", saying("Clean up"), `{"task":{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_INPUT_REQUIRED","timestamp":"*",
				"message":{"messageId":"$question","role":"ROLE_AGENT","taskId":"$task","contextId":"$context","parts":[
					{"text":"The agent wants to call delete with {\"file\":\"a.txt\"}.\n\nAnswer \"approve\" or \"deny\"."},
					{"mediaType":"application/json","data":{"callId":"call_delete","kind":"approval","tool":"delete","args":{"file":"a.txt"}}}]}}}}`)
			w.call("SendMessage", reply("$task", test.answer), `{"task":{"id":"$task","contextId":"$context","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"},
				"artifacts":[{"artifactId":"output","parts":[{"text":"Done."}]}],"history":["*",
					{"messageId":"$question","role":"ROLE_AGENT","taskId":"$task","contextId":"$context","parts":"*"},
					{"messageId":"msg-2","role":"ROLE_USER","taskId":"$task","contextId":"$context","parts":[`+test.answer+`]}]}}`)
			if got := results(m); !strings.HasPrefix(got, test.want) {
				t.Errorf("the model got %q, want %q", got, test.want)
			}
		})
	}
}

func TestQuestions(t *testing.T) {
	const question = `{"questions":[{"header":"Color","question":"Which color?","options":[{"label":"Red"},{"label":"Blue"}]}]}`
	const two = `{"questions":[{"header":"Color","question":"Which color?","options":[{"label":"Red"},{"label":"Blue"}]},{"header":"Size","question":"Which size?","options":[{"label":"S"},{"label":"L"}]}]}`
	for name, test := range map[string]struct {
		tool, args, asked string
		answer, want      string
	}{
		"option":  {"ask_user", question, "Which color?\n- Red\n- Blue", `{"text":"red"}`, "Red"},
		"text":    {"ask_user", question, "", `{"text":"Green"}`, "Green"},
		"data":    {"ask_user", question, "", `{"data":{"callId":"call_ask_user","answer":{"answers":[{"header":"Color","chosen":["Blue"]}]}}}`, "Blue"},
		"two":     {"ask_user", two, "", `{"text":"Red and S"}`, ":The user has answered with the message that follows.|user:Red and S"},
		"message": {"login", `{}`, "Who are you?", `{"text":"Alice"}`, ":Alice"},
		"value":   {"login", `{}`, "", `{"data":{"callId":"call_login","answer":{"name":"Alice"}}}`, `:{"name":"Alice"}`},
		"nothing": {"login", `{}`, "", `{"data":{"callId":"call_login","reason":"I do not say."}}`, "failed:I do not say."},
		"result":  {"lookup", `{"name":"x"}`, `The agent needs the result of lookup with {"name":"x"}.`, `{"text":"42"}`, ":42"},
		"file":    {"lookup", `{"name":"x"}`, "", `{"raw":"iVBORw0KGgo=","mediaType":"image/png"}`, "failed:There was no result."},
	} {
		t.Run(name, func(t *testing.T) {
			m := whole(agenttest.Call(test.tool, test.args), agenttest.Text("Done."))
			w := serve(t, remover(t, m), Options{Card: Card{InputModes: []string{"image/png"}}})
			w.call("SendMessage", saying("Hi"), `{"task":{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_INPUT_REQUIRED","timestamp":"*","message":"*"}}}`)
			task, _, err := w.s.load(t.Context(), "", w.names["$task"])
			if err != nil || test.asked != "" && !strings.HasPrefix(task.Status.Message.Text(), test.asked) {
				t.Errorf("asked %q, %v", task.Status.Message.Text(), err)
			}
			if q := task.Questions(); len(q) != 1 || q[0].Tool != test.tool || test.tool == "ask_user" && len(q[0].Questions) == 0 {
				t.Errorf("the questions are %+v", q)
			}
			w.call("SendMessage", reply("$task", `{"data":{"callId":"other","approved":true}}`), `! -32602 Invalid parameters: message.parts: The call \"other\" is not waiting for you`)
			w.call("SendMessage", reply("$task", test.answer), `{"task":{"id":"$task","contextId":"$context","history":"*","artifacts":"*","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"}}}`)
			if got := results(m); !strings.Contains(got, test.want) {
				t.Errorf("the model got %q, want %q", got, test.want)
			}
		})
	}
}

// Nobody but the application delivers the result of a job it has started.
func TestResultFromElsewhere(t *testing.T) {
	m := whole(agenttest.Call("pay", `{}`), agenttest.Text("Thank you."), agenttest.Text("Then not."))
	pay := tool.New("pay", "", func(context.Context, struct{}) (string, error) { return "", tool.AwaitResult(nil) })
	w := serve(t, build[string](t, m, agent.Tools(pay)), Options{})
	w.call("SendMessage", saying("I'll take it"), `{"task":{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_INPUT_REQUIRED","timestamp":"*",
		"message":{"messageId":"$question","role":"ROLE_AGENT","taskId":"$task","contextId":"$context","parts":[{"text":"The agent waits for the result of pay, which will come from elsewhere."},
			{"mediaType":"application/json","data":{"callId":"call_pay","kind":"result","tool":"pay","args":{},"elsewhere":true}}]}}}}`)
	w.call("SendMessage", reply("$task", `{"data":{"callId":"call_pay","answer":"Paid 500 EUR."}}`), `! -32602 Invalid parameters: message.parts: The call \"call_pay\" is not waiting for you`)
	w.call("SendMessage", reply("$task", `{"text":"Paid 500 EUR."}`), `{"task":{"id":"$task","contextId":"$context","history":"*","artifacts":"*","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"}}}`)
	if got := results(m); got != "failed:There was no result.|user:Paid 500 EUR." {
		t.Errorf("the model got %q", got)
	}
}

// If only some calls are decided, the agent asks again for the rest.
func TestSeveralApprovals(t *testing.T) {
	m := whole(agenttest.Parts(
		&llm.ToolCallPart{Tool: "delete", CallID: "1", Args: `{"file":"a.txt"}`},
		&llm.ToolCallPart{Tool: "delete", CallID: "2", Args: `{"file":"b.txt"}`},
		&llm.ToolCallPart{Tool: "delete", CallID: "3", Args: `{"file":"c.txt"}`}), agenttest.Text("Done."))
	w := serve(t, remover(t, m), Options{Visibility: func(string) ui.Visibility { return ui.Redacted }})
	waiting := func(texts, calls string) string {
		return `{"task":{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_INPUT_REQUIRED","timestamp":"*",
			"message":{"messageId":"*","role":"ROLE_AGENT","taskId":"$task","contextId":"$context","parts":[{"text":"` + texts + `"}` + calls + `]}}}}`
	}
	call := func(id string) string {
		return `,{"mediaType":"application/json","data":{"callId":"` + id + `","kind":"approval","tool":"delete"}}`
	}
	const text = `The agent wants to call delete.\n\n`
	w.call("SendMessage", saying("Clean up"), waiting(text+text+text+`Answer \"approve\" or \"deny\" for all of them.`, call("1")+call("2")+call("3")))
	w.call("SendMessage", reply("$task", `{"data":{"callId":"2"}}`), waiting(text+text+`Answer \"approve\" or \"deny\" for all of them.`, call("1")+call("3")))
	// A client that has not seen the answer sends its message again. It does not
	// decide about the other calls.
	w.call("SendMessage", reply("$task", `{"text":"approve"}`), `! -32602 Invalid parameters: message.messageId: The message msg-2 has been received already; ask for the task to see what has become of it`)
	w.call("SendMessage", strings.Replace(reply("$task", `{"text":"approve"}`), "msg-2", "msg-3", 1), `{"task":{"id":"$task","contextId":"$context","history":"*","artifacts":"*","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"}}}`)
	if got := results(m); got != ":Deleted a.txt.|denied:|:Deleted c.txt." && !strings.HasPrefix(got, ":Deleted a.txt.|denied:") {
		t.Errorf("the model got %q", got)
	}
}

func TestContexts(t *testing.T) {
	m := whole(agenttest.Call("delete", `{"file":"a.txt"}`), agenttest.Text("Fine."),
		agenttest.Call("delete", `{"file":"a.txt"}`), agenttest.Parts(&llm.ToolCallPart{Tool: "delete", CallID: "2", Args: `{"file":"b.txt"}`}),
		agenttest.Call("delete", `{"file":"b.txt"}`))
	w := serve(t, remover(t, m), Options{})
	// The client chooses the context.
	sent := 0
	in := func(context, task string) string {
		sent++
		return fmt.Sprintf(`{"message":{"role":"ROLE_USER","contextId":"%s","taskId":"%s","parts":[{"text":"Hi"}],"messageId":"m%d"}}`, context, task, sent)
	}
	w.call("SendMessage", in("my context", ""), `{"task":{"id":"$first","contextId":"my context","history":"*","status":"*"}}`)
	w.call("SendMessage", in("another", "$first"), "! -32602 Invalid parameters: message.contextId: The task belongs to another context")
	// The conversation goes on without the task.
	w.call("SendMessage", in("my context", ""), `{"task":{"id":"$second","contextId":"my context","history":"*","artifacts":"*","status":{"state":"TASK_STATE_COMPLETED","timestamp":"*"}}}`)
	w.call("GetTask", `{"id":"$first","historyLength":0}`, `{"id":"$first","contextId":"my context","status":{"state":"TASK_STATE_CANCELED","timestamp":"*",
		"message":{"messageId":"*","role":"ROLE_AGENT","contextId":"my context","taskId":"$first","parts":[{"text":"The conversation has gone on with another task."}]}}}`)
	w.call("SendMessage", in("my context", "$first"), "! -32004 The task has ended; send a message with its context ID, but without a task ID, to go on")

	// It waits for something else than the client knows of.
	w.call("SendMessage", in("elsewhere", ""), `{"task":{"id":"$asked","contextId":"elsewhere","history":"*","status":"*"}}`)
	c, err := w.s.chats.Load(t.Context(), "", "elsewhere")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.s.agent.Run(t.Context(), "Delete the other one.", w.s.chats.Continue(c), agent.Decide(agent.Decisions{"call_delete": agent.Deny("")})); err == nil {
		t.Fatal("the agent does not wait")
	}
	w.call("SendMessage", `{"message":{"role":"ROLE_USER","taskId":"$asked","parts":[{"text":"approve"}],"messageId":"m"}}`, "! -32004 The task has ended; send a message with its context ID, but without a task ID, to go on")

	// The same, but not over this protocol.
	w.call("SendMessage", in("my context", ""), `{"task":{"id":"$third","contextId":"my context","history":"*","status":{"state":"TASK_STATE_INPUT_REQUIRED","timestamp":"*","message":"*"}}}`)
	if err := w.s.chats.Delete(t.Context(), "", "my context"); err != nil {
		t.Fatal(err)
	}
	w.call("SendMessage", in("", "$third"), "! -32004 The task has ended; send a message with its context ID, but without a task ID, to go on")
	w.call("GetTask", `{"id":"$third","historyLength":0}`, `{"id":"$third","contextId":"my context","status":{"state":"TASK_STATE_CANCELED","timestamp":"*","message":"*"}}`)
}

// waiting is a model that answers when it is told to.
func waiting() (*agenttest.Model, chan string) {
	release := make(chan string)
	m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		select {
		case text := <-release:
			return agenttest.Text(text)(ctx, p)
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})
	m.Chunk = 1000
	return m, release
}

const async = `,"configuration":{"returnImmediately":true}}`

func working(id string) string {
	return `{"id":"` + id + `","contextId":"$context","history":"*","status":{"state":"TASK_STATE_WORKING","timestamp":"*"}}`
}

func TestAsync(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m, release := waiting()
		w := serve(t, build[string](t, m), Options{MaxRunning: 2})
		w.call("SendMessage", strings.TrimSuffix(saying("Hi"), "}")+async, `{"task":`+working("$task")+`}`)
		w.call("GetTask", `{"id":"$task"}`, working("$task"))
		w.call("SendMessage", reply("$task", `{"text":"Hi"}`), "! -32004 The agent is still working on the task "+w.names["$task"]+"; wait for it, or cancel it")
		w.call("SendMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"Hi"}],"messageId":"msg-uuid"}}`,
			"! -32004 The agent is still working on the task "+w.names["$task"]+"; wait for it, or cancel it")

		// The task goes on when the client goes.
		ctx, cancel := context.WithCancel(t.Context())
		f := w.open(ctx, "SubscribeToTask", `{"id":"$task"}`)
		f.expect(`{"task":` + working("$task") + `}`)
		cancel()
		f.body.Close()

		other := *w
		other.names = map[string]string{}
		other.call("SendMessage", strings.TrimSuffix(saying("Hi"), "}")+async, `{"task":`+working("$task")+`}`)
		resp := w.do(w.request(t.Context(), `{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":`+saying("Hi")+`}`))
		data, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("too many tasks: %s", resp.Status)
		}
		w.compare(string(data), "! -32000 The agent is busy. Try again later.")

		f = w.open(t.Context(), "SubscribeToTask", `{"id":"$task"}`)
		f.expect(`{"task":` + working("$task") + `}`)
		g := other.open(t.Context(), "SubscribeToTask", `{"id":"$task"}`)
		g.expect(`{"task":` + working("$task") + `}`)
		release <- "Hello."
		release <- "Hello."
		rest := chunk("Hello.", "first") + chunk("", "last") + status("TASK_STATE_COMPLETED")
		f.expect(rest)
		f.end()
		g.expect(rest)
		g.end()

		// A client that waits and gives up.
		ctx, cancel = context.WithCancel(t.Context())
		done := make(chan error)
		go func() {
			_, err := direct{w.s}.RoundTrip(w.request(ctx, `{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":`+saying("Hi")+`}`))
			done <- err
		}()
		synctest.Wait()
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Error(err)
		}
		release <- "Hello."
	})
}

// Of messages that begin the same conversation at the same time, one gets a task.
func TestOneTaskAtATime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m, release := waiting()
		data := &store.Memory{}
		o := Options{Tasks: data, Chats: &chat.Store{Data: data}}
		servers := []*wire{serve(t, build[string](t, m), o), serve(t, build[string](t, m), o)}
		for round := range 50 {
			var begun, refused atomic.Int32
			var wg sync.WaitGroup
			for i := range 6 {
				wg.Go(func() {
					w := servers[i%2]
					resp := w.do(w.request(t.Context(), fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":{"message":{"role":"ROLE_USER","contextId":"c%d","parts":[{"text":"Hi"}],"messageId":"m"}%s`, round, async+"}")))
					body, _ := io.ReadAll(resp.Body)
					switch {
					case strings.Contains(string(body), string(Working)):
						begun.Add(1)
					case strings.Contains(string(body), "still working"):
						refused.Add(1)
					default:
						t.Errorf("%s", body)
					}
				})
			}
			wg.Wait()
			if begun.Load() != 1 || refused.Load() != 5 {
				t.Fatalf("%d tasks have begun, %d were refused", begun.Load(), refused.Load())
			}
			release <- "Hello."
			synctest.Wait()
		}
		page := servers[0].do(servers[0].request(t.Context(), `{"jsonrpc":"2.0","id":1,"method":"ListTasks","params":{"contextId":"c7"}}`))
		if body, _ := io.ReadAll(page.Body); !strings.Contains(string(body), `"totalSize":1`) {
			t.Errorf("refused messages have left tasks: %s", body)
		}
	})
}

func TestCancel(t *testing.T) {
	m, release := waiting()
	w := serve(t, build[string](t, m), Options{})
	f := w.open(t.Context(), "SendStreamingMessage", saying("Hi"))
	f.expect(started("Hi"))
	canceled := `{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_CANCELED","timestamp":"*"}}`
	w.call("CancelTask", `{"id":"$task"}`, canceled)
	f.expect(status("TASK_STATE_CANCELED"))
	f.end()
	w.call("CancelTask", `{"id":"$task"}`, "! -32002 The task has already ended")
	w.call("GetTask", `{"id":"$task"}`, canceled)

	// The next task continues the conversation.
	context := w.names["$context"]
	delete(w.names, "$task")
	f = w.open(t.Context(), "SendStreamingMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"Hi"}],"messageId":"msg-uuid"}}`)
	f.expect(started("Hi"))
	release <- "Hello."
	f.expect(chunk("Hello.", "first") + chunk("", "last") + status("TASK_STATE_COMPLETED"))
	if w.names["$context"] != context {
		t.Error("there is a new context")
	}

	// One that waits.
	w = serve(t, remover(t, whole(agenttest.Call("delete", `{"file":"a.txt"}`))), Options{})
	w.call("SendMessage", saying("Hi"), `{"task":{"id":"$task","contextId":"$context","history":"*","status":"*"}}`)
	f = w.open(t.Context(), "SubscribeToTask", `{"id":"$task"}`)
	f.expect(`{"task":{"id":"$task","contextId":"$context","history":"*","status":"*"}}`)
	f.end()
	w.call("CancelTask", `{"id":"$task"}`, canceled)
}

func TestFailures(t *testing.T) {
	failed := func(text string) string {
		return `{"task":{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_FAILED","timestamp":"*",
			"message":{"messageId":"*","role":"ROLE_AGENT","taskId":"$task","contextId":"$context","parts":[{"text":"` + text + `"}]}}}}`
	}
	w := serve(t, build[string](t, whole(agenttest.Fail(errors.New("the key 123 is wrong")))), Options{})
	w.call("SendMessage", saying("Hi"), failed("Something went wrong."))

	w = serve(t, build[string](t, whole(agenttest.Text("Hi."))), Options{Run: func(_ *http.Request, in *Request) ([]agent.Option, error) {
		switch in.Message.Parts[0].Text {
		case "limit":
			return []agent.Option{agent.Limit(agent.Limits{TotalTokens: 1})}, nil
		case "poor":
			return nil, ui.Refuse(http.StatusPaymentRequired, "You have no credit left.")
		}
		return nil, errors.New("broken")
	}})
	clear(w.names)
	w.call("SendMessage", saying("limit"), failed("This took more work than is allowed and was stopped."))
	w.call("SendMessage", saying("poor"), "! -32000 You have no credit left.")
	w.call("SendMessage", saying("other"), "! -32603 Something went wrong.")
}

func userOf(r *http.Request) (string, error) {
	user, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if !ok {
		return "", ui.Refuse(http.StatusUnauthorized, "Who are you?")
	}
	return user, nil
}

func TestList(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := whole(agenttest.Text("1"), agenttest.Text("2"), agenttest.Text("3"), agenttest.Text("4"), agenttest.Call("delete", `{"file":"a.txt"}`))
		w := serve(t, remover(t, m), Options{Owner: userOf}).as("alice")
		bob := w.as("bob/alice")
		bob.names = map[string]string{}
		send := func(w *wire, name, context string) {
			c := *w
			c.names = map[string]string{"$context": context}
			c.call("SendMessage", `{"message":{"role":"ROLE_USER","contextId":"`+context+`","parts":[{"text":"`+name+`"}],"messageId":"`+name+`"}}`, `{"task":"*"}`)
			time.Sleep(2 * time.Millisecond) // so that the order is known
		}
		send(w, "a", "x")
		send(w, "b", "x")
		send(bob, "c", "x")
		send(w, "d", "y")
		send(w, "e", "z")

		w.call("ListTasks", `{}`, `{"tasks":["*","*","*","*"],"nextPageToken":"","pageSize":50,"totalSize":4}`)
		bob.call("ListTasks", `{}`, `{"tasks":[{"id":"$c","contextId":"x","status":"*"}],"nextPageToken":"","pageSize":50,"totalSize":1}`)
		w.call("ListTasks", `{"contextId":"x"}`, `{"tasks":[{"id":"$b","contextId":"x","status":"*"},{"id":"$a","contextId":"x","status":"*"}],"nextPageToken":"","pageSize":50,"totalSize":2}`)
		w.call("ListTasks", `{"contextId":"c295ea44"}`, `{"tasks":[],"nextPageToken":"","pageSize":50,"totalSize":0}`)
		w.call("ListTasks", `{"status":"TASK_STATE_INPUT_REQUIRED"}`, `{"tasks":[{"id":"$e","contextId":"z","status":{"state":"TASK_STATE_INPUT_REQUIRED","timestamp":"$time","message":"*"}}],"nextPageToken":"","pageSize":50,"totalSize":1}`)
		w.call("ListTasks", `{"statusTimestampAfter":"$time"}`, `{"tasks":[{"id":"$e","contextId":"z","status":"*"}],"nextPageToken":"","pageSize":50,"totalSize":1}`)
		w.call("ListTasks", `{"contextId":"y","includeArtifacts":true,"historyLength":3}`, `{"tasks":[{"id":"$d","contextId":"y","status":"*","artifacts":[{"artifactId":"output","parts":[{"text":"4"}]}],
		"history":[{"messageId":"d","role":"ROLE_USER","contextId":"y","taskId":"$d","parts":[{"text":"d"}]}]}],"nextPageToken":"","pageSize":50,"totalSize":1}`)
		w.call("ListTasks", `{"pageSize":3}`, `{"tasks":[{"id":"$e","contextId":"z","status":"*"},{"id":"$d","contextId":"y","status":"*"},{"id":"$b","contextId":"x","status":"*"}],"nextPageToken":"$next","pageSize":3,"totalSize":4}`)
		w.call("ListTasks", `{"pageSize":3,"pageToken":"$next"}`, `{"tasks":[{"id":"$a","contextId":"x","status":"*"}],"nextPageToken":"","pageSize":3,"totalSize":4}`)
		end := base64.RawURLEncoding.EncodeToString([]byte(`{"t":"1999-01-01T00:00:00Z","id":""}`))
		w.call("ListTasks", `{"pageToken":"`+end+`"}`, `{"tasks":[],"nextPageToken":"","pageSize":50,"totalSize":4}`)

		w.call("ListTasks", `{"pageSize":150}`, "! -32602 Invalid parameters: pageSize: Must be between 1 and 100, got 150")
		w.call("ListTasks", `{"pageSize":0}`, "! -32602 Invalid parameters: pageSize: Must be between 1 and 100, got 0")
		w.call("ListTasks", `{"historyLength":-5}`, "! -32602 Invalid parameters: historyLength: Must not be negative, got -5")
		w.call("ListTasks", `{"status":"TASK_STATE_RUNNING"}`, `! -32602 Invalid parameters: status: Unknown state \"TASK_STATE_RUNNING\"`)
		w.call("ListTasks", `{"pageToken":"?"}`, "! -32602 Invalid parameters: pageToken: Not a token of this server")
		w.call("ListTasks", `{"tenant":"x"}`, "! -32602 Invalid parameters: tenant: This agent has no tenants")

		// Nobody gets to know about the tasks of others.
		for method, params := range map[string]string{
			"GetTask": `{"id":"$e"}`, "CancelTask": `{"id":"$e"}`, "SubscribeToTask": `{"id":"$e"}`,
			"SendMessage": reply("$e", `{"text":"approve"}`), "SendStreamingMessage": reply("$e", `{"text":"approve"}`),
		} {
			c := w.as("bob/alice")
			c.call(method, params, "! -32001 Task not found")
			c.call(method, strings.Replace(params, `"$e"`, `"../alice/`+w.names["$e"]+`"`, 1), "! -32001 Task not found")
		}

		w = serve(t, build[string](t, agenttest.Func(agenttest.Text("Hi."))), Options{})
		w.call("SendMessage", saying("Hi"), `{"task":`+done("Hi", "Hi.")+`}`)
		w.call("ListTasks", `{}`, "! -32004 Without users, only the tasks of a context can be listed; set contextId")
		w.call("ListTasks", `{"contextId":"$context"}`, `{"tasks":[{"id":"$task","contextId":"$context","status":"*"}],"nextPageToken":"","pageSize":50,"totalSize":1}`)
	})
}
