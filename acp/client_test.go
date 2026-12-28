package acp

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/workspace"
)

// dial connects a to an agent whose messages are written by hand.
func dial(t *testing.T, a *Agent) *wire {
	t.Helper()
	here, there := net.Pipe()
	w := newWire(t, here)
	w.done <- nil
	a.Connect = func(context.Context) (io.ReadWriteCloser, error) { return there, nil }
	t.Cleanup(func() { a.Close() })
	return w
}

// open answers the first requests, and returns the thread.
func (w *wire) open(a *Agent, o ThreadOptions, capabilities, state string) *Thread {
	w.t.Helper()
	threads := make(chan *Thread, 1)
	go func() {
		t, err := a.Open(w.t.Context(), o)
		if err != nil {
			w.t.Error(err)
		}
		threads <- t
	}()
	w.expect(`1 initialize "*"`)
	w.send(`1 = {"protocolVersion":1,"agentCapabilities":` + capabilities + `}`)
	w.expect(`2 session/new "*"`)
	w.names["$session"] = "s1"
	w.send(`2 = {"sessionId":"s1"` + state + `}`)
	return <-threads
}

// show writes updates as text.
func (u *Update) show() string {
	switch {
	case u.Call != nil:
		c := u.Call
		s := fmt.Sprintf("call %s %q %s %s", c.ID, c.Title, c.Kind, c.Status)
		for _, x := range c.Content {
			switch {
			case x.Diff != nil:
				s += fmt.Sprintf(" diff %s %q %q %v", x.Diff.Path, x.Diff.Old, x.Diff.New, x.Diff.Created)
			case x.Terminal != "":
				s += " terminal " + x.Terminal
			case x.File != nil:
				s += " file " + x.File.MediaType
			default:
				s += fmt.Sprintf(" %q", x.Text)
			}
		}
		for _, l := range c.Locations {
			s += fmt.Sprintf(" at %s:%d", l.Path, l.Line)
		}
		if c.Input != nil || c.Output != nil {
			s += fmt.Sprintf(" %s -> %s", string(c.Input), string(c.Output))
		}
		return s
	case u.Thought != "":
		return "think " + u.Thought
	case u.Plan != nil:
		return "plan " + strings.ReplaceAll(u.Plan.String(), "\n", "; ")
	case u.Usage != nil:
		return fmt.Sprint("usage ", *u.Usage)
	case u.File != nil:
		return "file " + u.File.MediaType + u.File.URL
	case u.Stop != "":
		return "stop " + u.Stop
	}
	return "say " + u.Text
}

type streamed struct {
	updates []string
	err     error
}

// stream runs a turn in the background.
func stream(ctx context.Context, t *Thread, prompt string, more ...llm.Content) chan streamed {
	out := make(chan streamed, 1)
	go func() {
		var s streamed
		for u, err := range t.Stream(ctx, prompt, more...) {
			if err != nil {
				s.err = err
				break
			}
			s.updates = append(s.updates, u.show())
		}
		out <- s
	}()
	return out
}

func check(t *testing.T, got, want []string) {
	t.Helper()
	for i := range max(len(got), len(want)) {
		if i >= len(got) || i >= len(want) || got[i] != want[i] {
			t.Errorf("update %d differs:\n got %s\nwant %s", i, strings.Join(got, "\n     "), strings.Join(want, "\n     "))
			return
		}
	}
}

// The messages are those of the examples in the specification.
func TestClient(t *testing.T) {
	a := &Agent{Name: "test", Version: "2", Workspace: &workspace.Memory{}, Permit: func(_ context.Context, p *Permission) (string, error) {
		if p.Call.Title != "Analyzing Python code" || p.Call.Kind != Other || len(p.Options) != 2 {
			return "", fmt.Errorf("permission for %+v", p)
		}
		return p.Allow(), nil
	}}
	w := dial(t, a)
	threads := make(chan *Thread, 1)
	go func() {
		thread, err := a.Open(t.Context(), ThreadOptions{
			Dir: "/home/user/project", Dirs: []string{"/lib"}, Instructions: "Be brief.", Settings: map[string]string{"model": "model-2", "mode": "code"},
			Servers: []MCPServer{{Name: "files", Command: "/bin/files", Env: map[string]string{"A": "1"}}, {Name: "web", URL: "https://example.com/mcp", Header: map[string]string{"K": "v"}}, {Name: "old", URL: "https://example.com/sse", SSE: true}},
		})
		if err != nil {
			t.Error(err)
		}
		threads <- thread
	}()
	w.expect(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1,"clientCapabilities":{"fs":{"readTextFile":true,"writeTextFile":true}},"clientInfo":{"name":"test","version":"2"}}}`)
	w.send(`{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true,"promptCapabilities":{"image":true,"audio":true,"embeddedContext":true},"mcpCapabilities":{"http":true,"sse":true},"sessionCapabilities":{"additionalDirectories":{},"systemPrompt":{},"close":{}}},"agentInfo":{"name":"my-agent","title":"My Agent","version":"1.0.0"},"authMethods":[]}}`)
	w.expect(`{"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":"/home/user/project","additionalDirectories":["/lib"],"systemPrompt":{"mode":"append","content":[{"type":"text","text":"Be brief."}]},"mcpServers":[` +
		`{"name":"files","command":"/bin/files","args":[],"env":[{"name":"A","value":"1"}]},{"type":"http","name":"web","url":"https://example.com/mcp","headers":[{"name":"K","value":"v"}]},{"type":"sse","name":"old","url":"https://example.com/sse","headers":[]}]}}`)
	const mode = `{"id":"mode","name":"Session Mode","description":"Controls how the agent requests permission","category":"mode","type":"select","currentValue":"ask","options":[{"value":"ask","name":"Ask"},{"value":"code","name":"Code"}]}`
	w.send(`{"jsonrpc":"2.0","id":2,"result":{"sessionId":"sess_abc123def456","configOptions":[` + mode + `,{"id":"model","name":"Model","category":"model","type":"select","currentValue":"model-1","options":[{"group":"g","name":"G","options":[{"value":"model-1","name":"Model 1"}]}]}]}}`)
	w.expect(`{"jsonrpc":"2.0","id":3,"method":"session/set_config_option","params":{"sessionId":"sess_abc123def456","configId":"mode","value":"code"}}`)
	w.send(`{"jsonrpc":"2.0","id":3,"result":{"configOptions":[` + mode + `,{"id":"model","name":"Model","category":"model","type":"select","currentValue":"model-1","options":[{"group":"g","name":"G","options":[{"value":"model-1","name":"Model 1"},{"value":"model-2","name":"Model 2"}]}]}]}}`)
	w.expect(`{"jsonrpc":"2.0","id":4,"method":"session/set_config_option","params":{"sessionId":"sess_abc123def456","configId":"model","value":"model-2"}}`)
	w.send(`{"jsonrpc":"2.0","id":4,"result":{"configOptions":[]}}`)
	thread := <-threads
	if thread.ID != "sess_abc123def456" {
		t.Errorf("the ID is %s", thread.ID)
	}

	out := stream(t.Context(), thread, "Can you analyze this?", &llm.File{Name: "/home/user/project/main.py", MediaType: "text/x-python", Data: []byte("x")}, &llm.File{MediaType: "image/png", Data: []byte("x")})
	w.expect(`{"jsonrpc":"2.0","id":5,"method":"session/prompt","params":{"sessionId":"sess_abc123def456","prompt":[{"type":"text","text":"Can you analyze this?"},{"type":"resource","resource":{"uri":"file:///home/user/project/main.py","mimeType":"text/x-python","text":"x"}},{"type":"image","mimeType":"image/png","data":"eA=="}]}}`)
	w.names["$session"] = "sess_abc123def456"
	w.send(`
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess_abc123def456","update":{"sessionUpdate":"plan","entries":[{"content":"Check for syntax errors","priority":"high","status":"pending"},{"content":"Identify potential type issues","priority":"medium","status":"in_progress"}]}}}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess_abc123def456","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"I'll analyze your code."}}}}
		update {"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"Hm."}}
		update {"sessionUpdate":"agent_message_chunk","content":{"type":"image","mimeType":"image/png","data":"eA=="}}
		update {"sessionUpdate":"agent_message_chunk","content":{"type":"resource_link","uri":"https://example.com/x","name":"x"}}
		update {"sessionUpdate":"agent_message_chunk","content":{"type":"image","mimeType":"image/png","data":"?"}}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess_abc123def456","update":{"sessionUpdate":"tool_call","toolCallId":"call_001","title":"Analyzing Python code","kind":"other","status":"pending","rawInput":{"a":1}}}}
		{"jsonrpc":"2.0","id":5,"method":"session/request_permission","params":{"sessionId":"sess_abc123def456","toolCall":{"toolCallId":"call_001"},"options":[{"optionId":"allow-once","name":"Allow once","kind":"allow_once"},{"optionId":"reject-once","name":"Reject","kind":"reject_once"}]}}`)
	w.expect(`{"jsonrpc":"2.0","id":5,"result":{"outcome":{"outcome":"selected","optionId":"allow-once"}}}`)
	w.send(`
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess_abc123def456","update":{"sessionUpdate":"tool_call_update","toolCallId":"call_001","status":"in_progress","title":null,"content":null,"locations":[{"path":"/home/user/project/src/main.py","line":42}]}}}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_001","status":"completed","rawOutput":"ok","content":[{"type":"content","content":{"type":"text","text":"Analysis complete"}},{"type":"diff","path":"/home/user/project/src/config.json","oldText":"{\n  \"debug\": false\n}","newText":"{\n  \"debug\": true\n}"},{"type":"diff","path":"/new","oldText":null,"newText":"x"},{"type":"terminal","terminalId":"term_xyz789"},{"type":"content","content":{"type":"image","mimeType":"image/png","data":"eA=="}},{"type":"other"}]}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_001","content":[],"rawInput":null}
		update {"sessionUpdate":"tool_call_update"}
		update {"sessionUpdate":"plan_update","plan":{"type":"items","planId":"p","entries":[{"content":"Done","status":"completed"}]}}
		update {"sessionUpdate":"plan_update","plan":{"type":"markdown","planId":"p","content":"x"}}
		update {"sessionUpdate":"usage_update","used":53000,"size":200000,"cost":{"amount":0.045,"currency":"USD"}}
		update {"sessionUpdate":"something_new","x":1}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"other","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"not for us"}}}}
		{"jsonrpc":"2.0","method":"other/thing","params":{}}
		{"jsonrpc":"2.0","id":5,"result":{"stopReason":"end_turn"}}`)
	got := <-out
	if got.err != nil {
		t.Error(got.err)
	}
	at := ` at /home/user/project/src/main.py:42 {"a":1} -> `
	check(t, got.updates, []string{
		"plan 1. [ ] Check for syntax errors; 2. [>] Identify potential type issues", "say I'll analyze your code.", "think Hm.", "file image/png", "file https://example.com/x",
		`call call_001 "Analyzing Python code" other pending {"a":1} -> `,
		`call call_001 "Analyzing Python code" other in_progress` + at,
		`call call_001 "Analyzing Python code" other completed "Analysis complete" diff /home/user/project/src/config.json "{\n  \"debug\": false\n}" "{\n  \"debug\": true\n}" false diff /new "" "x" true terminal term_xyz789 file image/png` + at + `"ok"`,
		`call call_001 "Analyzing Python code" other completed` + at + `"ok"`,
		"plan 1. [x] Done", "usage {53000 200000 0.045 USD}", "stop end_turn",
	})

	go thread.Close()
	w.expect(`{"jsonrpc":"2.0","id":6,"method":"session/close","params":{"sessionId":"sess_abc123def456"}}`)
	w.send(`{"jsonrpc":"2.0","id":6,"result":{}}`)
}

func TestClientRefuses(t *testing.T) {
	a := &Agent{}
	w := dial(t, a)
	thread := w.open(a, ThreadOptions{Dir: "/work"}, `{}`, ``)
	for want, o := range map[string]ThreadOptions{
		"absolute path":       {Dir: "work"},
		"continue threads":    {Dir: "/work", ID: "x"},
		"several directories": {Dir: "/work", Dirs: []string{"/lib"}},
		"instructions":        {Dir: "/work", Instructions: "x"},
		"transport http":      {Dir: "/work", Servers: []MCPServer{{Name: "x", URL: "https://example.com"}}},
		"transport sse":       {Dir: "/work", Servers: []MCPServer{{Name: "x", URL: "https://example.com", SSE: true}}},
	} {
		if _, err := a.Open(t.Context(), o); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", want, err)
		}
	}
	for want, c := range map[string][]llm.Content{
		"image":   {&llm.File{MediaType: "image/png", Name: "image", Data: []byte("x")}},
		"audio":   {&llm.File{MediaType: "audio/wav", Name: "audio", Data: []byte("x")}},
		"text":    {&llm.File{MediaType: "text/plain", Name: "text", Data: []byte("x")}},
		"neither": {&llm.File{MediaType: "text/plain", ID: "file-1"}},
	} {
		if _, err := thread.Run(t.Context(), "Hi", c...); !errors.Is(err, llm.ErrUnsupported) || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", want, err)
		}
	}
	if _, err := thread.Run(t.Context(), ""); err == nil {
		t.Error("an empty prompt")
	}
	ctx, cancel := context.WithCancelCause(t.Context())
	cancel(errors.New("no time"))
	if _, err := thread.Run(ctx, "Hi"); err == nil || !strings.Contains(err.Error(), "no time") {
		t.Errorf("a context that is done: %v", err)
	}
	if err := thread.Close(); err != nil { // the agent does not need to know
		t.Error(err)
	}
	if err := thread.Close(); err != nil {
		t.Error(err)
	}
	if _, err := thread.Run(t.Context(), "Hi"); err == nil || !strings.Contains(err.Error(), "closed") {
		t.Errorf("a closed thread: %v", err)
	}
}

func TestClientSettings(t *testing.T) {
	const options = `,"configOptions":[{"id":"model","name":"M","type":"select","currentValue":"a","options":[{"value":"a","name":"A"},{"value":"b","name":"B"}]}]`
	const modes = `,"modes":{"currentModeId":"ask","availableModes":[{"id":"ask","name":"Ask"},{"id":"code","name":"Code"}]}`
	for _, test := range []struct {
		state, setting, value string
		call, answer          string
		want                  string
	}{
		{options, "model", "c", "", "", `no value "c"; there are: a, b`},
		{options, "mode", "c", "", "", `no setting "mode"; there are: model`},
		{"", "mode", "c", "", "", `no setting "mode"; there are: none`},
		{options, "model", "b", `3 session/set_config_option {"sessionId":"s1","configId":"model","value":"b"}`, `3 ! -32603 Sold out`, `the setting "model": Sold out`},
		{modes, "mode", "code", `3 session/set_mode {"sessionId":"s1","modeId":"code"}`, `3 = {}`, ``},
		{modes, "mode", "x", `3 session/set_mode {"sessionId":"s1","modeId":"x"}`, `3 ! -32602 No`, `there are: ask, code`},
	} {
		a := &Agent{}
		w := dial(t, a)
		done := make(chan error, 1)
		go func() {
			_, err := a.Open(t.Context(), ThreadOptions{Dir: "/work", Settings: map[string]string{test.setting: test.value}})
			done <- err
		}()
		w.expect(`1 initialize "*"`)
		w.send(`1 = {"protocolVersion":1}`)
		w.expect(`2 session/new "*"`)
		w.send(`2 = {"sessionId":"s1"` + test.state + `}`)
		if test.call != "" {
			w.expect(test.call)
			w.send(test.answer)
		}
		if err := <-done; test.want == "" && err != nil || test.want != "" && (err == nil || !strings.Contains(err.Error(), test.want)) {
			t.Errorf("got %v, want %s", err, test.want)
		}
	}
}

func TestClientLogin(t *testing.T) {
	const methods = `1 = {"protocolVersion":1,"agentCapabilities":{"loadSession":true,"sessionCapabilities":{"resume":{}}},"authMethods":[{"id":"browser","name":"Browser"}]}`
	for _, test := range []struct{ login, answer, want string }{
		{"", "", `login required; the agent offers: "browser" (Browser)`},
		{"browser", `3 ! -32603 No`, "logging in: No"},
		{"browser", `3 = {}`, ""},
	} {
		a := &Agent{Login: test.login}
		w := dial(t, a)
		done := make(chan error, 1)
		go func() {
			_, err := a.Open(t.Context(), ThreadOptions{Dir: "/work", ID: "old"})
			done <- err
		}()
		w.expect(`1 initialize "*"`)
		w.send(methods)
		w.expect(`2 session/resume {"sessionId":"old","cwd":"/work","mcpServers":[]}`)
		w.send(`2 ! -32000 Authentication required`)
		if test.answer != "" {
			w.expect(`3 authenticate {"methodId":"browser"}`)
			w.send(test.answer)
		}
		if test.want == "" {
			w.expect(`4 session/resume {"sessionId":"old","cwd":"/work","mcpServers":[]}`)
			w.send(`4 = {}`)
		}
		if err := <-done; test.want == "" && err != nil || test.want != "" && (err == nil || !strings.Contains(err.Error(), test.want)) {
			t.Errorf("got %v, want %s", err, test.want)
		}
		if test.want != "" {
			continue
		}
		if _, err := a.Open(t.Context(), ThreadOptions{Dir: "/work", ID: "old"}); err == nil {
			t.Error("the same thread twice")
		}
	}
}

const askPermission = `9 session/request_permission {"sessionId":"s1","toolCall":{"toolCallId":"c","title":"Delete everything"},"options":[{"optionId":"a","name":"Allow","kind":"allow_always"},{"optionId":"r","name":"Reject","kind":"reject_once"}]}`

func TestClientPermissions(t *testing.T) {
	for name, test := range map[string]struct {
		permit       func(context.Context, *Permission) (string, error)
		options      string
		answer, want string
	}{
		"nobody": {nil, "", `9 = {"outcome":{"outcome":"selected","optionId":"r"}}`, ""},
		"reject": {func(context.Context, *Permission) (string, error) { return "", nil }, "", `9 = {"outcome":{"outcome":"selected","optionId":"r"}}`, ""},
		"once": {func(_ context.Context, p *Permission) (string, error) { return p.Allow(), nil }, "",
			`9 = {"outcome":{"outcome":"selected","optionId":"r"}}`, ""}, // since it can only be allowed forever
		"always": {func(_ context.Context, p *Permission) (string, error) { return p.Options[0].ID, nil }, "", `9 = {"outcome":{"outcome":"selected","optionId":"a"}}`, ""},
		"error":  {func(context.Context, *Permission) (string, error) { return "", errors.New("nobody is there") }, "", `9 = {"outcome":{"outcome":"cancelled"}}`, "nobody is there"},
		"no no":  {nil, `9 session/request_permission {"sessionId":"s1","toolCall":{"toolCallId":"c"},"options":[]}`, `9 = {"outcome":{"outcome":"cancelled"}}`, "take no for an answer"},
	} {
		t.Run(name, func(t *testing.T) {
			a := &Agent{Permit: test.permit}
			w := dial(t, a)
			thread := w.open(a, ThreadOptions{Dir: "/work"}, `{}`, ``)
			w.send(askPermission) // without a turn
			w.expect(`9 = {"outcome":{"outcome":"cancelled"}}`)
			out := stream(t.Context(), thread, "Hi")
			w.expect(`3 session/prompt "*"`)
			w.send(cmp.Or(test.options, askPermission))
			if test.want == "" {
				w.expect(test.answer)
			} else { // both are sent at the same time
				for range 2 {
					if got := w.skip(); !strings.Contains(got, `"cancelled"`) && !strings.Contains(got, `"session/cancel"`) {
						t.Error(got)
					}
				}
			}
			w.send(`3 = {"stopReason":"end_turn"}`)
			got := <-out
			if test.want == "" && got.err != nil || test.want != "" && (got.err == nil || !strings.Contains(got.err.Error(), test.want)) {
				t.Errorf("the turn ended with %v", got.err)
			}
		})
	}
}

func TestClientCancels(t *testing.T) {
	asked := make(chan bool)
	a := &Agent{Permit: func(ctx context.Context, _ *Permission) (string, error) {
		asked <- true
		<-ctx.Done()
		return "a", nil
	}}
	w := dial(t, a)
	thread := w.open(a, ThreadOptions{Dir: "/work"}, `{}`, ``)
	ctx, cancel := context.WithCancel(t.Context())
	out := stream(ctx, thread, "Hi")
	w.expect(`3 session/prompt "*"`)
	if _, err := thread.Run(t.Context(), "Hi"); err == nil || !strings.Contains(err.Error(), "busy") {
		t.Errorf("a second turn: %v", err)
	}
	if err := thread.Close(); err == nil {
		t.Error("the thread was closed during a turn")
	}
	w.send(askPermission)
	<-asked
	cancel()
	for range 2 { // the notification, and the answer that nobody can give any more
		if got := w.skip(); !strings.Contains(got, `"outcome":"cancelled"`) && !strings.Contains(got, `"session/cancel"`) {
			t.Error(got)
		}
	}
	w.send(`3 = {"stopReason":"cancelled"}`)
	if got := <-out; !errors.Is(got.err, context.Canceled) {
		t.Errorf("the turn ended with %v", got.err)
	}
	// The thread goes on. The agent itself can take back a question.
	out = stream(t.Context(), thread, "Hi")
	w.expect(`4 session/prompt "*"`)
	w.send(askPermission)
	<-asked
	w.send(`{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":9}}`)
	w.expect(`9 = {"outcome":{"outcome":"cancelled"}}`)
	w.send(`4 = {"stopReason":"cancelled"}`)
	if got := <-out; got.err != nil || fmt.Sprint(got.updates) != "[stop cancelled]" {
		t.Errorf("the turn ended with %v", got)
	}
}

func TestLeavingTheLoop(t *testing.T) {
	a := &Agent{}
	w := dial(t, a)
	thread := w.open(a, ThreadOptions{Dir: "/work"}, `{}`, ``)
	done := make(chan bool)
	go func() {
		for range thread.Stream(t.Context(), "Hi") {
			break
		}
		done <- true
	}()
	w.expect(`3 session/prompt "*"`)
	w.names["$session"] = "s1"
	w.send(text("Hello."))
	w.expect(`{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"s1"}}`)
	w.send(`3 = {"stopReason":"cancelled"}`)
	<-done
}

func TestAgentThatDoesNotStop(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := &Agent{}
		w := dial(t, a)
		thread := w.open(a, ThreadOptions{Dir: "/work"}, `{}`, ``)
		ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
		defer cancel()
		out := stream(ctx, thread, "Hi")
		w.expect(`3 session/prompt "*"
			{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"s1"}}
			{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":3}}`)
		if got := <-out; !errors.Is(got.err, context.DeadlineExceeded) {
			t.Errorf("the turn ended with %v", got.err)
		}
		if _, err := thread.Run(t.Context(), "Hi"); err == nil || !strings.Contains(err.Error(), "did not stop") {
			t.Errorf("the thread goes on: %v", err)
		}
		a.Close()
	})
}

func TestAgentThatSendsTooMuch(t *testing.T) {
	long := strings.Repeat("x", 600)
	for name, update := range map[string]string{
		"queue": `{"sessionUpdate":"plan","entries":[{"content":"` + long + `","status":"pending"}]}`,
		"calls": `{"sessionUpdate":"tool_call","toolCallId":"%d","title":"` + long + `","content":[{"type":"diff","path":"/a","oldText":"` + long[:200] + `","newText":""},{"type":"content","content":{"type":"text","text":"x"}}]}`,
		"text":  `{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"` + long + `"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			a := &Agent{MaxBytes: 2000}
			w := dial(t, a)
			thread := w.open(a, ThreadOptions{Dir: "/work"}, `{}`, ``)
			done := make(chan error, 1)
			go func() {
				_, err := thread.run(t.Context(), "Hi", nil, func(*Update) {
					if name == "queue" {
						time.Sleep(10 * time.Millisecond)
					}
				})
				done <- err
			}()
			w.expect(`3 session/prompt "*"`)
			go func() {
				for i := range 50 {
					line := strings.ReplaceAll(expand("update "+update), "$session", "s1")
					if _, err := io.WriteString(w.conn, strings.ReplaceAll(line, "%d", fmt.Sprint(i))+"\n"); err != nil {
						return
					}
				}
			}()
			w.expect(`{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"s1"}}`)
			w.send(`3 = {"stopReason":"cancelled"}`)
			if err := <-done; err == nil || !strings.Contains(err.Error(), "more than can be kept") && !strings.Contains(err.Error(), "says too much") {
				t.Errorf("the turn ended with %v", err)
			}
		})
	}
}

func TestOtherVersion(t *testing.T) {
	a := &Agent{}
	w := dial(t, a)
	done := make(chan error, 1)
	go func() {
		_, err := a.Open(t.Context(), ThreadOptions{Dir: "/work"})
		done <- err
	}()
	w.expect(`1 initialize "*"`)
	w.send(`1 = {"protocolVersion":2}`)
	if err := <-done; !errors.Is(err, llm.ErrUnsupported) {
		t.Errorf("version 2: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	b := &Agent{Connect: func(ctx context.Context) (io.ReadWriteCloser, error) { <-ctx.Done(); return nil, ctx.Err() }}
	if _, err := b.Open(ctx, ThreadOptions{Dir: "/work"}); !errors.Is(err, context.Canceled) {
		t.Errorf("a context that is done: %v", err)
	}
	b.Close()
}

// What an agent asks of the program that uses it, with the examples of the
// specification.
func TestHost(t *testing.T) {
	ws := &workspace.Memory{Exec: func(ctx context.Context, c *workspace.Command) (int, error) {
		switch c.Args[0] {
		case "npm":
			fmt.Fprintf(c.Stdout, "%s in %s with %v", strings.Join(c.Args, " "), c.Dir, c.Env)
			return 1, nil
		case "yes":
			for range 100 {
				io.WriteString(c.Stdout, "ä\n")
			}
			return 0, nil
		case "broken":
			return -1, errors.New("no memory")
		case "sleep":
			<-ctx.Done()
			return -1, ctx.Err()
		}
		return 0, nil
	}}
	for name, text := range map[string]string{"main.py": "1\n2\n3\n4", "binary": "\xff"} {
		if err := ws.WriteFile(t.Context(), name, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	a := &Agent{Workspace: ws}
	w := dial(t, a)
	thread := w.open(a, ThreadOptions{}, `{}`, ``)
	if info, _ := ws.Info(t.Context()); len(info.Shell) == 0 {
		t.Fatal("the workspace has no commands")
	}
	notFound := func(what string) string { return `9 ! -32002 ` + what }
	for _, test := range [][2]string{
		{`9 fs/read_text_file {"sessionId":"s1","path":"/workspace/main.py","line":2,"limit":2}`, `9 = {"content":"2\n3\n"}`},
		{`9 fs/read_text_file {"sessionId":"s1","path":"/workspace/main.py","line":3}`, `9 = {"content":"3\n4"}`},
		{`9 fs/read_text_file {"sessionId":"s1","path":"/workspace/main.py","limit":9}`, `9 = {"content":"1\n2\n3\n4"}`},
		{`9 fs/read_text_file {"sessionId":"s1","path":"/workspace/main.py","line":1000000000000,"limit":-1}`, `9 = {"content":""}`},
		{`9 fs/read_text_file {"sessionId":"s1","path":"/workspace/none"}`, notFound(`There is no file /workspace/none`)},
		{`9 fs/read_text_file {"sessionId":"s1","path":"/etc/passwd"}`, `9 ! -32602 /etc/passwd cannot be accessed`},
		{`9 fs/read_text_file {"sessionId":"s1","path":"/workspace/binary"}`, `9 ! -32602 /workspace/binary is not a text`},
		{`9 fs/read_text_file {"sessionId":"s2","path":"/workspace/main.py"}`, `{"jsonrpc":"2.0","id":9,"error":{"code":-32002,"message":"Resource not found","data":{"sessionId":"s2"}}}`},
		{`9 fs/write_text_file {"sessionId":"s1","path":"/workspace/config.json","content":"{}"}`, `9 = {}`},
		{`9 fs/write_text_file {"sessionId":"s1","path":"/etc/passwd","content":"{}"}`, `9 ! -32602 /etc/passwd cannot be accessed`},
		{`9 fs/write_text_file {"sessionId":"s1","path":"/workspace","content":"{}"}`, `{"jsonrpc":"2.0","id":9,"error":{"code":-32603,"message":"*"}}`},
		{`9 terminal/create {"sessionId":"s1","command":"npm","args":["test","--coverage"],"env":[{"name":"NODE_ENV","value":"test"}],"cwd":"/workspace","outputByteLimit":1048576}`, `9 = {"terminalId":"terminal-1"}`},
		{`9 terminal/wait_for_exit {"sessionId":"s1","terminalId":"terminal-1"}`, `{"jsonrpc":"2.0","id":9,"result":{"exitCode":1,"signal":null}}`},
		{`9 terminal/output {"sessionId":"s1","terminalId":"terminal-1"}`, `{"jsonrpc":"2.0","id":9,"result":{"output":"npm test --coverage in /workspace with map[NODE_ENV:test]","truncated":false,"exitStatus":{"exitCode":1,"signal":null}}}`},
		{`9 terminal/release {"sessionId":"s1","terminalId":"terminal-1"}`, `9 = {}`},
		{`9 terminal/output {"sessionId":"s1","terminalId":"terminal-1"}`, notFound(`There is no terminal terminal-1`)},
		{`9 terminal/create {"sessionId":"s1","command":"yes","args":["ä"],"outputByteLimit":7}`, `9 = {"terminalId":"terminal-2"}`},
		{`9 terminal/wait_for_exit {"sessionId":"s1","terminalId":"terminal-2"}`, `9 = {"exitCode":0,"signal":null}`},
		{`9 terminal/output {"sessionId":"s1","terminalId":"terminal-2"}`, `9 = {"output":"\nä\nä\n","truncated":true,"exitStatus":{"exitCode":0,"signal":null}}`},
		{`9 terminal/create {"sessionId":"s1","command":"broken","args":["x"]}`, `9 = {"terminalId":"terminal-3"}`},
		{`9 terminal/wait_for_exit {"sessionId":"s1","terminalId":"terminal-3"}`, `9 = {"exitCode":126,"signal":null}`},
		{`9 terminal/output {"sessionId":"s1","terminalId":"terminal-3"}`, `9 = {"output":"no memory","truncated":false,"exitStatus":{"exitCode":126,"signal":null}}`},
		{`9 terminal/create {"sessionId":"s1","command":"sleep","args":["60"]}`, `9 = {"terminalId":"terminal-4"}`},
		{`9 terminal/output {"sessionId":"s1","terminalId":"terminal-4"}`, `9 = {"output":"","truncated":false}`},
		{`9 terminal/kill {"sessionId":"s1","terminalId":"terminal-4"}`, `9 = {}`},
		{`9 terminal/wait_for_exit {"sessionId":"s1","terminalId":"terminal-4"}`, `9 = {"exitCode":null,"signal":"SIGKILL"}`},
		{`9 terminal/create {"sessionId":"s1","command":""}`, `9 ! -32602 There is no command`},
		{`9 terminal/attach {"sessionId":"s1"}`, `9 ! -32601 Method not found: terminal/attach`},
		{`9 fs/read_text_file {"sessionId":4}`, `{"jsonrpc":"2.0","id":9,"error":{"code":-32602,"message":"*"}}`},
	} {
		w.send(test[0])
		w.expect(test[1])
	}
	for i := range maxTerminals - 3 {
		w.send(`9 terminal/create {"sessionId":"s1","command":"sleep","args":["60"]}`)
		w.expect(fmt.Sprintf(`9 = {"terminalId":"terminal-%d"}`, i+5))
	}
	w.send(`9 terminal/create {"sessionId":"s1","command":"sleep 60"}`)
	w.expect(`9 ! -32603 There are too many terminals; release those that are not needed`)
	// The agent stops waiting.
	w.send(`9 terminal/wait_for_exit {"sessionId":"s1","terminalId":"terminal-5"}
		{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":9}}`)
	w.expect(`9 ! -32800 Request cancelled`)
	if err := thread.Close(); err != nil {
		t.Error(err)
	}
	w.send(`9 terminal/create {"sessionId":"s1","command":"sleep 60"}`)
	w.expect(`{"jsonrpc":"2.0","id":9,"error":{"code":-32002,"message":"Resource not found","data":{"sessionId":"s1"}}}`)
}

func TestHostWithoutWorkspace(t *testing.T) {
	a := &Agent{}
	w := dial(t, a)
	w.open(a, ThreadOptions{Dir: "/work"}, `{}`, ``)
	w.send(`9 fs/read_text_file {"sessionId":"s1","path":"/etc/passwd"}`)
	w.expect(`9 ! -32601 Method not found: fs/read_text_file`)
}

func TestShellLine(t *testing.T) {
	var got []string
	ws := &workspace.Memory{Exec: func(_ context.Context, c *workspace.Command) (int, error) { got = c.Args; return 0, nil }}
	a := &Agent{Workspace: ws}
	w := dial(t, a)
	w.open(a, ThreadOptions{}, `{}`, ``)
	w.send(`9 terminal/create {"sessionId":"s1","command":"npm test | tail"}`)
	w.expect(`9 = {"terminalId":"terminal-1"}`)
	w.send(`9 terminal/wait_for_exit {"sessionId":"s1","terminalId":"terminal-1"}`)
	w.expect(`9 = "*"`)
	info, _ := ws.Info(t.Context())
	if want := append(info.Shell, "npm test | tail"); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("ran %q, want %q", got, want)
	}
}
