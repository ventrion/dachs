package acp

import (
	"context"
	"errors"
	"fmt"
	"net"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/kit/plan"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

type file struct {
	Path string `json:"path"`
}

// reader is a tool that reads files.
func reader(opts ...tool.Option) agent.Option {
	return agent.Tools(tool.New("read_file", "Reads a file.", func(_ context.Context, in file) (string, error) {
		if in.Path == "none" {
			return "", llm.Failf("There is no such file.")
		}
		return "contents of " + in.Path, nil
	}, append([]tool.Option{tool.OfKind(tool.Reads)}, opts...)...))
}

// The messages are those of the examples in the specification.
func TestConversation(t *testing.T) {
	m := model(
		agenttest.Parts(&llm.ThinkingPart{Text: "Hm."}, &llm.TextPart{Text: "Let me look."}, agenttest.ToolCall("read_file", `{"path":"src/main.py"}`)),
		agenttest.Text("Looks good."))
	w := serve(t, build(t, m, agent.Name("reviewer"), reader()), Options{Title: "Reviewer", Version: "1.2"})
	w.send(`{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1,"clientCapabilities":{"auth":{"terminal":true},"fs":{"readTextFile":true,"writeTextFile":true},"terminal":true},"clientInfo":{"name":"my-client","title":"My Client","version":"1.0.0"}}}`)
	w.expect(`{"jsonrpc":"2.0","id":0,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":false,"promptCapabilities":{"image":true,"audio":false,"embeddedContext":true},"mcpCapabilities":{"http":false,"sse":false},"sessionCapabilities":{"additionalDirectories":{},"systemPrompt":{},"close":{}}},"agentInfo":{"name":"reviewer","title":"Reviewer","version":"1.2"},"authMethods":[]}}`)
	w.send(`{"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd":"/home/user/project","mcpServers":[]}}`)
	w.expect(`{"jsonrpc":"2.0","id":1,"result":{"sessionId":"$session"}}`)
	w.send(`{"jsonrpc":"2.0","id":2,"method":"session/prompt","params":{"sessionId":"$session","prompt":[{"type":"text","text":"Can you analyze this code for potential issues?"},{"type":"resource","resource":{"uri":"file:///home/user/project/main.py","mimeType":"text/x-python","text":"def process_data(items):\n    for item in items:\n        print(item)"}}]}}`)
	w.expect(`
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"$session","update":{"sessionUpdate":"agent_thought_chunk","messageId":"$message","content":{"type":"text","text":"Hm."}}}}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"$session","update":{"sessionUpdate":"agent_message_chunk","messageId":"$message","content":{"type":"text","text":"Let me look."}}}}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"$session","update":{"sessionUpdate":"tool_call","toolCallId":"call_read_file","title":"Read file","name":"read_file","kind":"read","status":"pending"}}}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"$session","update":{"sessionUpdate":"tool_call_update","toolCallId":"call_read_file","title":"Read file src/main.py","rawInput":{"path":"src/main.py"},"locations":[{"path":"/home/user/project/src/main.py"}]}}}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"$session","update":{"sessionUpdate":"tool_call_update","toolCallId":"call_read_file","status":"in_progress"}}}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"$session","update":{"sessionUpdate":"tool_call_update","toolCallId":"call_read_file","status":"completed","content":[{"type":"content","content":{"type":"text","text":"` + "```\\ncontents of src/main.py\\n```" + `"}}]}}}
		{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"$session","update":{"sessionUpdate":"agent_message_chunk","messageId":"$next","content":{"type":"text","text":"Looks good."}}}}
		{"jsonrpc":"2.0","id":2,"result":{"stopReason":"end_turn"}}`)
	if w.names["$message"] == w.names["$next"] {
		t.Error("two messages have the same ID")
	}
	user := m.Prompts()[0].Messages[0].(*llm.Request).Parts[0].(*llm.UserPart)
	if f, ok := user.Content[1].(*llm.File); !ok || f.Name != "/home/user/project/main.py" || f.MediaType != "text/x-python" || len(user.Content) != 2 {
		t.Errorf("the model got %v", user.Content)
	}
}

// readsFile are the messages for a call of read_file up to its execution.
const readsFile = `
	update {"sessionUpdate":"tool_call","toolCallId":"call_read_file","title":"Read file","name":"read_file","kind":"read","status":"pending"}
	update {"sessionUpdate":"tool_call_update","toolCallId":"call_read_file","title":"Read file a","rawInput":{"path":"a"},"locations":[{"path":"/work/a"}]}
`

const readsAgain = `
	update {"sessionUpdate":"tool_call","toolCallId":"$again","title":"Read file","name":"read_file","kind":"read","status":"pending"}
	update {"sessionUpdate":"tool_call_update","toolCallId":"$again","title":"Read file a","rawInput":{"path":"a"},"locations":[{"path":"/work/a"}]}
`

func permission(id, call string) string {
	return id + ` session/request_permission {"sessionId":"$session","toolCall":{"toolCallId":"` + call + `","title":"Read file a","name":"read_file","kind":"read","status":"pending","rawInput":{"path":"a"},"locations":[{"path":"/work/a"}]},"options":[` +
		`{"optionId":"0","name":"Allow","kind":"allow_once"},{"optionId":"1","name":"Always allow exactly this in this session","kind":"allow_always"},{"optionId":"2","name":"Reject","kind":"reject_once"}]}`
}

func done(call string) string {
	return `
		update {"sessionUpdate":"tool_call_update","toolCallId":"` + call + `","status":"in_progress"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"` + call + `","status":"completed","content":[{"type":"content","content":{"type":"text","text":"` + "```\\ncontents of a\\n```" + `"}}]}
`
}

func rejected(call, why string) string {
	return `update {"sessionUpdate":"tool_call_update","toolCallId":"` + call + `","status":"failed","content":[{"type":"content","content":{"type":"text","text":"` + why + `"}}]}
`
}

func TestPermission(t *testing.T) {
	reads := agenttest.Call("read_file", `{"path":"a"}`)
	m := model(reads, agenttest.Text("1"), reads, agenttest.Text("2"), reads, agenttest.Text("3"), reads, agenttest.Text("4"), reads, reads, agenttest.Text("5"))
	w := serve(t, build(t, m, reader(tool.NeedsApproval())), Options{})
	w.begin(`{}`, ``)

	w.say("2", "Allow it.")
	w.expect(readsFile + permission("1", "call_read_file"))
	w.send(`1 = {"outcome":{"outcome":"selected","optionId":"0"}}`)
	w.expect(done("call_read_file") + text("1") + `
		2 = {"stopReason":"end_turn"}`)

	// IDs of calls that the model uses again are changed.
	w.say("3", "Reject it.")
	w.expect(readsAgain + permission("2", "$again"))
	w.send(`2 = {"outcome":{"outcome":"selected","optionId":"2"}}`)
	w.expect(rejected("$again", "The user has rejected this call.") + text("2") + `
		3 = {"stopReason":"end_turn"}`)

	w.names["$again"] = ""
	w.say("4", "Dismiss it.")
	w.expect(readsAgain + permission("3", "$again"))
	w.send(`{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"$session"}}`)
	w.expect(`{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":3}}`)
	w.send(`3 = {"outcome":{"outcome":"cancelled"}}`)
	w.expect(`update {"sessionUpdate":"tool_call_update","toolCallId":"$again","status":"failed"}
		4 = {"stopReason":"cancelled"}`)

	// The model learns of it with the next message.
	w.say("5", "Never mind.")
	w.expect(`update {"sessionUpdate":"tool_call_update","toolCallId":"$again","content":[{"type":"content","content":{"type":"text","text":"The user has sent a message instead of deciding about this call."}}]}
		` + text("3") + `
		5 = {"stopReason":"end_turn"}`)

	w.names["$again"] = ""
	w.say("6", "Allow it always.")
	w.expect(readsAgain + permission("4", "$again"))
	w.send(`4 = {"outcome":{"outcome":"selected","optionId":"1"}}`)
	w.expect(done("$again") + text("4") + `
		6 = {"stopReason":"end_turn"}`)
	w.names["$again"] = ""
	w.say("7", "Twice.")
	w.expect(readsAgain + done("$again"))
	w.names["$again"] = ""
	w.expect(readsAgain + done("$again") + text("5") + `
		7 = {"stopReason":"end_turn"}`)
}

func TestPermissionWithStrangeAnswers(t *testing.T) {
	for _, test := range []struct{ answer, end string }{
		{`1 = {"outcome":{"outcome":"selected","optionId":"7"}}`, `2 ! -32603 Something went wrong.`},
		{`1 = {"outcome":{"outcome":"selected","optionId":"yes"}}`, `2 ! -32603 Something went wrong.`},
		{`1 ! -32601 Method not found`, `2 ! -32601 Method not found`},
		{`1 = {"outcome":{"outcome":"postponed"}}`, `update {"sessionUpdate":"tool_call_update","toolCallId":"call_read_file","status":"failed"}
			2 = {"stopReason":"cancelled"}`},
	} {
		w := serve(t, build(t, model(agenttest.Call("read_file", `{"path":"a"}`)), reader(tool.NeedsApproval())), Options{})
		w.begin(`{}`, ``)
		w.say("2", "Hi")
		w.expect(readsFile + permission("1", "call_read_file"))
		w.send(test.answer)
		w.expect(test.end)
	}
}

func TestChoices(t *testing.T) {
	reads := agenttest.Call("read_file", `{"path":"a"}`)
	w := serve(t, build(t, model(reads, reads, agenttest.Text("Pity.")), reader(tool.NeedsApproval())), Options{
		Choices: func(call agent.PendingCall) []Choice {
			return []Choice{{Name: "Never read", Kind: RejectAlways, Scope: call.Tool, Decision: agent.Deny("No.")}}
		},
		Describe: func(c *ToolCall) { c.ID, c.Title, c.Locations = "ignored", "Custom", nil },
	})
	w.begin(`{}`, ``)
	w.say("2", "Hi")
	w.expect(`
		update {"sessionUpdate":"tool_call","toolCallId":"call_read_file","title":"Custom","name":"read_file","kind":"read","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_read_file","rawInput":{"path":"a"}}
		1 session/request_permission {"sessionId":"$session","toolCall":{"toolCallId":"call_read_file","title":"Custom","name":"read_file","kind":"read","status":"pending","rawInput":{"path":"a"},"content":[{"type":"content","content":{"type":"text","text":"` + "```json\\n{\\n\\t\\\"path\\\": \\\"a\\\"\\n}\\n```" + `"}}]},"options":[{"optionId":"0","name":"Never read","kind":"reject_always"}]}`)
	w.send(`1 = {"outcome":{"outcome":"selected","optionId":"0"}}`)
	w.expect(rejected("call_read_file", "No.") + `
		update {"sessionUpdate":"tool_call","toolCallId":"call_read_file-2","title":"Custom","name":"read_file","kind":"read","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_read_file-2","rawInput":{"path":"a"}}
		` + rejected("call_read_file-2", "No.") + text("Pity.") + `
		2 = {"stopReason":"end_turn"}`)
}

// A call that an agent behind a tool wants to make is shown and decided too.
func TestNestedPermission(t *testing.T) {
	inner := build(t, model(agenttest.Call("read_file", `{"path":"a"}`), agenttest.Text("It says a.")), agent.Name("helper"), reader(tool.NeedsApproval()))
	outer := build(t, model(agenttest.Call("delegate", `{"prompt":"Read a."}`), agenttest.Text("Done.")), agent.Tools(inner.Tool("delegate", "Delegates.")))
	w := serve(t, outer, Options{})
	w.begin(`{}`, ``)
	w.say("2", "Hi")
	const call = `"title":"Read file a","name":"read_file","kind":"other","status":"pending","rawInput":{"path":"a"}`
	w.expect(`
		update {"sessionUpdate":"tool_call","toolCallId":"call_delegate","title":"Delegate","name":"delegate","kind":"other","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_delegate","rawInput":{"prompt":"Read a."}}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_delegate","status":"in_progress"}
		update {"sessionUpdate":"tool_call","toolCallId":"call_delegate/call_read_file","title":"Read file","name":"read_file","kind":"other","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_delegate/call_read_file","title":"Read file a","rawInput":{"path":"a"}}
		1 session/request_permission {"sessionId":"$session","toolCall":{"toolCallId":"call_delegate/call_read_file",` + call + `},"options":"*"}`)
	w.send(`1 = {"outcome":{"outcome":"selected","optionId":"0"}}`)
	w.expect(`
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_delegate/call_read_file","status":"in_progress"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_delegate/call_read_file","status":"completed","content":[{"type":"content","content":{"type":"text","text":"contents of a"}}]}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_delegate","status":"completed","content":[{"type":"content","content":{"type":"text","text":"It says a."}}]}
		` + text("Done.") + `
		2 = {"stopReason":"end_turn"}`)
}

func TestCancel(t *testing.T) {
	started := make(chan struct{})
	waits := tool.New("wait", "Waits.", func(ctx context.Context, _ struct{}) (string, error) {
		close(started)
		<-ctx.Done()
		return "", context.Cause(ctx)
	}, tool.OfKind(tool.Executes))
	w := serve(t, build(t, model(agenttest.Call("wait", `{}`), agenttest.Text("Again.")), agent.Tools(waits)), Options{})
	w.begin(`{}`, ``)
	w.send(`{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"$session"}}
		{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"unknown"}}`) // there is nothing to cancel
	w.say("2", "Wait.")
	w.expect(`
		update {"sessionUpdate":"tool_call","toolCallId":"call_wait","title":"Wait","name":"wait","kind":"execute","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_wait","rawInput":{}}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_wait","status":"in_progress"}`)
	<-started
	w.say("3", "Are you there?")
	w.expect(`3 ! -32600 The agent is still busy with the last prompt`)
	w.send(`{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"$session"}}`)
	w.expect(rejected("call_wait", "*") + `2 = {"stopReason":"cancelled"}`)
	w.say("4", "Go on.")
	w.expect(text("Again.") + `
		4 = {"stopReason":"end_turn"}`)
	w.send(`5 session/close {"sessionId":"$session"}
		6 session/close {"sessionId":"$session"}`)
	w.expectAnyOrder(`5 = {}
		6 = {}`)
	w.say("7", "Hello?")
	w.expect(`{"jsonrpc":"2.0","id":7,"error":{"code":-32002,"message":"Resource not found","data":{"sessionId":"$session"}}}`)
}

func TestStopReasons(t *testing.T) {
	var logged []error
	for _, test := range []struct {
		step agenttest.Step
		opts []agent.Option
		want string
	}{
		{agenttest.Respond(&llm.Response{FinishReason: llm.FinishLength, Parts: []llm.ResponsePart{&llm.TextPart{Text: "Well"}}}), nil, text("Well") + `2 = {"stopReason":"max_tokens"}`},
		{agenttest.Fail(llm.ErrContentFiltered), nil, `2 = {"stopReason":"refusal"}`},
		{agenttest.Fail(agent.ErrTruncated), nil, `2 = {"stopReason":"max_tokens"}`},
		{agenttest.Fail(&agent.LimitError{What: "requests"}), nil, `2 = {"stopReason":"max_turn_requests"}`},
		{agenttest.Fail(&agent.LimitError{What: "dollars"}), nil, `2 = {"stopReason":"max_tokens"}`},
		{agenttest.Fail(fmt.Errorf("the key: %w", ErrLoginRequired)), nil, `2 ! -32000 Authentication required`},
		{agenttest.Fail(errors.New("secret")), nil, `2 ! -32603 Oh no`},
	} {
		w := serve(t, build(t, model(test.step), test.opts...), Options{ErrorText: func(err error) string { logged = append(logged, err); return "Oh no" }})
		w.begin(`{}`, ``)
		w.say("2", "Hi")
		w.expect(test.want)
	}
	if len(logged) != 1 || !strings.Contains(logged[0].Error(), "secret") {
		t.Errorf("ErrorText got %v", logged)
	}
}

func TestRefusals(t *testing.T) {
	w := serve(t, build(t, model()), Options{})
	w.send(`1 session/new {"cwd":"/work","mcpServers":[]}`)
	w.expect(`1 ! -32600 The connection has to be initialized first`)
	w.send(`0 initialize {"protocolVersion":7,"clientCapabilities":{}}`)
	w.expect(`{"jsonrpc":"2.0","id":0,"result":{"protocolVersion":1,"agentCapabilities":"*","agentInfo":{"name":"agent","version":"0"},"authMethods":[]}}`)
	w.send(`0 initialize {"protocolVersion":1,"clientCapabilities":{}}`)
	w.expect(`0 ! -32600 The connection is already initialized`)
	w.send(`1 session/new {"cwd":"/work","mcpServers":[]}`)
	w.expect(`1 = {"sessionId":"$session"}`)
	for _, test := range [][2]string{
		{`2 session/new {"cwd":"work","mcpServers":[]}`, `2 ! -32602 Not an absolute path: \"work\"`},
		{`2 session/new {"cwd":"/work","additionalDirectories":["x"],"mcpServers":[]}`, `2 ! -32602 Not an absolute path: \"x\"`},
		{`2 session/new {"cwd":"/work","mcpServers":[{"name":"x","command":"x","args":[],"env":[]}]}`, `2 ! -32602 This agent cannot use MCP servers`},
		{`2 session/new {"cwd":"/work","mcpServers":[{"name":"x","args":[],"env":[]}]}`, `2 ! -32602 The MCP server x has no command`},
		{`2 session/new {"cwd":"/work","mcpServers":[{"type":"http","name":"x"}]}`, `2 ! -32602 The MCP server x has no URL`},
		{`2 session/new {"cwd":"/work","mcpServers":[{"type":"smoke","name":"x"}]}`, `2 ! -32602 The MCP server x has the unknown type \"smoke\"`},
		{`2 session/new {"cwd":"/work","mcpServers":[],"systemPrompt":{"mode":"override","content":[]}}`, `2 ! -32602 The mode \"override\" of the system prompt is not supported`},
		{`2 session/new {"cwd":"/work","mcpServers":[],"systemPrompt":{"mode":"append","content":[{"type":"image"}]}}`, `2 ! -32602 The system prompt can only contain text`},
		{`2 session/prompt {"sessionId":"$session","prompt":[]}`, `2 ! -32602 The prompt is empty`},
		{`2 session/prompt {"sessionId":"$session","prompt":[{"type":"text","text":""}]}`, `2 ! -32602 The prompt is empty`},
		{`2 session/prompt {"sessionId":"$session","prompt":[{"type":"video"}]}`, `2 ! -32602 Content of the type \"video\" is not supported`},
		{`2 session/prompt {"sessionId":"$session","prompt":[{"type":"image","mimeType":"image/png","data":"?"}]}`, `2 ! -32602 The data of the image is not valid Base64`},
		{`2 session/prompt {"sessionId":"$session","prompt":[{"type":"image","mimeType":"text/html","data":"eA=="}]}`, `2 ! -32602 \"text/html\" is no media type of an image`},
		{`2 session/prompt {"sessionId":"$session","prompt":[{"type":"audio","mimeType":"audio/wav","data":"eA=="}]}`, `2 ! -32602 Files of the type audio/wav are not supported`},
		{`2 session/prompt {"sessionId":"$session","prompt":[{"type":"resource_link","name":"x"}]}`, `2 ! -32602 A resource link has no URI`},
		{`2 session/prompt {"sessionId":"$session","prompt":[{"type":"resource","resource":{"uri":"x"}}]}`, `2 ! -32602 A resource needs a URI and either text or a blob`},
		{`2 session/prompt {"sessionId":"$session","prompt":[{"type":"resource","resource":{"uri":"x","blob":"?"}}]}`, `2 ! -32602 The data of x is not valid Base64`},
		{`2 session/set_mode {"sessionId":"$session","modeId":"x"}`, `2 ! -32602 There are no modes`},
		{`2 session/set_config_option {"sessionId":"$session","configId":"x","value":"y"}`, `2 ! -32602 There is no value \"y\" for the setting \"x\"`},
		{`2 session/set_config_option {"sessionId":"$session","configId":"x","type":"boolean","value":true}`, `2 ! -32602 The value has to be a string`},
		{`2 authenticate {"methodId":"x"}`, `2 ! -32602 There is no such way to log in: x`},
		{`2 logout {}`, `2 ! -32601 Method not found: logout`},
		{`2 session/list {}`, `2 ! -32601 Method not found: session/list`},
		{`2 session/fork {}`, `2 ! -32601 Method not found: session/fork`},
	} {
		w.send(test[0])
		w.expect(test[1])
	}
	for _, method := range []string{"session/set_mode", "session/set_config_option", "session/prompt"} {
		w.send(`3 ` + method + ` {"sessionId":"other","value":"x"}`)
		w.expect(`{"jsonrpc":"2.0","id":3,"error":{"code":-32002,"message":"Resource not found","data":{"sessionId":"other"}}}`)
	}
}

func TestPromptContent(t *testing.T) {
	m := model(agenttest.Text("I see."))
	w := serve(t, build(t, m), Options{Accept: []string{"image/", "audio/", "application/pdf"}})
	w.begin(`{}`, ``)
	w.send(strings.Join(strings.Fields(`2 session/prompt {"sessionId":"$session","prompt":[
		{"type":"text","text":"Look:"},
		{"type":"image","mimeType":"image/png","data":"eA==","uri":"file:///work/a.png"},
		{"type":"audio","mimeType":"audio/wav","data":"eA=="},
		{"type":"resource_link","uri":"file:///work/b%20c.go","name":"b","description":"main"},
		{"type":"resource_link","uri":"https://example.com/x","name":""},
		{"type":"resource","resource":{"uri":"file:///work/d.bin","mimeType":"application/pdf","blob":"eA=="}},
		{"type":"resource","resource":{"uri":"zed:///thread/1","mimeType":"weird/type","text":"x"}},
		{"type":"resource","resource":{"uri":"file:///C:/work/empty","text":""}}]}`), " "))
	w.expect(text("I see.") + `
		2 = {"stopReason":"end_turn"}`)
	var got []string
	for _, c := range m.Prompts()[0].Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Content {
		if f, ok := c.(*llm.File); ok {
			got = append(got, f.MediaType+" "+f.Name+" "+string(f.Data))
		} else {
			got = append(got, string(c.(llm.Text)))
		}
	}
	want := []string{"Look:", "image/png file:///work/a.png x", "audio/wav  x", "[b](/work/b c.go) (main)", "[x](https://example.com/x)",
		"application/pdf /work/d.bin x", "text/plain zed:///thread/1 x", "[C:/work/empty is empty]"}
	if !slices.Equal(got, want) {
		t.Errorf("\n got %q\nwant %q", got, want)
	}
}

// modes are settings as a coding agent has them.
func settingsForTest() []Setting {
	return []Setting{
		{ID: "mode", Name: "Mode", Category: "mode", Values: []Value{
			{ID: "ask", Name: "Ask", Description: "Asks before every change", Options: []agent.Option{agent.Instructions("Ask first.")}},
			{ID: "code", Options: []agent.Option{agent.Instructions("Just do it.")}},
		}},
		{ID: "effort", Category: "thought_level", Values: []Value{{ID: "low"}, {ID: "high"}}},
	}
}

const settings = `[{"id":"mode","name":"Mode","category":"mode","type":"select","currentValue":"$mode","options":[{"value":"ask","name":"Ask","description":"Asks before every change"},{"value":"code","name":"code"}]},` +
	`{"id":"effort","name":"effort","category":"thought_level","type":"select","currentValue":"$effort","options":[{"value":"low","name":"low"},{"value":"high","name":"high"}]}]`

const modeList = `{"currentModeId":"$mode","availableModes":[{"id":"ask","name":"Ask","description":"Asks before every change"},{"id":"code","name":"code"}]}`

func TestSettings(t *testing.T) {
	m := model(agenttest.Call("go", `{}`), agenttest.Text("1"), agenttest.Text("2"))
	var session *Session
	goes := tool.New("go", "Goes.", func(ctx context.Context, _ struct{}) (string, error) {
		return "gone", session.Choose(ctx, "mode", "ask")
	})
	w := serve(t, build(t, m, agent.Tools(goes)), Options{Open: func(ctx context.Context, s *Session) ([]agent.Option, error) {
		session = s
		s.Settings = settingsForTest()
		return []agent.Option{agent.Instructions("Work in " + s.Dir + ".")}, s.Choose(ctx, "effort", "high")
	}})
	w.names["$mode"], w.names["$effort"] = "ask", "high"
	w.begin(`{}`, `,"modes":`+modeList+`,"configOptions":`+settings)

	w.send(`2 session/set_mode {"sessionId":"$session","modeId":"code"}`)
	w.names["$mode"] = "code"
	w.expect(`update {"sessionUpdate":"config_option_update","configOptions":` + settings + `}
		2 = {}`)
	w.send(`3 session/set_config_option {"sessionId":"$session","configId":"effort","value":"low"}`)
	w.names["$effort"] = "low"
	w.expect(`3 = {"configOptions":` + settings + `}`)
	w.say("4", "Hi")
	w.names["$mode"] = "ask"
	w.expect(`
		update {"sessionUpdate":"tool_call","toolCallId":"call_go","title":"Go","name":"go","kind":"other","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_go","rawInput":{}}`)
	w.expectAnyOrder(`
		update {"sessionUpdate":"usage_update","used":"*","size":100000}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_go","status":"in_progress"}
		update {"sessionUpdate":"config_option_update","configOptions":` + settings + `}
		update {"sessionUpdate":"current_mode_update","currentModeId":"ask"}`)
	w.expect(`update {"sessionUpdate":"tool_call_update","toolCallId":"call_go","status":"completed","content":[{"type":"content","content":{"type":"text","text":"gone"}}]}
		` + text("1") + `4 = {"stopReason":"end_turn"}`)
	w.send(`5 session/set_config_option {"sessionId":"$session","configId":"mode","value":"code"}`)
	w.names["$mode"] = "code"
	w.expect(`update {"sessionUpdate":"current_mode_update","currentModeId":"code"}
		5 = {"configOptions":` + settings + `}`)
	w.say("6", "Hi")
	w.expect(text("2") + `6 = {"stopReason":"end_turn"}`)

	for i, p := range m.Prompts() { // choosing another mode applies to the next run
		if got := fmt.Sprint(p.Instructions); !strings.Contains(got, "Work in /work.") || !strings.Contains(got, "Just do it.") {
			t.Errorf("instructions of request %d: %s", i, got)
		}
	}
	if err := session.Choose(t.Context(), "mode", "none"); err == nil || session.Value("none") != "" {
		t.Errorf("a value that does not exist: %v", err)
	}
}

func TestWrongSettings(t *testing.T) {
	for _, x := range [][]Setting{
		{{ID: "", Values: []Value{{ID: "a"}}}},
		{{ID: "a"}},
		{{ID: "a", Values: []Value{{ID: "a"}}}, {ID: "a", Values: []Value{{ID: "a"}}}},
		{{ID: "a", Values: []Value{{ID: "a"}, {ID: "a"}}}},
		{{ID: "a", Values: []Value{{}}}},
	} {
		w := serve(t, build(t, model()), Options{Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
			s.Settings = x
			return nil, nil
		}})
		w.send(`0 initialize {"protocolVersion":1}`)
		w.expect(`0 = "*"`)
		w.send(`1 session/new {"cwd":"/work","mcpServers":[]}`)
		w.expect(`1 ! -32603 Something went wrong.`)
	}
}

func TestCommands(t *testing.T) {
	m := model(agenttest.Text("Fine."), agenttest.Text("What?"))
	w := serve(t, build(t, m), Options{Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
		s.Commands = []Command{
			{Name: "review", Description: "Reviews.", Hint: "what", Expand: func(_ context.Context, in string) (string, error) { return "Review " + in + ".", nil }},
			{Name: "about", Description: "Says what this is.", Expand: func(context.Context, string) (string, error) { s.Say("A test."); return "", nil }},
			{Name: "fail", Description: "Fails.", Expand: func(context.Context, string) (string, error) { return "", errors.New("x") }},
			{Name: "plain", Description: "Is for the agent."},
		}
		return nil, nil
	}})
	w.begin(`{}`, ``)
	w.expect(`update {"sessionUpdate":"available_commands_update","availableCommands":[{"name":"review","description":"Reviews.","input":{"hint":"what"}},{"name":"about","description":"Says what this is."},{"name":"fail","description":"Fails."},{"name":"plain","description":"Is for the agent."}]}`)
	w.say("2", `/review\nthe  code `)
	w.expect(text("Fine.") + `2 = {"stopReason":"end_turn"}`)
	w.say("3", "/about")
	w.expect(text("A test.") + `3 = {"stopReason":"end_turn"}`)
	w.say("4", "/fail")
	w.expect(`4 ! -32603 Something went wrong.`)
	w.say("5", "/plain text")
	w.expect(text("What?") + `5 = {"stopReason":"end_turn"}`)
	for i, want := range []string{"Review the  code.", "/plain text"} {
		h := m.Prompts()[i].Messages
		if got := h[len(h)-1].(*llm.Request).Parts[0].(*llm.UserPart).Content[0]; got != llm.Text(want) {
			t.Errorf("prompt %q, want %q", got, want)
		}
	}
}

func TestLogin(t *testing.T) {
	in := false
	o := Options{
		Logins: []Login{
			{ID: "browser", Name: "Browser", Description: "Opens a browser.", Do: func(context.Context) error { in = true; return nil }},
			{ID: "terminal", Args: []string{"login"}, Env: map[string]string{"A": "b"}},
		},
		Logout: func(context.Context) error { in = false; return nil },
		Open: func(context.Context, *Session) ([]agent.Option, error) {
			if !in {
				return nil, ErrLoginRequired
			}
			return nil, nil
		},
	}
	const browser = `{"id":"browser","name":"Browser","description":"Opens a browser."}`
	for capabilities, methods := range map[string]string{
		`{}`:                         browser,
		`{"auth":{"terminal":true}}`: browser + `,{"type":"terminal","id":"terminal","name":"terminal","args":["login"],"env":{"A":"b"}}`,
	} {
		in = false
		w := serve(t, build(t, model()), o)
		w.send(`0 initialize {"protocolVersion":1,"clientCapabilities":` + capabilities + `}`)
		w.expect(`0 = {"protocolVersion":1,"agentInfo":{"name":"agent","version":"0"},"authMethods":[` + methods + `],"agentCapabilities":{"loadSession":false,"promptCapabilities":{"image":true,"audio":false,"embeddedContext":true},"mcpCapabilities":{"http":false,"sse":false},"sessionCapabilities":{"additionalDirectories":{},"systemPrompt":{},"close":{}},"auth":{"logout":{}}}}`)
		w.send(`1 session/new {"cwd":"/work","mcpServers":[]}`)
		w.expect(`1 ! -32000 Authentication required`)
		w.send(`2 authenticate {"methodId":"terminal"}`)
		w.expect(`2 ! -32602 There is no such way to log in: terminal`)
		w.send(`3 authenticate {"methodId":"browser"}`)
		w.expect(`3 = {}`)
		w.send(`4 session/new {"cwd":"/work","mcpServers":[]}`)
		w.expect(`4 = {"sessionId":"*"}`)
		w.send(`5 logout {}`)
		w.expect(`5 = {}`)
		w.send(`6 session/new {"cwd":"/work","mcpServers":[]}`)
		w.expect(`6 ! -32000 Authentication required`)
	}
}

type closingSet struct {
	tool.Set
	closed chan bool
}

func (c closingSet) Close() error { close(c.closed); return nil }

func TestMCPServers(t *testing.T) {
	var got []MCPServer
	closed := make(chan bool)
	m := model(agenttest.Text("Hi."))
	w := serve(t, build(t, m), Options{MCP: func(_ context.Context, s *Session, servers []MCPServer) (tool.Set, error) {
		if servers[0].Name == "bad" {
			return nil, errors.New("does not start")
		}
		got = servers
		return closingSet{tool.New("x", "X.", func(context.Context, struct{}) (string, error) { return "", nil }), closed}, nil
	}})
	w.send(`0 initialize {"protocolVersion":1}`)
	w.expect(`{"jsonrpc":"2.0","id":0,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":false,"promptCapabilities":"*","mcpCapabilities":{"http":true,"sse":true},"sessionCapabilities":"*"},"agentInfo":"*","authMethods":[]}}`)
	w.send(`1 session/new {"cwd":"/work","additionalDirectories":["/lib"],"systemPrompt":{"mode":"append","content":[{"type":"text","text":"Be brief."},{"type":"text","text":"Be kind."}]},"mcpServers":[` +
		`{"name":"files","command":"/bin/files","args":["--stdio"],"env":[{"name":"KEY","value":"secret"}]},{"type":"http","name":"web","url":"https://example.com/mcp","headers":[{"name":"X-Key","value":"1"}]},{"type":"sse","name":"old","url":"https://example.com/sse","headers":[]}]}`)
	w.expect(`1 = {"sessionId":"$session"}`)
	want := []MCPServer{
		{Name: "files", Command: "/bin/files", Args: []string{"--stdio"}, Env: map[string]string{"KEY": "secret"}},
		{Name: "web", URL: "https://example.com/mcp", Header: map[string]string{"X-Key": "1"}},
		{Name: "old", URL: "https://example.com/sse", SSE: true},
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("\n got %v\nwant %v", got, want)
	}
	w.say("2", "Hi")
	w.expect(text("Hi.") + `2 = {"stopReason":"end_turn"}`)
	if p := m.Prompts()[0]; len(p.Tools) != 1 || !strings.Contains(fmt.Sprint(p.Instructions), "Be brief.\n\nBe kind.") {
		t.Errorf("tools %v, instructions %v", p.Tools, p.Instructions)
	}
	w.send(`3 session/close {"sessionId":"$session"}`)
	w.expect(`3 = {}`)
	<-closed
	w.send(`4 session/new {"cwd":"/work","mcpServers":[{"name":"bad","command":"x","args":[],"env":[]}]}`)
	w.expect(`4 ! -32603 Something went wrong.`)
}

const askCall = `{"questions":[{"header":"Database","question":"Which one?","options":[{"label":"Postgres","description":"Is proven"},{"label":"SQLite"}]},{"header":"Extras","question":"What else?","options":[{"label":"Cache"},{"label":"Queue"}],"several":true}]}`

func TestQuestionsInAForm(t *testing.T) {
	for _, test := range []struct{ answer, want string }{
		{`{"action":"accept","content":{"q1":"SQLite","q2":["Cache","Queue"]}}`, "SQLite"},
		{`{"action":"accept","content":{"q1":"Oracle","q1_text":"MySQL\u0007\tthen"}}`, "MySQL then"},
		{`{"action":"accept","content":{"q1":"Oracle","q2":[]}}`, "(no answer)"},
		{`{"action":"decline"}`, "declined"},
		{`{"action":"cancel"}`, "declined"},
	} {
		m := model(agenttest.Call("ask_user", askCall), agenttest.Text("Good."))
		w := serve(t, build(t, m, ask.User(ask.Config{})), Options{Describe: func(c *ToolCall) { c.Input = nil }})
		w.begin(`{"elicitation":{"form":{}}}`, ``)
		w.say("2", "Hi")
		w.expect(`
			update {"sessionUpdate":"tool_call","toolCallId":"call_ask_user","title":"Ask user","name":"ask_user","kind":"think","status":"pending"}
			update {"sessionUpdate":"tool_call_update","toolCallId":"call_ask_user","status":"in_progress"}
			1 elicitation/create {"sessionId":"$session","toolCallId":"call_ask_user","mode":"form","message":"The agent has some questions.","requestedSchema":{"type":"object","properties":{` +
			`"q1":{"type":"string","title":"Database","description":"Which one?\nPostgres: Is proven","oneOf":[{"const":"Postgres","title":"Postgres"},{"const":"SQLite","title":"SQLite"}]},"q1_text":{"type":"string","title":"Database: another answer"},` +
			`"q2":{"type":"array","title":"Extras","description":"What else?","items":{"anyOf":[{"const":"Cache","title":"Cache"},{"const":"Queue","title":"Queue"}]}},"q2_text":{"type":"string","title":"Extras: another answer"}}}}`)
		w.send(`1 = ` + test.answer)
		w.expect(`update {"sessionUpdate":"tool_call_update","toolCallId":"call_ask_user","status":"completed","content":"*"}
			` + text("Good.") + `2 = {"stopReason":"end_turn"}`)
		if got := lastResult(m).Text; !strings.Contains(got, test.want) {
			t.Errorf("%s: the model got %q", test.answer, got)
		}
	}
}

// lastResult returns the last result of a tool that the model was given.
func lastResult(m *agenttest.Model) *llm.ToolResultPart {
	var last *llm.ToolResultPart
	for _, msg := range m.Prompts()[len(m.Prompts())-1].Messages {
		if r, ok := msg.(*llm.Request); ok {
			for _, p := range r.Parts {
				if r, ok := p.(*llm.ToolResultPart); ok {
					last = r
				}
			}
		}
	}
	return last
}

// Without forms the question is written down, and the next message answers it.
func TestQuestionsAsText(t *testing.T) {
	m := model(agenttest.Call("ask_user", askCall), agenttest.Text("Good."))
	w := serve(t, build(t, m, ask.User(ask.Config{})), Options{Describe: func(c *ToolCall) { c.Input = nil }})
	w.begin(`{}`, ``)
	w.say("2", "Hi")
	w.expect(`update {"sessionUpdate":"tool_call","toolCallId":"call_ask_user","title":"Ask user","name":"ask_user","kind":"think","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_ask_user","status":"in_progress"}
		` + text(`Which one?\n- Postgres: Is proven\n- SQLite\n\nWhat else?\n- Cache\n- Queue\n`) + `2 = {"stopReason":"end_turn"}`)
	w.say("3", "SQLite")
	w.expect(`update {"sessionUpdate":"tool_call_update","toolCallId":"call_ask_user","status":"completed","content":[{"type":"content","content":{"type":"text","text":"The user has answered with the message that follows."}}]}
		` + text("Good.") + `3 = {"stopReason":"end_turn"}`)
}

// Tools can ask something without package ask, or wait for something else.
func TestOtherPauses(t *testing.T) {
	name := tool.New("name", "Asks for a name.", func(context.Context, struct{}) (string, error) {
		return "", tool.AskUser(map[string]any{"question": "What is it called?"})
	})
	robot := tool.External[struct{}]("robot", "Moves a robot.")
	m := model(agenttest.Call("name", `{}`), agenttest.Call("name", `{}`), agenttest.Call("robot", `{}`), agenttest.Text("Good."))
	w := serve(t, build(t, m, agent.Tools(name, robot)), Options{Visibility: func(string) ui.Visibility { return ui.Private }})
	w.begin(`{"elicitation":{"form":{}}}`, ``)
	w.say("2", "Hi")
	// Even a hidden tool has to be shown when the user is asked something.
	const form = ` elicitation/create {"sessionId":"$session","toolCallId":"$call","mode":"form","message":"The agent has a question.","requestedSchema":{"type":"object","properties":{"q1_text":{"type":"string","title":"Answer","description":"What is it called?"}}}}`
	shown := func(name, title string) string {
		w.names["$call"] = ""
		return `update {"sessionUpdate":"tool_call","toolCallId":"$call","title":"` + title + `","name":"` + name + `","kind":"other","status":"pending"}
			update {"sessionUpdate":"tool_call_update","toolCallId":"$call","rawInput":{}}
`
	}
	w.expect(shown("name", "Name") + "1" + form)
	w.send(`1 = {"action":"accept","content":{"q1_text":"Bob"}}`)
	w.expect(`update {"sessionUpdate":"tool_call_update","toolCallId":"$call","status":"completed","content":"*"}`)
	w.expect(shown("name", "Name") + "2" + form)
	if got := lastResult(m).Text; got != "Bob" {
		t.Errorf("the answer was %q", got)
	}
	w.send(`2 = {"action":"decline"}`)
	w.expect(rejected("$call", ui.RedactedText))
	w.expect(shown("robot", "Robot") + `2 = {"stopReason":"end_turn"}`)
	if got := lastResult(m); got.Outcome != llm.Failed || !strings.Contains(got.Text, "does not want") {
		t.Errorf("the refusal was %v %q", got.Outcome, got.Text)
	}
	w.say("3", "And?")
	w.expect(rejected("call_robot", "There was no result.") + text("Good.") + `3 = {"stopReason":"end_turn"}`)
	if got := lastResult(m); got.Outcome != llm.Failed || got.Text != "There was no result." {
		t.Errorf("the missing result was %v %q", got.Outcome, got.Text)
	}
}

func TestFormFails(t *testing.T) {
	w := serve(t, build(t, model(agenttest.Call("ask_user", askCall)), ask.User(ask.Config{})), Options{Visibility: func(string) ui.Visibility { return ui.Private }})
	w.begin(`{"elicitation":{"form":{}}}`, ``)
	w.say("2", "Hi")
	w.expect(`update "*"
		update "*"
		{"jsonrpc":"2.0","id":1,"method":"elicitation/create","params":"*"}`)
	w.send(`1 ! -32603 No window`)
	w.expect(`2 ! -32603 No window`)
}

// emits is a tool that makes events.
func emits(name string, kind tool.Kind, events ...agent.Event) agent.Option {
	return agent.Tools(tool.New(name, "Emits events.", func(ctx context.Context, _ struct {
		Path string `json:"path,omitzero"`
	}) (string, error) {
		for _, ev := range events {
			agent.RunFrom(ctx).Emit(ev)
		}
		return "done", nil
	}, tool.OfKind(kind)))
}

func TestPlanAndCompaction(t *testing.T) {
	events := []agent.Event{
		&plan.Changed{New: plan.Plan{Tasks: []plan.Task{{Text: "Look", Status: plan.Done}, {Text: "Think", Status: plan.Doing}, {Text: "Sleep", Status: plan.Dropped}, {Text: "Act", Status: plan.Open}}}},
		&compact.Done{Strategies: []string{"drop"}}, // without a beginning
		&compact.Started{}, &compact.Started{}, &compact.Done{Strategies: []string{"drop"}},
		&compact.Started{}, &compact.Done{Err: errors.New("x")},
		&compact.Started{},
	}
	const entries = `"entries":[{"content":"Look","priority":"medium","status":"completed"},{"content":"Think","priority":"medium","status":"in_progress"},{"content":"Act","priority":"medium","status":"pending"}]`
	for capabilities, want := range map[string]string{
		`{}`: `update {"sessionUpdate":"plan",` + entries + `}
			` + text("Hi."),
		`{"plan":{},"session":{"compaction":{}}}`: `update {"sessionUpdate":"plan_update","plan":{"type":"items","planId":"plan",` + entries + `}}
			update {"sessionUpdate":"compaction_update","compactionId":"$a","status":"in_progress"}
			update {"sessionUpdate":"compaction_update","compactionId":"$a","status":"completed"}
			update {"sessionUpdate":"compaction_update","compactionId":"$b","status":"in_progress"}
			update {"sessionUpdate":"compaction_update","compactionId":"$b","status":"failed","error":"Something went wrong."}
			update {"sessionUpdate":"compaction_update","compactionId":"$c","status":"in_progress"}
			` + text("Hi.") + `
			update {"sessionUpdate":"compaction_update","compactionId":"$c","status":"failed"}`,
	} {
		w := serve(t, build(t, model(agenttest.Call("work", `{}`), agenttest.Text("Hi.")), emits("work", "", events...)), Options{Visibility: func(string) ui.Visibility { return ui.Private }})
		w.begin(capabilities, ``)
		w.say("2", "Hi")
		w.expect(want)
		w.expect(`2 = {"stopReason":"end_turn"}`)
	}
}

func TestUsage(t *testing.T) {
	respond := func(in, out int, cost float64, parts ...llm.ResponsePart) agenttest.Step {
		return agenttest.Respond(&llm.Response{Parts: parts, Usage: llm.Usage{InputTokens: in, OutputTokens: out, Cost: cost}})
	}
	m := model(respond(100, 20, 0.5, agenttest.ToolCall("work", `{}`)), respond(130, 5, 0.25, &llm.TextPart{Text: "Hi."}))
	w := serve(t, build(t, m, emits("work", "")), Options{Visibility: func(string) ui.Visibility { return ui.Private }})
	w.begin(`{}`, ``)
	w.say("2", "Hi")
	w.expect(`update {"sessionUpdate":"usage_update","used":120,"size":100000}
		update {"sessionUpdate":"agent_message_chunk","messageId":"*","content":{"type":"text","text":"Hi."}}
		update {"sessionUpdate":"usage_update","used":135,"size":100000}
		update {"sessionUpdate":"usage_update","used":135,"size":100000,"cost":{"amount":0.75,"currency":"USD"}}
		2 = {"stopReason":"end_turn"}`)
}

// What is not text, and calls that the provider answers itself.
func TestOtherParts(t *testing.T) {
	m := model(agenttest.Parts(
		&llm.NativeCallPart{Tool: native.KindWebSearch, CallID: "n1", Args: `{"query":"Go   1.27"}`},
		&llm.NativeResultPart{Tool: native.KindWebSearch, CallID: "n1", Result: "found"},
		&llm.NativeCallPart{Tool: native.KindCodeExecution, CallID: "n2", Args: `{"command":"ls -l"}`},
		&llm.NativeResultPart{Tool: native.KindCodeExecution, CallID: "n2", Outcome: llm.Failed, Result: map[string]any{"code": 1}},
		&llm.FilePart{File: &llm.File{MediaType: "image/png", Data: []byte("x")}},
		&llm.FilePart{File: &llm.File{MediaType: "audio/wav", Data: []byte("x")}},
		&llm.FilePart{File: &llm.File{MediaType: "text/csv", Data: []byte("a,b")}},
		&llm.FilePart{File: &llm.File{MediaType: "application/pdf", Name: "https://example.com/a", Data: []byte("x")}},
		&llm.FilePart{File: &llm.File{MediaType: "video/mp4", URL: "https://example.com/v.mp4", Name: "v"}},
		&llm.FilePart{File: &llm.File{MediaType: "video/mp4", ID: "file-1", Name: "w"}},
		&llm.SpeechPart{Transcript: "Hello."},
	))
	w := serve(t, build(t, m), Options{})
	w.begin(`{}`, ``)
	w.say("2", "Hi")
	file := func(block string) string {
		return `update {"sessionUpdate":"agent_message_chunk","messageId":"*","content":` + block + `}
`
	}
	w.expect(`
		update {"sessionUpdate":"tool_call","toolCallId":"n1","title":"Web search","name":"web_search","kind":"search","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"n1","title":"Web search Go 1.27","rawInput":{"query":"Go   1.27"}}
		update {"sessionUpdate":"tool_call_update","toolCallId":"n1","status":"completed","content":[{"type":"content","content":{"type":"text","text":"` + "```\\nfound\\n```" + `"}}]}
		update {"sessionUpdate":"tool_call","toolCallId":"n2","title":"Code execution","name":"code_execution","kind":"execute","status":"pending"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"n2","title":"ls -l","rawInput":{"command":"ls -l"}}
		update {"sessionUpdate":"tool_call_update","toolCallId":"n2","status":"failed","content":[{"type":"content","content":{"type":"text","text":"{\"code\":1}"}}]}
	` + file(`{"type":"image","mimeType":"image/png","data":"eA=="}`) + file(`{"type":"audio","mimeType":"audio/wav","data":"eA=="}`) +
		file(`{"type":"resource","resource":{"uri":"attachment:///file.csv","mimeType":"text/csv","text":"a,b"}}`) +
		file(`{"type":"resource","resource":{"uri":"https://example.com/a","mimeType":"application/pdf","blob":"eA=="}}`) +
		file(`{"type":"resource_link","uri":"https://example.com/v.mp4","name":"v","mimeType":"video/mp4"}`) +
		text("[w]") + text("Hello.") + `2 = {"stopReason":"end_turn"}`)
}

func TestStructuredOutput(t *testing.T) {
	type answer struct {
		N int `json:"n"`
	}
	m := model(agenttest.Call("final_result", `{"n":"x"}`), agenttest.Call("final_result", `{"n":4}`))
	a, err := agent.New[answer](m, agent.OutputMode(llm.OutputTool))
	if err != nil {
		t.Fatal(err)
	}
	here, there := net.Pipe()
	w := newWire(t, here)
	go func() { w.done <- Serve(t.Context(), a, Options{In: there, Out: there}); there.Close() }()
	w.begin(`{}`, ``)
	w.say("2", "2+2?")
	w.expect(text("```json\\n{\\n\\t\\\"n\\\": 4\\n}\\n```") + `2 = {"stopReason":"end_turn"}`)
}
