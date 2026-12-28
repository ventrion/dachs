package acp

import (
	"context"
	"encoding/base64"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/kit/plan"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/ui"
)

const titled = `update {"sessionUpdate":"session_info_update","title":"$title","updatedAt":"*"}
`

func TestRestore(t *testing.T) {
	chats := &chat.Store{Data: &store.Memory{}}
	o := Options{Chats: chats, Owner: "me", Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
		s.Settings = settingsForTest()
		return nil, nil
	}}
	m := model(
		agenttest.Parts(&llm.ThinkingPart{Text: "Hm."}, &llm.TextPart{Text: "Let me look."}, agenttest.ToolCall("read_file", `{"path":"a"}`), agenttest.ToolCall("update_plan", `{"add":[{"text":"Look","status":"done"}]}`)),
		agenttest.Text("Looks good."), agenttest.Call("ask_user", askCall), agenttest.Text("All right."))
	a := build(t, m, reader(), plan.Tasks(plan.Config{}), ask.User(ask.Config{}))
	w := serve(t, a, o)
	w.names["$mode"], w.names["$effort"] = "ask", "low"
	w.send(`0 initialize {"protocolVersion":1}`)
	w.expect(`{"jsonrpc":"2.0","id":0,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true,"promptCapabilities":"*","mcpCapabilities":"*","sessionCapabilities":{"list":{},"delete":{},"title":{},"additionalDirectories":{},"systemPrompt":{},"resume":{},"close":{}}},"agentInfo":"*","authMethods":[]}}`)
	w.send(`1 session/new {"cwd":"/work","additionalDirectories":["/lib"],"mcpServers":[]}`)
	w.expect(`1 = {"sessionId":"$session","modes":` + modeList + `,"configOptions":` + settings + `}`)
	w.send(`2 session/set_mode {"sessionId":"$session","modeId":"code"}`)
	w.expect(`update "*"
		2 = {}`)
	w.send(`3 session/list {}`)
	w.expect(`3 = {"sessions":[]}`) // it is only kept when there is something in it
	w.names["$title"] = "Check a. Please."
	w.say("4", `Check  a.\u0020Please.\nNow.`)
	w.expect(titled)
	for !strings.Contains(w.skip(), `"id":4`) {
	}
	w.say("5", "Ask me.")
	for !strings.Contains(w.skip(), `"id":5`) {
	}

	// Another process continues.
	w = serve(t, a, o)
	w.names["$mode"], w.names["$effort"] = "ask", "low"
	w.begin(`{}`, `,"modes":`+modeList+`,"configOptions":`+settings)
	list, err := chats.List(t.Context(), "me")
	if err != nil || len(list) != 1 {
		t.Fatal(list, err)
	}
	w.names["$session"] = list[0].ID
	w.send(`2 session/list {"cwd":"/work"}`)
	w.expect(`2 = {"sessions":[{"sessionId":"$session","cwd":"/work","additionalDirectories":["/lib"],"title":"Check a. Please.","updatedAt":"*"}]}`)
	w.send(`3 session/list {"cwd":"/other"}`)
	w.expect(`3 = {"sessions":[]}`)
	w.names["$mode"] = "code"
	w.send(`4 session/load {"sessionId":"$session","cwd":"/work","mcpServers":[]}`)
	w.expect(`
		update {"sessionUpdate":"user_message_chunk","messageId":"$one","content":{"type":"text","text":"Check  a. Please.\nNow."}}
		update {"sessionUpdate":"agent_thought_chunk","messageId":"$two","content":{"type":"text","text":"Hm."}}
		update {"sessionUpdate":"agent_message_chunk","messageId":"$two","content":{"type":"text","text":"Let me look."}}
		update {"sessionUpdate":"tool_call","toolCallId":"call_read_file","title":"Read file a","name":"read_file","kind":"read","status":"pending","rawInput":{"path":"a"},"locations":[{"path":"/work/a"}]}
		update {"sessionUpdate":"tool_call","toolCallId":"call_update_plan","title":"Update plan","name":"update_plan","kind":"think","status":"pending","rawInput":"*"}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_read_file","status":"completed","content":[{"type":"content","content":{"type":"text","text":"` + "```\\ncontents of a\\n```" + `"}}]}
		update {"sessionUpdate":"tool_call_update","toolCallId":"call_update_plan","status":"completed","content":"*"}
		` + text("Looks good.") + `
		update {"sessionUpdate":"user_message_chunk","messageId":"*","content":{"type":"text","text":"Ask me."}}
		update {"sessionUpdate":"tool_call","toolCallId":"call_ask_user","title":"Ask user","name":"ask_user","kind":"think","status":"pending","rawInput":"*"}
		update {"sessionUpdate":"plan","entries":[{"content":"Look","priority":"medium","status":"completed"}]}
		4 = {"modes":` + modeList + `,"configOptions":` + settings + `}`)

	// The same without the messages. The call is shown in full when it goes on.
	w.send(`5 session/resume {"sessionId":"$session","cwd":"/work/","mcpServers":[]}`)
	w.expect(`5 = {"modes":` + modeList + `,"configOptions":` + settings + `}`)
	w.say("6", "Postgres")
	w.expect(`
		update {"sessionUpdate":"tool_call","toolCallId":"call_ask_user","title":"Ask user","name":"ask_user","kind":"think","status":"completed","rawInput":"*","content":"*"}
		` + text("All right.") + `6 = {"stopReason":"end_turn"}`)

	for _, test := range [][2]string{
		{`7 session/set_title {"sessionId":"$session","title":" A\n title "}`, `7 = {"title":"A title"}`},
		{`7 session/set_title {"sessionId":"$session","title":" "}`, `7 ! -32602 The title is empty`},
		{`7 session/list {"cwd":"work"}`, `7 ! -32602 Not an absolute path: \"work\"`},
		{`7 session/list {"cursor":"?"}`, `7 ! -32602 The cursor is invalid`},
		{`7 session/load {"sessionId":"$session","cwd":"work","mcpServers":[]}`, `7 ! -32602 Not an absolute path: \"work\"`},
		{`7 session/load {"sessionId":"$session","cwd":"/other","mcpServers":[]}`, `7 ! -32602 The session belongs to the directory /work`},
		{`7 session/delete {"sessionId":"$session"}`, `7 = {}`},
		{`7 session/delete {"sessionId":"$session"}`, `7 = {}`},
		{`7 session/load {"sessionId":"$session","cwd":"/work","mcpServers":[]}`, `{"jsonrpc":"2.0","id":7,"error":{"code":-32002,"message":"Resource not found","data":{"sessionId":"$session"}}}`},
		{`7 session/set_title {"sessionId":"$session","title":"x"}`, `{"jsonrpc":"2.0","id":7,"error":{"code":-32002,"message":"Resource not found","data":{"sessionId":"$session"}}}`},
		{`7 session/resume {"cwd":"/work","mcpServers":[]}`, `{"jsonrpc":"2.0","id":7,"error":{"code":-32002,"message":"Resource not found","data":{"sessionId":""}}}`},
	} {
		w.send(test[0])
		w.expect(test[1])
	}
}

// skip returns the next message.
func (w *wire) skip() string {
	w.t.Helper()
	line, err := w.lines.ReadString('\n')
	if err != nil {
		w.t.Fatal(err)
	}
	return line
}

// Sessions of others, and chats that are no sessions, do not exist.
func TestForeignChats(t *testing.T) {
	chats := &chat.Store{Data: &store.Memory{}}
	other := chat.New("you", "yours")
	other.Meta = map[string]any{"acp": map[string]any{"dir": "/work"}}
	plain := chat.New("me", "mine")
	for _, c := range []*chat.Chat{other, plain} {
		if err := chats.Save(t.Context(), c); err != nil {
			t.Fatal(err)
		}
	}
	w := serve(t, build(t, model()), Options{Chats: chats, Owner: "me"})
	w.begin(`{}`, ``)
	w.send(`2 session/list {}`)
	w.expect(`2 = {"sessions":[]}`)
	for _, id := range []string{"yours", "mine", "none", strings.Repeat("x", 300)} {
		for _, method := range []string{"load", "resume", "set_title"} {
			w.send(`3 session/` + method + ` {"sessionId":"` + id + `","cwd":"/work","mcpServers":[],"title":"x"}`)
			w.expect(`{"jsonrpc":"2.0","id":3,"error":{"code":-32002,"message":"Resource not found","data":{"sessionId":"` + id + `"}}}`)
		}
	}
	w.send(`4 session/delete {"sessionId":"yours"}`)
	w.expect(`4 = {}`)
	if _, err := chats.Load(t.Context(), "you", "yours"); err != nil {
		t.Errorf("the chat of somebody else: %v", err)
	}
}

func TestListPages(t *testing.T) {
	chats := &chat.Store{Data: &store.Memory{}}
	var want []string
	for i := range 250 {
		c := chat.New("", fmt.Sprintf("s%03d", i))
		c.Meta = map[string]any{"acp": map[string]any{"dir": "/work"}}
		if err := chats.Save(t.Context(), c); err != nil {
			t.Fatal(err)
		}
		want = append(want, c.ID)
	}
	s := &server{o: Options{Chats: chats}}
	var got []string
	in := &listRequest{}
	for pages := 1; ; pages++ {
		out, err := s.list(t.Context(), in)
		if err != nil {
			t.Fatal(err)
		}
		list := out.(*listResponse)
		for _, x := range list.Sessions {
			got = append(got, x.ID)
		}
		if in.Cursor = list.Next; in.Cursor == "" {
			if pages != 3 {
				t.Errorf("%d pages", pages)
			}
			break
		}
	}
	slices.Sort(got)
	if !slices.Equal(got, want) {
		t.Errorf("%d sessions: %v", len(got), got)
	}
	in.Cursor = base64.RawURLEncoding.EncodeToString([]byte("yesterday x"))
	if _, err := s.list(t.Context(), in); err == nil {
		t.Error("a cursor with a wrong time")
	}
}

// A title that is set before the first message is the one of the session.
func TestTitle(t *testing.T) {
	chats := &chat.Store{Data: &store.Memory{}}
	w := serve(t, build(t, model(agenttest.Text("Hi."))), Options{Chats: chats})
	w.begin(`{}`, ``)
	w.send(`2 session/set_title {"sessionId":"$session","title":"Mine"}`)
	w.expect(`2 = {"title":"Mine"}`)
	w.say("3", "Hi")
	w.names["$title"] = "Mine"
	w.expect(titled + text("Hi.") + `3 = {"stopReason":"end_turn"}`)
	list, err := chats.List(t.Context(), "")
	if err != nil || len(list) != 1 || list[0].Title != "Mine" || time.Since(list[0].Updated) > time.Hour {
		t.Errorf("%v, %v", list, err)
	}
}

// A call that was running when the program ended has failed, one that waits
// goes on waiting, and what must not be seen stays hidden.
func TestReplay(t *testing.T) {
	chats := &chat.Store{Data: &store.Memory{}}
	c := chat.New("", "s")
	c.Meta = map[string]any{"acp": map[string]any{"dir": "/work", "kinds": map[string]string{"read_file": "read"}}}
	call := func(name, id string) *llm.ToolCallPart {
		return &llm.ToolCallPart{Tool: name, CallID: id, Args: `{"path":"a"}`}
	}
	c.Conversation.Messages = llm.History{
		&llm.Request{Parts: []llm.RequestPart{&llm.SystemPart{Text: "x"}, &llm.UserPart{Content: []llm.Content{llm.Text("Hi"), &llm.File{MediaType: "image/png", Data: []byte("x")}}}}},
		&llm.Response{Parts: []llm.ResponsePart{&llm.CompactionPart{Summary: "It was long."}, call("read_file", "1"), call("secret", "2"), call("hidden", "3"),
			&llm.NativeCallPart{Tool: "hidden", CallID: "4"}, &llm.SpeechPart{Transcript: "Yes."}, call("read_file", "1")}},
		&llm.Request{Parts: []llm.RequestPart{
			&llm.ToolResultPart{Tool: "secret", CallID: "2", Text: "password"}, &llm.ToolResultPart{Tool: "hidden", CallID: "3", Text: "password"},
		}},
	}
	if err := chats.Save(t.Context(), c); err != nil {
		t.Fatal(err)
	}
	w := serve(t, build(t, model()), Options{Chats: chats, Visibility: func(name string) ui.Visibility {
		return map[string]ui.Visibility{"secret": ui.Redacted, "hidden": ui.Private}[name]
	}})
	w.begin(`{"session":{"compaction":{}}}`, ``)
	w.send(`2 session/load {"sessionId":"s","cwd":"/work","mcpServers":[]}`)
	w.names["$session"] = "s"
	w.expect(`
		update {"sessionUpdate":"user_message_chunk","messageId":"$m","content":{"type":"text","text":"Hi"}}
		update {"sessionUpdate":"user_message_chunk","messageId":"$m","content":{"type":"image","data":"eA==","mimeType":"image/png"}}
		update {"sessionUpdate":"compaction_update","compactionId":"*","status":"completed","summary":[{"type":"text","text":"It was long."}]}
		update {"sessionUpdate":"tool_call","toolCallId":"1","title":"Read file a","name":"read_file","kind":"read","status":"pending","rawInput":{"path":"a"},"locations":[{"path":"/work/a"}]}
		update {"sessionUpdate":"tool_call","toolCallId":"2","title":"Secret a","name":"secret","kind":"other","status":"pending","rawInput":{"path":"a"}}
		` + text("Yes.") + `
		update {"sessionUpdate":"tool_call_update","toolCallId":"2","status":"completed","content":[{"type":"content","content":{"type":"text","text":"` + ui.RedactedText + `"}}]}
		update {"sessionUpdate":"tool_call_update","toolCallId":"1","status":"failed"}
		2 = {}`)
}

func TestLoadTwiceAtOnce(t *testing.T) {
	chats := &chat.Store{Data: &store.Memory{}}
	c := chat.New("", "s")
	c.Meta = map[string]any{"acp": map[string]any{"dir": "/work"}}
	if err := chats.Save(t.Context(), c); err != nil {
		t.Fatal(err)
	}
	closed := make(chan bool, 2)
	var both sync.WaitGroup
	both.Add(2)
	w := serve(t, build(t, model()), Options{Chats: chats, Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
		s.Cleanup(func() { closed <- true })
		both.Done()
		both.Wait()
		return nil, nil
	}})
	w.send(`0 initialize {"protocolVersion":1}
		1 session/load {"sessionId":"s","cwd":"/work","mcpServers":[]}
		2 session/load {"sessionId":"s","cwd":"/work","mcpServers":[]}`)
	for range 3 {
		if got := w.skip(); !strings.Contains(got, `"result"`) {
			t.Error(got)
		}
	}
	<-closed // the one that was replaced
	w.send(`3 session/close {"sessionId":"s"}`)
	w.expect(`3 = {}`)
	<-closed
}

func TestCleanup(t *testing.T) {
	var order []string
	var session *Session
	w := serve(t, build(t, model()), Options{Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
		session = s
		s.Cleanup(func() { order = append(order, "first") })
		s.Cleanup(func() { order = append(order, "second") })
		if s.Dir == "/bad" {
			return nil, ErrLoginRequired
		}
		return nil, nil
	}})
	w.begin(`{}`, ``)
	w.send(`2 session/close {"sessionId":"$session"}`)
	w.expect(`2 = {}`)
	session.Cleanup(func() { order = append(order, "late") })
	w.send(`3 session/new {"cwd":"/bad","mcpServers":[]}`)
	w.expect(`3 ! -32000 Authentication required`)
	if got := strings.Join(order, " "); got != "second first late second first" {
		t.Errorf("cleanup: %s", got)
	}
	// A turn cannot begin in a session that is being closed.
	if _, _, err := session.begin(t.Context()); err == nil {
		t.Error("a turn in a closed session")
	}
}
