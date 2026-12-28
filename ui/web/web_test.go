package web

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/ui"
	"github.com/ventrion/dachs/ui/vercel"
)

func model(steps ...agenttest.Step) *agenttest.Model {
	m := agenttest.Script(steps...)
	m.ModelInfo.Profile.NativeTools = []string{native.KindWebSearch}
	return m
}

func build(t *testing.T, m llm.Model, opts ...agent.Option) *agent.Agent[string] {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// ask sends a request to h and returns the answer.
func ask(h http.Handler, method, url, body string, header ...string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, url, strings.NewReader(body))
	if body != "" {
		r.Header.Set("Content-Type", "application/json")
	}
	for i := 0; i < len(header); i += 2 {
		r.Header.Set(header[i], header[i+1])
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w
}

const local = "http://localhost:7932"

func say(text, extra string) string {
	return `{"id":"c1","trigger":"submit-message","messages":[{"id":"u1","role":"user","parts":[{"type":"text","text":"` + text + `"}]}]` + extra + `}`
}

func TestPage(t *testing.T) {
	h := Handler(build(t, model()), Options{})
	w := ask(h, "GET", local+"/", "")
	page, policy := w.Body.String(), w.Header().Get("Content-Security-Policy")
	if w.Code != 200 || !strings.HasPrefix(page, "<!doctype html>") || strings.Contains(page, "/* style.css */") || strings.Contains(page, "/* script.js */") {
		t.Fatalf("status %d:\n%.300s", w.Code, page)
	}
	for _, want := range []string{"default-src 'none'", "script-src 'sha256-", "connect-src 'self'", "frame-ancestors 'none'", "require-trusted-types-for 'script'"} {
		if !strings.Contains(policy, want) {
			t.Errorf("the policy lacks %s: %s", want, policy)
		}
	}
	if strings.Contains(policy, "unsafe") {
		t.Errorf("the policy allows something unsafe: %s", policy)
	}
	// Nothing that turns text into markup or code may get into the page.
	for _, bad := range []string{"innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "DOMParser", "eval(", "new Function", "srcdoc", "https://cdn", "<link rel=\"stylesheet"} {
		if strings.Contains(page, bad) {
			t.Errorf("the page contains %s", bad)
		}
	}
	for path, want := range map[string]int{"/nothing": 404, "/api/chats": 404, "/api/chats/x": 404, "/api/health": 200} {
		if w := ask(h, "GET", local+path, ""); w.Code != want {
			t.Errorf("%s: status %d, want %d", path, w.Code, want)
		}
	}
}

func TestHosts(t *testing.T) {
	for _, c := range []struct {
		host  string
		names []string
		want  bool
	}{
		{"127.0.0.1:7932", nil, true},
		{"192.168.1.5", nil, true},
		{"[::1]:7932", nil, true},
		{"[::1]", nil, true},
		{"localhost", nil, true},
		{"LOCALHOST.:80", nil, true},
		{"my-app.localhost:7932", nil, true},
		{"", nil, false},
		{"evil.example", nil, false},
		{"localhost.evil.example", nil, false},
		{"127.0.0.1.evil.example", nil, false},
		{"notlocalhost", nil, false},
		{"ui.example.com:443", []string{"UI.example.com"}, true},
		{"ui.example.com.", []string{"ui.example.com"}, true},
		{"example.com", []string{"*.example.com"}, false},
		{"a.b.example.com", []string{"*.example.com"}, true},
		{"evilexample.com", []string{"*.example.com"}, false},
		{"evilexample.com", []string{"*example.com"}, false},
		{"anything.example", []string{"*"}, true},
		{"", []string{"*"}, true},
	} {
		if got := allowed(c.host, c.names); got != c.want {
			t.Errorf("host %q with %q: %v", c.host, c.names, got)
		}
	}
	m := model(agenttest.Text("Hi"))
	h := Handler(build(t, m), Options{})
	for _, path := range []string{"/", "/api/health", "/api/configure", "/api/chat"} {
		if w := ask(h, "GET", "http://rebound.example"+path, ""); w.Code != http.StatusMisdirectedRequest || !strings.Contains(w.Body.String(), "Options.Hosts") {
			t.Errorf("%s: status %d %s", path, w.Code, w.Body)
		}
	}
	if w := ask(h, "POST", "http://rebound.example/api/chat", say("x", "")); w.Code != http.StatusMisdirectedRequest || len(m.Prompts()) > 0 {
		t.Errorf("status %d", w.Code)
	}
}

func TestCrossOrigin(t *testing.T) {
	m := model(agenttest.Text("Hi"))
	h := Handler(build(t, m), Options{})
	w := ask(h, "OPTIONS", local+"/api/chat", "", "Origin", "https://evil.example", "Access-Control-Request-Method", "POST")
	for name := range w.Header() {
		if strings.HasPrefix(name, "Access-Control-") {
			t.Errorf("another origin is given %s", name)
		}
	}
	for _, kind := range []string{"text/plain", "application/x-www-form-urlencoded", "multipart/form-data", ""} {
		r := httptest.NewRequest("POST", local+"/api/chat", strings.NewReader(say("x", "")))
		if kind != "" {
			r.Header.Set("Content-Type", kind)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != http.StatusUnsupportedMediaType || len(m.Prompts()) > 0 {
			t.Errorf("%q: status %d", kind, w.Code)
		}
	}
}

func TestChoices(t *testing.T) {
	plain := agenttest.Script(agenttest.Text("plain"))
	plain.ModelInfo = llm.Info{Provider: "p", Name: "small"}
	smart := model(agenttest.Text("smart"), agenttest.Text("smart"), agenttest.Text("smart"))
	smart.ModelInfo.Name = "big"
	smart.ModelInfo.Profile.Thinking = true
	var extra []string
	o := Options{
		Title:        "Desk",
		Models:       []Model{{Model: plain}, {Name: "Smart", Model: smart}, {Name: "Smart", Model: smart}},
		Efforts:      []llm.Effort{llm.EffortLow, llm.EffortHigh},
		Tools:        []llm.NativeTool{&native.WebSearch{}, &native.CodeExecution{}},
		Instructions: "Be brief.",
		Run: func(_ *http.Request, in *vercel.Request) ([]agent.Option, error) {
			if in.ID == "forbidden" {
				return nil, ui.Refuse(403, "Not yours.")
			}
			extra = append(extra, in.ID)
			return []agent.Option{agent.Instructions("Be kind.")}, nil
		},
	}
	own := model(agenttest.Text("own"))
	h := Handler(build(t, own, agent.Name("desk")), o)
	if got := strings.TrimSpace(ask(h, "GET", local+"/api/configure", "").Body.String()); got != `{"title":"Desk","models":[`+
		`{"id":"","name":"Default","builtinTools":["web_search","code_execution"],"thinking":true},`+
		`{"id":"small","name":"small","builtinTools":[],"thinking":false},`+
		`{"id":"Smart","name":"Smart","builtinTools":["web_search"],"thinking":true},`+
		`{"id":"Smart (2)","name":"Smart (2)","builtinTools":["web_search"],"thinking":true}],`+
		`"builtinTools":[{"id":"web_search","name":"Web search"},{"id":"code_execution","name":"Code execution"}],`+
		`"efforts":["low","high"],"stored":false,"maxBytes":33554432}` {
		t.Errorf("configuration: %s", got)
	}

	if w := ask(h, "POST", local+"/api/chat", say("Hi", "")); !strings.Contains(w.Body.String(), `"own"`) || len(own.Prompts()) != 1 {
		t.Errorf("status %d %s", w.Code, w.Body)
	}
	w := ask(h, "POST", local+"/api/chat", say("Hi", `,"model":"Smart","builtinTools":["web_search","web_search"],"effort":"high"`))
	if len(smart.Prompts()) != 1 {
		t.Fatalf("status %d %s", w.Code, w.Body)
	}
	p := smart.Prompts()[0]
	if len(p.NativeTools) != 1 || p.Settings.Thinking != llm.EffortHigh || !strings.Contains(p.SystemText(), "Be brief.") || !strings.Contains(p.SystemText(), "Be kind.") {
		t.Errorf("native tools %v, thinking %q, system prompt %q", p.NativeTools, p.Settings.Thinking, p.SystemText())
	}
	if !slices.Equal(extra, []string{"c1", "c1"}) {
		t.Errorf("Run was called for %q", extra)
	}
	for body, want := range map[string]int{
		say("Hi", `,"model":"openai:gpt-expensive"`):                 400,
		say("Hi", `,"builtinTools":["shell"]`):                       400,
		say("Hi", `,"effort":"max"`):                                 400,
		say("Hi", `,"model":7`):                                      400,
		strings.Replace(say("Hi", ""), `"c1"`, `"forbidden"`, 1):     403,
		`{"id":"c1","trigger":"submit-message","messages":"nothing"`: 400,
	} {
		if w := ask(h, "POST", local+"/api/chat", body); w.Code != want {
			t.Errorf("%s: status %d, want %d: %s", body, w.Code, want, w.Body)
		}
	}
	small := Handler(build(t, model()), Options{Options: ui.Options{MaxBytes: 100}})
	if w := ask(small, "POST", local+"/api/chat", say(strings.Repeat("x", 200), "")); w.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("an oversized body has status %d", w.Code)
	}
	if got := ask(Handler(build(t, model(), agent.Name("desk")), Options{}), "GET", local+"/api/configure", "").Body.String(); !strings.Contains(got, `"title":"desk"`) || strings.Contains(got, "null") {
		t.Errorf("configuration: %s", got)
	}
}

// broken is a store that has failed.
type broken struct{ store.Memory }

func (*broken) Get(context.Context, string) (store.Item, error) {
	return store.Item{}, errors.New("password=hunter2 refused")
}

func TestStoredChats(t *testing.T) {
	o := Options{Options: ui.Options{
		Chats: &chat.Store{Data: &store.Memory{}},
		Owner: func(r *http.Request) (string, error) {
			if user := r.Header.Get("User"); user != "" {
				return user, nil
			}
			return "", ui.Refuse(401, "Sign in.")
		},
	}}
	h := Handler(build(t, model(agenttest.Text("One"), agenttest.Text("Two"))), o)
	if w := ask(h, "POST", local+"/api/chat", say("Hello there", ""), "User", "ann"); w.Code != 200 {
		t.Fatalf("status %d %s", w.Code, w.Body)
	}
	ask(h, "POST", local+"/api/chat", strings.Replace(say("Later", ""), `"c1"`, `"c2"`, 1), "User", "ann")
	get := func(user, path string) (int, []byte) {
		w := ask(h, "GET", local+path, "", "User", user)
		return w.Code, w.Body.Bytes()
	}
	var list []chatInfo
	if _, body := get("ann", "/api/chats"); jsonx.Unmarshal(body, &list) != nil || len(list) != 2 || list[0].ID != "c2" || list[1].ID != "c1" || list[1].Updated.IsZero() || list[1].Messages != nil {
		t.Errorf("chats: %s", body)
	}
	var one chatInfo
	if _, body := get("ann", "/api/chats/c1"); jsonx.Unmarshal(body, &one) != nil || len(one.Messages) != 2 || one.Messages[0].ID != "u1" || one.Messages[1].Role != "assistant" {
		t.Errorf("chat: %s", body)
	}
	// Nobody reaches the chats of others.
	if status, body := get("bob", "/api/chats"); status != 200 || strings.TrimSpace(string(body)) != "[]" {
		t.Errorf("status %d %s", status, body)
	}
	if status, _ := get("bob", "/api/chats/c1"); status != 404 {
		t.Errorf("status %d", status)
	}
	if status, _ := get("", "/api/chats"); status != 401 {
		t.Errorf("status %d", status)
	}
	ask(h, "DELETE", local+"/api/chats/c1", "", "User", "bob")
	if status, _ := get("ann", "/api/chats/c1"); status != 200 {
		t.Error("someone else has deleted the chat")
	}
	if w := ask(h, "DELETE", local+"/api/chats/c1", "", "User", "ann"); w.Code != 200 {
		t.Errorf("status %d %s", w.Code, w.Body)
	}
	if status, _ := get("ann", "/api/chats/c1"); status != 404 {
		t.Errorf("status %d after deleting", status)
	}

	o.Chats = &chat.Store{Data: &broken{}}
	h = Handler(build(t, model()), o)
	if status, body := get("ann", "/api/chats/c1"); status != 500 || strings.Contains(string(body), "hunter2") {
		t.Errorf("status %d %s", status, body)
	}
}

func TestDisconnect(t *testing.T) {
	stopped := make(chan error, 1)
	started := make(chan bool, 1)
	m := agenttest.Func(func(ctx context.Context, _ *llm.Prompt) (*llm.Response, error) {
		started <- true
		<-ctx.Done()
		stopped <- ctx.Err()
		return nil, ctx.Err()
	})
	s := httptest.NewServer(Handler(build(t, m), Options{}))
	defer s.Close()
	ctx, cancel := context.WithCancel(t.Context())
	r, _ := http.NewRequestWithContext(ctx, "POST", s.URL+"/api/chat", strings.NewReader(say("Hi", "")))
	r.Header.Set("Content-Type", "application/json")
	go func() { <-started; cancel() }()
	if resp, err := http.DefaultClient.Do(r); err == nil {
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
	}
	if err := <-stopped; !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
}
