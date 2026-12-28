package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	xterm "golang.org/x/term"

	"github.com/ventrion/dachs/a2a"
	"github.com/ventrion/dachs/acp"
	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/permit"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/mcp"
)

// fake is the model that "-m fake:x" stands for.
var fake llm.Model

func init() {
	llm.Register("fake", func(string) (llm.Model, error) {
		if fake == nil {
			return nil, errors.New("no model")
		}
		return fake, nil
	})
}

func TestMain(m *testing.M) {
	if os.Getenv("DACHS_TEST_SERVE") != "" { // see TestServe
		fake = agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			return agenttest.Text("You said: "+p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Text())(ctx, p)
		})
		if os.Getenv("DACHS_TEST_SERVE") == "files" { // see TestAgentOfEditor
			fake = agenttest.Script(write("hello.txt", "Hello\n"), agenttest.Text("Written."))
		}
		main()
		return
	}
	os.Exit(m.Run())
}

type session struct {
	t         *testing.T
	dir, data string
}

func newSession(t *testing.T) *session { return &session{t, t.TempDir(), t.TempDir()} }

// run calls the program with something to read.
func (s *session) run(input string, args ...string) (string, error) {
	s.t.Helper()
	var out bytes.Buffer
	c := &command{in: strings.NewReader(input), out: &out, err: &out, env: func(string) string { return "" }}
	verb := []string{}
	if len(args) > 0 && args[0] == "web" {
		verb, args = args[:1], args[1:]
	}
	err := c.run(s.t.Context(), append(append(verb, "-data", s.data, "-C", s.dir), args...))
	return out.String(), err
}

func (s *session) want(want string, input string, args ...string) {
	s.t.Helper()
	got, err := s.run(input, args...)
	if err != nil {
		s.t.Fatal(err)
	}
	if want = strings.TrimPrefix(want, "\n"); got != want {
		s.t.Errorf("got\n%s\nwant\n%s", got, want)
	}
}

func write(path, text string) agenttest.Step {
	return agenttest.Call("write_file", fmt.Sprintf(`{"path":%q,"content":%q}`, path, text))
}

func TestCode(t *testing.T) {
	s := newSession(t)
	fake = agenttest.Script(
		write("a.txt", "one\n"), agenttest.Call("run_command", `{"command":"cat a.txt"}`), agenttest.Text("Done."),
		agenttest.Call("run_command", `{"command":"cat a.txt"}`), agenttest.Text("Again."),
		write("b.txt", "two\n"), agenttest.Text("And b."))
	got, err := s.run("Write a.\nyes\nalways\n/mode\n/mode edits\n/mode odd\n/model\n/model fake:y\n/model nobody:x\n", "-m", "fake:x", "-code")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"write_file\n  path: a.txt\n  content: one\n  Calls of write_file need approval.\nAllow this? Type yes, no or always",
		"    +one\n", "run_command\n  command: cat a.txt\n", "instead:     one\n", "Done.\n",
		"> The mode is careful.\n> The mode is edits now.\n> the mode is one of", "> which one?", "> From now on it is fake:y.\n",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("%q is missing in\n%s", want, got)
		}
	}
	if data, _ := os.ReadFile(filepath.Join(s.dir, "a.txt")); string(data) != "one\n" {
		t.Errorf("the file has %q", data)
	}

	// The command was allowed for good, and the last chat goes on.
	if got, err := s.run("", "-m", "fake:x", "-code", "-c", "Once", "more"); err != nil || strings.Contains(got, "Allow") || !strings.HasSuffix(got, "Again.\n") {
		t.Errorf("%v\n%s", err, got)
	}
	prompts := fake.(*agenttest.Model).Prompts()
	if n := len(prompts[4].Messages); n != 9 {
		t.Errorf("the model saw %d messages", n)
	}
	if got, err := s.run("", "-m", "fake:x", "-code", "-mode", "edits", "Write b"); err != nil || strings.Contains(got, "Allow") {
		t.Errorf("%v\n%s", err, got)
	}
}

func TestPrint(t *testing.T) {
	s := newSession(t)
	fake = agenttest.Script(write("a", "x"), agenttest.Text("I may not."), agenttest.Text("Short."))
	s.want("I may not.\n", "", "-m", "fake:x", "-code", "-p", "Write a")
	if _, err := os.Stat(filepath.Join(s.dir, "a")); err == nil {
		t.Error("the file was written")
	}
	s.want("Short.\n", "some\ntext\n", "-m", "fake:x", "-p", "Sum", "up:", "-")
	p := fake.(*agenttest.Model).Prompts()
	if text := p[2].Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Text(); text != "Sum up:\n\nsome\ntext" {
		t.Errorf("%q", text)
	}
}

func TestAgentFile(t *testing.T) {
	s := newSession(t)
	file := filepath.Join(s.dir, "agent.yaml")
	text := "name: judge\nmodel: fake:x\ninstructions: Be fair.\noutput:\n  type: object\n  properties:\n    fair: {type: boolean}\n  required: [fair]\n"
	if err := os.WriteFile(file, []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
	m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		if len(p.Instructions) == 0 || p.Instructions[0].Text != "Be fair." {
			return nil, errors.New("no instructions")
		}
		if len(p.Tools) > 0 {
			return agenttest.Call(p.Tools[len(p.Tools)-1].Name, `{"fair":true}`)(ctx, p)
		}
		return agenttest.Text(`{"fair":true}`)(ctx, p)
	})
	fake = m
	s.want("{\n\t\"fair\": true\n}\n", "", "-a", file, "-p", "Judge")
	s.want("{\n\t\"fair\": true\n}\n", "", "-a", file, "-m", "fake:y", "Judge")
}

// Programs of the model need the same approvals as its calls.
func TestPrograms(t *testing.T) {
	s := newSession(t)
	file := filepath.Join(t.TempDir(), "agent.yaml")
	if err := os.WriteFile(file, []byte("model: fake:x\nuse:\n  - coder\n  - code: {save: approved}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	program := "for name in [\"a\", \"b\"]:\n    write_file(path=name, content=name)\nlen(find_files(pattern=\"*\"))"
	args, _ := json.Marshal(map[string]string{"code": program})
	fake = agenttest.Script(agenttest.Call("run_code", string(args)), agenttest.Text("Done."))
	got, err := s.run("Write two files.\nyes\nyes\n", "-a", file)
	if err != nil || strings.Count(got, "Allow this?") != 2 || !strings.HasSuffix(strings.TrimRight(got, "> \n"), "Done.") {
		t.Errorf("%v\n%s", err, got)
	}
	for _, name := range []string{"a", "b"} {
		if data, _ := os.ReadFile(filepath.Join(s.dir, name)); string(data) != name {
			t.Errorf("%s has %q", name, data)
		}
	}
	for _, tl := range fake.(*agenttest.Model).Prompts()[0].Tools {
		if tl.Name == "write_file" {
			t.Error("the model sees the tool that programs call")
		}
	}
}

func TestOnline(t *testing.T) {
	s := newSession(t)
	tools := func(want ...string) {
		t.Helper()
		m := agenttest.Script(agenttest.Text("Yes."))
		fake = m
		s.want("Yes.\n", "", "-m", "fake:x", "-web", map[bool]string{true: "duckduckgo", false: "none"}[len(want) == 2], "-p", "Can you read the web?")
		var got []string
		for _, x := range m.Prompts()[0].Tools {
			got = append(got, x.Name)
		}
		if !slices.Equal(got, want) {
			t.Errorf("%q instead of %q", got, want)
		}
	}
	tools("web_fetch")
	tools("web_search", "web_fetch")
	if _, err := s.run("", "-m", "fake:x", "-web", "altavista", "-p", "Hi"); err == nil {
		t.Error("no error for a service that does not exist")
	}
}

func TestErrors(t *testing.T) {
	s := newSession(t)
	fake = nil
	file := filepath.Join(s.dir, "bad.yaml")
	if err := os.WriteFile(file, []byte("nonsense: 1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	for want, args := range map[string][]string{
		"which model":     {"Hi"},
		"no model":        {"-m", "fake:x", "Hi"},
		"nonsense":        {"-m", "fake:x", "-a", file, "Hi"},
		"missing.json":    {"-m", "fake:x", "-a", filepath.Join(s.dir, "missing.json")},
		"mode is one of":  {"-m", "fake:x", "-mode", "x", "Hi"},
		"needs a message": {"-p"},
		"no message":      {"web", "Hi"},
		"not defined":     {"-nope"},
	} {
		if _, err := s.run("", args...); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", want, err)
		}
	}
	fake = agenttest.Script()
	if _, err := s.run("", "-m", "fake:x", "-c"); err == nil || !strings.Contains(err.Error(), "no chat") {
		t.Error(err)
	}
}

func TestLists(t *testing.T) {
	var out bytes.Buffer
	c := &command{out: &out, err: &out}
	if err := c.run(t.Context(), []string{"models", "anthropic:", "Haiku"}); err != nil || !strings.Contains(out.String(), "anthropic:claude-haiku") || !strings.Contains(out.String(), "per million") || strings.Contains(out.String(), "sonnet") {
		t.Errorf("%v\n%s", err, out.String())
	}
	if err := c.run(t.Context(), []string{"models", "nothing like it"}); err == nil {
		t.Error("no error")
	}
	out.Reset()
	if err := c.run(t.Context(), []string{"schema"}); err != nil || !strings.Contains(out.String(), `"mcp"`) || !strings.Contains(out.String(), `"coder"`) {
		t.Errorf("%v\n%.300s", err, out.String())
	}
}

func TestWeb(t *testing.T) {
	fake = agenttest.Script()
	url := serving(t, "web")
	resp, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	page, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 || !strings.Contains(string(page), "assistant") {
		t.Errorf("%s\n%.300s", resp.Status, page)
	}
}

// Documents that are uploaded become text if the model reads nothing else.
func TestDocuments(t *testing.T) {
	m := agenttest.Script(agenttest.Text("Two."))
	m.ModelInfo.Profile.InputTypes = nil
	fake = m
	s := newSession(t)
	c := &command{model: "fake:x", dir: s.dir, data: s.data, env: func(string) string { return "" }}
	a, err := c.assistant(t.Context(), true)
	if err != nil {
		t.Fatal(err)
	}
	mail := &llm.File{Name: "order.eml", MediaType: llm.MediaTypeByName("order.eml"), Data: []byte("Subject: Order\r\n\r\nTwo cakes, please.\r\n")}
	if _, err := agent.Must(agent.New[string](nil, a.options...)).Run(t.Context(), "How many?", agent.Attach(mail)); err != nil {
		t.Fatal(err)
	}
	u := m.Prompts()[0].Messages[0].(*llm.Request).Parts[0].(*llm.UserPart)
	if f, ok := u.Content[1].(*llm.File); !ok || !strings.HasPrefix(f.MediaType, "text/") || !strings.Contains(string(f.Data), "Two cakes, please.") {
		t.Errorf("the model got %v", u.Content)
	}
}

func TestAgentServer(t *testing.T) {
	fake = agenttest.Script(agenttest.Text("Hello to you"))
	url := serving(t, "a2a")
	m := agenttest.Script(agenttest.Call("colleague", `{"message":"Hello"}`), agenttest.Text("ok"))
	colleague := (&a2a.Client{URL: url}).Tool("colleague", "Asks a colleague.")
	if _, err := agent.Must(agent.New[string](m, agent.Tools(colleague))).Run(t.Context(), "Go"); err != nil {
		t.Fatal(err)
	}
	if r := m.Prompts()[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); !strings.Contains(r.Text, "Hello to you") {
		t.Errorf("%+v", r)
	}
	r, _ := http.NewRequestWithContext(t.Context(), "GET", url+a2a.CardPath[1:], nil)
	for host, status := range map[string]int{"localhost:1": 200, "[::1]:1": 200, "rebound.example.com": 421} {
		r.Host = host
		resp, err := http.DefaultClient.Do(r)
		if err != nil {
			t.Fatal(err)
		}
		if resp.Body.Close(); resp.StatusCode != status {
			t.Errorf("%s: %s", host, resp.Status)
		}
	}
}

// serving starts a server, which has to end at the end of the test, and returns
// its address.
func serving(t *testing.T, verb string) string {
	r, w := io.Pipe()
	c := &command{out: io.Discard, err: w, env: func(string) string { return "" }}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	data := t.TempDir()
	go func() { done <- c.run(ctx, []string{verb, "-m", "fake:x", "-data", data, "-listen", "127.0.0.1:0"}) }()
	t.Cleanup(func() {
		cancel()
		select {
		case err := <-done:
			if err != nil {
				t.Error(err)
			}
		case <-time.After(10 * time.Second):
			t.Error("it does not end")
		}
	})
	var what, url string
	if _, err := fmt.Fscanf(r, "The %s is at %s Ctrl+C ends it.\n", &what, &url); err != nil {
		t.Fatal(err)
	}
	return strings.TrimSuffix(url, ".")
}

// TestServe uses this program from an agent, over MCP.
func TestServe(t *testing.T) {
	cmd := exec.Command(os.Args[0], "mcp", "-m", "fake:x", "-data", t.TempDir())
	cmd.Env = append(os.Environ(), "DACHS_TEST_SERVE=1")
	server := &mcp.Server{Command: cmd}
	defer server.Close()
	m := agenttest.Script(agenttest.Call("assistant", `{"prompt":"Hello"}`), agenttest.Text("ok"))
	if _, err := agent.Must(agent.New[string](m, agent.Tools(server))).Run(t.Context(), "Go"); err != nil {
		t.Fatal(err)
	}
	if r := m.Prompts()[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); r.Text != "You said: Hello" {
		t.Errorf("%+v", r)
	}
}

func TestEditor(t *testing.T) {
	var out bytes.Buffer
	keys := strings.NewReader("ab\x7fc\r" + "\x1b[200~one\rtwo\r\x1b[201~three\r" + "\x04")
	terminal := xterm.NewTerminal(struct {
		io.Reader
		io.Writer
	}{keys, &out}, "")
	for _, want := range []string{"ac", "one\ntwo\nthree"} {
		if got, err := lines(terminal, "> "); got != want || err != nil {
			t.Errorf("%q, %v instead of %q", got, err, want)
		}
	}
	if _, err := lines(terminal, "> "); err != io.EOF {
		t.Error(err)
	}
	if editor(os.Stdin, os.Stdout) != nil {
		if info, _ := os.Stdin.Stat(); info.Mode()&os.ModeCharDevice == 0 {
			t.Error("an editor without a terminal")
		}
	}
}

func TestAgentOfEditor(t *testing.T) {
	dir := t.TempDir()
	cmd := exec.Command(os.Args[0], "acp", "-m", "fake:x", "-code", "-data", t.TempDir())
	cmd.Env = append(os.Environ(), "DACHS_TEST_SERVE=files")
	var asked []string
	helper := &acp.Agent{Command: cmd, Permit: func(_ context.Context, p *acp.Permission) (string, error) {
		asked = append(asked, p.Call.Title)
		return p.Allow(), nil
	}}
	defer helper.Close()
	thread, err := helper.Open(t.Context(), acp.ThreadOptions{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	reply, err := thread.Run(t.Context(), "Write a file")
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "hello.txt"))
	if err != nil || string(data) != "Hello\n" || reply.Text != "Written." || len(asked) != 1 {
		t.Errorf("%q, %v, %+v, asked %q", data, err, reply, asked)
	}
	for _, mode := range []string{"careful", "unattended", "read_only"} {
		if v := modeSetting(permit.Mode(mode)).Values; v[0].ID != mode || !slices.ContainsFunc(v, func(v acp.Value) bool { return v.ID == "careful" }) {
			t.Errorf("%s: %+v", mode, v)
		}
	}
	all, err := servers(t.Context(), &acp.Session{Dir: dir}, []acp.MCPServer{
		{Name: "a", Command: "x", Args: []string{"y"}, Env: map[string]string{"K": "v"}}, {Name: "b", URL: "https://example.com", Header: map[string]string{"X-Key": "1"}},
	})
	if s := all.(mcp.Servers); err != nil || len(s) != 2 || s[0].Command.Dir != dir || !slices.Contains(s[0].Command.Env, "K=v") || s[1].Header.Get("X-Key") != "1" {
		t.Errorf("%+v, %v", s, err)
	}
}
