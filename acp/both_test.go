package acp

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
	"github.com/ventrion/dachs/workspace/workspacetest"
)

// join returns a client for an agent that is served by this package.
func join(t *testing.T, a *agent.Agent[string], o Options, c *Agent) *Agent {
	t.Helper()
	served := make(chan error, 1)
	c.Connect = func(context.Context) (io.ReadWriteCloser, error) {
		here, there := net.Pipe()
		o.In, o.Out = there, there
		go func() { served <- Serve(t.Context(), a, o); there.Close() }()
		return here, nil
	}
	t.Cleanup(func() {
		if c.Close(); c.link != nil {
			<-served
		}
	})
	return c
}

func openThread(t *testing.T, c *Agent, o ThreadOptions) *Thread {
	t.Helper()
	thread, err := c.Open(t.Context(), o)
	if err != nil {
		t.Fatal(err)
	}
	return thread
}

// The workspace that works through an editor has to do what every other does.
func TestWorkspace(t *testing.T) {
	workspacetest.Run(t, func(t *testing.T) workspace.Workspace {
		var ws workspace.Workspace
		dir := t.TempDir()
		c := join(t, build(t, model()), Options{Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
			ws = s.Workspace(nil)
			return nil, nil
		}}, &Agent{Workspace: &workspace.Local{Dir: dir}})
		openThread(t, c, ThreadOptions{})
		return ws
	})
}

// editor is a workspace with a file that has unsaved changes.
type editor struct {
	workspace.Workspace
	unsaved map[string]string
	written []string
}

func (e *editor) Open(ctx context.Context, name string) (fs.File, error) {
	if text, ok := e.unsaved[filepath.Base(name)]; ok {
		m := &workspace.Memory{}
		if err := m.WriteFile(ctx, "x", []byte(text), 0o644); err != nil {
			return nil, err
		}
		return m.Open(ctx, "x")
	}
	return e.Workspace.Open(ctx, name)
}

func (e *editor) WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode) error {
	e.written = append(e.written, filepath.Base(name))
	delete(e.unsaved, filepath.Base(name))
	return e.Workspace.WriteFile(ctx, name, data, perm)
}

// write creates a file.
func write(t *testing.T, dir, name, text string) string {
	t.Helper()
	file := filepath.Join(dir, name)
	if err := os.WriteFile(file, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return file
}

// A coding agent works on the buffers of the editor, and asks before it changes
// something.
func TestFilesInAnEditor(t *testing.T) {
	dir := t.TempDir()
	a, b := write(t, dir, "a.txt", "one\ntwo\nthree\n"), filepath.Join(dir, "sub", "b.txt")
	host := &editor{Workspace: &workspace.Local{Dir: dir}, unsaved: map[string]string{"a.txt": "one\nTWO\nthree\n"}}
	m := model(
		agenttest.Call("read_file", `{"path":"a.txt"}`),
		agenttest.Parts(agenttest.ToolCall("edit_file", `{"path":"a.txt","edits":[{"old_text":"TWO","new_text":"2"}]}`), agenttest.ToolCall("write_file", `{"path":"sub/b.txt","content":"new\n"}`)),
		agenttest.Call("grep", `{"pattern":"2"}`),
		agenttest.Call("delete_file", `{"path":"a.txt"}`),
		agenttest.Text("Done."))
	var asked []string
	c := join(t, build(t, m), Options{Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
		return []agent.Option{files.New(s.Workspace(nil), files.Options{Approve: files.Changes})}, nil
	}}, &Agent{Workspace: host, Permit: func(_ context.Context, p *Permission) (string, error) {
		asked = append(asked, (&Update{Call: &p.Call}).show())
		if p.Call.Kind == Delete {
			return "", nil
		}
		return p.Allow(), nil
	}})
	got := <-stream(t.Context(), openThread(t, c, ThreadOptions{Dir: dir}), "Go")
	if got.err != nil {
		t.Fatal(got.err)
	}
	if !strings.Contains(lastResultOf(m, "read_file").Text, "TWO") {
		t.Errorf("the agent has read %q", lastResultOf(m, "read_file").Text)
	}
	if !strings.Contains(lastResultOf(m, "grep").Text, "2") {
		t.Errorf("the agent has found %q", lastResultOf(m, "grep").Text)
	}
	diffA := fmt.Sprintf("diff %s %q %q false", a, "one\nTWO\nthree\n", "one\n2\nthree\n")
	diffB := fmt.Sprintf("diff %s %q %q true", b, "", "new\n")
	gone := fmt.Sprintf("diff %s %q %q false", a, "one\n2\nthree\n", "")
	for i, want := range []string{diffA, diffB, gone} {
		if i >= len(asked) || !strings.Contains(asked[i], want) {
			t.Errorf("question %d:\n got %v\nwant %s", i, asked, want)
		}
	}
	for _, want := range []string{
		`call call_edit_file "Edit file a.txt" edit completed ` + diffA + " at " + a + ":0",
		`call call_write_file "Write file sub/b.txt" edit completed ` + diffB + " at " + b + ":0",
		`call call_delete_file "Delete file a.txt" delete failed "The user has rejected this call." at ` + a + ":0",
	} {
		if !slices.ContainsFunc(got.updates, func(u string) bool { return strings.HasPrefix(u, want) }) {
			t.Errorf("missing: %s\n     %s", want, strings.Join(got.updates, "\n     "))
		}
	}
	if fmt.Sprint(host.written) != "[a.txt b.txt]" {
		t.Errorf("written through the editor: %v", host.written)
	}
	if data, err := os.ReadFile(a); err != nil || string(data) != "one\n2\nthree\n" {
		t.Errorf("a.txt is %q, %v", data, err)
	}
}

func lastResultOf(m *agenttest.Model, name string) *llm.ToolResultPart {
	out := &llm.ToolResultPart{}
	for _, p := range m.Prompts() {
		for _, msg := range p.Messages {
			if r, ok := msg.(*llm.Request); ok {
				for _, p := range r.Parts {
					if r, ok := p.(*llm.ToolResultPart); ok && r.Tool == name {
						out = r
					}
				}
			}
		}
	}
	return out
}

// Without the abilities of an editor, changes are shown as the tools report them.
func TestFilesWithoutAnEditor(t *testing.T) {
	dir := t.TempDir()
	text := strings.Repeat("x\n", 20)
	a := write(t, dir, "a.txt", "one\n"+text+"two")
	m := model(
		agenttest.Call("read_file", `{"path":"a.txt"}`),
		agenttest.Call("write_file", fmt.Sprintf(`{"path":"a.txt","content":%q}`, "1\n"+text+"2")),
		agenttest.Call("move_file", `{"from":"a.txt","to":"b.txt"}`),
		agenttest.Text("Done."))
	c := join(t, build(t, m), Options{Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
		return []agent.Option{files.New(s.Workspace(nil), files.Options{})}, nil
	}}, &Agent{})
	got := <-stream(t.Context(), openThread(t, c, ThreadOptions{Dir: dir}), "Go")
	if got.err != nil {
		t.Fatal(got.err)
	}
	for _, want := range []string{
		fmt.Sprintf(`call call_write_file "Write file a.txt" edit completed diff %s "one\nx\nx\nx\n" "1\nx\nx\nx\n" false diff %s "x\nx\nx\ntwo" "x\nx\nx\n2" false at %s:0`, a, a, a),
		fmt.Sprintf(`call call_move_file "Move file a.txt" move completed`),
	} {
		if !slices.ContainsFunc(got.updates, func(u string) bool { return strings.HasPrefix(u, want) }) {
			t.Errorf("missing: %s\n     %s", want, strings.Join(got.updates, "\n     "))
		}
	}
}

// shell is a tool that runs a command in a workspace.
func shell(ws workspace.Workspace) tool.Tool {
	return tool.New("run_command", "Runs a command.", func(ctx context.Context, in struct {
		Command string `json:"command"`
	}) (string, error) {
		info, err := ws.Info(ctx)
		if err != nil {
			return "", err
		}
		var out strings.Builder
		exit, err := ws.Run(ctx, &workspace.Command{Args: append(info.Shell, in.Command), Stdout: &out, Stderr: &out})
		return fmt.Sprintf("%s(status %d)", out.String(), exit), err
	}, tool.OfKind(tool.Executes))
}

func TestTerminals(t *testing.T) {
	m := model(
		agenttest.Call("run_command", `{"command":"echo $A; exit 3"}`),
		agenttest.Call("run_command", `{"command":"kill -9 $$"}`),
		agenttest.Call("run_command", `{"command":"echo waiting; sleep 60"}`))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	started := 0
	c := join(t, build(t, m), Options{Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
		return []agent.Option{agent.Tools(shell(s.Workspace(&workspace.Local{Dir: s.Dir, Env: map[string]string{"A": "b"}})))}, nil
	}}, &Agent{Workspace: &workspace.Local{Dir: t.TempDir()}})
	thread := openThread(t, c, ThreadOptions{})
	var updates []string
	var err error
	for u, e := range thread.Stream(ctx, "Go") {
		if err = e; err != nil {
			break
		}
		updates = append(updates, u.show())
		if u.Call != nil && len(u.Call.Content) > 0 && u.Call.Status == InProgress {
			if started++; started == 3 {
				cancel()
			}
		}
	}
	if !errors.Is(err, context.Canceled) {
		t.Errorf("the turn ended with %v", err)
	}
	results := []string{}
	for _, msg := range m.Prompts()[2].Messages {
		if r, ok := msg.(*llm.Request); ok {
			for _, p := range r.Parts {
				if r, ok := p.(*llm.ToolResultPart); ok {
					results = append(results, r.Text)
				}
			}
		}
	}
	if fmt.Sprintf("%q", results) != `["b\n(status 3)" "(status 137)"]` {
		t.Errorf("the results are %q", results)
	}
	if want := `call call_run_command "echo $A; exit 3" execute completed terminal terminal-1 {"command":"echo $A; exit 3"} -> `; !slices.Contains(updates, want) {
		t.Errorf("missing: %s\n     %s", want, strings.Join(updates, "\n     "))
	}
	thread.mu.Lock()
	left := len(thread.terminals)
	thread.mu.Unlock()
	if left != 0 {
		t.Errorf("%d terminals were not released", left)
	}
}

// A sandbox is not left for the terminal of an editor.
func TestConfinedCommands(t *testing.T) {
	c := &clientCapabilities{Terminal: true}
	s := &Session{Dir: t.TempDir(), server: &server{client: c}}
	ran := false
	ws := s.Workspace(&workspace.Memory{Exec: func(context.Context, *workspace.Command) (int, error) { ran = true; return 0, nil }})
	if exit, err := ws.Run(t.Context(), &workspace.Command{Args: []string{"true"}}); exit != 0 || err != nil || !ran {
		t.Errorf("%d, %v", exit, err)
	}
	s.server.client = &clientCapabilities{}
	if _, ok := s.Workspace(nil).(*workspace.Local); !ok {
		t.Error("an editor without abilities changes the workspace")
	}
}

func TestReadOnlyFiles(t *testing.T) {
	dir := t.TempDir()
	var ws workspace.Workspace
	host := &editor{Workspace: &workspace.Local{Dir: dir}}
	c := join(t, build(t, model()), Options{Open: func(_ context.Context, s *Session) ([]agent.Option, error) {
		ws = s.Workspace(&workspace.Local{Dir: dir, ReadOnly: true})
		return nil, nil
	}}, &Agent{Workspace: host})
	openThread(t, c, ThreadOptions{})
	write(t, dir, "a", "x")
	for _, name := range []string{"a", "b", "sub/c"} {
		if err := ws.WriteFile(t.Context(), name, []byte("y"), 0o644); !errors.Is(err, fs.ErrPermission) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if len(host.written) > 0 {
		t.Errorf("the editor has written %v", host.written)
	}
}

func TestTool(t *testing.T) {
	inner := model(
		agenttest.Parts(&llm.TextPart{Text: "Let me see."}, agenttest.ToolCall("read_file", `{"path":"a"}`)), agenttest.Text("It is fine."),
		agenttest.Fail(agent.ErrTruncated), agenttest.Fail(llm.ErrContentFiltered), agenttest.Fail(errors.New("secret")),
		agenttest.Parts(&llm.TextPart{Text: "Only this."}, agenttest.ToolCall("read_file", `{"path":"a"}`)), agenttest.Respond(&llm.Response{FinishReason: llm.FinishLength, Parts: []llm.ResponsePart{&llm.TextPart{Text: " "}}}),
	)
	c := join(t, build(t, inner, reader(tool.NeedsApproval())), Options{}, &Agent{Permit: func(ctx context.Context, p *Permission) (string, error) {
		if agent.RunFrom(ctx) == nil {
			t.Error("the run is not known")
		}
		return p.Allow(), nil
	}})
	call := agenttest.Call("reviewer", `{"prompt":"Check a."}`)
	m := model(call, call, call, call, call, agenttest.Text("Thanks."))
	a := build(t, m, agent.Tools(c.Tool("reviewer", "Reviews.", ThreadOptions{Dir: "/work"}, tool.OfKind(tool.Reads))))
	updates := 0
	if _, err := a.Run(t.Context(), "Go", agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if u, ok := ev.(*Update); ok && u.EventKind() == "acp_update" {
			updates++
		}
	})); err != nil {
		t.Fatal(err)
	}
	var got []string
	last := m.Prompts()[len(m.Prompts())-1]
	for _, msg := range last.Messages {
		if r, ok := msg.(*llm.Request); ok {
			for _, p := range r.Parts {
				if r, ok := p.(*llm.ToolResultPart); ok {
					got = append(got, string(r.Outcome)+": "+r.Text)
				}
			}
		}
	}
	check(t, got, []string{
		": It is fine.", ": [The agent has stopped early: max_tokens]", "failed: [The agent has stopped early: refusal]",
		"failed: The agent has failed: Something went wrong.", ": Only this.\n\n[The agent has stopped early: max_tokens]",
	})
	if updates < 10 {
		t.Errorf("%d updates", updates)
	}
}

// Another process continues a thread.
func TestContinue(t *testing.T) {
	chats := &chat.Store{Data: &store.Memory{}}
	m := model(agenttest.Text("Hello."), agenttest.Text("I do."))
	id := ""
	for _, prompt := range []string{"Hi", "Do you remember?"} {
		c := join(t, build(t, m), Options{Chats: chats}, &Agent{})
		thread := openThread(t, c, ThreadOptions{Dir: "/work", ID: id})
		id = thread.ID
		if _, err := thread.Run(t.Context(), prompt); err != nil {
			t.Fatal(err)
		}
		if err := thread.Close(); err != nil {
			t.Error(err)
		}
	}
	if n := len(m.Prompts()[1].Messages); n != 3 {
		t.Errorf("the second prompt has %d messages", n)
	}
}

// TestMain lets the test be an agent as a program.
func TestMain(m *testing.M) {
	switch os.Getenv("ACP_TEST_AGENT") {
	case "":
		os.Exit(m.Run())
	case "good":
		a, _ := agent.New[string](model(agenttest.Text("Hello.")))
		if err := Serve(context.Background(), a, Options{}); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	case "bad":
		fmt.Fprintln(os.Stderr, "there is no configuration")
		os.Exit(2)
	case "crash":
		a, _ := agent.New[string](model(func(context.Context, *llm.Prompt) (*llm.Response, error) {
			fmt.Fprintln(os.Stderr, "out of memory")
			os.Exit(3)
			return nil, nil
		}))
		Serve(context.Background(), a, Options{})
	}
}

func program(kind string) *exec.Cmd {
	c := exec.Command(os.Args[0])
	c.Env = append(os.Environ(), "ACP_TEST_AGENT="+kind)
	return c
}

func TestProgram(t *testing.T) {
	a := &Agent{Command: program("good")}
	thread := openThread(t, a, ThreadOptions{})
	if reply, err := thread.Run(t.Context(), "Hi"); err != nil || *reply != (Reply{"Hello.", EndTurn}) {
		t.Errorf("%v, %v", reply, err)
	}
	if err := a.Close(); err != nil {
		t.Error(err)
	}
	if _, err := thread.Run(t.Context(), "Hi"); err == nil {
		t.Error("a thread goes on after its agent was closed")
	}
	if _, err := a.Open(t.Context(), ThreadOptions{}); err == nil {
		t.Error("a closed agent goes on")
	}
	if err := (&Agent{}).Close(); err != nil {
		t.Error(err)
	}
}

func TestBrokenPrograms(t *testing.T) {
	a := &Agent{Command: program("bad")}
	defer a.Close()
	for range 2 { // it is started again
		if _, err := a.Open(t.Context(), ThreadOptions{}); err == nil || !strings.Contains(err.Error(), "there is no configuration") {
			t.Errorf("the error does not say what is wrong: %v", err)
		}
	}
	b := &Agent{Command: program("crash")}
	defer b.Close()
	thread := openThread(t, b, ThreadOptions{})
	if _, err := thread.Run(t.Context(), "Hi"); err == nil || !strings.Contains(err.Error(), "out of memory") {
		t.Errorf("the error does not say what is wrong: %v", err)
	}
	openThread(t, b, ThreadOptions{}) // in a new process
	for _, c := range []*Agent{{}, {Command: exec.Command("./does-not-exist")}, {Connect: func(context.Context) (io.ReadWriteCloser, error) { return nil, errors.New("no") }}} {
		if _, err := c.Open(t.Context(), ThreadOptions{}); err == nil {
			t.Error("connected to nothing")
		}
		c.Close()
	}
}

// A program that does not end with its input is killed.
func TestStubbornProgram(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		here, there := net.Pipe()
		defer here.Close()
		killed := make(chan struct{})
		l := &link{agent: &Agent{}, ready: make(chan struct{}), ended: make(chan struct{}), hangUp: func() {}, kill: func() { close(killed) }}
		l.ctx, l.cancel = context.WithCancel(t.Context())
		close(l.ready)
		begin := time.Now()
		l.stop()
		<-killed
		if d := time.Since(begin); d != giveUp || l.ctx.Err() == nil {
			t.Errorf("killed after %s", d)
		}
		there.Close()
	})
}
