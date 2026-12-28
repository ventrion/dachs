package shell_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/shell"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

type args map[string]any

// step is a call the model makes, and what the result has to contain; with a !
// in front it must not be there.
type step struct {
	tool string
	args args
	want []string
}

func run(command string, want ...string) step {
	return step{"run_command", args{"command": command}, want}
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func local(t *testing.T) *workspace.Local {
	t.Helper()
	if _, err := exec.LookPath("sh"); err != nil || runtime.GOOS == "windows" {
		t.Skip("needs a POSIX shell")
	}
	return &workspace.Local{Dir: t.TempDir()}
}

// play has a model make some calls, one after the other, and returns the
// results.
func play(t *testing.T, opt agent.Option, steps []step, opts ...agent.Option) ([]*llm.ToolResultPart, *agenttest.Model) {
	t.Helper()
	var results []*llm.ToolResultPart
	next := 0
	m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		if next > 0 {
			r := result(p)
			results = append(results, r)
			text := fmt.Sprintf("%s %s", r.Outcome, r.Text)
			for _, want := range steps[next-1].want {
				unwanted, not := strings.CutPrefix(want, "!")
				if not && strings.Contains(text, unwanted) || !not && !strings.Contains(text, want) {
					t.Errorf("step %d, %v:\n%.2000s\nwant: %q", next, steps[next-1].args, text, want)
				}
			}
		}
		if next == len(steps) {
			return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "done"}}}, nil
		}
		s := steps[next]
		next++
		data, err := json.Marshal(s.args)
		if err != nil {
			return nil, err
		}
		call := agenttest.ToolCall(s.tool, string(data))
		call.CallID = fmt.Sprint("call", next)
		return &llm.Response{Parts: []llm.ResponsePart{call}}, nil
	})
	a, err := agent.New[string](m, append([]agent.Option{opt}, opts...)...)
	must(t, err)
	if _, err = a.Run(t.Context(), "Go."); err != nil {
		t.Fatalf("after step %d: %v", next, err)
	}
	return results, m
}

func result(p *llm.Prompt) *llm.ToolResultPart {
	for _, m := range slices.Backward(p.Messages) {
		if r, ok := m.(*llm.Request); ok {
			for _, part := range r.Parts {
				if r, ok := part.(*llm.ToolResultPart); ok {
					return r
				}
			}
		}
	}
	return &llm.ToolResultPart{}
}

func TestRun(t *testing.T) {
	ws := local(t)
	t.Setenv("DACHS_TEST_TOKEN", "from the parent")
	must(t, os.Mkdir(ws.Dir+"/sub", 0o755))
	results, m := play(t, shell.New(ws, shell.Options{Env: map[string]string{"A": "1"}}), []step{
		run("echo out; echo err >&2; echo out", " out\nerr\nout", "!exit"),
		run("echo x; exit 3", "x\n(exit status 3)"),
		run("true", "(no output)"),
		run("false", "(no output)\n(exit status 1)"),
		run("no-such-program", "not found", "(exit status 127)"),
		run("cat; echo $A $PAGER $TERM $DACHS_TEST_TOKEN.", "1 cat dumb ."),
		run("printf '\\033[31mred\\033[0m 1%%\\r2%%\\n'", "2%", "!red", "!\x1b"),
		run("cd sub\npwd", "/sub"),
		run("pwd", "!/sub"),
		{"run_command", args{"command": "pwd", "directory": "sub"}, []string{"/sub"}},
		{"run_command", args{"command": "pwd", "directory": "none"}, []string{"failed", `"none" does not exist`}},
		{"run_command", args{"command": "pwd", "directory": "/etc"}, []string{"failed", "outside of the workspace"}},
		run("echo a\x00b", "failed", "could not be run"),
		run(": "+strings.Repeat("x", 3<<20), "failed", "too long"),
		run("  \n", "retried", "empty"),
		run("printf 'gr\\374n'", "gr\uFFFDn"),
		run("kill -9 $$", "(exit status 137)"),
	})
	for i, want := range map[int]int{0: 0, 1: 3, 3: 1, 16: 137} {
		if got, ok := results[i].Meta["exit_code"].(int); !ok || got != want {
			t.Errorf("step %d: %v", i+1, results[i].Meta)
		}
	}
	spec := m.Prompts()[0].Tools[0]
	if data, _ := json.Marshal(spec.Parameters); !strings.Contains(string(data), `"command"`) || !strings.Contains(string(data), `"background"`) || !strings.Contains(spec.Description, "linux") && runtime.GOOS == "linux" {
		t.Errorf("%s %s", spec.Description, data)
	}
}

// beat is a loop that shows by a growing file that it is alive.
const beat = "while :; do echo x >>beat; sleep 0.05; done"

func alive(t *testing.T, dir string) bool {
	t.Helper()
	size := func() int64 {
		info, err := os.Stat(dir + "/beat")
		if err != nil {
			t.Error("it has not run at all")
			return 0
		}
		return info.Size()
	}
	before := size()
	time.Sleep(300 * time.Millisecond)
	return size() > before
}

func TestTimeout(t *testing.T) {
	t.Parallel()
	ws := local(t)
	start := time.Now()
	results, _ := play(t, shell.New(ws, shell.Options{Timeout: 300 * time.Millisecond, MaxTimeout: 600 * time.Millisecond}), []step{
		run("echo before; ("+beat+") & sleep 60", "failed", "before\n(Stopped after 300ms", "in the background"),
		{"run_command", args{"command": "sleep 60", "timeout": 1e300}, []string{"failed", "Stopped after 600ms"}},
	})
	if time.Since(start) > 20*time.Second {
		t.Errorf("took %v", time.Since(start))
	}
	if _, ok := results[0].Meta["exit_code"]; ok {
		t.Error("there is an exit code")
	}
	if alive(t, ws.Dir) {
		t.Error("a process is still running")
	}
}

func TestLongOutput(t *testing.T) {
	t.Parallel()
	ws := local(t)
	results, _ := play(t, shell.New(ws, shell.Options{MaxBytes: 1000}), []step{
		run("for i in 1 2 3 4 5 6 7 8 9; do echo $i; done", "1\n2"),
		run("i=0; while [ $i -lt 1000 ]; do echo \"line $i ä\"; i=$((i+1)); done; exit 2", "line 0 ä\n", "line 999 ä\n(exit status 2)", "!line 500", "bytes are left out here. All of the output is in the file .dachs/output/"),
		run("yes äöü | head -c 30000000", "bytes are left out", "bytes from the middle, is in the file .dachs"),
	})
	names := regexp.MustCompile(`\.dachs/output/[-a-z0-9]+\.txt`)
	name := names.FindString(results[1].Text)
	data, err := os.ReadFile(filepath.Join(ws.Dir, name))
	if err != nil || strings.Count(string(data), "\n") != 1000 || !strings.Contains(string(data), "line 500 ä\n") {
		t.Errorf("%s: %d bytes, %v", name, len(data), err)
	}
	if len(results[1].Text) > 1300 || len(results[2].Text) > 1300 {
		t.Errorf("%d and %d bytes", len(results[1].Text), len(results[2].Text))
	}
	data, err = os.ReadFile(filepath.Join(ws.Dir, names.FindString(results[2].Text)))
	if err != nil || len(data) > 10<<20+200 || !strings.Contains(string(data), "bytes were not kept") {
		t.Errorf("%d bytes, %v", len(data), err)
	}
	if data, _ := os.ReadFile(ws.Dir + "/.dachs/output/.gitignore"); string(data) != "*\n" {
		t.Errorf(".gitignore: %q", data)
	}
	if os.Getuid() != 0 {
		must(t, os.Mkdir(ws.Dir+"/locked", 0o500))
		play(t, shell.New(ws, shell.Options{MaxBytes: 1000, OutputDir: "locked/x"}), []step{run("yes | head -c 10000", "could not be saved", "y\ny")})
	}
}

// A command that never stops writing must not fill the memory.
func TestFlood(t *testing.T) {
	t.Parallel()
	ws := local(t)
	stop := make(chan struct{})
	var most uint64
	var wg sync.WaitGroup
	wg.Go(func() {
		for {
			var s runtime.MemStats
			runtime.ReadMemStats(&s)
			most = max(most, s.HeapAlloc)
			select {
			case <-stop:
				return
			case <-time.After(20 * time.Millisecond):
			}
		}
	})
	events := 0
	play(t, shell.New(ws, shell.Options{Timeout: 2 * time.Second}), []step{
		run("yes", "failed", "Stopped after 2s", "from the middle"),
	}, agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if o, ok := ev.(*shell.Output); ok {
			events += len(o.Text)
		}
	}))
	close(stop)
	wg.Wait()
	if most > 150<<20 {
		t.Errorf("%d MB in use", most>>20)
	}
	if events == 0 || events > 600_000 {
		t.Errorf("%d bytes in events", events)
	}
}

func TestSecrets(t *testing.T) {
	t.Parallel()
	ws := local(t)
	var events strings.Builder
	secrets := map[string]string{"TOKEN": "abc123", "LONG": "abc123456", "EMPTY": "", "KEY": "first line\nsecond line\n"}
	play(t, shell.New(ws, shell.Options{Secrets: secrets, MaxBytes: 500}), []step{
		run("echo $TOKEN $LONG; echo -n abc; sleep 0.1; echo 123", "[TOKEN] [LONG]\n[TOKEN]", "!abc123"),
		run("for i in 1 2 3 4 5 6 7 8 9; do echo $TOKEN "+strings.Repeat("x", 100)+"; done", "!abc123", "left out"),
		{"run_command", args{"command": "pwd", "directory": "abc123/x"}, []string{"failed"}},
		run("echo \"$KEY\" | grep second; echo \"$KEY\"", "[KEY]\n[KEY]", "!line"),
		{"run_command", args{"command": "echo $TOKEN; sleep 60", "background": true}, []string{"[TOKEN]", "!abc123"}},
	}, agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if o, ok := ev.(*shell.Output); ok && o.EventKind() == "command_output" {
			events.WriteString(o.CallID + o.ID + ":" + o.Text)
		}
	}))
	if s := events.String(); strings.Contains(s, "abc123") || strings.Contains(s, " line") || !strings.HasPrefix(s, "call1:[TOKEN] [LONG]\ncall1:[TOKEN]\n") || !strings.Contains(s, "call5bg1:[TOKEN]\n") {
		t.Errorf("events: %s", s)
	}
	files, _ := filepath.Glob(ws.Dir + "/.dachs/output/*.txt")
	if len(files) != 1 {
		t.Fatal(files)
	}
	if data, _ := os.ReadFile(files[0]); strings.Contains(string(data), "abc123") || !strings.Contains(string(data), "[TOKEN]") {
		t.Errorf("the file: %s", data)
	}
}

func TestRules(t *testing.T) {
	t.Parallel()
	ws := local(t)
	play(t, shell.New(ws, shell.Options{Allow: []string{"echo *", "ls"}, Deny: []string{"echo secret"}}), []step{
		run("echo hi && ls", "hi"),
		run("rm x", `"rm x" is not allowed. Allowed are: echo *, ls.`, "failed"),
		run("echo $(rm x)", "failed", "substitutions"),
		run("echo x > y", "failed", "/dev/null"),
		run("echo 'secret'", "failed", `"echo secret" is not allowed`),
		{"run_command", args{"command": "touch x", "background": true}, []string{"failed", "not allowed"}},
	})
	play(t, shell.New(ws, shell.Options{Deny: []string{"rm"}}), []step{
		run("for i in a b; do echo $i > $i; done; ls", "a\nb"),
		run("sh -c 'rm a'", "failed", `"rm" is not allowed`),
		{"run_command", args{"command": "sh", "background": true}, []string{"Started in the background with the ID bg1"}},
		{"send_input", args{"id": "bg1", "text": "rm a"}, []string{"failed", "not allowed"}},
		{"send_input", args{"id": "bg1", "text": "echo $((1+1))"}, []string{" 2\n(running for"}},
	})
	if _, err := os.Stat(ws.Dir + "/a"); err != nil {
		t.Error(err)
	}
	for _, o := range []shell.Options{{Allow: []string{""}}, {Deny: []string{"[a"}}, {Allow: []string{}}} {
		if _, err := agent.New[string](nil, shell.New(ws, o)); err == nil {
			t.Errorf("%+v: no error", o)
		}
	}
	// The rules are made for another kind of shell.
	windows := &windows{workspace.Memory{Exec: func(context.Context, *workspace.Command) (int, error) { t.Error("it ran"); return 0, nil }}}
	play(t, shell.New(windows, shell.Options{Allow: []string{"dir"}}), []step{run("dir", "failed", "POSIX")})
}

type windows struct{ workspace.Memory }

func (*windows) Info(context.Context) (*workspace.Info, error) {
	return &workspace.Info{Dir: "C:/x", OS: "windows", Arch: "amd64", Shell: []string{`C:\Windows\System32\cmd.exe`, "/C"}}, nil
}

func TestApprove(t *testing.T) {
	t.Parallel()
	ws := local(t)
	o := shell.Options{Approve: func(_ context.Context, command string) bool { return !shell.Covered(command, "cat *", "sh") }}
	m := agenttest.Script(agenttest.Call("run_command", `{"command":"cat /dev/null"}`), agenttest.Call("run_command", `{"command":"echo x >y","directory":"."}`), agenttest.Text("ok"))
	a, err := agent.New[string](m, shell.New(ws, o))
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || p.Calls[0].Meta["command"] != "echo x >y" || p.Calls[0].Meta["directory"] != "." {
		t.Fatalf("%v %+v", err, p)
	}
	if _, err := os.Stat(ws.Dir + "/y"); err == nil {
		t.Error("it ran without consent")
	}
	_, err = a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	must(t, err)
	if _, err := os.Stat(ws.Dir + "/y"); err != nil {
		t.Error("it did not run after the consent")
	}

	m = agenttest.Script(agenttest.Call("run_command", `{"command":"sh","background":true}`), agenttest.Call("send_input", `{"id":"bg1","text":"rm y"}`))
	a, err = agent.New[string](m, shell.New(ws, o))
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	if p, ok := errors.AsType[*agent.Paused](err); !ok || p.Calls[0].Meta["input"] != "rm y" || p.Calls[0].Meta["command"] != "sh" {
		t.Errorf("%v", err)
	}
}

func TestBackground(t *testing.T) {
	t.Parallel()
	ws := local(t)
	results, _ := play(t, shell.New(ws, shell.Options{}), []step{
		{"run_command", args{"command": "echo begin; (" + beat + ") & while read -r l; do echo \"got $l\"; done; echo end; sleep 0.7; exit 4", "background": true}, []string{"with the ID bg1", "begin\n(running for"}},
		{"read_output", args{"id": "bg1"}, []string{"(no output)\n(running"}},
		{"send_input", args{"id": "bg1", "text": "one\ntwo"}, []string{"got one", "running"}},
	})
	if results[0].Meta["exit_code"] != nil {
		t.Error("there is an exit code")
	}
	if alive(t, ws.Dir) {
		t.Error("it is still running after the end of the run")
	}

	_, m := play(t, shell.New(ws, shell.Options{}), []step{
		{"run_command", args{"command": "while read -r l; do echo \"got $l\"; done; sleep 0.7; echo end; exit 4", "background": true}, nil},
		{"send_input", args{"id": "bg1", "text": "x\n", "close": true}, []string{"got x"}},
		{"send_input", args{"id": "bg1", "text": "x"}, []string{"failed", "the input is closed"}},
		run("sleep 1"),
		{"read_output", args{"id": "bg1"}, []string{"end\n(exit status 4)"}},
		{"read_output", args{"id": "bg1"}, []string{"failed", "No commands are running"}},
		{"run_command", args{"command": "exit 5", "background": true}, []string{"bg2", "(exit status 5)"}},
		{"run_command", args{"command": "sleep 60", "background": true}, []string{"bg3"}},
		{"stop_command", args{"id": "bg2"}, []string{"failed", `There is no command "bg2", only bg3.`}},
		{"stop_command", args{"id": "bg3"}, []string{"(stopped)", "!failed"}},
		{"run_command", args{"command": "for i in 1 2 3 4 5 6; do echo $i; sleep 0.3; done; sleep 60", "background": true}, nil},
		{"read_output", args{"id": "bg4", "wait": 30, "until": "4"}, []string{"3\n4\n(running", "!6"}},
		{"read_output", args{"id": "bg4", "wait": 0.1}, []string{"(running"}},
		{"run_command", args{"command": "sleep 1; echo x", "background": true}, []string{"(no output)"}},
		{"read_output", args{"id": "bg5", "wait": 30}, []string{" x\n(ended with exit status 0)"}},
		{"run_command", args{"command": "x", "background": true, "directory": "none"}, []string{"failed: "}},
	})
	var told []string
	for _, p := range m.Prompts()[len(m.Prompts())-1].Messages {
		if r, ok := p.(*llm.Request); ok {
			for _, p := range r.Parts {
				if c, ok := p.(*llm.ContextPart); ok {
					told = append(told, c.Text)
				}
			}
		}
	}
	if len(told) != 1 || !strings.HasPrefix(told[0], "The command bg1 in the background has ended: while read") {
		t.Errorf("%q", told)
	}
}

func TestBackgroundLongOutput(t *testing.T) {
	t.Parallel()
	ws := local(t)
	results, _ := play(t, shell.New(ws, shell.Options{MaxBytes: 500}), []step{
		{"run_command", args{"command": "echo first; sleep 1; yes | head -c 5000; sleep 60", "background": true}, []string{"first"}},
		{"read_output", args{"id": "bg1", "wait": 30, "until": "y"}, nil},
		{"read_output", args{"id": "bg1", "wait": 1}, nil},
		{"stop_command", args{"id": "bg1"}, []string{"(stopped)"}},
	})
	if s := results[1].Text + results[2].Text; !strings.Contains(s, "left out") || strings.Contains(s, "first") {
		t.Errorf("%s", s)
	}
	files, _ := filepath.Glob(ws.Dir + "/.dachs/output/*.txt")
	if len(files) != 1 {
		t.Fatal(files)
	}
	if data, _ := os.ReadFile(files[0]); !strings.HasPrefix(string(data), "first\ny\n") {
		t.Errorf("%.100q", data)
	}
}

func TestKeepRunning(t *testing.T) {
	t.Parallel()
	ws := local(t)
	ended := make(chan shell.Status, 10)
	bg := &shell.Background{Ended: func(s shell.Status) { ended <- s }}
	defer bg.Close()
	opt := shell.New(ws, shell.Options{Background: bg})
	play(t, opt, []step{
		{"run_command", args{"command": beat, "background": true}, []string{"bg1"}},
		{"run_command", args{"command": "sleep 1; exit 3", "background": true}, []string{"bg2"}},
	})
	if !alive(t, ws.Dir) {
		t.Error("it was stopped at the end of the run")
	}
	if s := <-ended; s.ID != "bg2" || s.Exit != 3 || s.Err != nil || s.Ended.Before(s.Started) {
		t.Errorf("%+v", s)
	}
	if all := bg.Commands(); len(all) != 2 || all[0].ID != "bg1" || !all[0].Ended.IsZero() || all[1].Exit != 3 {
		t.Errorf("%+v", all)
	}
	_, m := play(t, opt, []step{{"read_output", args{"id": "bg2"}, []string{"(exit status 3)"}}})
	if data, _ := json.Marshal(m.Prompts()[0].Messages); !strings.Contains(string(data), "bg2 in the background has ended") {
		t.Errorf("%s", data)
	}
	must(t, bg.Close())
	if alive(t, ws.Dir) || len(bg.Commands()) != 0 {
		t.Error("it is still running after Close")
	}
	if len(ended) != 0 {
		t.Error("Ended was called for a command that was stopped")
	}
}

func TestTooMany(t *testing.T) {
	t.Parallel()
	ws := &workspace.Memory{Exec: func(ctx context.Context, _ *workspace.Command) (int, error) {
		<-ctx.Done()
		return -1, context.Cause(ctx)
	}}
	bg := &shell.Background{}
	defer bg.Close()
	var parts []llm.ResponsePart
	for i := range 25 {
		c := agenttest.ToolCall("run_command", `{"command":"x","background":true}`)
		c.CallID = fmt.Sprint(i)
		parts = append(parts, c)
	}
	a, err := agent.New[string](agenttest.Script(agenttest.Parts(parts...), agenttest.Text("ok")), shell.New(ws, shell.Options{Background: bg}))
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	must(t, err)
	if n := len(bg.Commands()); n != 20 {
		t.Errorf("%d commands", n)
	}
}

// Without Run hooks the end of the context stops the commands.
func TestOnDemand(t *testing.T) {
	t.Parallel()
	ws := local(t)
	play(t, agent.OnDemand("shell", "Commands.", shell.New(ws, shell.Options{})), []step{
		{"load_capability", args{"id": "shell"}, nil},
		{"run_command", args{"command": beat, "background": true}, []string{"bg1"}},
	})
	for end := time.Now().Add(10 * time.Second); alive(t, ws.Dir); {
		if time.Now().After(end) {
			t.Fatal("it is still running")
		}
	}
}

func TestCancelledRun(t *testing.T) {
	t.Parallel()
	ws := local(t)
	ctx, cancel := context.WithTimeout(t.Context(), 1500*time.Millisecond)
	defer cancel()
	m := agenttest.Script(agenttest.Call("run_command", `{"command":"`+beat+`","background":true}`), agenttest.Call("run_command", `{"command":"sleep 60"}`))
	a, err := agent.New[string](m, shell.New(ws, shell.Options{}))
	must(t, err)
	if _, err = a.Run(ctx, "Go."); !errors.Is(err, context.DeadlineExceeded) {
		t.Error(err)
	}
	if alive(t, ws.Dir) {
		t.Error("the command in the background is still running")
	}
}

func TestToolsAndKinds(t *testing.T) {
	t.Parallel()
	names := func(ws workspace.Workspace, o shell.Options) string {
		var all []string
		a, err := agent.New[string](agenttest.Script(agenttest.Text("ok")), shell.New(ws, o), agent.Use(agent.Hooks{Tools: func(_ context.Context, tools []tool.Tool) ([]tool.Tool, error) {
			for _, x := range tools {
				all = append(all, x.Name+":"+string(x.Kind))
			}
			return tools, nil
		}}))
		must(t, err)
		_, err = a.Run(t.Context(), "Go.")
		must(t, err)
		return strings.Join(all, " ")
	}
	ws := &workspace.Memory{Exec: func(context.Context, *workspace.Command) (int, error) { return 0, nil }}
	if s := names(ws, shell.Options{}); s != "run_command:execute read_output:read send_input:execute stop_command:execute" {
		t.Error(s)
	}
	if s := names(ws, shell.Options{NoBackground: true}); s != "run_command:execute" {
		t.Error(s)
	}
	if s := names(&workspace.Memory{}, shell.Options{}); s != "" {
		t.Error(s)
	}
	play(t, shell.New(ws, shell.Options{NoBackground: true}), []step{run("x", "(no output)")})
}

func TestUnavailable(t *testing.T) {
	t.Parallel()
	ws := &workspace.Memory{Exec: func(context.Context, *workspace.Command) (int, error) {
		return -1, fmt.Errorf("%w: gone", workspace.ErrUnavailable)
	}}
	a, err := agent.New[string](agenttest.Script(agenttest.Call("run_command", `{"command":"x"}`)), shell.New(ws, shell.Options{}))
	must(t, err)
	if _, err := a.Run(t.Context(), "Go."); !errors.Is(err, workspace.ErrUnavailable) {
		t.Error(err)
	}
	bg := &shell.Background{}
	a, err = agent.New[string](agenttest.Script(agenttest.Call("run_command", `{"command":"x","background":true}`), agenttest.Text("ok")), shell.New(&workspace.Local{Dir: t.TempDir() + "/none"}, shell.Options{Background: bg}))
	must(t, err)
	if _, err := a.Run(t.Context(), "Go."); !errors.Is(err, workspace.ErrUnavailable) {
		t.Error(err)
	}
}

func TestRegister(t *testing.T) {
	t.Parallel()
	ws := local(t)
	reg := spec.New()
	shell.Register(reg, ws)
	run := func(config, command string) (string, error) {
		s, err := spec.Parse([]byte(`{"use":[` + config + `]}`))
		must(t, err)
		opts, err := reg.Options(t.Context(), s)
		must(t, err)
		m := agenttest.Script(agenttest.Call("run_command", `{"command":"`+command+`"}`), agenttest.Text("ok"))
		a, err := agent.New[string](m, opts...)
		must(t, err)
		if _, err = a.Run(t.Context(), "Go."); err != nil {
			return "", err
		}
		return result(m.Prompts()[1]).Text, nil
	}
	if s, err := run(`"shell"`, "echo a"); err != nil || s != "a" {
		t.Error(s, err)
	}
	if s, err := run(`{"shell":{"no_approval":["echo *"],"env":{"B":"b"},"timeout":"5s","foreground_only":true}}`, "echo $B"); err != nil || s != "b" {
		t.Error(s, err)
	}
	if _, err := run(`{"shell":{"no_approval":["echo *"]}}`, "ls"); err == nil {
		t.Error("nobody was asked")
	}
	if _, err := run(`{"shell":{"approve":true}}`, "ls"); err == nil {
		t.Error("nobody was asked")
	}
	if s, err := run(`{"shell":{"allow":["ls"]}}`, "echo a"); err != nil || !strings.Contains(s, "not allowed") {
		t.Error(s, err)
	}
}
