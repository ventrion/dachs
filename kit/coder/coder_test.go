package coder_test

import (
	"context"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/coder"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func TestCoder(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil || runtime.GOOS == "windows" {
		t.Skip("needs a POSIX shell")
	}
	ws := &workspace.Local{Dir: t.TempDir()}
	for name, text := range map[string]string{"AGENTS.md": "Run ./check.", "check": "grep -q right lib/a.txt", "lib/a.txt": "wrong\n", "lib/AGENTS.md": "Words only."} {
		must(t, ws.WriteFile(t.Context(), name, []byte(text), 0o755))
	}
	m := agenttest.Script(
		agenttest.Call("run_command", `{"command":"sh check"}`),
		agenttest.Call("read_file", `{"path":"lib/a.txt"}`),
		agenttest.Call("edit_file", `{"path":"lib/a.txt","edits":[{"old_text":"wrong","new_text":"right"}]}`),
		agenttest.Call("run_command", `{"command":"sh check && echo more >>lib/a.txt"}`),
		agenttest.Text("Fixed."),
	)
	kinds := map[string]tool.Kind{}
	a, err := agent.New[string](m, coder.New(ws, coder.Options{}), agent.Use(agent.Hooks{Tools: func(_ context.Context, tools []tool.Tool) ([]tool.Tool, error) {
		for _, x := range tools {
			kinds[x.Name] = x.Kind
		}
		return tools, nil
	}}))
	must(t, err)
	_, err = a.Run(t.Context(), "Make the check pass.")
	must(t, err)
	if data, _ := os.ReadFile(ws.Dir + "/lib/a.txt"); string(data) != "right\nmore\n" {
		t.Errorf("%q", data)
	}
	var said []string
	for i, p := range m.Prompts() {
		for _, part := range p.Messages[len(p.Messages)-1].(*llm.Request).Parts {
			switch part := part.(type) {
			case *llm.ToolResultPart:
				said = append(said, part.Text)
				if want := map[int]any{1: 1, 4: 0}[i]; part.Meta["exit_code"] != want {
					t.Errorf("request %d: exit code %v", i, part.Meta["exit_code"])
				}
			case *llm.ContextPart:
				said = append(said, part.Text)
			}
		}
	}
	all := strings.Join(said, "\n")
	for _, want := range []string{"Run ./check.", "Words only.", "(exit status 1)", "lib/a.txt", "have changed since you read or wrote them"} {
		if !strings.Contains(all, want) {
			t.Errorf("%q is missing in\n%s", want, all)
		}
	}
	for name, kind := range kinds {
		if kind == "" {
			t.Errorf("%s has no kind", name)
		}
	}
	if len(kinds) != 12 {
		t.Errorf("%d tools", len(kinds))
	}
}

func TestInstructions(t *testing.T) {
	commands := &workspace.Memory{Exec: func(context.Context, *workspace.Command) (int, error) { return 1, nil }}
	for _, c := range []struct {
		ws        workspace.Workspace
		o         coder.Options
		have, not []string
		tools     string
	}{
		{commands, coder.Options{}, []string{"by running it", "Ask only if", "The working directory is \"", "AGENTS.md or CLAUDE.md"}, []string{"cannot run", "cannot change", "Nobody"}, "run_command"},
		{&workspace.Memory{}, coder.Options{Unattended: true}, []string{"cannot run anything", "Nobody can answer"}, []string{"by running it", "Ask only if"}, "write_file"},
		{commands, coder.Options{NoShell: true}, []string{"cannot run anything"}, []string{"by running it"}, "write_file"},
		{commands, coder.Options{NoShell: true, Files: files.Options{ReadOnly: true}}, []string{"cannot change files"}, []string{"cannot run", "Make the change"}, "read_file"},
		{commands, coder.Options{Instructions: "Be brief."}, []string{"Be brief.\n\nThe working directory"}, []string{"software engineer"}, "run_command"},
	} {
		m := agenttest.Script(agenttest.Text("ok"))
		a, err := agent.New[string](m, coder.New(c.ws, c.o))
		must(t, err)
		_, err = a.Run(t.Context(), "Go.")
		must(t, err)
		p := m.Prompts()[0]
		for _, want := range c.have {
			if !strings.Contains(p.SystemText(), want) {
				t.Errorf("%q is missing in\n%s", want, p.SystemText())
			}
		}
		for _, not := range c.not {
			if strings.Contains(p.SystemText(), not) {
				t.Errorf("%q is in\n%s", not, p.SystemText())
			}
		}
		if !slices.ContainsFunc(p.Tools, func(s llm.ToolSpec) bool { return s.Name == c.tools }) || slices.ContainsFunc(p.Tools, func(s llm.ToolSpec) bool { return s.Name == "run_command" }) != (c.tools == "run_command") {
			t.Errorf("wrong tools: %v", p.Tools)
		}
	}
}

func TestRegister(t *testing.T) {
	reg := spec.New()
	coder.Register(reg, &workspace.Memory{Exec: func(context.Context, *workspace.Command) (int, error) { return 0, nil }})
	s, err := spec.Parse([]byte(`{"use":[{"coder":{"unattended":true,"files":{"read_only":true},"shell":{"allow":["ls"]},"repository":{"no_overview":true}}}]}`))
	must(t, err)
	opts, err := reg.Options(t.Context(), s)
	must(t, err)
	m := agenttest.Script(agenttest.Call("run_command", `{"command":"rm x"}`), agenttest.Text("ok"))
	a, err := agent.New[string](m, opts...)
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	must(t, err)
	p := m.Prompts()
	if r, ok := p[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); !ok || r.Outcome != "failed" || !strings.Contains(p[0].SystemText(), "Nobody") {
		t.Errorf("%+v", r)
	}
	for _, x := range p[0].Tools {
		if x.Name == "write_file" {
			t.Error("files can be written")
		}
	}
}

func TestUnavailable(t *testing.T) {
	a, err := agent.New[string](agenttest.Script(agenttest.Text("ok")), coder.New(&workspace.Local{Dir: t.TempDir() + "/none"}, coder.Options{}))
	must(t, err)
	if _, err := a.Run(t.Context(), "Go."); err == nil {
		t.Error("no error")
	}
}
