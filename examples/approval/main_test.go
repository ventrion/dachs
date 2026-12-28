package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
)

func Test(t *testing.T) {
	file := filepath.Join(t.TempDir(), "approval.json")
	for reply, want := range map[string]llm.Outcome{"yes": llm.Succeeded, "Keep them": llm.Denied} {
		m := agenttest.Script(agenttest.Call("delete_file", `{"path":"/x"}`), agenttest.Text("All right."), agenttest.Text("Hello."))
		a, err := newAgent(m)
		if err != nil {
			t.Fatal(err)
		}
		if text, err := answer(t.Context(), a, file, "Delete it"); err != nil || !strings.HasPrefix(text, "May I call delete_file") {
			t.Fatal(text, err)
		}
		if text, err := answer(t.Context(), a, file, reply); err != nil || text != "All right." {
			t.Fatal(text, err)
		}
		if r := m.Prompts()[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); r.Outcome != want {
			t.Errorf("%+v", r)
		}
		if text, err := answer(t.Context(), a, file, "Hi"); err != nil || text != "Hello." {
			t.Error(text, err)
		}
	}
}
