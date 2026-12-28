package decision

import (
	"testing"

	"github.com/vinzenz/dachs/agent"
	"github.com/vinzenz/dachs/agenttest"
	"github.com/vinzenz/dachs/llm"
)

// This package is below package agent and has copies of its stock texts.
func TestStockTexts(t *testing.T) {
	m := agenttest.Script(agenttest.Call(outputName, `{"result":[1]}`))
	if _, err := agent.Must(agent.New[[]int](m, agent.OutputMode(llm.OutputTool))).Run(t.Context(), "Hi"); err != nil {
		t.Fatal(err)
	}
	o := m.Prompts()[0].Tools[0]
	if o.Name != outputName || o.Description != stockPurpose || o.Parameters.Property(wrapper) == nil {
		t.Errorf("package agent calls it %q, %q, %v", o.Name, o.Description, o.Parameters)
	}
}
