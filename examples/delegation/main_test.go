package main

import (
	"context"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
)

func Test(t *testing.T) {
	m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		switch {
		case strings.HasPrefix(p.Instructions[0].Text, "Collect"):
			return agenttest.Call("final_result", `{"facts":["They dig."]}`)(ctx, p)
		case len(p.Messages) == 1:
			return agenttest.Parts(agenttest.ToolCall("research", `{"prompt":"Food?"}`), agenttest.ToolCall("research", `{"prompt":"Homes?"}`))(ctx, p)
		}
		return agenttest.Text("Badgers dig.")(ctx, p)
	})
	a, err := newAgent(m)
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "Write about badgers")
	if err != nil || res.Output != "Badgers dig." || res.Usage.Requests != 4 {
		t.Error(res, err)
	}
}
