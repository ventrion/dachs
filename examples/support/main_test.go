package main

import (
	"context"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
)

type testBank struct{ asked int }

func (b *testBank) Balance(_ context.Context, customer int) (int, error) {
	b.asked = customer
	return 501, nil
}

func Test(t *testing.T) {
	m := agenttest.Script(
		agenttest.Call("balance", `{}`),
		agenttest.Call("final_result", `{"text":"Blocked.","block_card":true,"risk":1}`),
		agenttest.Call("final_result", `{"text":"Blocked.","block_card":true,"risk":8}`))
	a, err := newAgent(m)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Run(t.Context(), "Hi"); err == nil || !strings.Contains(err.Error(), "Session") {
		t.Errorf("a missing dependency: %v", err)
	}
	bank := &testBank{}
	res, err := a.Run(t.Context(), "My card is gone", agent.Deps(Session{7, "Ada"}, bank))
	if err != nil || res.Output.Risk != 8 || bank.asked != 7 {
		t.Error(res, err, bank)
	}
	p := m.Prompts()
	if r := p[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); r.Text != "5.01 EUR" {
		t.Errorf("%+v", r)
	}
}
