package guard_test

import (
	"context"
	"errors"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/guard"
	"github.com/ventrion/dachs/llm"
)

func TestUnfiltered(t *testing.T) {
	cut := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		r, err := agenttest.Text("I cannot")(ctx, p)
		r.FinishReason = llm.FinishContentFilter
		return r, err
	})
	a := agent.Must(agent.New[string](cut))
	if r, err := a.Run(t.Context(), "Hi"); err != nil || r.Output != "I cannot" {
		t.Error("without the option:", r, err)
	}
	if _, err := a.Run(t.Context(), "Hi", guard.Unfiltered()); !errors.Is(err, llm.ErrContentFiltered) {
		t.Error(err)
	}
	other := &llm.Fallback{Models: []llm.Model{cut, agenttest.Script(agenttest.Text("Hello."))}, Accept: llm.Unfiltered}
	if r, err := a.Run(t.Context(), "Hi", agent.Model(other), guard.Unfiltered()); err != nil || r.Output != "Hello." {
		t.Error("with another model:", r, err)
	}
}
