package agent_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

func TestOverride(t *testing.T) {
	inner := agent.Must(agent.New[string](agenttest.Script(agenttest.Text("real inner"))))
	outer := agent.Must(agent.New[string](agenttest.Script(agenttest.Text("real")),
		agent.Tools(inner.Tool("ask", "Ask."))))
	var runs []string
	fake := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		if len(p.Tools) > 0 && len(p.Messages) == 1 {
			return said(agenttest.ToolCall("ask", `{"prompt":"x"}`)), nil
		}
		return said(&llm.TextPart{Text: "fake"}), nil
	})
	ctx := agent.Override(t.Context(), agent.Model(fake))
	ctx = agent.Override(ctx, agent.OnEvent(func(ctx context.Context, ev agent.Event) {
		if e, ok := ev.(*agent.RunFinished); ok {
			runs = append(runs, e.Output.(string))
		}
	}))
	r, err := outer.Run(ctx, "go")
	if err != nil || r.Output != "fake" || strings.Join(runs, " ") != "fake fake" {
		t.Error(r, err, runs)
	}
}

// TestConversationInHook holds a conversation from a Request hook, which is
// what realtime sessions do.
func TestConversationInHook(t *testing.T) {
	add := tool.New("add", "Add.", func(_ context.Context, in struct {
		A int `json:"a"`
		B int `json:"b"`
	}) (int, error) {
		if in.A < 0 {
			return 0, tool.AskApproval(nil)
		}
		return in.A + in.B, nil
	})
	var results []string
	live := func(decide agent.Option) agent.Option {
		return agent.Options(decide, agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, _ agent.RequestFunc) (*llm.Response, error) {
			run := agent.RunFrom(ctx)
			results = nil
			for _, args := range []string{`{"a":1,"b":2}`, `{"a":"x"}`, `{"a":-1,"b":2}`} {
				res, err := run.Perform(ctx, &llm.ToolCallPart{Tool: "add", CallID: "c" + args, Args: args})
				if err != nil {
					return nil, err
				}
				results = append(results, res.Text)
				run.Flush()
			}
			res, err := run.Perform(ctx, &llm.ToolCallPart{Tool: "sub", CallID: "d"})
			if err != nil || res.Outcome != llm.Retried {
				t.Error(res, err)
			}
			run.Record(said(&llm.TextPart{Text: "said before"}), llm.UserText("and heard"))
			if err := run.Spend(llm.Usage{OutputTokens: 5}); err != nil {
				return nil, err
			}
			return said(&llm.TextPart{Text: "bye"}), nil
		}}))
	}
	a := agent.Must(agent.New[string](agenttest.Script(), agent.Tools(add)))
	finished := 0
	r, err := a.Run(t.Context(), "hi", live(agent.OnPaused(func(_ context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
		return agent.Decisions{calls[0].CallID: agent.Deny("no")}, nil
	})), agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if _, ok := ev.(*agent.ToolFinished); ok {
			finished++
		}
	}))
	if err != nil {
		t.Fatal(err)
	}
	if results[0] != "3" || !strings.Contains(results[1], "a") || results[2] != "no" || finished != 3 {
		t.Error(results, finished)
	}
	if r.Output != "bye" || len(r.Messages()) != 4 || r.Usage.OutputTokens < 5 || r.Usage.ToolCalls != 3 {
		t.Error(r.Output, len(r.Messages()), r.Usage)
	}
	_, err = a.Run(t.Context(), "hi", live(agent.Options()))
	var p *agent.Paused
	if !errors.As(err, &p) || p.Calls[0].Tool != "add" {
		t.Error(err)
	}
}

func said(parts ...llm.ResponsePart) *llm.Response { return &llm.Response{Parts: parts} }
