package chat_test

import (
	"context"
	"errors"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/kit/limits"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

type database struct{}

// A run that fails before it has really begun leaves the chat as it was.
func TestFailureKeepsChat(t *testing.T) {
	broken := errors.New("broken")
	for name, opt := range map[string]agent.Option{
		"unmet need": agent.Needs[*database](),
		"hook":       agent.Use(agent.Hooks{Run: func(context.Context, func(context.Context) error) error { return broken }}),
		"budget":     (&limits.Budgets{List: []limits.Budget{{Cost: 5, Of: func(context.Context) (string, error) { return "", broken }}}}).Agent(),
	} {
		t.Run(name, func(t *testing.T) {
			chats := &chat.Store{Data: &store.Memory{}}
			a := agent.Must(agent.New[string](agenttest.Script(agenttest.Text("hello Ann")), chats.Session("ann", "1")))
			if _, err := a.Run(t.Context(), "I am Ann"); err != nil {
				t.Fatal(err)
			}
			b := agent.Must(agent.New[string](agenttest.Script(agenttest.Text("x")), chats.Session("ann", "1"), opt))
			if _, err := b.Run(t.Context(), "next question"); err == nil {
				t.Fatal("no error")
			}
			c, err := chats.Load(t.Context(), "ann", "1")
			if err != nil || len(c.Conversation.Messages) != 2 || c.Conversation.Usage.Requests != 1 {
				t.Errorf("%v, %+v", err, c)
			}
		})
	}
}

// An output that waits for other calls is part of the chat.
func TestSubmittedOutput(t *testing.T) {
	submit := tool.New("submit", "", func(ctx context.Context, _ struct{}) (string, error) {
		return "ok", agent.RunFrom(ctx).SubmitOutput(ctx, "submitted")
	})
	refund := tool.New("refund", "", func(context.Context, struct{}) (string, error) { return "ok", nil }, tool.NeedsApproval())
	chats := &chat.Store{Data: &store.Memory{}}
	a := agent.Must(agent.New[string](agenttest.Script(agenttest.Parts(agenttest.ToolCall("submit", "{}"), agenttest.ToolCall("refund", "{}"))),
		agent.Tools(submit, refund), chats.Session("ann", "1")))
	if _, err := a.Run(t.Context(), "x"); err == nil {
		t.Fatal("not paused")
	}
	fork, err := chats.Fork(t.Context(), "ann", "1", "2", -1)
	if err != nil || fork.Conversation.Output == nil {
		t.Fatal(err, "the copy has no output")
	}
	r, err := a.Run(t.Context(), "", agent.Decide(agent.Decisions{"call_refund": agent.Approve()}))
	if err != nil || r.Output != "submitted" {
		t.Fatal(r, err)
	}
	c, err := chats.Load(t.Context(), "ann", "1")
	if err != nil || c.Conversation.Output != nil || len(c.Conversation.Pending) != 0 {
		t.Error(err, c.Conversation.Output)
	}
	if _, ok := c.Conversation.Messages[len(c.Conversation.Messages)-1].(*llm.Request); !ok {
		t.Error("the results are missing")
	}
}
