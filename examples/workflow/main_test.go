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
		text := p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Text()
		switch {
		case text == "Topic: gophers":
			return agenttest.Text("first")(ctx, p)
		case strings.Contains(text, "Your last attempt:\nfirst\n\nThe critic says: Rhyme!"):
			return agenttest.Text("second")(ctx, p)
		case text == "first":
			return agenttest.Call("final_result", `{"good":false,"advice":"Rhyme!"}`)(ctx, p)
		case text == "second":
			return agenttest.Call("final_result", `{"good":true}`)(ctx, p)
		}
		t.Errorf("unexpected: %q", text)
		return nil, llm.ErrInvalidRequest
	})
	g, err := newGraph(m)
	if err != nil {
		t.Fatal(err)
	}
	state := &State{}
	if text, err := g.Run(t.Context(), state, "gophers"); err != nil || text != "second" || state.Attempts != 2 {
		t.Error(text, err, state)
	}
	if d := g.Mermaid(); !strings.Contains(d, "review") {
		t.Error(d)
	}
}
