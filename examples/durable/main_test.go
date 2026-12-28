package main

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

// The first process dies while it waits. The second one goes on.
func Test(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		data := &store.Memory{}
		requests := 0
		m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			if requests++; len(p.Messages) == 1 {
				return agenttest.Call("refund", `{"order":"17","amount":25}`)(ctx, p)
			}
			return agenttest.Text("You get your money back.")(ctx, p)
		})
		process := func() (*durable.Engine, *durable.Workflow[string, string]) {
			e := &durable.Engine{Store: data}
			w, err := newWorkflow(m, e)
			if err != nil {
				t.Fatal(err)
			}
			return e, w
		}
		_, w := process()
		ctx, cancel := context.WithTimeout(t.Context(), time.Hour)
		defer cancel()
		if _, err := w.Run(ctx, "17", "broken"); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatal(err)
		}
		e, w := process()
		if err := e.Send(t.Context(), "17", "approval", true); err != nil {
			t.Fatal(err)
		}
		if text, err := w.Run(t.Context(), "17", "broken"); err != nil || text != "You get your money back." || requests != 2 {
			t.Error(text, err, requests)
		}
	})
}
