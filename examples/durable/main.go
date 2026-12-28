// Durable is a workflow that survives crashes. The agent asks a person before it
// refunds something, and waits for the answer for as long as it takes. Stop the
// program at any time and start it again: it goes on where it was, and does
// nothing twice.
//
//	go run ./examples/durable begin 17      # begins and waits; press Ctrl+C
//	go run ./examples/durable approve 17    # in another terminal, or later
//	go run ./examples/durable begin 17      # goes on
package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log"
	"os"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

type refund struct {
	Order  string  `json:"order"`
	Amount float64 `json:"amount" description:"In euros"`
}

func newWorkflow(model llm.Model, engine *durable.Engine) (*durable.Workflow[string, string], error) {
	pay := func(ctx context.Context, in refund) (string, error) {
		// A payment service uses the key to recognize a request it has had before,
		// in case the program dies between the payment and storing the result.
		fmt.Printf("paying %.2f for order %s (key %s)\n", in.Amount, in.Order, durable.Key(ctx))
		return "paid", nil
	}
	clerk, err := agent.New[string](model,
		durable.Agent(), // requests and tool calls become steps
		agent.Instructions("You handle complaints. Refund orders if that is justified."),
		agent.Tools(tool.New("refund", "Refund an order.", pay, tool.NeedsApproval())),
		agent.OnPaused(func(ctx context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
			decisions := agent.Decisions{}
			for _, call := range calls {
				fmt.Printf("waiting for approval of %s %s\n", call.Tool, call.Args)
				approved, err := durable.Receive[bool](ctx, "approval")
				if err != nil {
					return nil, err
				}
				if decisions[call.CallID] = agent.Deny("The manager has refused."); approved {
					decisions[call.CallID] = agent.Approve()
				}
			}
			return decisions, nil
		}),
	)
	if err != nil {
		return nil, err
	}
	return engine.Workflow("complaint", func(ctx context.Context, text string) (string, error) {
		res, err := clerk.Run(ctx, text)
		if err != nil {
			return "", err
		}
		return res.Output, nil
	}), nil
}

func run(ctx context.Context, model llm.Model) error {
	if len(os.Args) != 3 {
		return errors.New("usage: durable begin|approve order")
	}
	engine := &durable.Engine{Store: store.Dir("workflows")}
	id := "complaint-" + os.Args[2]
	if os.Args[1] == "approve" {
		return engine.Send(ctx, id, "approval", true)
	}
	w, err := newWorkflow(model, engine)
	if err != nil {
		return err
	}
	text, err := w.Run(ctx, id, "Order "+os.Args[2]+" for 25 euros arrived broken. I want my money back!")
	fmt.Println(text)
	return err
}

func main() {
	model, err := llm.Open(cmp.Or(os.Getenv("DACHS_MODEL"), "anthropic:claude-sonnet-5-6"))
	if err != nil {
		log.Fatal(err)
	}
	if err := run(context.Background(), model); err != nil {
		log.Fatal(err)
	}
}
