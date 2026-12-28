// Support is a customer service agent of a bank. It shows dependencies that
// change with every run, instructions made for a run, and checks of the output.
//
//	go run ./examples/support
package main

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"os"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/tool"
)

// Bank is what the tools need. Tests can use another one.
type Bank interface {
	Balance(ctx context.Context, customer int) (cents int, err error)
}

// Session is what differs between runs. The model never sees or chooses the
// customer, so it cannot be talked into looking at somebody else's account.
type Session struct {
	Customer int
	Name     string
}

// Advice is the answer.
type Advice struct {
	Text      string `json:"text" description:"Reply to the customer"`
	BlockCard bool   `json:"block_card" description:"Whether to block the card"`
	Risk      int    `json:"risk" minimum:"0" maximum:"10"`
}

func balance(ctx context.Context, _ struct{}) (string, error) {
	cents, err := deps.From[Bank](ctx).Balance(ctx, deps.From[Session](ctx).Customer)
	return fmt.Sprintf("%d.%02d EUR", cents/100, cents%100), err
}

func newAgent(model llm.Model) (*agent.Agent[Advice], error) {
	return agent.New[Advice](model,
		agent.Needs[Session](), agent.Needs[Bank](), // forgetting one is an error at once
		agent.Instructions("You are a support agent of our bank. Help the customer and judge the risk of the query."),
		agent.InstructionsFunc(func(ctx context.Context) (string, error) {
			return "The customer's name is " + deps.From[Session](ctx).Name + ".", nil
		}),
		agent.Tools(tool.New("balance", "The customer's current balance.", balance)),
		agent.CheckOutput(func(_ context.Context, a Advice) error {
			if a.BlockCard && a.Risk < 5 {
				return llm.Retryf("a card is only blocked if the risk is at least 5")
			}
			return nil
		}),
	)
}

type demoBank struct{}

func (demoBank) Balance(context.Context, int) (int, error) { return 12345, nil }

func run(ctx context.Context, model llm.Model) error {
	a, err := newAgent(model)
	if err != nil {
		return err
	}
	session := agent.Deps(Session{Customer: 123, Name: "Ada"}, demoBank{})
	for _, question := range []string{"What is my balance?", "I just lost my card!"} {
		res, err := a.Run(ctx, question, session)
		if err != nil {
			return err
		}
		fmt.Printf("> %s\n%+v\n", question, res.Output)
	}
	return nil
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
