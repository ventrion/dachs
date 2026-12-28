// Delegation has an editor who hands research to another agent, which is just
// another tool. Its usage counts towards the limits of the editor.
//
//	go run ./examples/delegation "the history of the zipper"
package main

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
)

func newAgent(model llm.Model) (*agent.Agent[string], error) {
	type Facts struct {
		Facts []string `json:"facts" minItems:"1"`
	}
	researcher, err := agent.New[Facts](model,
		agent.Name("researcher"),
		agent.Instructions("Collect facts about one question. Only what you are sure of."),
	)
	if err != nil {
		return nil, err
	}
	return agent.New[string](model,
		agent.Name("editor"),
		agent.Instructions("Write a short article. Have the researcher find out about several questions at the same time first."),
		agent.Tools(researcher.Tool("research", "Collects facts about a question.")),
		agent.Limit(agent.Limits{Requests: 20}), // for both together
	)
}

func run(ctx context.Context, model llm.Model) error {
	a, err := newAgent(model)
	if err != nil {
		return err
	}
	s := a.Stream(ctx, "Write about "+cmp.Or(strings.Join(os.Args[1:], " "), "badgers"))
	for ev := range s.Events() {
		switch ev := ev.(type) {
		case *agent.ToolStarted:
			fmt.Println("asks:", ev.Args)
		case *llm.PartDelta:
			fmt.Print(ev.Text)
		}
	}
	res, err := s.Result()
	if err != nil {
		return err
	}
	fmt.Printf("\n(%s)\n", res.Usage)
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
