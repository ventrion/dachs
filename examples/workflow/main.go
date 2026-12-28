// Workflow is a graph of steps: one agent writes, another one criticizes, until
// the text is good enough. The graph can be drawn, and a run can be stored
// between any two steps.
//
// The same with a for loop would be shorter; package graph says when a graph is
// worth it.
//
//	go run ./examples/workflow
package main

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"os"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/graph"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
)

// State is what the steps share.
type State struct {
	Topic    string
	Draft    string
	Attempts int
}

// Review is what the critic says.
type Review struct {
	Good   bool   `json:"good"`
	Advice string `json:"advice,omitzero" description:"What to change, if it is not good"`
}

func newGraph(model llm.Model) (*graph.Graph[State, string, string], error) {
	writer, err := agent.New[string](model, agent.Instructions("You write limericks. Answer with nothing but the limerick."))
	if err != nil {
		return nil, err
	}
	critic, err := agent.New[Review](model, agent.Instructions("You judge limericks strictly: rhyme, rhythm, wit."))
	if err != nil {
		return nil, err
	}

	g := graph.New[State, string, string]("limerick")
	write := g.Step("write", func(ctx context.Context, r *graph.Run[State], advice string) (string, error) {
		if r.State.Attempts++; r.State.Topic == "" {
			r.State.Topic = advice // the input of the graph
		}
		prompt := "Topic: " + r.State.Topic
		if r.State.Draft != "" {
			prompt += "\n\nYour last attempt:\n" + r.State.Draft + "\n\nThe critic says: " + advice
		}
		res, err := writer.Run(ctx, prompt)
		if err != nil {
			return "", err
		}
		r.State.Draft = res.Output
		return res.Output, nil
	})
	review := g.Step("review", func(ctx context.Context, r *graph.Run[State], draft string) (Review, error) {
		res, err := critic.Run(ctx, draft)
		if err != nil {
			return Review{}, err
		}
		if r.State.Attempts == 3 {
			res.Output.Good = true // it has to do
		}
		return res.Output, nil
	})
	revise := g.Step("revise", func(_ context.Context, _ *graph.Run[State], v Review) (string, error) { return v.Advice, nil })
	publish := g.Step("publish", func(_ context.Context, r *graph.Run[State], _ Review) (string, error) { return r.State.Draft, nil })

	g.Start().To(write)
	write.To(review)
	review.When("good", func(v Review) bool { return v.Good }, publish).Else(revise)
	revise.To(write)
	publish.To(g.End())
	return g, nil
}

func run(ctx context.Context, model llm.Model) error {
	g, err := newGraph(model)
	if err != nil {
		return err
	}
	fmt.Println(g.Mermaid())
	state := &State{}
	text, err := g.Run(ctx, state, "a gopher who learns to cook")
	if err != nil {
		return err
	}
	fmt.Printf("%s\n(after %d attempts)\n", text, state.Attempts)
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
