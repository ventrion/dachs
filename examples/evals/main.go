// Evals measures how well an agent works, and compares two sets of instructions.
//
//	go run ./examples/evals
package main

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/evals"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
)

// Event is what the agent finds in a text.
type Event struct {
	Title string `json:"title"`
	Day   string `json:"day" description:"As 2006-01-02"`
}

func dataset(judge llm.Model) evals.Dataset[string, Event] {
	return evals.Dataset[string, Event]{
		Name: "events",
		Cases: []evals.Case[string, Event]{
			{Name: "plain", Input: "The picnic is on 3 May 2027.", Want: &Event{"Picnic", "2027-05-03"}},
			{Name: "relative", Input: "Today is 2027-05-03. Tomorrow we play chess.", Want: &Event{"Chess", "2027-05-04"}},
		},
		Evaluators: []evals.Evaluator{
			evals.FuncOf("day", func(_ context.Context, t *evals.Trial) (bool, error) {
				return t.Output.(Event).Day == t.Want.(Event).Day, nil
			}),
			evals.MaxDuration{Limit: 30 * time.Second},
			evals.Judge{Model: judge, Name: "title", Rubric: "The title names the event in at most three words.", Input: true},
		},
	}
}

func compare(ctx context.Context, model llm.Model) ([]*evals.Report, error) {
	var reports []*evals.Report
	for _, variant := range []struct{ name, instructions string }{
		{"short", "Extract the event."},
		{"detailed", "Extract the event. Work out dates that are given relative to others. Titles have at most three words."},
	} {
		a, err := agent.New[Event](model, agent.Instructions(variant.instructions))
		if err != nil {
			return nil, err
		}
		report, err := dataset(model).Run(ctx, func(ctx context.Context, text string) (Event, error) {
			res, err := a.Run(ctx, text)
			if err != nil {
				return Event{}, err
			}
			return res.Output, nil
		}, evals.Options{Name: variant.name})
		if err != nil {
			return nil, err
		}
		reports = append(reports, report)
	}
	return reports, nil
}

func run(ctx context.Context, model llm.Model) error {
	reports, err := compare(ctx, model)
	for _, r := range reports {
		fmt.Println(r)
	}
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
