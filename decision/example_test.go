package decision_test

import (
	"context"
	"fmt"
	"log"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/decision"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// keywords is a very small decision model. The likeliest option is the one
// whose description shares the most words with the text.
type keywords struct{}

func (keywords) Info() llm.Info { return llm.Info{Provider: "example", Name: "keywords"} }

func (keywords) Decide(_ context.Context, r *decision.Request) (*decision.Result, error) {
	text, err := r.StateText()
	if err != nil {
		return nil, err
	}
	similar := func(description string) float64 {
		n := 0.1
		for word := range strings.FieldsSeq(strings.ToLower(description)) {
			if strings.Contains(strings.ToLower(text), word) {
				n++
			}
		}
		return n
	}
	res := &decision.Result{Answers: map[string]decision.Answer{}}
	for _, q := range r.Questions {
		a := decision.Answer{Probabilities: map[string]float64{}}
		switch question := q.Question.(type) {
		case decision.YesNo:
			yes, no := similar(question.Yes), similar(question.No)
			a = decision.Answer{Yes: yes / (yes + no)}
		case decision.Choice:
			total, best := 0.0, 0.0
			for _, o := range question.Options {
				total += similar(o.Description)
			}
			for _, o := range question.Options {
				n := similar(o.Description)
				if a.Probabilities[o.Name] = n / total; n > best {
					a.Choice, best = o.Name, n
				}
			}
			a.Confidence = best / total
		default:
			return nil, llm.Unsupportedf("rubrics")
		}
		res.Answers[q.Name] = a
	}
	return res, nil
}

func ExampleModel_Decide() {
	model := &decision.Model{Decider: keywords{}}
	res, err := model.Decide(context.Background(), &decision.Request{
		State: "I was charged twice, I want my money back!",
		Questions: []decision.Named{
			{Name: "refund", Question: decision.YesNo{Text: "Do they want a refund?", Yes: "money back", No: "a question"}},
			{Name: "team", Question: decision.Choice{Text: "Which team owns it?", Options: []decision.Option{
				{Name: "billing", Description: "charged money invoice"},
				{Name: "technical", Description: "error crash broken"},
			}}},
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("refund: %.2f\n", res.Answers["refund"].Yes)
	fmt.Printf("team: %s, %.2f\n", res.Answers["team"].Choice, res.Answers["team"].Probabilities["billing"])
	// Output:
	// refund: 0.66
	// team: billing, 0.95
}

type Team string

// JSONSchema tells the model what the teams do.
func (Team) JSONSchema() *jsonschema.Schema {
	return decision.Choice{Text: "Which team owns it?", Options: []decision.Option{
		{Name: "billing", Description: "charged money invoice"},
		{Name: "technical", Description: "error crash broken"},
	}}.Schema()
}

// A decision model does what it is sure of, and a language model the rest.
func ExampleModel() {
	type Ticket struct {
		Team Team `json:"team"`
	}
	small := &decision.Model{Decider: keywords{}, Options: decision.Options{Answer: 0.8}}
	large := agenttest.Script(agenttest.Call(agent.DefaultOutputName, `{"team": "technical"}`))

	triage, err := agent.New[Ticket](llm.NewFallback(small, large))
	if err != nil {
		log.Fatal(err)
	}
	for _, text := range []string{"I was charged twice, I want my money back!", "It does not work."} {
		res, err := triage.Run(context.Background(), text)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(res.Output.Team, "by", res.Response().Provider)
	}
	// Output:
	// billing by example
	// technical by test
}
