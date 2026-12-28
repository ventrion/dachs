package openai

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strconv"

	"github.com/ventrion/dachs/decision"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

func init() {
	llm.Register("openai-decisions", open(func(c Client, name string) llm.Model { return c.Decisions(name) }))
}

// Decisions returns a model that answers questions with OpenAI's Decisions API
// instead of writing text. Package decision tells how it is used by agents and
// without one. It is also available as "openai-decisions" to llm.Open.
func (c Client) Decisions(model string) *decision.Model {
	c.Provider = c.provider() + "-decisions" // it has its own prices, and responses that nobody can continue
	d := &decisions{responses{client: c.http(), name: model}}
	d.profile = llm.Profile{InputTypes: []string{"image/"}, NoSampling: true}
	return &decision.Model{Decider: d, Limits: decision.Limits{Images: 128, Questions: 200, Options: 255, Levels: 10}}
}

// decisions writes conversations like the Responses API.
type decisions struct{ responses }

type decisionQuestion struct {
	Type         string           `json:"type"`
	Name         string           `json:"name"`
	Instructions string           `json:"instructions"`
	Choices      []decisionOption `json:"choices,omitempty"`
	Levels       []decisionOption `json:"levels,omitempty"`
}

type decisionOption struct {
	Value       string `json:"value,omitzero"` // of a choice
	Label       string `json:"label,omitzero"` // of a level
	Description string `json:"description,omitzero"`
}

type decisionAnswer struct {
	Type          string   `json:"type"`
	Name          string   `json:"name"`
	Probability   *float64 `json:"probability"`
	Choice        string   `json:"choice"`
	Score         float64  `json:"score"`
	Confidence    float64  `json:"confidence"`
	Probabilities []struct {
		Value       any     `json:"value"` // of a level, a number
		Label       string  `json:"label"`
		Probability float64 `json:"probability"`
	} `json:"probabilities"`
}

func (d *decisions) Decide(ctx context.Context, r *decision.Request) (*decision.Result, error) {
	input, err := d.decisionInput(ctx, r)
	if err != nil {
		return nil, err
	}
	questions := make([]decisionQuestion, len(r.Questions))
	for i, q := range r.Questions {
		questions[i] = convertQuestion(q)
	}
	var res struct {
		Model   string           `json:"model"`
		Answers []decisionAnswer `json:"answers"`
		Usage   responseUsage    `json:"usage"`
	}
	header, err := d.client.JSON(ctx, httpx.Request{
		Path: "/decisions", Settings: r.Settings, Model: d.name,
		Body: map[string]any{"model": d.name, "input": input, "questions": questions},
	}, &res)
	if err != nil {
		return nil, err
	}
	out := &decision.Result{Answers: map[string]decision.Answer{}, Model: res.Model, ID: header.Get("X-Request-Id"), Usage: res.Usage.convert()}
	for _, a := range res.Answers {
		if _, twice := out.Answers[a.Name]; twice {
			return nil, &llm.APIError{Provider: d.client.Provider, Model: d.name, Kind: llm.ErrBadResponse, Message: fmt.Sprintf("there are two answers to %q", a.Name)}
		}
		answer := decision.Answer{Yes: math.NaN(), Choice: a.Choice, Score: a.Score, Confidence: a.Confidence, Refused: a.Type == "refusal"}
		if a.Probability != nil {
			answer.Yes = *a.Probability
		}
		if len(a.Probabilities) > 0 {
			answer.Probabilities = map[string]float64{}
		}
		for _, p := range a.Probabilities {
			name, ok := p.Value.(string)
			if !ok {
				name = p.Label
			}
			answer.Probabilities[name] = p.Probability
		}
		out.Answers[a.Name] = answer
	}
	return out, nil
}

// convertQuestion writes a question as OpenAI wants it, with text for
// everything there is to know about it.
func convertQuestion(q decision.Named) decisionQuestion {
	out := decisionQuestion{Name: q.Name}
	switch q := q.Question.(type) {
	case decision.YesNo:
		out.Type = "predicate"
		q.Context = slices.Clone(q.Context)
		// There is no other place for what the answers mean.
		for _, meaning := range []decision.Note{{Name: "if yes", Text: q.Yes}, {Name: "if no", Text: q.No}} {
			if meaning.Text != "" {
				q.Context = append(q.Context, meaning)
			}
		}
		out.Instructions = decision.Text(q)
	case decision.Choice:
		out.Type, out.Instructions = "choice", decision.Text(q)
		for _, o := range q.Options {
			out.Choices = append(out.Choices, decisionOption{Value: o.Name, Description: o.Description})
		}
	case decision.Score:
		out.Type, out.Instructions = "score", decision.Text(q)
		for i, level := range q.Levels {
			out.Levels = append(out.Levels, decisionOption{Label: strconv.Itoa(i), Description: level})
		}
	}
	return out
}

// decisionInput returns the conversation as items of the Responses API, which
// the Decisions API reads too, or else the state as a message of the user.
func (d *decisions) decisionInput(ctx context.Context, r *decision.Request) (any, error) {
	var items []any
	if len(r.Messages) == 0 {
		text, err := r.StateText()
		if err != nil {
			return nil, err
		}
		content := []any{inputText(text)}
		for i, f := range r.Images {
			image, err := d.file(ctx, f)
			if err != nil {
				return nil, err
			}
			content = append(content, inputText(fmt.Sprintf("<image %d>:", i+1)), image)
		}
		items = []any{inputMessage("user", content)}
	}
	p := llm.Prompt{Messages: r.Messages}
	system, turns := p.Turns(llm.TurnOptions{Provider: d.client.Provider, SystemInHistory: true})
	for _, s := range system {
		items = append(items, inputMessage("system", []any{inputText(s.Text)}))
	}
	for _, t := range turns {
		var err error
		if items, err = d.input(ctx, items, []llm.Turn{t}); err != nil {
			return nil, err
		}
		if t.Response == nil {
			continue
		}
		// Messages of the assistant can only have text.
		for _, part := range t.Response.Parts {
			if p, ok := part.(*llm.FilePart); ok {
				image, err := d.file(ctx, p.File)
				if err != nil {
					return nil, err
				}
				items = append(items, inputMessage("user", []any{inputText("The assistant has made this image:"), image}))
			}
		}
	}

	// The result of a call that is not in the conversation any more is refused.
	called := map[any]bool{}
	for i, item := range items {
		item := item.(map[string]any)
		switch item["type"] {
		case "function_call":
			called[item["call_id"]] = true
		case "function_call_output":
			if called[item["call_id"]] {
				continue
			}
			content := []any{inputText("A tool has returned this:")}
			if text, ok := item["output"].(string); ok {
				content = append(content, inputText(text))
			} else {
				content = append(content, item["output"].([]any)...)
			}
			items[i] = inputMessage("user", content)
		}
	}
	if len(items) == 1 {
		if item := items[0].(map[string]any); item["role"] == "user" {
			if text, ok := item["content"].(string); ok {
				return text, nil
			}
		}
	}
	return items, nil
}
