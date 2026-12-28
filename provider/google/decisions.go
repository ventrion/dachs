package google

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"fmt"
	"math"
	"strings"

	"github.com/ventrion/dachs/decision"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

const decisionsProvider = "google-decisions"

func init() {
	llm.Register(decisionsProvider, open(Client{}, func(c Client, name string) llm.Model { return c.Decisions(name) }))
}

// Decisions returns a model that answers questions with the Decisions API
// instead of writing text, such as "gemini-decision-2". Package decision tells
// how it is used by agents and without one. It is also available as
// "google-decisions" to llm.Open. Google Cloud does not have it.
func (c Client) Decisions(model string) *decision.Model {
	d := &decisions{service: c.service(), name: model}
	d.Provider = decisionsProvider
	return &decision.Model{Decider: d, Limits: decision.Limits{Questions: 1000, Options: 255, Levels: 255}}
}

type decisions struct {
	*service
	name string
}

func (d *decisions) Info() llm.Info {
	return llm.Info{Provider: d.Provider, Name: d.name, Profile: llm.Profile{InputTypes: []string{"image/"}, NoSampling: true}}
}

type decisionQuestion struct {
	Type         string `json:"type"`
	Instructions string `json:"instructions"`
	Criteria     any    `json:"criteria,omitzero"`
}

// decisionOptions are an object with the descriptions by name, in the order in
// which the model is to read them.
type decisionOptions []decision.Option

func (options decisionOptions) MarshalJSONTo(enc *jsontext.Encoder) error {
	if err := enc.WriteToken(jsontext.BeginObject); err != nil {
		return err
	}
	for _, o := range options {
		description := jsontext.Null
		if o.Description != "" {
			description = jsontext.String(o.Description)
		}
		if err := cmp.Or(enc.WriteToken(jsontext.String(o.Name)), enc.WriteToken(description)); err != nil {
			return err
		}
	}
	return enc.WriteToken(jsontext.EndObject)
}

func convertQuestion(q decision.Question) decisionQuestion {
	out := decisionQuestion{Instructions: decision.Text(q)}
	switch q := q.(type) {
	case decision.YesNo:
		out.Type = "noul"
		if q.Yes != "" || q.No != "" {
			out.Criteria = struct {
				Yes string `json:"true_description,omitzero"`
				No  string `json:"false_description,omitzero"`
			}{q.Yes, q.No}
		}
	case decision.Choice:
		out.Type = "choice"
		out.Criteria = decisionOptions(q.Options)
	case decision.Score:
		out.Type, out.Criteria = "score", q.Levels
	}
	return out
}

func (d *decisions) Decide(ctx context.Context, r *decision.Request) (*decision.Result, error) {
	if d.cloud {
		return nil, llm.Unsupportedf("decisions with Google Cloud; use the Gemini API")
	}
	text, err := r.StateText()
	if err != nil {
		return nil, err
	}
	var input any = text
	if len(r.Images) > 0 {
		blocks := []map[string]string{{"type": "text", "text": text}}
		for i, f := range r.Images {
			image := map[string]string{"type": "image", "data": f.Base64(), "mime_type": f.MediaType}
			if level := resolution(f, r.Settings); level != "" {
				image["resolution"] = level
			}
			blocks = append(blocks, map[string]string{"type": "text", "text": fmt.Sprintf("<image %d>:", i+1)}, image)
		}
		input = blocks
	}
	// The API allows few characters in the names of questions.
	questions, names := map[string]decisionQuestion{}, map[string]string{}
	for i, q := range r.Questions {
		id := fmt.Sprintf("q%d", i)
		questions[id], names[id] = convertQuestion(q.Question), q.Name
	}
	var res struct {
		Answers map[string]struct {
			Yes           *float64           `json:"noul"`
			Choice        string             `json:"choice"`
			Score         float64            `json:"score"`
			Confidence    float64            `json:"confidence"`
			Probabilities map[string]float64 `json:"probabilities"`
		} `json:"answers"`
		Usage struct {
			Input      int `json:"total_input_tokens"`
			Output     int `json:"total_output_tokens"`
			ByModality []struct {
				Modality string `json:"modality"`
				Tokens   int    `json:"tokens"`
			} `json:"input_tokens_by_modality"`
		} `json:"usage"`
	}
	if _, err := d.JSON(ctx, httpx.Request{
		Path: "/decisions", Settings: r.Settings, Model: d.name,
		Body: map[string]any{"model": d.name, "input": input, "questions": questions},
	}, &res); err != nil {
		return nil, err
	}
	tokens := usage{Prompt: res.Usage.Input, Candidates: res.Usage.Output}
	for _, u := range res.Usage.ByModality {
		tokens.PromptDetails = append(tokens.PromptDetails, modality{strings.ToUpper(u.Modality), u.Tokens})
	}
	// The response says neither its ID nor which model it is from.
	out := &decision.Result{Answers: map[string]decision.Answer{}, Model: d.name, Usage: tokens.convert()}
	for id, a := range res.Answers {
		name := cmp.Or(names[id], id)
		answer := decision.Answer{Yes: math.NaN(), Choice: a.Choice, Score: a.Score, Confidence: a.Confidence, Probabilities: a.Probabilities}
		if a.Yes != nil {
			answer.Yes, answer.Confidence = *a.Yes, 0
		}
		// Google does not round, so the sum must be exact.
		sum := 0.0
		for _, p := range a.Probabilities {
			sum += p
		}
		if len(a.Probabilities) > 0 && math.Abs(sum-1) > 1e-6 {
			return nil, &llm.APIError{
				Provider: d.Provider, Model: d.name, Kind: llm.ErrBadResponse,
				Message: fmt.Sprintf("the probabilities for %q add up to %v", name, sum),
			}
		}
		out.Answers[name] = answer
	}
	return out, nil
}

// resolution returns the detail with which an image is read, such as "low", or
// "" for the default.
func resolution(f *llm.File, s llm.Settings) string {
	level := ""
	if o := llm.OptionsOf[*Options](s); o != nil {
		level = o.MediaResolution
	}
	var own struct {
		Level string `json:"level"`
	}
	if v, ok := f.Extra["mediaResolution"]; ok && jsonx.Convert(v, &own) == nil {
		level = cmp.Or(own.Level, level)
	}
	level = strings.TrimPrefix(level, "MEDIA_RESOLUTION_")
	if level == "UNSPECIFIED" {
		return ""
	}
	return strings.ToLower(level)
}
