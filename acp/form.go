package acp

import (
	"encoding/json/jsontext"
	"fmt"
	"strings"
	"unicode"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/kit/ask"
)

type elicitationRequest struct {
	Session string         `json:"sessionId,omitzero"`
	Call    string         `json:"toolCallId,omitzero"`
	Mode    string         `json:"mode"`
	Message string         `json:"message"`
	Schema  jsontext.Value `json:"requestedSchema,omitzero"`
}

type elicitationResponse struct {
	Action  string         `json:"action"`
	Content map[string]any `json:"content,omitempty"`
}

// form returns the text and the schema of a form for questions. The question
// with the index 0 has the fields q1, and q1_text for an answer in the user's
// own words.
func form(q ask.Questions) (message string, schema jsontext.Value) {
	type choice struct {
		Const string `json:"const"`
		Title string `json:"title"`
	}
	type items struct {
		AnyOf []choice `json:"anyOf"`
	}
	type field struct {
		Type        string   `json:"type"`
		Title       string   `json:"title"`
		Description string   `json:"description,omitzero"`
		OneOf       []choice `json:"oneOf,omitempty"`
		Items       *items   `json:"items,omitzero"`
	}
	var fields strings.Builder // an object, whose order is that of the questions
	add := func(name string, f field) {
		if fields.Len() > 0 {
			fields.WriteByte(',')
		}
		fmt.Fprintf(&fields, "%q:%s", name, jsonx.MustMarshal(f))
	}
	for i, x := range q.List {
		name := fmt.Sprintf("q%d", i+1)
		if len(x.Options) == 0 {
			add(name+"_text", field{Type: "string", Title: x.Header, Description: x.Text})
			continue
		}
		f := field{Type: "string", Title: x.Header, Description: x.Text}
		var choices []choice
		for _, o := range x.Options {
			choices = append(choices, choice{o.Label, o.Label})
			if o.Description != "" {
				f.Description += "\n" + o.Label + ": " + o.Description
			}
		}
		if f.OneOf = choices; x.Several {
			f.Type, f.OneOf, f.Items = "array", nil, &items{choices}
		}
		add(name, f)
		add(name+"_text", field{Type: "string", Title: x.Header + ": another answer"})
	}
	message = "The agent has a question."
	if len(q.List) > 1 {
		message = "The agent has some questions."
	}
	return message, jsontext.Value(`{"type":"object","properties":{` + fields.String() + `}}`)
}

// answers reads a form that was filled in. What is missing or strange counts as
// no answer.
func answers(q ask.Questions, content map[string]any) ask.Reply {
	var out ask.Reply
	for i, x := range q.List {
		name := fmt.Sprintf("q%d", i+1)
		a := ask.Answer{Header: x.Header}
		if text, _ := content[name+"_text"].(string); strings.TrimSpace(text) != "" {
			a.Text = clean(text)
		} else {
			switch v := content[name].(type) {
			case string:
				a.Chosen = []string{v}
			case []any:
				for _, v := range v {
					if label, ok := v.(string); ok {
						a.Chosen = append(a.Chosen, label)
					}
				}
			}
		}
		if a.Text == "" && (len(a.Chosen) == 0 || (ask.Questions{List: []ask.Question{x}}).Check(ask.Reply{Answers: []ask.Answer{a}}) != nil) {
			a.Chosen, a.Text = nil, "(no answer)"
		}
		out.Answers = append(out.Answers, a)
	}
	return out
}

// clean removes control and invisible characters except for line breaks.
func clean(s string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r == '\t':
			return ' '
		case unicode.IsGraphic(r) || r == '\n':
			return r
		}
		return -1
	}, s)
}
