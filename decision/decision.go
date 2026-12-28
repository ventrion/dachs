package decision

import (
	"context"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// Question is a [YesNo], a [Choice] or a [Score]. They are used as values, not
// as pointers.
type Question interface {
	// about returns the question and what is to be known about it.
	about() (text string, context []Note)
}

// YesNo is a question whose answer is yes or no.
type YesNo struct {
	Text string
	// Yes and No say what the answers mean. They can be left out.
	Yes, No string
	Context []Note
}

// Choice asks for one of several options. The options may speak for
// themselves, without Text.
type Choice struct {
	Text    string
	Options []Option
	Context []Note
}

// Option is a possible answer to a [Choice].
type Option struct {
	Name        string
	Description string // can be left out
}

// Score asks for a position on a rubric.
type Score struct {
	Text string
	// Levels describe the rubric from the lowest level to the highest.
	Levels  []string
	Context []Note
}

// Note is something a model should know to understand a question. The name says
// what it is, such as "background" for what the whole task is about. No two
// notes of a question have the same name, and "question" is taken.
type Note struct{ Name, Text string }

func (q YesNo) about() (string, []Note)  { return q.Text, q.Context }
func (q Choice) about() (string, []Note) { return q.Text, q.Context }
func (q Score) about() (string, []Note)  { return q.Text, q.Context }

// Schema returns the schema of a boolean that asks this question.
func (q YesNo) Schema() *jsonschema.Schema {
	s := &jsonschema.Schema{Types: []string{"boolean"}, Description: q.Text}
	if q.Yes != "" || q.No != "" {
		s.OneOf = []*jsonschema.Schema{{Const: true, Description: q.Yes}, {Const: false, Description: q.No}}
	}
	return s
}

// Schema returns the schema of a string that asks this question.
func (q Choice) Schema() *jsonschema.Schema {
	s := &jsonschema.Schema{Types: []string{"string"}, Description: q.Text}
	for _, o := range q.Options {
		s.OneOf = append(s.OneOf, &jsonschema.Schema{Const: o.Name, Description: o.Description})
	}
	return s
}

// Schema returns the schema of an integer that asks this question. The lowest
// level is 0.
func (q Score) Schema() *jsonschema.Schema {
	s := &jsonschema.Schema{Types: []string{"integer"}, Description: q.Text}
	for i, level := range q.Levels {
		s.OneOf = append(s.OneOf, &jsonschema.Schema{Const: float64(i), Description: level})
	}
	return s
}

// Text returns a question with its context as plain text, for services that
// take nothing else. The meaning of the answers is not part of it. A note with
// the name "field" is left out if there is a question, which says more.
func Text(q Question) string {
	text, notes := q.about()
	if text != "" {
		notes = slices.DeleteFunc(slices.Clone(notes), func(n Note) bool { return n.Name == "field" })
		notes = append(notes, Note{"question", text})
	}
	if len(notes) == 1 {
		return notes[0].Text
	}
	lines := make([]string, len(notes))
	for i, n := range notes {
		first := min(1, len(n.Name))
		lines[i] = strings.ToUpper(n.Name[:first]) + n.Name[first:] + ": " + n.Text
	}
	return strings.Join(lines, "\n")
}

// Named is a question with the name under which its answer is found.
type Named struct {
	Name     string
	Question Question
}

// Request is a number of questions about the same thing. They are answered
// independently of each other.
type Request struct {
	// State is what the questions are about: a string, or anything that can be
	// encoded as JSON.
	State     any
	Questions []Named
	// Images belong to State, which refers to them as "<image 1>", "<image 2>"
	// and so on.
	Images []*llm.File
	// Messages are the conversation from which State was made, if it was, for
	// services that take one instead of State. They have the same images.
	Messages llm.History
	Settings llm.Settings
}

// StateText returns State as text: a string as it is, anything else as JSON.
func (r *Request) StateText() (string, error) {
	if s, ok := r.State.(string); ok {
		return s, nil
	}
	b, err := jsonx.Marshal(r.State)
	return string(b), err
}

// Result has the answers to a [Request] by the names of the questions.
type Result struct {
	Answers map[string]Answer
	// Model is the name reported by the service, which can be more specific
	// than the one requested.
	Model string
	ID    string
	Usage llm.Usage
}

// Answer is the answer to one question.
type Answer struct {
	// Yes is the probability that the answer to a [YesNo] is yes. A [Decider]
	// sets it to NaN if the service has not said.
	Yes float64
	// Choice is the name of the option that was chosen from a [Choice].
	Choice string
	// Score is the position on the rubric of a [Score]: 0 is the lowest level,
	// and 1.5 is between the second and the third.
	Score float64
	// Probabilities has every option of a Choice by its name, and every level
	// of a Score by its number, from "0".
	Probabilities map[string]float64
	// Confidence is how sure the service says it is of a Choice or a Score.
	// Services calculate it in different ways.
	Confidence float64
	// Refused is how a [Decider] reports that the service would not answer.
	// [Model] makes an error of it that matches llm.ErrContentFiltered.
	Refused bool
}

// Decider is a decision model as a provider implements it. [Model] checks
// requests before they get here, and the answers.
type Decider interface {
	// Info names the model. Of the profile, only ContextWindow, InputTypes and
	// NoSampling matter.
	Info() llm.Info
	// Decide answers all questions of a request. The images have data.
	Decide(ctx context.Context, r *Request) (*Result, error)
}

// Limits says how much a model takes in one request. Zero means that no limit
// is known.
type Limits struct {
	Images    int
	Questions int
	Options   int // of a Choice
	Levels    int // of a Score
}
