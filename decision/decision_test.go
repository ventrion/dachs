package decision

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// script is a decision model that gives prepared answers. Questions that have
// none are answered with no, or with the first option or level.
type script struct {
	info     llm.Info
	answers  map[string]Answer
	err      error
	requests []*Request
}

func (s *script) Info() llm.Info {
	if s.info.Name == "" {
		s.info = llm.Info{Provider: "test", Name: "scripted", Profile: llm.Profile{InputTypes: []string{"image/"}}}
	}
	return s.info
}

func (s *script) Decide(_ context.Context, r *Request) (*Result, error) {
	s.requests = append(s.requests, r)
	if s.err != nil {
		return nil, s.err
	}
	res := &Result{Answers: map[string]Answer{}, Model: "scripted-1", ID: "r1", Usage: llm.Usage{Requests: 1, InputTokens: 10}}
	for _, q := range r.Questions {
		a, ok := s.answers[q.Name]
		if !ok {
			switch q := q.Question.(type) {
			case Choice:
				a = pick(q, q.Options[0].Name, 1)
			case Score:
				a = level(0, spread(len(q.Levels), 0)...)
			}
		} else if c, ok := q.Question.(Choice); ok && a.Probabilities == nil {
			a = pick(c, a.Choice, a.Confidence)
		}
		res.Answers[q.Name] = a
	}
	return res, nil
}

// pick chooses an option with a probability. The rest goes to the others.
func pick(q Choice, name string, p float64) Answer {
	a := Answer{Choice: name, Confidence: p, Probabilities: map[string]float64{}}
	for _, o := range q.Options {
		a.Probabilities[o.Name] = (1 - p) / float64(len(q.Options)-1)
	}
	a.Probabilities[name] = p
	return a
}

func chosen(name string, p float64) Answer {
	return Answer{Choice: name, Confidence: p}
}

func yes(p float64) Answer { return Answer{Yes: p} }

func level(score float64, p ...float64) Answer {
	a := Answer{Score: score, Confidence: 0.9, Probabilities: map[string]float64{}}
	for i, p := range p {
		a.Probabilities[fmt.Sprint(i)] = p
	}
	return a
}

func spread(n, at int) []float64 {
	p := make([]float64, n)
	p[at] = 1
	return p
}

func ask(questions ...Named) *Request {
	return &Request{State: "My card was charged twice.", Questions: questions}
}

func TestDecide(t *testing.T) {
	d := &script{answers: map[string]Answer{
		"urgent": yes(0.8),
		"team":   chosen("billing", 0.9),
		"anger":  level(1.3, 0.1, 0.5, 0.4),
	}}
	m := &Model{Decider: d}
	res, err := m.Decide(t.Context(), ask(
		Named{"urgent", YesNo{Text: "Is it urgent?"}},
		Named{"team", Choice{Options: []Option{{"billing", "Money"}, {"sales", ""}}}},
		Named{"anger", Score{Text: "How angry?", Levels: []string{"calm", "annoyed", "furious"}}},
	))
	if err != nil {
		t.Fatal(err)
	}
	if res.Answers["urgent"].Yes != 0.8 || res.Answers["team"].Choice != "billing" || res.Answers["anger"].Score != 1.3 || res.Usage.Requests != 1 {
		t.Errorf("got %+v", res)
	}
	if q := d.requests[0].Questions[1].Question.(Choice); q.Text != "Which of these applies?" {
		t.Errorf("a choice without a text is sent as %q", q.Text)
	}
}

func TestDecideRefuses(t *testing.T) {
	yesNo := YesNo{Text: "Is it?"}
	two := []Option{{"a", ""}, {"b", ""}}
	for name, test := range map[string]struct {
		request *Request
		want    string
	}{
		"nothing":           {ask(), "no questions"},
		"no name":           {ask(Named{"", yesNo}), "name of its own"},
		"same name":         {ask(Named{"q", yesNo}, Named{"q", yesNo}), "name of its own"},
		"no question":       {ask(Named{Name: "q"}), "there is no question"},
		"pointer":           {ask(Named{"q", &yesNo}), "not a *decision.YesNo"},
		"same notes":        {ask(Named{"q", YesNo{Text: "?", Context: []Note{{"a", "x"}, {"a", "y"}}}}), `the note "a" needs`},
		"note without name": {ask(Named{"q", YesNo{Context: []Note{{"", "x"}}}}), `the note "" needs`},
		"no text":           {ask(Named{"q", YesNo{}}), "no text"},
		"one option":        {ask(Named{"q", Choice{Options: two[:1]}}), "two options"},
		"same options":      {ask(Named{"q", Choice{Options: []Option{{"a", ""}, {"a", ""}}}}), `the option "a"`},
		"many options":      {ask(Named{"q", Choice{Options: append(two, Option{"c", ""}, Option{"d", ""})}}), "at most 3"},
		"one level":         {ask(Named{"q", Score{Levels: []string{"x"}}}), "two levels"},
		"many levels":       {ask(Named{"q", Score{Levels: []string{"x", "y", "z"}}}), "at most 2"},
		"many questions":    {ask(Named{"1", yesNo}, Named{"2", yesNo}, Named{"3", yesNo}), "at most 2"},
		"body": {&Request{State: "x", Questions: []Named{{"q", yesNo}},
			Settings: llm.Settings{Body: map[string]any{"questions": 1}}}, "Settings.Body"},
		"images": {&Request{State: "x", Questions: []Named{{"q", yesNo}},
			Images: []*llm.File{llm.Data([]byte("1"), "image/png"), llm.Data([]byte("2"), "image/png")}}, "at most 1"},
		"image type": {&Request{State: "x", Questions: []Named{{"q", yesNo}},
			Images: []*llm.File{llm.Data([]byte("1"), "application/pdf")}}, "application/pdf"},
		"upload": {&Request{State: "x", Questions: []Named{{"q", yesNo}},
			Images: []*llm.File{llm.Upload("openai", "f1")}}, "uploaded"},
		"address": {&Request{State: "x", Questions: []Named{{"q", yesNo}},
			Images: []*llm.File{llm.FileURL("http://127.0.0.1/x.png")}}, "127.0.0.1"},
	} {
		t.Run(name, func(t *testing.T) {
			d := &script{}
			m := &Model{Decider: d, Limits: Limits{Images: 1, Questions: 2, Options: 3, Levels: 2}}
			_, err := m.Decide(t.Context(), test.request)
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Errorf("got %v, want an error with %q", err, test.want)
			}
			if len(d.requests) > 0 {
				t.Error("a request was made")
			}
		})
	}
	d := &script{info: llm.Info{Provider: "test", Name: "text"}}
	r := &Request{State: "x", Questions: []Named{{"q", yesNo}}, Images: []*llm.File{llm.FileURL("https://example.com/x.png")}}
	if _, err := (&Model{Decider: d}).Decide(t.Context(), r); !errors.Is(err, llm.ErrUnsupported) {
		t.Errorf("a model for text took an image: %v", err)
	}
}

func TestAnswersAreChecked(t *testing.T) {
	choice := Choice{Options: []Option{{"a", ""}, {"b", ""}, {"c", ""}}}
	score := Score{Levels: []string{"x", "y", "z"}}
	probabilities := func(a, b, c float64) map[string]float64 { return map[string]float64{"a": a, "b": b, "c": c} }
	for name, test := range map[string]struct {
		question Question
		answer   Answer
		want     string // empty if it is fine
	}{
		"yes":                {YesNo{Text: "?"}, yes(1), ""},
		"another type":       {YesNo{Text: "?"}, Answer{Choice: "a"}, "not an answer of yes or no"},
		"too likely":         {YesNo{Text: "?"}, yes(1.01), "not a probability"},
		"not a number":       {YesNo{Text: "?"}, yes(math.NaN()), "not a probability"},
		"choice":             {choice, Answer{Choice: "a", Probabilities: probabilities(0.5, 0.3, 0.2)}, ""},
		"rounded":            {choice, Answer{Choice: "a", Probabilities: probabilities(0.33, 0.33, 0.33)}, ""},
		"unknown option":     {choice, Answer{Choice: "d", Probabilities: probabilities(0.5, 0.3, 0.2)}, "not an option"},
		"sum":                {choice, Answer{Choice: "a", Probabilities: probabilities(0.5, 0.3, 0.1)}, "add up to 0.900"},
		"missing option":     {choice, Answer{Choice: "a", Probabilities: map[string]float64{"a": 0.5, "b": 0.5}}, "2 probabilities"},
		"other option":       {choice, Answer{Choice: "a", Probabilities: map[string]float64{"a": 0.5, "b": 0.5, "d": 0}}, `no probability for "c"`},
		"negative":           {choice, Answer{Choice: "a", Probabilities: probabilities(1.2, -0.2, 0)}, "no probability"},
		"confidence":         {choice, Answer{Choice: "a", Confidence: 2, Probabilities: probabilities(0.5, 0.3, 0.2)}, "confidence"},
		"score":              {score, level(1.1, 0.2, 0.5, 0.3), ""},
		"rounded score":      {score, level(1.11, 0.2, 0.5, 0.3), ""},
		"precise score":      {score, level(1.1093, 0.2, 0.5, 0.3), ""},
		"wrong score":        {score, level(1.2, 0.2, 0.5, 0.3), "does not result"},
		"score too high":     {score, level(2.001, 0, 0, 1), "does not result"},
		"score too low":      {score, level(-0.001, 1, 0, 0), "does not result"},
		"exact":              {score, level(1.23456, 0.12345, 0.51854, 0.35801), ""},
		"exact but wrong":    {score, level(1.24456, 0.12345, 0.51854, 0.35801), "does not result"},
		"score sum":          {score, level(1, 0.2, 0.2, 0.2), "add up"},
		"score is no number": {score, level(math.NaN(), 0.2, 0.5, 0.3), "does not result"},
	} {
		t.Run(name, func(t *testing.T) {
			m := &Model{Decider: &script{answers: map[string]Answer{"q": test.answer}}}
			_, err := m.Decide(t.Context(), ask(Named{"q", test.question}))
			if test.want == "" {
				if err != nil {
					t.Error(err)
				}
				return
			}
			if !errors.Is(err, llm.ErrBadResponse) || !strings.Contains(err.Error(), test.want) {
				t.Errorf("got %v, want %q", err, test.want)
			}
		})
	}
}

// wrong gives a fixed result.
type wrong struct{ result Result }

func (w wrong) Info() llm.Info { return llm.Info{Provider: "test", Name: "wrong"} }
func (w wrong) Decide(context.Context, *Request) (*Result, error) {
	return &w.result, nil
}

func TestAnswersBelongToQuestions(t *testing.T) {
	q := ask(Named{"q", YesNo{Text: "?"}})
	for _, answers := range []map[string]Answer{nil, {"q": yes(1), "r": yes(1)}} {
		m := &Model{Decider: wrong{Result{Answers: answers}}}
		if _, err := m.Decide(t.Context(), q); !errors.Is(err, llm.ErrBadResponse) {
			t.Errorf("%v: got %v", answers, err)
		}
	}
}

func TestRefusal(t *testing.T) {
	m := &Model{Decider: &script{answers: map[string]Answer{"a": {Refused: true}, "b": yes(1), "c": {Refused: true}}}}
	no := YesNo{Text: "?"}
	_, err := m.Decide(t.Context(), ask(Named{"a", no}, Named{"b", no}, Named{"c", no}))
	if !errors.Is(err, llm.ErrContentFiltered) || !strings.Contains(err.Error(), `declined to answer "a", "c"`) {
		t.Errorf("got %v", err)
	}
}

func TestText(t *testing.T) {
	for want, q := range map[string]Question{
		"Is it?":         YesNo{Text: "Is it?", Yes: "It is."},
		"You sort mail.": Choice{Context: []Note{{"background", "You sort mail."}}},
		"Background: You sort mail.\nQuestion: Which team?": Score{Text: "Which team?",
			Context: []Note{{"background", "You sort mail."}, {"field", "team"}}},
	} {
		if got := Text(q); got != want {
			t.Errorf("got %q, want %q", got, want)
		}
	}
	r := &Request{State: map[string]any{"b": 1, "a": "x"}}
	if s, err := r.StateText(); err != nil || s != `{"a":"x","b":1}` {
		t.Errorf("got %s, %v", s, err)
	}
	r.State = "plain"
	if s, err := r.StateText(); err != nil || s != "plain" {
		t.Errorf("got %s, %v", s, err)
	}
}

func TestSchemas(t *testing.T) {
	for want, s := range map[string]*jsonschema.Schema{
		`{"type":"boolean","description":"Is it?"}`: YesNo{Text: "Is it?"}.Schema(),
		`{"type":"boolean","description":"Is it?","oneOf":[{"description":"It is.","const":true},{"description":"It is not.","const":false}]}`: YesNo{Text: "Is it?", Yes: "It is.", No: "It is not."}.Schema(),
		`{"type":"string","description":"Which?","oneOf":[{"description":"First","const":"a"},{"const":"b"}]}`:                                 Choice{Text: "Which?", Options: []Option{{"a", "First"}, {"b", ""}}}.Schema(),
		`{"type":"integer","description":"How?","oneOf":[{"description":"low","const":0},{"description":"high","const":1}]}`:                   Score{Text: "How?", Levels: []string{"low", "high"}}.Schema(),
	} {
		if got := string(jsonx.MustMarshal(s)); got != want {
			t.Errorf("got  %s\nwant %s", got, want)
		}
	}
}

func TestManyRoundedProbabilities(t *testing.T) {
	for _, test := range []struct {
		options, positive int
		probability       float64
		ok                bool
	}{
		{255, 205, 0.01, false}, // more than 1, however they were rounded
		{255, 199, 0.01, true},
		{200, 0, 0, false},
		{200, 200, 0.005, true},
	} {
		q, a := Choice{}, Answer{Choice: "0", Probabilities: map[string]float64{}}
		for i := range test.options {
			name := strconv.Itoa(i)
			q.Options = append(q.Options, Option{Name: name})
			if a.Probabilities[name] = 0; i < test.positive {
				a.Probabilities[name] = test.probability
			}
		}
		if err := check(q, a); (err == nil) != test.ok {
			t.Errorf("%+v: got %v", test, err)
		}
	}
}
