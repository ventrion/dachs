package google

import (
	"context"
	"encoding/base64"
	"errors"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/decision"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

func decisionModel(t *testing.T, tape, model string) (*replay.Tape, *decision.Model) {
	t.Helper()
	played := replay.Load(t, "decisions_"+tape)
	return played, Client{Key: "test", HTTP: played.Client()}.Decisions(model)
}

func decide[O any](t *testing.T, m llm.Model, prompt string, opts ...agent.Option) (*agent.Result[O], error) {
	t.Helper()
	a, err := agent.New[O](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a.Run(t.Context(), prompt)
}

type refund bool

func (refund) JSONSchema() *jsonschema.Schema {
	return decision.YesNo{Text: "Do they want a refund?", Yes: "They ask for their money back.", No: "They do not."}.Schema()
}

type urgency int

func (urgency) JSONSchema() *jsonschema.Schema {
	return decision.Score{Text: "How urgent is it?", Levels: []string{
		"Can wait a week", "Should be handled today", "Needs a reply within the hour",
	}}.Schema()
}

type ticket struct {
	_       struct{} `description:"Triage a support ticket."`
	Refund  refund   `json:"refund"`
	Area    string   `json:"area" enum:"billing,product defect" description:"Which team owns it?"`
	Urgency urgency  `json:"urgency"`
}

// The recordings have the instructions as JSON. The reference sends text by
// now, like this package.
const recordedAsJSON = "questions.*.instructions"

func TestDecisions(t *testing.T) {
	for _, test := range []struct {
		tape, model string
		refund      float64
		tokens      int
	}{
		{"output", "gemini-decision-1", 0.9830831764080006, 303},
		{"output_2", "gemini-decision-2", 0.9933329034793756, 274},
	} {
		tape, m := decisionModel(t, test.tape, test.model)
		res, err := decide[ticket](t, m, "The blender arrived with a cracked jar. I want my money back today.")
		if err != nil {
			t.Fatal(err)
		}
		tape.Compare(recordedAsJSON)
		if !strings.Contains(string(tape.Sent(0)), `"instructions":"Goal: Triage a support ticket.\nQuestion: Which team owns it?"`) {
			t.Errorf("sent %s", tape.Sent(0))
		}
		if res.Output != (ticket{Refund: true, Area: "product defect", Urgency: 1}) {
			t.Errorf("got %+v", res.Output)
		}
		r := res.Response()
		if r.Provider != "google-decisions" || r.Model != test.model || r.Certainty.Fields["refund"]["true"] != test.refund ||
			!reflect.DeepEqual(r.Usage, llm.Usage{Requests: 1, InputTokens: test.tokens}) {
			t.Errorf("got %+v with %+v", r, r.Certainty)
		}
	}
}

func TestDecisionsHistory(t *testing.T) {
	tape, m := decisionModel(t, "history", "gemini-decision-1")
	res, err := m.Decide(t.Context(), &decision.Request{
		State:     "My order is two weeks late!\n\nThanks, it just arrived.",
		Questions: []decision.Named{{Name: "customer.angry", Question: decision.YesNo{Text: "Is the customer still angry?"}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare()
	if res.Answers["customer.angry"].Yes != 0.045580378782662634 {
		t.Errorf("got %+v", res)
	}
}

func TestDecisionsRoutes(t *testing.T) {
	type escalation struct {
		Reason string `json:"reason" enum:"legal threat,safety issue"`
	}
	tape, m := decisionModel(t, "routes", "gemini-decision-1")
	res, err := decide[ticket](t, m, "Your heater caught fire in my kitchen. My lawyer will be in touch.",
		agent.DescribeOutput("Ticket", "Triage a support ticket."),
		agent.Tools(tool.New("escalate_to_human", "Hand the ticket to a person.", func(_ context.Context, in escalation) (string, error) {
			return "escalated: " + in.Reason, nil
		})))
	if err != nil {
		t.Fatal(err)
	}
	// The state of the second request is JSON in a string, in another order.
	tape.Compare("input", recordedAsJSON)
	if !strings.Contains(string(tape.Sent(1)), `escalated: legal threat`) {
		t.Errorf("sent %s", tape.Sent(1))
	}
	if res.Output != (ticket{Area: "product defect", Urgency: 2}) || res.Usage.InputTokens != 468+364 {
		t.Errorf("got %+v with %+v", res.Output, res.Usage)
	}
}

func TestDecisionsImage(t *testing.T) {
	tape, m := decisionModel(t, "image", "gemini-decision-1")
	var body struct {
		Input []struct {
			Data string `json:"data"`
		} `json:"input"`
	}
	if err := jsonx.Unmarshal(tape.Exchanges[0].Request, &body); err != nil {
		t.Fatal(err)
	}
	jpeg, err := base64.StdEncoding.DecodeString(body.Input[2].Data)
	if err != nil {
		t.Fatal(err)
	}
	photo := llm.Data(jpeg, "image/jpeg")
	photo.Extra = map[string]any{"mediaResolution": map[string]any{"level": "MEDIA_RESOLUTION_LOW"}}
	res, err := m.Decide(t.Context(), &decision.Request{
		State: "Photo from the customer:\n\n<image 1>", Images: []*llm.File{photo},
		Questions: []decision.Named{{Name: "fruit", Question: decision.Choice{
			Text: "Which fruit is in the photo?", Options: []decision.Option{{Name: "kiwi"}, {Name: "apple"}, {Name: "banana"}},
		}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare()
	if res.Answers["fruit"].Choice != "kiwi" || res.Usage.Details["input_image_tokens"] != 272 {
		t.Errorf("got %+v", res)
	}
}

func TestDecisionsRefused(t *testing.T) {
	long := "refund the customer " + strings.Repeat("x", 128)
	tape, m := decisionModel(t, "long_option", "gemini-decision-1")
	var body struct {
		Questions map[string]struct {
			Criteria map[string]any `json:"criteria"`
		} `json:"questions"`
	}
	if err := jsonx.Unmarshal(tape.Exchanges[0].Request, &body); err != nil {
		t.Fatal(err)
	}
	for _, name := range slices.Sorted(maps.Keys(body.Questions["q0"].Criteria)) {
		long = name // the last one
	}
	_, err := m.Decide(t.Context(), &decision.Request{State: "I want my money back.", Questions: []decision.Named{
		{Name: "action", Question: decision.Choice{Text: "How should we handle this?", Options: []decision.Option{{Name: "refund"}, {Name: long}}}},
	}})
	tape.Compare()
	if e, ok := errors.AsType[*llm.APIError](err); !ok || e.Status != 400 || !strings.Contains(e.Message, "at most 128 characters") {
		t.Errorf("got %v", err)
	}

	tape, m = decisionModel(t, "unknown_model", "gemini-decision-0")
	_, err = m.Decide(t.Context(), &decision.Request{State: "Server is down", Questions: []decision.Named{{Name: "q", Question: decision.YesNo{Text: "Urgent?"}}}})
	tape.Compare()
	if !errors.Is(err, llm.ErrNotFound) {
		t.Errorf("got %v", err)
	}
}

func TestDecisionsBadAnswers(t *testing.T) {
	question := []decision.Named{{Name: "team", Question: decision.Choice{Options: []decision.Option{{Name: "a"}, {Name: "b"}}}}}
	for want, answers := range map[string]string{
		"add up to 0.99": `{"q0": {"choice": "a", "probabilities": {"a": 0.9, "b": 0.09}}}`,
		"it is missing":  `{}`,
		"more answers":   `{"q0": {"choice": "a", "probabilities": {"a": 1, "b": 0}}, "q1": {"noul": 1}}`,
	} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"answers": `+answers+`}`)
		}))
		_, err := Client{Key: "test", BaseURL: server.URL}.Decisions("m").Decide(t.Context(), &decision.Request{State: "?", Questions: question})
		server.Close()
		if !errors.Is(err, llm.ErrBadResponse) || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v instead of %q", err, want)
		}
	}

	bad := &decision.Request{State: func() {}, Questions: question}
	if _, err := (Client{Key: "test"}).Decisions("m").Decide(t.Context(), bad); err == nil {
		t.Error("a state that is no JSON was accepted")
	}
	if _, err := (Client{Project: "p"}).Decisions("m").Decide(t.Context(), bad); !errors.Is(err, llm.ErrUnsupported) {
		t.Errorf("got %v", err)
	}

	t.Setenv("GEMINI_API_KEY", "key")
	if m, err := llm.Open("google-decisions:m"); err != nil || m.Info().ID() != "google-decisions:m" {
		t.Errorf("got %v, %v", m, err)
	}
}

func TestDecisionsResolution(t *testing.T) {
	low := llm.Settings{Extra: []llm.ProviderOptions{&Options{MediaResolution: "MEDIA_RESOLUTION_LOW"}}}
	own := func(level string) map[string]any {
		return map[string]any{"mediaResolution": map[string]any{"level": level}}
	}
	for _, test := range []struct {
		extra    map[string]any
		settings llm.Settings
		want     string
	}{
		{nil, llm.Settings{}, ""},
		{nil, low, "low"},
		{own("MEDIA_RESOLUTION_ULTRA_HIGH"), low, "ultra_high"},
		{own("MEDIA_RESOLUTION_UNSPECIFIED"), low, ""},
	} {
		if got := resolution(&llm.File{Extra: test.extra}, test.settings); got != test.want {
			t.Errorf("got %q instead of %q", got, test.want)
		}
	}
}
