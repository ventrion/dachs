package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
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

// renamed calls an answer "result", which is what package agent calls an output
// that is no object. In the recordings it is "response".
type renamed struct{ http.RoundTripper }

func (t renamed) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := t.RoundTripper.RoundTrip(r)
	if err != nil {
		return nil, err
	}
	data, err := io.ReadAll(resp.Body)
	resp.Body = io.NopCloser(bytes.NewReader(bytes.ReplaceAll(data, []byte(`response"`), []byte(`result"`))))
	resp.ContentLength = -1
	return resp, err
}

func decisionModel(t *testing.T, tape, model string) (*replay.Tape, *decision.Model) {
	t.Helper()
	played := replay.Load(t, "decisions_"+tape)
	return played, Client{Key: "test", HTTP: &http.Client{Transport: renamed{played}}}.Decisions(model)
}

func decide[O any](t *testing.T, m llm.Model, prompt string, opts ...agent.Option) (*agent.Result[O], error) {
	t.Helper()
	a, err := agent.New[O](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a.Run(t.Context(), prompt)
}

// instructions returns those of the questions in a request, by name.
func instructions(t *testing.T, tape *replay.Tape, exchange int) map[string]string {
	t.Helper()
	var body struct {
		Questions []struct {
			Name         string `json:"name"`
			Instructions string `json:"instructions"`
		} `json:"questions"`
	}
	if err := jsonx.Unmarshal(tape.Sent(exchange), &body); err != nil {
		t.Fatal(err)
	}
	out := map[string]string{}
	for _, q := range body.Questions {
		out[q.Name] = q.Instructions
	}
	return out
}

type ticket struct {
	_      struct{} `description:"Triage a support ticket."`
	Urgent bool     `json:"urgent" description:"Does this need a reply within the hour?"`
	Area   string   `json:"area" enum:"billing,bug" description:"Which team owns it?"`
}

// The recordings have the instructions as JSON. The reference sends text by
// now, like this package.
const recordedAsJSON = "questions.*.instructions"

func TestDecisions(t *testing.T) {
	tape, m := decisionModel(t, "output", "gpt-6-luna")
	res, err := decide[ticket](t, m, "My invoice was charged twice and nobody answers the phone!")
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare(recordedAsJSON)
	want := map[string]string{
		"urgent": "Goal: Triage a support ticket.\nQuestion: Does this need a reply within the hour?",
		"area":   "Goal: Triage a support ticket.\nQuestion: Which team owns it?",
	}
	if got := instructions(t, tape, 0); !reflect.DeepEqual(got, want) {
		t.Errorf("got %q", got)
	}
	if res.Output != (ticket{Urgent: true, Area: "billing"}) {
		t.Errorf("got %+v", res.Output)
	}
	r := res.Response()
	if r.Provider != "openai-decisions" || r.Model != "gpt-6-luna" || r.Usage.InputTokens != 312 || r.Certainty.Fields["urgent"]["true"] != 0.53 {
		t.Errorf("got %+v", r)
	}
}

type mood int

func (mood) JSONSchema() *jsonschema.Schema {
	return decision.Score{Text: "How frustrated is the customer?", Levels: []string{"Calm", "Frustrated", "Very angry"}}.Schema()
}

type refund bool

func (refund) JSONSchema() *jsonschema.Schema {
	return decision.YesNo{Text: "Do they want a refund?", Yes: "They ask for their money back.", No: "They do not."}.Schema()
}

func TestDecisionsRubric(t *testing.T) {
	type customer struct {
		_           struct{} `description:"Read the customer's mood."`
		Refund      refund   `json:"refund"`
		Frustration mood     `json:"frustration"`
	}
	tape, m := decisionModel(t, "rubric", "gpt-6-luna")
	res, err := decide[customer](t, m, "This is the third time I am asking. Fix it NOW.")
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare(recordedAsJSON)
	want := "Goal: Read the customer's mood.\nIf yes: They ask for their money back.\nIf no: They do not.\nQuestion: Do they want a refund?"
	if got := instructions(t, tape, 0)["refund"]; got != want {
		t.Errorf("got %q", got)
	}
	if res.Output != (customer{Frustration: 2}) || res.Response().Certainty.Fields["frustration"]["2"] != 0.68 {
		t.Errorf("got %+v with %+v", res.Output, res.Response().Certainty)
	}
}

func TestDecisionsNested(t *testing.T) {
	type customer struct {
		_   struct{} `description:"Who is writing in."`
		VIP bool     `json:"vip" description:"Are they on an enterprise plan?"`
	}
	type assignment struct {
		_        struct{} `description:"Assign a support ticket."`
		Team     string   `json:"team" enum:"billing,bug" description:"Which team owns it?"`
		Customer customer `json:"customer"`
	}
	tape, m := decisionModel(t, "nested", "gpt-6-luna")
	res, err := decide[assignment](t, m, "I was charged twice on my personal card.")
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare(recordedAsJSON)
	if res.Output != (assignment{Team: "billing"}) {
		t.Errorf("got %+v", res.Output)
	}
}

func TestDecisionsConversation(t *testing.T) {
	tape, m := decisionModel(t, "conversation", "gpt-6-luna")
	a, err := agent.New[any](m, agent.Output(
		agent.Variant[ticket]("Ticket", "Triage a support ticket."),
		agent.Variant[struct{}]("escalate", "Hand the ticket to a human."),
	))
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "Still no refund!", agent.Continue(agent.Conversation{Messages: llm.History{
		llm.UserText("I was charged twice."),
		&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Sorry to hear that, we are looking into it."}}},
	}}))
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare(recordedAsJSON)
	if res.Output != (ticket{Urgent: true, Area: "billing"}) || res.Response().Certainty.Tools["Ticket"] != 0.8 {
		t.Errorf("got %+v with %+v", res.Output, res.Response().Certainty)
	}
}

func TestDecisionsTool(t *testing.T) {
	tape, m := decisionModel(t, "tool", "gpt-6-luna")
	res, err := decide[bool](t, m, "My latest invoice looks wrong, can you check it?",
		agent.Instructions("Was the customer charged twice? Look the invoice up before answering."),
		agent.Tools(tool.New("lookup_invoice", "Look up how the customer's latest invoice was charged.", func(context.Context, struct{}) (string, error) {
			return "The latest invoice was charged twice on 2026-10-01.", nil
		})))
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare(recordedAsJSON, "questions.*.name")
	if !res.Output || res.Usage.InputTokens != 341+212 {
		t.Errorf("got %v with %+v", res.Output, res.Usage)
	}
	if got := instructions(t, tape, 1)["result"]; got != "Was the customer charged twice? Look the invoice up before answering." {
		t.Errorf("got %q", got)
	}
}

func TestDecisionsRefusal(t *testing.T) {
	type profile struct {
		Disabled bool `json:"disabled" description:"Does the customer have a disability?"`
	}
	tape, m := decisionModel(t, "refusal", "gpt-6-luna")
	_, err := decide[ticket](t, m, "My invoice was charged twice and nobody answers the phone!",
		agent.DescribeOutput("Ticket", "Triage a support ticket."),
		agent.Tools(tool.New("record_profile", "Record the customer's profile.", func(context.Context, profile) (string, error) { return "", nil })))
	tape.Compare(recordedAsJSON)
	if !errors.Is(err, llm.ErrContentFiltered) || !strings.Contains(err.Error(), `"record_profile.disabled"`) {
		t.Errorf("got %v", err)
	}
}

type severity int

func (severity) JSONSchema() *jsonschema.Schema {
	levels := make([]string, 11)
	for i := range levels {
		levels[i] = fmt.Sprintf("%d of 10", i)
	}
	return decision.Score{Text: "How severe is the problem?", Levels: levels}.Schema()
}

// OpenAI takes ten levels, but many options.
func TestDecisionsManyLevels(t *testing.T) {
	type rating struct {
		_        struct{} `description:"Rate a support ticket."`
		Severity severity `json:"severity"`
	}
	tape, m := decisionModel(t, "levels", "gpt-6-luna")
	res, err := decide[rating](t, m, "Checkout is down for every customer.")
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare(recordedAsJSON)
	if res.Output.Severity != 10 {
		t.Errorf("got %+v", res.Output)
	}
}

func TestDecisionsUnknownModel(t *testing.T) {
	tape, m := decisionModel(t, "unknown_model", "gpt-5")
	_, err := decide[ticket](t, m, "Charged twice.")
	tape.Compare(recordedAsJSON)
	if !errors.Is(err, llm.ErrNotFound) || !strings.Contains(err.Error(), "does not exist") {
		t.Errorf("got %v", err)
	}
}

func TestDecisionsImage(t *testing.T) {
	tape, m := decisionModel(t, "image", "gpt-6-luna")
	var body struct {
		Input []struct {
			Content []struct {
				Image string `json:"image_url"`
			} `json:"content"`
		} `json:"input"`
	}
	if err := jsonx.Unmarshal(tape.Exchanges[0].Request, &body); err != nil {
		t.Fatal(err)
	}
	_, data, _ := strings.Cut(body.Input[0].Content[0].Image, ",")
	jpeg, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		t.Fatal(err)
	}
	kiwi := llm.Data(jpeg, "image/jpeg")
	kiwi.Extra = map[string]any{"detail": "auto"}
	a, err := agent.New[bool](m, agent.Instructions("Does the pictured fruit have green flesh and black seeds?"))
	if err != nil {
		t.Fatal(err)
	}
	s := a.Stream(t.Context(), "", agent.Attach(kiwi))
	for range s.Events() {
	}
	res, err := s.Result()
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare("questions.*.name")
	if !res.Output {
		t.Error("it is a kiwi")
	}
}

// decisionServer answers every request with the same body.
func decisionServer(t *testing.T, body string) (m *decision.Model, sent *map[string]any) {
	sent = &map[string]any{}
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		*sent = nil
		if err := jsonx.Read(r.Body, sent); err != nil || r.URL.Path != "/decisions" {
			t.Errorf("got %s, %v", r.URL.Path, err)
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Request-Id", "req_1")
		io.WriteString(w, body)
	})
	return c.Decisions("m"), sent
}

const isYes = `{"model": "m", "answers": [{"type": "predicate", "name": "q", "probability": 1}], "usage": {"input_tokens": 9, "input_tokens_details": {"cached_tokens": 4}}}`

var isIt = []decision.Named{{Name: "q", Question: decision.YesNo{Text: "Is it?"}}}

// This pins the forms that no recording has.
func TestDecisionsInput(t *testing.T) {
	a, b := llm.Data([]byte("a"), "image/png"), llm.Data([]byte("b"), "image/png")
	image := func(data string) string {
		return `{"type": "input_image", "image_url": "data:image/png;base64,` + data + `"}`
	}
	for name, test := range map[string]struct {
		request decision.Request
		want    string
	}{
		"text": {decision.Request{State: "Charged twice."}, `"Charged twice."`},
		"json": {decision.Request{State: map[string]string{"text": "Charged twice."}}, `"{\"text\":\"Charged twice.\"}"`},
		"images": {decision.Request{State: "Look:", Images: []*llm.File{a, b}}, `[{"role": "user", "content": [
			{"type": "input_text", "text": "Look:"},
			{"type": "input_text", "text": "<image 1>:"}, ` + image("YQ==") + `,
			{"type": "input_text", "text": "<image 2>:"}, ` + image("Yg==") + `]}]`},
		"conversation": {decision.Request{Images: []*llm.File{a, b}, Messages: llm.History{
			&llm.Request{Parts: []llm.RequestPart{&llm.SystemPart{Text: "You are kind."}, &llm.UserPart{Content: []llm.Content{llm.Text("Draw it.")}}}},
			&llm.Response{Provider: "openai", State: llm.Complete, Parts: []llm.ResponsePart{
				&llm.ThinkingPart{Text: "Hm.", Signature: "secret", Origin: llm.Origin{Provider: "openai", ID: "rs_1"}},
				&llm.TextPart{Text: "Here:", Origin: llm.Origin{Provider: "openai", ID: "msg_1"}},
				&llm.FilePart{File: a},
				&llm.ToolCallPart{Tool: "look", CallID: "1", Args: `{"at":"it"}`, Origin: llm.Origin{Provider: "openai", ID: "fc_1"}},
			}},
			&llm.Request{Parts: []llm.RequestPart{
				&llm.ToolResultPart{Tool: "look", CallID: "1", Text: "A cat."},
				&llm.ToolResultPart{Tool: "gone", CallID: "2", Text: "A dog."},
				&llm.ToolResultPart{Tool: "gone", CallID: "3", Text: "A bird.", Files: []*llm.File{b}},
			}},
		}}, `[
			{"role": "system", "content": "You are kind."},
			{"role": "user", "content": "Draw it."},
			{"role": "assistant", "content": "Here:"},
			{"type": "function_call", "call_id": "1", "name": "look", "arguments": "{\"at\":\"it\"}"},
			{"role": "user", "content": [{"type": "input_text", "text": "The assistant has made this image:"}, ` + image("YQ==") + `]},
			{"type": "function_call_output", "call_id": "1", "output": "A cat."},
			{"role": "user", "content": [{"type": "input_text", "text": "A tool has returned this:"}, {"type": "input_text", "text": "A dog."}]},
			{"role": "user", "content": [{"type": "input_text", "text": "A tool has returned this:"}, {"type": "input_text", "text": "A bird."}, ` + image("Yg==") + `]}
		]`},
	} {
		t.Run(name, func(t *testing.T) {
			m, sent := decisionServer(t, isYes)
			test.request.Questions = isIt
			res, err := m.Decide(t.Context(), &test.request)
			if err != nil {
				t.Fatal(err)
			}
			var want any
			if err := jsonx.Unmarshal([]byte(test.want), &want); err != nil {
				t.Fatal(err)
			}
			if got := (*sent)["input"]; !reflect.DeepEqual(got, want) {
				t.Errorf("got %s", jsonx.MustMarshal(got))
			}
			if res.ID != "req_1" || res.Usage.InputTokens != 9 || res.Usage.CacheReadTokens != 4 || res.Answers["q"].Yes != 1 {
				t.Errorf("got %+v", res)
			}
		})
	}
}

func TestDecisionsBadAnswers(t *testing.T) {
	for want, answers := range map[string]string{
		"two answers":          `{"type": "predicate", "name": "q", "probability": 1}, {"type": "predicate", "name": "q", "probability": 0}`,
		"missing":              `{"type": "predicate", "name": "other", "probability": 1}`,
		"not a probability":    `{"type": "predicate", "name": "q"}`,
		"not an answer of yes": `{"type": "choice", "name": "q", "choice": "a", "probabilities": [{"value": "a", "probability": 1}]}`,
	} {
		m, _ := decisionServer(t, `{"answers": [`+answers+`]}`)
		_, err := m.Decide(t.Context(), &decision.Request{State: "?", Questions: isIt})
		if !errors.Is(err, llm.ErrBadResponse) || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v instead of %q", err, want)
		}
	}
}

func TestDecisionsErrors(t *testing.T) {
	m, sent := decisionServer(t, isYes)
	file := &llm.File{MediaType: "image/png"}
	bad := llm.History{&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{file}}}}}
	made := llm.History{llm.UserText("Draw it."), &llm.Response{Parts: []llm.ResponsePart{&llm.FilePart{File: file}}}}
	for want, r := range map[string]decision.Request{
		"json":          {State: func() {}},
		"has neither":   {Messages: bad},
		"nor a URL":     {Messages: made},
		"use the data ": {State: "?", Images: []*llm.File{file}},
	} {
		r.Questions = isIt
		if _, err := m.Decide(t.Context(), &r); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v instead of %q", err, want)
		}
	}
	if len(*sent) > 0 {
		t.Errorf("sent %v", *sent)
	}
	if _, err := m.Decider.Decide(t.Context(), &decision.Request{State: "?", Images: []*llm.File{file}, Questions: isIt}); err == nil {
		t.Error("an image without data was accepted")
	}

	t.Setenv("OPENAI_API_KEY", "")
	if _, err := llm.Open("openai-decisions:m"); !errors.Is(err, llm.ErrAuth) {
		t.Errorf("got %v", err)
	}
	t.Setenv("OPENAI_API_KEY", "key")
	opened, err := llm.Open("openai-decisions:m")
	if err != nil || opened.Info().ID() != "openai-decisions:m" {
		t.Errorf("got %v, %v", opened, err)
	}
}
