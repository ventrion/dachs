package openai

import (
	"errors"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// service is a compatible service that always answers the same and keeps the
// body of the last request.
type service struct {
	answer string
	quirks Quirks
	body   map[string]any
}

func (s *service) RoundTrip(r *http.Request) (*http.Response, error) {
	data, _ := io.ReadAll(r.Body)
	s.body = nil
	_ = jsonx.Unmarshal(data, &s.body)
	return &http.Response{StatusCode: 200, Header: http.Header{}, Request: r, Body: io.NopCloser(strings.NewReader(s.answer))}, nil
}

func (s *service) model() llm.Model {
	return Client{Provider: "service", Key: "test", HTTP: &http.Client{Transport: s}, Describe: func(string) (llm.Profile, Quirks) {
		p, _ := Compatible()
		return p, s.quirks
	}}.Chat("m")
}

// stream returns the response to a stream of these chunks.
func (s *service) stream(t *testing.T, chunks ...string) (*llm.Response, error) {
	t.Helper()
	s.answer = "data: " + strings.Join(append(chunks, "[DONE]"), "\n\ndata: ") + "\n\n"
	var last *llm.Response
	for ev, err := range s.model().Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}}) {
		if err != nil {
			return nil, err
		}
		if f, ok := ev.(*llm.Finished); ok {
			last = f.Response
		}
	}
	return last, nil
}

// sent returns the messages in the request for a history, as JSON.
func (s *service) sent(t *testing.T, h ...llm.Message) string {
	t.Helper()
	s.answer = `{"choices":[{"message":{"content":"."},"finish_reason":"stop"}]}`
	if _, err := s.model().Generate(t.Context(), &llm.Prompt{Messages: h}); err != nil {
		t.Fatal(err)
	}
	return string(jsonx.MustMarshal(s.body["messages"]))
}

func delta(fields string) string { return `{"choices":[{"index":0,"delta":{` + fields + `}}]}` }

const stop = `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`

func TestReasoningDetails(t *testing.T) {
	s := &service{quirks: Quirks{ReasoningDetails: true}}
	r, err := s.stream(t,
		delta(`"reasoning":"Let ","reasoning_details":[{"type":"reasoning.text","text":"Let ","format":"f","index":0}]`),
		delta(`"reasoning":"me.","reasoning_details":[{"type":"reasoning.text","text":"me.","format":"f","index":0}]`),
		delta(`"reasoning_details":[{"type":"reasoning.text","signature":"sig","format":"f","index":0}]`),
		delta(`"reasoning_details":[{"type":"reasoning.encrypted","data":"x","id":"r1","index":1}]`),
		delta(`"content":"Yes."`), stop)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Parts) != 3 || r.Parts[0].(*llm.ThinkingPart).Text != "Let me." || r.Text() != "Yes." {
		t.Fatalf("%+v", r.Parts)
	}
	const want = `{"content":"Yes.","reasoning_details":[{"format":"f","index":0,"signature":"sig","text":"Let me.","type":"reasoning.text"},` +
		`{"data":"x","id":"r1","index":1,"type":"reasoning.encrypted"}],"role":"assistant"}`
	if got := s.sent(t, r); got != "["+want+"]" {
		t.Error(got)
	}
	r.Provider = "other"
	for _, p := range r.Parts {
		if p, ok := p.(*llm.ThinkingPart); ok {
			p.Origin.Provider = "other"
		}
	}
	if got := s.sent(t, r); strings.Contains(got, "reasoning") {
		t.Error("sent the reasoning of another provider:", got)
	}
}

func TestCallIDLength(t *testing.T) {
	s := &service{quirks: Quirks{CallIDLength: 9}}
	for _, id := range []string{"abcDEF123", "call_1", "abc-EF123"} {
		s.sent(t, &llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "f", CallID: id}}},
			&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "f", CallID: id, Text: "1"}}})
		messages := s.body["messages"].([]any)
		call := messages[0].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)["id"].(string)
		if result := messages[1].(map[string]any)["tool_call_id"]; call != result || len(call) != 9 || (call == id) != (id == "abcDEF123") {
			t.Errorf("%s became %s and %s", id, call, result)
		}
	}
}

func TestAnswers(t *testing.T) {
	full := func(err *llm.APIError) bool { return strings.Contains(err.Message, "too long") }
	for _, x := range []struct {
		name   string
		quirks Quirks
		chunks []string
		check  func(r *llm.Response, err error) bool
	}{
		{"blank lines", Quirks{TrimStart: true}, []string{delta(`"content":"\n"`), delta(`"content":"\n Yes.\n"`), delta(`"content":" No."`), stop},
			func(r *llm.Response, err error) bool { return err == nil && r.Text() == "Yes.\n No." }},
		{"citation before the text", Quirks{}, []string{
			delta(`"annotations":[{"type":"url_citation","url_citation":{"url":"u","start_index":3,"end_index":5,"content":"q"}}]`),
			delta(`"content":"äöü"`), delta(`"content":"ab."`), stop,
		}, func(r *llm.Response, err error) bool {
			c := r.Parts[0].(*llm.TextPart).Citations
			return err == nil && len(c) == 1 && r.Text()[c[0].Start:c[0].End] == "ab" && c[0].URL == "u" && c[0].Quote == "q"
		}},
		{"wrong type", Quirks{}, []string{delta(`"content":"a","tool_calls":"none"`), stop},
			func(_ *llm.Response, err error) bool { return errors.Is(err, llm.ErrBadResponse) }},
		{"error", Quirks{}, []string{delta(`"content":"a"`), `{"error":{"code":429,"message":"slow down"}}`},
			func(_ *llm.Response, err error) bool { return errors.Is(err, llm.ErrRateLimited) }},
		{"classified error", Quirks{Classify: func(e *llm.APIError) { e.Kind = llm.ErrContextTooLong }}, []string{`{"error":{"code":400,"message":"no"}}`},
			func(_ *llm.Response, err error) bool { return errors.Is(err, llm.ErrContextTooLong) }},
		{"harmless error", Quirks{Recover: func(_ *llm.Assembler, e *llm.APIError) bool { return full(e) }},
			[]string{delta(`"content":"a"`), `{"choices":[{"delta":{},"finish_reason":"length"}]}`, `{"error":{"code":400,"message":"too long"}}`},
			func(r *llm.Response, err error) bool {
				return err == nil && r.Text() == "a" && r.FinishReason == llm.FinishLength
			}},
		{"other error", Quirks{Recover: func(_ *llm.Assembler, e *llm.APIError) bool { return full(e) }},
			[]string{delta(`"content":"a"`), `{"error":{"code":500,"message":"no"}}`}, func(_ *llm.Response, err error) bool { return err != nil }},
		{"no end", Quirks{NeedsFinishReason: true}, []string{delta(`"content":"a"`)},
			func(_ *llm.Response, err error) bool { return errors.Is(err, llm.ErrBadResponse) }},
	} {
		t.Run(x.name, func(t *testing.T) {
			s := &service{quirks: x.quirks}
			if r, err := s.stream(t, x.chunks...); !x.check(r, err) {
				t.Errorf("%+v, %v", r, err)
			}
		})
	}
}

func TestSamplingFields(t *testing.T) {
	s := &service{answer: `{"choices":[{"message":{"content":"."}}]}`}
	prompt := &llm.Prompt{Messages: llm.History{llm.UserText("hi")}, Settings: llm.Settings{TopK: 3, Seed: new(1)}}
	for _, x := range []struct {
		quirks Quirks
		want   []string
	}{{Quirks{TopK: true}, []string{"seed", "top_k"}}, {Quirks{}, []string{"seed"}}, {Quirks{TopK: true, Unsupported: []string{"seed"}}, []string{"top_k"}}} {
		s.quirks = x.quirks
		if _, err := s.model().Generate(t.Context(), prompt); err != nil {
			t.Fatal(err)
		}
		for _, k := range []string{"seed", "top_k"} {
			if _, sent := s.body[k]; sent != slices.Contains(x.want, k) {
				t.Errorf("%+v: %s is sent: %v", x.want, k, sent)
			}
		}
	}
}

func TestPlainSchema(t *testing.T) {
	s := jsonschema.MustParse(`{"type":"object","properties":{
		"a":{"anyOf":[{"type":"string","format":"date"},{"type":"null"}],"description":"A."},
		"b":{"type":["integer","null"],"exclusiveMinimum":0},
		"c":{"const":"x"},
		"d":{"enum":[1,2]}}}`)
	got, strict := Parameters(s, new(true), Quirks{PlainSchema: true})
	const want = `{"properties":{` +
		`"a":{"description":"A.\n(format: date)","nullable":true,"type":"string"},` +
		`"b":{"description":"(> 0)","nullable":true,"type":"integer"},` +
		`"c":{"enum":["x"]},` +
		`"d":{"description":"(one of [1 2])"}},"type":"object"}`
	var fields any
	if err := jsonx.Unmarshal([]byte(got.String()), &fields); err != nil {
		t.Fatal(err)
	}
	if string(jsonx.MustMarshal(fields)) != want || strict {
		t.Error(got)
	}
	if strings.Contains(s.String(), "nullable") {
		t.Error("the schema was changed")
	}
}
