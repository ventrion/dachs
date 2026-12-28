package mistral

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/transcribe"
)

func load(t *testing.T, name, model string) (*replay.Tape, llm.Model) {
	t.Helper()
	tape := replay.Load(t, name)
	return tape, Client{Key: "test", HTTP: tape.Client()}.Model(model)
}

// accepted are differences without a meaning: Mistral's library writes out the
// defaults of these fields, and "any" is an older word for "required".
var accepted = []string{"top_p", "n", "messages.*.tool_calls.*.index", "tools.*.function.description"}

func call(id, city string) *llm.ToolCallPart {
	return &llm.ToolCallPart{Tool: "get_weather", CallID: id, Args: `{"city":"` + city + `"}`}
}

func TestReplay(t *testing.T) {
	run := func(t *testing.T, m llm.Model, prompt string, opts ...agent.Option) *agent.Result[string] {
		t.Helper()
		r, err := agent.Must(agent.New[string](m, opts...)).Run(t.Context(), prompt)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	t.Run("penalties", func(t *testing.T) {
		tape, m := load(t, "penalties", "mistral-large-latest")
		run(t, m, "hello", agent.Settings(llm.Settings{PresencePenalty: new(0.5), FrequencyPenalty: new(0.25)}))
		tape.Compare(accepted...)
	})
	t.Run("cache", func(t *testing.T) {
		tape, m := load(t, "prompt_cache", "mistral-large-latest")
		a := agent.Must(agent.New[string](m,
			agent.Instructions(strings.TrimSpace(strings.Repeat("Retain this instruction prefix for the entire conversation. ", 24))),
			agent.Settings(llm.Settings{Extra: []llm.ProviderOptions{&Options{CacheKey: "pydantic-ai-test-mistral-history-cache"}}})))
		first, err := a.Run(t.Context(), "Reply with exactly: cache probe one.")
		if err != nil {
			t.Fatal(err)
		}
		second, err := a.Run(t.Context(), "Reply with exactly: cache probe two.", agent.History(first.Messages()))
		if err != nil || second.Usage.CacheReadTokens != 224 {
			t.Errorf("%+v %v", second, err)
		}
		tape.Compare(accepted...)
	})
	t.Run("text file", func(t *testing.T) {
		tape, m := load(t, "text_file", "mistral-large-latest")
		run(t, m, "What is the main content on this document?", agent.Attach(llm.Data([]byte("Dummy TXT file\n"), "text/plain")))
		tape.Compare(append(accepted, "messages.0.content.1.text")...) // the ID in it is another hash
	})
	t.Run("nested arguments", func(t *testing.T) {
		type slot struct {
			Start string `json:"start"`
			End   string `json:"end"`
		}
		type meeting struct {
			Title string `json:"title"`
			Slot  slot   `json:"slot"`
		}
		tape, m := load(t, "glm", "zai-glm-latest")
		var got meeting
		r := run(t, m, `Schedule "Design review" on 2030-03-04 from 10:00 to 10:30 UTC. Call the tool, then reply done.`,
			agent.Tools(tool.New("schedule", "Schedule a meeting in the given slot.", func(_ context.Context, in meeting) (string, error) {
				got = in
				return "scheduled", nil
			})))
		if got.Slot.End != "2030-03-04T10:30:00Z" || r.Output != "Done" || r.Usage.ThinkingTokens != 43 {
			t.Errorf("%+v %+v", got, r)
		}
		// The recorded ID is a hash by another method; ours has the length, too.
		tape.Compare(append(accepted, "tools.0.function.parameters.properties.slot.title", "tools.0.function.parameters.properties.slot.additionalProperties",
			"messages.*.tool_calls.*.id", "messages.*.tool_call_id", "messages.1.tool_calls.0.function.arguments")...)
	})
	t.Run("strict", func(t *testing.T) {
		tape, m := load(t, "strict", "mistral-small-latest")
		paint := jsonx.MustMarshal(map[string]any{"type": "object", "title": "Paint", "required": []string{"color"},
			"properties": map[string]any{"color": map[string]any{"type": "string", "enum": []string{"red", "blue"}}}})
		spec := llm.ToolSpec{Name: "paint", Description: "Paint the wall.", Strict: new(true), Output: true}
		if err := jsonx.Unmarshal(paint, &spec.Parameters); err != nil {
			t.Fatal(err)
		}
		r, err := m.Generate(t.Context(), &llm.Prompt{
			Messages: llm.History{llm.UserText(`Call paint with color exactly "green". Do not use any other color.`)}, Tools: []llm.ToolSpec{spec}, NeedsTool: true,
		})
		if err != nil || len(r.ToolCalls()) != 1 || r.FinishReason != llm.FinishToolCalls {
			t.Error(r, err)
		}
		tape.Compare(append(accepted, "tool_choice")...)
	})
	t.Run("IDs of others", func(t *testing.T) {
		tape, m := load(t, "foreign_ids", "voxtral-small-latest")
		result := func(id, text string) *llm.ToolResultPart {
			return &llm.ToolResultPart{Tool: "get_weather", CallID: id, Text: text}
		}
		ids := []string{"call_abc123def456ghi789jkl012", "toolu_01A09q90qw90lq917835lq9", "pyd_ai_0123456789abcdef0123456789abcdef", "aB3dE5gH9"}
		p := &llm.Prompt{
			Messages: llm.History{
				llm.UserText("What is the weather in Paris, London and Berlin?"),
				&llm.Response{Parts: []llm.ResponsePart{call(ids[0], "Paris"), call(ids[1], "Londres"), call(ids[2], "Berlin")}},
				&llm.Request{Parts: []llm.RequestPart{result(ids[0], "Sunny, 21C"), result(ids[1], `{"error":"Use the English city name."}`), result(ids[2], "Cloudy, 15C")}},
				&llm.Response{Parts: []llm.ResponsePart{call(ids[3], "London")}},
				&llm.Request{Parts: []llm.RequestPart{result(ids[3], "Rainy, 12C")}},
				llm.UserText("Summarize the weather in those three cities in one sentence, without calling tools."),
			},
			Tools: []llm.ToolSpec{{Name: "get_weather"}},
		}
		for range 2 {
			if _, err := m.Generate(t.Context(), p); err != nil {
				t.Fatal(err)
			}
		}
		if string(tape.Sent(0)) != string(tape.Sent(1)) {
			t.Error("the same history was sent in two ways")
		}
		var sent struct {
			Messages []struct {
				ToolCalls []struct {
					ID string `json:"id"`
				} `json:"tool_calls"`
				ToolCallID string `json:"tool_call_id"`
			} `json:"messages"`
		}
		if err := jsonx.Unmarshal(tape.Sent(0), &sent); err != nil {
			t.Fatal(err)
		}
		for i, c := range sent.Messages[1].ToolCalls {
			if len(c.ID) != 9 || sent.Messages[2+i].ToolCallID != c.ID {
				t.Errorf("%+v", sent)
			}
		}
		if sent.Messages[5].ToolCalls[0].ID != ids[3] {
			t.Error("a good ID was changed")
		}
		tape.Compare(append(accepted, "messages.*.tool_calls.*.id", "messages.*.tool_call_id", "tools.0.function.parameters")...)
	})
}

func TestThinking(t *testing.T) {
	t.Run("stream", func(t *testing.T) {
		tape, m := load(t, "thinking_stream", "magistral-medium-latest")
		s := agent.Must(agent.New[string](m)).Stream(t.Context(), "How do I cross the street?")
		var text strings.Builder
		for delta := range s.Text() {
			text.WriteString(delta)
		}
		r, err := s.Result()
		if err != nil {
			t.Fatal(err)
		}
		if !strings.HasPrefix(r.Response().Thinking(), "Okay, the user is asking") || !strings.HasPrefix(text.String(), "To cross the street safely") || len(r.Response().Parts) != 2 {
			t.Errorf("%+v", r.Response().Parts)
		}
		tape.Compare()
	})
	t.Run("of another provider", func(t *testing.T) {
		tape := replay.Load(t, "thinking")
		var recorded struct {
			Messages []struct {
				Content jsontext.Value `json:"content"`
			} `json:"messages"`
		}
		var content []struct {
			Text     string `json:"text"`
			Thinking []struct {
				Text string `json:"text"`
			} `json:"thinking"`
		}
		if err := jsonx.Unmarshal(tape.Exchanges[0].Request, &recorded); err != nil {
			t.Fatal(err)
		}
		if err := jsonx.Unmarshal(recorded.Messages[1].Content, &content); err != nil {
			t.Fatal(err)
		}
		parts := []llm.ResponsePart{}
		for _, thought := range content[0].Thinking {
			parts = append(parts, &llm.ThinkingPart{Text: thought.Text, Signature: "for OpenAI", Origin: llm.Origin{Provider: "openai"}})
		}
		parts = append(parts, &llm.TextPart{Text: content[1].Text})
		r, err := agent.Must(agent.New[string](Client{Key: "test", HTTP: tape.Client()}.Model("magistral-medium-latest"))).Run(t.Context(),
			"Considering the way to cross the street, analogously, how do I cross the river?",
			agent.History(llm.History{llm.UserText("How do I cross the street?"), &llm.Response{Parts: parts}}))
		if err != nil || !strings.HasPrefix(r.Response().Thinking(), "**Analogizing crossing a river**") {
			t.Errorf("%+v %v", r, err)
		}
		tape.Compare(accepted...)
	})
	t.Run("signature", func(t *testing.T) {
		web := &server{answer: `{"choices":[{"message":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"hm"}],"signature":"abc"},{"type":"text","text":"ok"}]}}]}`}
		r, err := web.client().Model("mistral-large-latest").Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}, Settings: llm.Settings{Thinking: llm.EffortNone}})
		if err != nil || r.Text() != "ok" || r.Thinking() != "hm" {
			t.Fatal(r, err)
		}
		if got := web.body(t)["reasoning_effort"]; got != "low" {
			t.Error(got)
		}
		if _, err := web.client().Model("mistral-large-latest").Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi"), r, llm.UserText("so?")}}); err != nil {
			t.Fatal(err)
		}
		want := `{"content":[{"signature":"abc","thinking":[{"text":"hm","type":"text"}],"type":"thinking"},{"text":"ok","type":"text"}],"role":"assistant"}`
		if got := string(jsonx.MustMarshal(web.body(t)["messages"].([]any)[1])); got != want {
			t.Errorf("sent %s, want %s", got, want)
		}
	})
}

func TestParallelCalls(t *testing.T) {
	for _, x := range []struct{ name, model string }{{"parallel", "mistral-small-latest"}, {"parallel_glm", "zai-glm-5-3"}} {
		t.Run(x.name, func(t *testing.T) {
			tape, m := load(t, x.name, x.model)
			a := agent.Must(agent.New[string](m, agent.Tools(
				tool.New("get_weather", "", func(_ context.Context, in struct {
					City string `json:"city"`
				}) (string, error) {
					return "Sunny in " + in.City + ".", nil
				}),
				tool.New("get_time", "", func(_ context.Context, in struct {
					Zone string `json:"tz"`
				}) (string, error) {
					return "12:00 in " + in.Zone + ".", nil
				}))))
			r, err := a.Stream(t.Context(), "Call get_weather for Paris, get_weather for London, and get_time for UTC. Call all three tools at once.").Result()
			if err != nil {
				t.Fatal(err)
			}
			if calls := r.Messages()[1].(*llm.Response).ToolCalls(); len(calls) != 3 || string(calls[1].Object()) != `{"city":"London"}` && calls[1].Args != `{"city": "London"}` {
				t.Errorf("%+v", calls)
			}
			tape.Compare(append(accepted, "messages.1.tool_calls.*.function.arguments", "messages.*.tool_calls.*.id", "messages.*.tool_call_id")...)
		})
	}
}

// server answers every request the same way and keeps the last one.
type server struct {
	answer string
	status int // 0 means 200
	path   string
	header http.Header
	data   []byte
}

func (s *server) client() Client { return Client{Key: "test", HTTP: &http.Client{Transport: s}} }

func (s *server) RoundTrip(r *http.Request) (*http.Response, error) {
	s.data, _ = io.ReadAll(r.Body)
	s.path, s.header = r.URL.String(), r.Header
	return &http.Response{StatusCode: max(s.status, 200), Header: http.Header{}, Request: r, Body: io.NopCloser(strings.NewReader(s.answer))}, nil
}

func (s *server) body(t *testing.T) (body map[string]any) {
	t.Helper()
	if err := jsonx.Unmarshal(s.data, &body); err != nil {
		t.Fatal(err)
	}
	return body
}

func TestRequest(t *testing.T) {
	web := &server{answer: `{"choices":[{"message":{"content":"ok"}}]}`}
	files := &llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{
		llm.FileURL("https://example.com/a.pdf"), &llm.File{Data: []byte("%PDF"), MediaType: "application/pdf", Name: "b.pdf"},
		&llm.File{ID: "3fa85f64", Provider: "mistral"}, llm.Data([]byte("x"), "audio/mpeg"), llm.FileURL("https://example.com/c.mp3"),
	}}}}
	_, err := web.client().Model("mistral-medium-latest").Generate(t.Context(), &llm.Prompt{
		Messages: llm.History{files}, Tools: []llm.ToolSpec{{Name: "f"}}, ToolChoice: llm.ToolChoice{Mode: llm.ChooseNone},
		Settings: llm.Settings{Thinking: llm.EffortLow, Seed: new(7), MaxTokens: 10, TopK: 5, LogitBias: map[string]int{"1": 1}, ServiceTier: "default",
			Extra: []llm.ProviderOptions{&Options{SafePrompt: true, Guardrails: []map[string]any{{"block_on_error": true}}}}},
	})
	want := `{"guardrails":[{"block_on_error":true}],"max_tokens":10,"messages":[{"content":[` +
		`{"document_name":"a.pdf","document_url":"https://example.com/a.pdf","type":"document_url"},{"document_name":"b.pdf","document_url":"data:application/pdf;base64,JVBERg==","type":"document_url"},` +
		`{"file_id":"3fa85f64","type":"file"},{"input_audio":"eA==","type":"input_audio"},{"input_audio":"https://example.com/c.mp3","type":"input_audio"}],"role":"user"}],` +
		`"model":"mistral-medium-latest","random_seed":7,"reasoning_effort":"high","safe_prompt":true,"service_tier":"standard_only","top_k":5}`
	if got := string(jsonx.MustMarshal(web.body(t))); got != want || err != nil {
		t.Errorf("sent\n%s, want\n%s (%v)", got, want, err)
	}
	if web.path != "https://api.mistral.ai/v1/chat/completions" || web.header.Get("Authorization") != "Bearer test" {
		t.Error(web.path, web.header)
	}
}

func TestErrors(t *testing.T) {
	for _, x := range []struct {
		status int
		answer string
		kind   error
	}{
		{400, `{"object":"error","message":"Invalid model: x","type":"invalid_model","param":null,"code":"1500"}`, llm.ErrNotFound},
		{400, `{"object":"error","message":"Prompt contains 200000 tokens","type":"invalid_request_prompt_too_long","param":null,"code":"3059"}`, llm.ErrContextTooLong},
		{400, `{"object":"error","message":"Prompt exceeds the maximum context length of 32768","type":"invalid_request_error","code":"3051"}`, llm.ErrContextTooLong},
		{422, `{"detail":[{"type":"missing","loc":["body","model"],"msg":"Field required"}]}`, llm.ErrInvalidRequest},
		{401, `{"detail":"Unauthorized"}`, llm.ErrAuth},
	} {
		web := &server{answer: x.answer, status: x.status}
		if _, err := web.client().Model("mistral-large-latest").Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}}); !errors.Is(err, x.kind) {
			t.Errorf("%s: %v", x.answer, err)
		}
	}
}

func TestEmbeddings(t *testing.T) {
	web := &server{answer: `{"id":"e1","object":"list","model":"codestral-embed","data":[{"index":1,"embedding":[3,4]},{"index":0,"embedding":[1,2]}],"usage":{"prompt_tokens":5,"total_tokens":5}}`}
	r, err := web.client().Embeddings("codestral-embed").Embed(t.Context(), &embedding.Request{Texts: []string{"a", "b"}, Dimensions: 2})
	if err != nil || !reflect.DeepEqual(r.Vectors, [][]float32{{1, 2}, {3, 4}}) || r.Usage.InputTokens != 5 {
		t.Error(r, err)
	}
	if got, want := string(jsonx.MustMarshal(web.body(t))), `{"encoding_format":"float","input":["a","b"],"model":"codestral-embed","output_dimension":2}`; got != want {
		t.Error(got)
	}
}

func TestTranscription(t *testing.T) {
	web := &server{answer: `{"model":"voxtral-mini-2507","text":" Hello there.","language":"en","segments":[{"type":"transcription_segment","text":" Hello there.","start":0.5,"end":1.5,"score":null,"speaker_id":"speaker_1"}],"usage":{"prompt_audio_seconds":2,"prompt_tokens":4,"total_tokens":10,"completion_tokens":6}}`}
	r, err := web.client().Transcription("voxtral-mini-latest").Transcribe(t.Context(), &transcribe.Request{
		Audio: llm.Data([]byte("sound"), "audio/mpeg"), Diarize: true, Keywords: []string{"Dachs", "Go"}, Settings: llm.Settings{Temperature: new(0.0)},
	})
	if err != nil || r.Text != "Hello there." || r.Duration.Seconds() != 2 || r.Usage.OutputTokens != 6 || len(r.Segments) != 1 || r.Segments[0].Speaker != "speaker_1" {
		t.Fatalf("%+v %v", r, err)
	}
	_, params, _ := mime.ParseMediaType(web.header.Get("Content-Type"))
	form, err := multipart.NewReader(strings.NewReader(string(web.data)), params["boundary"]).ReadForm(1 << 20)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string][]string{"model": {"voxtral-mini-latest"}, "diarize": {"true"}, "context_bias": {"Dachs", "Go"}, "timestamp_granularities": {"segment"}, "temperature": {"0"}}
	if !reflect.DeepEqual(form.Value, want) || len(form.File["file"]) != 1 {
		t.Error(form.Value)
	}
	if _, err := web.client().Transcription("voxtral-mini-latest").Transcribe(t.Context(), &transcribe.Request{Audio: llm.Data([]byte("x"), "audio/mpeg"), Prompt: "hm"}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}
