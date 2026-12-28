package cohere

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

func load(t *testing.T, name string) (*replay.Tape, Client) {
	t.Helper()
	tape := replay.Load(t, name)
	return tape, Client{Key: "test", HTTP: tape.Client()}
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
	t.Run("instructions", func(t *testing.T) {
		tape, c := load(t, "instructions")
		r := run(t, c.Model("command-r7b-12-2024"), "What is the capital of France?", agent.Instructions("You are a helpful assistant."))
		if !strings.HasPrefix(r.Output, "The capital of France is Paris.") || r.Usage.InputTokens != 542 || r.Usage.Details["billed_input_tokens"] != 13 || r.Response().FinishReason != llm.FinishStop {
			t.Errorf("%+v", r)
		}
		tape.Compare()
	})
	t.Run("little thinking", func(t *testing.T) {
		tape, c := load(t, "thinking_minimal")
		r := run(t, c.Model("command-a-reasoning-08-2025"), "What is 2+2? Reply with just the number.", agent.Thinking(llm.EffortMinimal))
		if r.Output != "4" || !strings.HasPrefix(r.Response().Thinking(), "Okay, the user is asking") || r.Usage.ThinkingTokens != 252 || r.Usage.CacheReadTokens != 1344 {
			t.Errorf("%+v", r)
		}
		tape.Compare()
	})
	t.Run("no thinking", func(t *testing.T) {
		tape, c := load(t, "thinking_none")
		run(t, c.Model("command-a-reasoning-08-2025"), "What is 2+2? Reply with just the number.", agent.Thinking(llm.EffortNone))
		tape.Compare()
	})
	t.Run("thinking of another provider", func(t *testing.T) {
		tape, c := load(t, "thinking_foreign")
		var recorded struct {
			Messages []struct {
				Content any `json:"content"`
			} `json:"messages"`
		}
		if err := jsonx.Unmarshal(tape.Exchanges[0].Request, &recorded); err != nil {
			t.Fatal(err)
		}
		blocks := recorded.Messages[1].Content.([]any)
		history := llm.History{llm.UserText("How do I cross the street?"), &llm.Response{Parts: []llm.ResponsePart{
			&llm.ThinkingPart{Text: blocks[0].(map[string]any)["thinking"].(string), Signature: "for OpenAI", Origin: llm.Origin{Provider: "openai"}},
			&llm.TextPart{Text: blocks[1].(map[string]any)["text"].(string)},
		}}}
		run(t, c.Model("command-a-reasoning-08-2025"), "Considering the way to cross the street, analogously, how do I cross the river?", agent.History(history))
		tape.Compare()
	})
}

func temperature() tool.Tool {
	return tool.New("get_temperature", "Get the current temperature in a city.", func(context.Context, struct {
		City string `json:"city"`
	}) (string, error) {
		return "24 degrees Celsius", nil
	})
}

func TestToolPlan(t *testing.T) {
	const prompt = "Use get_temperature to find the temperature in Paris, then report the result."
	check := func(t *testing.T, tape *replay.Tape, r *agent.Result[string], err error, expected ...string) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		first := r.Messages()[1].(*llm.Response)
		if first.Thinking() != "I will use the get_temperature tool to find the temperature in Paris." || first.FinishReason != llm.FinishToolCalls {
			t.Errorf("%+v", first)
		}
		text := r.Response().Parts[0].(*llm.TextPart)
		if len(text.Citations) != 1 || text.Text[text.Citations[0].Start:text.Citations[0].End] != "24 degrees Celsius." || !strings.HasSuffix(text.Citations[0].Document, ":0") {
			t.Errorf("%+v", text)
		}
		tape.Compare(expected...)
	}
	t.Run("whole", func(t *testing.T) {
		tape, c := load(t, "tool_plan")
		r, err := agent.Must(agent.New[string](c.Model("command-r7b-12-2024"), agent.Tools(temperature()))).Run(t.Context(), prompt)
		check(t, tape, r, err)
	})
	t.Run("stream", func(t *testing.T) {
		tape, c := load(t, "stream_tool")
		r, err := agent.Must(agent.New[string](c.Model("command-r7b-12-2024"), agent.Tools(temperature()))).Stream(t.Context(), prompt).Result()
		check(t, tape, r, err, "messages.1.tool_calls.0.function.arguments") // we keep the blanks between tokens
	})
}

func TestStream(t *testing.T) {
	tape, c := load(t, "stream_thinking")
	s := agent.Must(agent.New[string](c.Model("command-a-reasoning-08-2025"), agent.Thinking(llm.EffortHigh))).Stream(t.Context(), "What is 17 times 19? Give just the answer.")
	var text strings.Builder
	for delta := range s.Text() {
		text.WriteString(delta)
	}
	r, err := s.Result()
	if err != nil {
		t.Fatal(err)
	}
	if text.String() != "323" || !strings.HasPrefix(r.Response().Thinking(), "Okay, so I need") || r.Response().ID != "f2cbfb06-b80d-4de1-9207-45bfafacdb51" {
		t.Errorf("%q %+v", text.String(), r.Response())
	}
	tape.Compare("thinking.token_budget") // not given in the recording
}

// server answers every request the same way and keeps the last one.
type server struct {
	answer string
	status int // 0 means 200
	body   map[string]any
}

func (s *server) client() Client { return Client{Key: "test", HTTP: &http.Client{Transport: s}} }

func (s *server) RoundTrip(r *http.Request) (*http.Response, error) {
	data, _ := io.ReadAll(r.Body)
	s.body = nil
	_ = jsonx.Unmarshal(data, &s.body)
	return &http.Response{StatusCode: max(s.status, 200), Header: http.Header{}, Request: r, Body: io.NopCloser(strings.NewReader(s.answer))}, nil
}

func TestRequest(t *testing.T) {
	web := &server{answer: `{"id":"1","message":{"content":[{"type":"thinking","thinking":"hm"},{"type":"text","text":"Über Dachse: sie graben."}],
		"citations":[{"start":13,"end":23,"text":"sie graben","content_index":1,"type":"TEXT_CONTENT","sources":[{"type":"document","id":"7","document":{"id":"7","title":"Badgers","text":"…"}}]},
		{"start":0,"end":2,"content_index":0,"type":"THINKING_CONTENT","sources":[{"type":"document","id":"7"}]}]},"finish_reason":"MAX_TOKENS"}`}
	hello := llm.History{llm.UserText("hi")}
	tools := []llm.ToolSpec{{Name: "f"}, {Name: "g"}}
	schema := jsonschema.MustParse(`{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}`)
	for _, x := range []struct {
		name, model string
		prompt      llm.Prompt
		want        string // or empty if it is refused
	}{
		{"settings", "command-r-08-2024", llm.Prompt{Messages: hello, Settings: llm.Settings{
			MaxTokens: 5, Temperature: new(0.0), TopP: new(0.5), TopK: 3, Seed: new(1), Stop: []string{"x"}, PresencePenalty: new(0.1), FrequencyPenalty: new(0.2), Thinking: llm.EffortHigh,
		}}, `{"frequency_penalty":0.2,"k":3,"max_tokens":5,"messages":[{"content":"hi","role":"user"}],"model":"command-r-08-2024","p":0.5,"presence_penalty":0.1,"seed":1,"stop_sequences":["x"],"stream":false,"temperature":0}`},
		{"documents", "command-a-plus-05-2026", llm.Prompt{Messages: hello, Settings: llm.Settings{Thinking: llm.EffortMax, Extra: []llm.ProviderOptions{
			&Options{Documents: []Document{{ID: "7", Data: map[string]any{"title": "Badgers"}}}, Citations: "FAST"},
		}}}, `{"citation_options":{"mode":"FAST"},"documents":[{"data":{"title":"Badgers"},"id":"7"}],"messages":[{"content":"hi","role":"user"}],"model":"command-a-plus-05-2026","stream":false,"thinking":{"token_budget":31000,"type":"enabled"}}`},
		{"schema", "command-a-03-2025", llm.Prompt{Messages: hello, Output: &llm.OutputSpec{Mode: llm.OutputNative, Schema: schema}},
			`{"messages":[{"content":"Answer with a JSON object.","role":"system"},{"content":"hi","role":"user"}],"model":"command-a-03-2025","response_format":{"json_schema":{"properties":{"a":{"type":"string"}},"required":["a"],"type":"object"},"type":"json_object"},"stream":false}`},
		{"schema and tools", "command-a-03-2025", llm.Prompt{Messages: hello, Tools: tools, Output: &llm.OutputSpec{Mode: llm.OutputNative, Schema: schema}}, ""},
		{"one tool", "command-a-03-2025", llm.Prompt{Messages: hello, Tools: tools, ToolChoice: llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"g"}}},
			`{"messages":[{"content":"hi","role":"user"}],"model":"command-a-03-2025","stream":false,"tool_choice":"REQUIRED","tools":[{"function":{"description":"","name":"g","parameters":{"additionalProperties":false,"type":"object"}},"type":"function"}]}`},
		{"forced", "command-r-08-2024", llm.Prompt{Messages: hello, Tools: tools, ToolChoice: llm.ToolChoice{Mode: llm.ChooseRequired}}, ""},
		{"image", "command-a-vision-07-2025", llm.Prompt{Messages: llm.History{&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("What?"), llm.Data([]byte("x"), "image/png")}}}}}},
			`{"messages":[{"content":[{"text":"What?","type":"text"},{"image_url":{"url":"data:image/png;base64,eA=="},"type":"image_url"}],"role":"user"}],"model":"command-a-vision-07-2025","stream":false}`},
		{"audio", "command-a-plus-05-2026", llm.Prompt{Messages: llm.History{&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Data([]byte("x"), "audio/mpeg")}}}}}}, ""},
	} {
		t.Run(x.name, func(t *testing.T) {
			r, err := web.client().Model(x.model).Generate(t.Context(), &x.prompt)
			if x.want == "" {
				if !errors.Is(err, llm.ErrUnsupported) {
					t.Error(err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := string(jsonx.MustMarshal(web.body)); got != x.want {
				t.Errorf("sent\n%s, want\n%s", got, x.want)
			}
			text := r.Parts[1].(*llm.TextPart)
			if len(text.Citations) != 1 || text.Citations[0] != (llm.Citation{Start: 14, End: 24, Document: "7", Title: "Badgers"}) || r.FinishReason != llm.FinishLength {
				t.Errorf("%+v %s", text, r.FinishReason)
			}
		})
	}
}

func TestErrors(t *testing.T) {
	web := &server{status: 400, answer: `{"id":"1","message":"too many tokens: total number of tokens in the prompt cannot exceed 128000 - received 200000."}`}
	if _, err := web.client().Model("command-a-03-2025").Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}}); !errors.Is(err, llm.ErrContextTooLong) {
		t.Error(err)
	}
	web = &server{answer: "data: {\"type\":\"message-start\",\"id\":\"1\"}\n\ndata: {\"type\":\"content-delta\",\"index\":0,\"delta\":{\"message\":{\"content\":{\"text\":\"Hel\"}}}}\n\n"}
	var last error
	for _, err := range web.client().Model("command-a-03-2025").Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}}) {
		last = err
	}
	if !errors.Is(last, llm.ErrBadResponse) {
		t.Error(last)
	}
}

func TestEmbeddings(t *testing.T) {
	embed := func(t *testing.T, name, model string, r *embedding.Request) error {
		t.Helper()
		tape, c := load(t, name)
		got, err := embedding.Embed(t.Context(), c.Embeddings(model), r)
		if err == nil && (len(got.Vectors) != len(r.Texts) || len(got.Vectors[0]) != 1536 || got.Usage.InputTokens == 0) {
			t.Errorf("%d vectors, %+v", len(got.Vectors), got.Usage)
		}
		tape.Compare()
		return err
	}
	if err := embed(t, "embed_documents", "embed-v4.0", &embedding.Request{Texts: []string{"hello", "world"}, Purpose: embedding.ForDocument}); err != nil {
		t.Error(err)
	}
	if err := embed(t, "embed_query", "embed-v4.0", &embedding.Request{Texts: []string{"Hello, world!"}, Purpose: embedding.ForQuery, Truncate: true}); err != nil {
		t.Error(err)
	}
	if err := embed(t, "embed_error", "nonexistent", &embedding.Request{Texts: []string{"Hello, world!"}, Purpose: embedding.ForQuery}); !errors.Is(err, llm.ErrNotFound) {
		t.Error(err)
	}
	tape, c := load(t, "count_tokens")
	n, err := c.Embeddings("embed-v4.0").(embedding.TokenCounter).CountTokens(t.Context(), "Hello, world!")
	if n != 4 || err != nil {
		t.Error(n, err)
	}
	tape.Compare()
}
