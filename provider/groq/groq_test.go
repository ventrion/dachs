package groq

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/transcribe"
)

func load(t *testing.T, name string) (*replay.Tape, Client) {
	t.Helper()
	tape := replay.Load(t, name)
	return tape, Client{Key: "test", HTTP: tape.Client()}
}

type city struct {
	City    string `json:"city"`
	Country string `json:"country"`
}

func (city) Description() string { return "A city and its country." }

func TestReplay(t *testing.T) {
	ctx := t.Context()
	t.Run("raw thinking", func(t *testing.T) {
		tape, c := load(t, "thinking")
		m := c.Model("deepseek-r1-distill-llama-70b")
		chef := agent.Instructions("You are a chef.")
		format := func(s string) agent.Option {
			return agent.Settings(llm.Settings{Extra: []llm.ProviderOptions{&Options{ReasoningFormat: s}}})
		}
		r, err := agent.Must(agent.New[string](m, chef, format("raw"))).Run(ctx, "I want a recipe to cook Uruguayan alfajores.")
		if err != nil {
			t.Fatal(err)
		}
		if !strings.HasPrefix(r.Response().Thinking(), "Okay, so I want to make Uruguayan alfajores.") || strings.Contains(r.Output, "think>") {
			t.Error(r.Response().Thinking(), r.Output)
		}
		r, err = agent.Must(agent.New[string](m, chef, format("parsed"))).Run(ctx, "Considering the Uruguayan recipe, how can I cook the Argentinian one?", agent.History(r.Messages()))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.HasPrefix(r.Response().Thinking(), "Alright") {
			t.Error(r.Response().Thinking())
		}
		tape.Compare("n", "messages.2.content") // recorded with a history without the reasoning
	})
	t.Run("JSON schema", func(t *testing.T) {
		tape, c := load(t, "native")
		r, err := agent.Must(agent.New[city](c.Model("openai/gpt-oss-120b"), agent.OutputMode(llm.OutputNative))).Run(ctx, "What is the largest city in Mexico?")
		if err != nil {
			t.Fatal(err)
		}
		if r.Output != (city{"Mexico City", "Mexico"}) || r.Response().Thinking() == "" {
			t.Error(r.Output, r.Response())
		}
		tape.Compare("n", "response_format.json_schema.name", "response_format.json_schema.description")
	})
	t.Run("JSON object", func(t *testing.T) {
		tape, c := load(t, "prompted")
		r, err := agent.Must(agent.New[city](c.Model("openai/gpt-oss-120b"), agent.OutputMode(llm.OutputPrompted))).Run(ctx, "What is the largest city in Mexico?")
		if err != nil {
			t.Fatal(err)
		}
		if r.Output != (city{"Mexico City", "Mexico"}) {
			t.Error(r.Output)
		}
		tape.Compare("n", "messages.0.content") // the instructions are worded differently
	})
	t.Run("image", func(t *testing.T) {
		tape, c := load(t, "image")
		r, err := agent.Must(agent.New[string](c.Model("meta-llama/llama-4-scout-17b-16e-instruct"))).Run(ctx, "What is the name of this fruit?",
			agent.Attach(&llm.File{MediaType: "image/jpeg", URL: "https://t3.ftcdn.net/jpg/00/85/79/92/360_F_85799278_0BBGV9OAdQDTLnKwAPBCcg1J7QtiieJY.jpg"}))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(r.Output, "potato") {
			t.Error(r.Output)
		}
		tape.Compare("n")
	})
}

func TestFailedCalls(t *testing.T) {
	ctx := t.Context()
	concise := agent.Instructions("Be concise. Never use pretty double quotes, just regular ones.")
	something := agent.Tools(tool.New("get_something_by_name", "", func(_ context.Context, in struct {
		Name string `json:"name"`
	}) (string, error) {
		return "Something with name: " + in.Name, nil
	}))
	const prompt = `Please call the "get_something_by_name" tool with non-existent parameters to test error handling; on the second try you can use valid args`

	t.Run("malformed", func(t *testing.T) {
		tape, c := load(t, "failed_call")
		r, err := agent.Must(agent.New[string](c.Model("openai/gpt-oss-120b"), concise, something)).Run(ctx, prompt)
		if err != nil {
			t.Fatal(err)
		}
		first := r.Messages()[1].(*llm.Response)
		if calls := first.ToolCalls(); len(calls) != 1 || calls[0].Args != `{"foo":"bar"}` || first.FinishReason != llm.FinishError {
			t.Errorf("%+v", first)
		}
		if !strings.Contains(r.Output, "Something with name: test") {
			t.Error(r.Output)
		}
		tape.Compare("n", "messages.2.tool_calls.0.id", "messages.3") // the ID is made up, the error is worded differently
	})
	t.Run("malformed in a stream", func(t *testing.T) {
		tape, c := load(t, "failed_call_stream")
		s := agent.Must(agent.New[string](c.Model("openai/gpt-oss-120b"), concise, something)).Stream(ctx, prompt)
		r, err := s.Result()
		if err != nil {
			t.Fatal(err)
		}
		first := r.Messages()[1].(*llm.Response)
		if calls := first.ToolCalls(); len(calls) != 1 || calls[0].Args != `{"invalid_param":"value"}` || first.Thinking() == "" {
			t.Errorf("%+v", first)
		}
		for i := range tape.Exchanges { // the recorded requests lack the answers to the calls
			for _, d := range tape.Diff(i, "n", "messages", "stream_options") {
				t.Error(i, d)
			}
		}
	})
	t.Run("text", func(t *testing.T) {
		tape, c := load(t, "failed_call_text")
		type answer struct {
			Response string `json:"response" enum:"yes,no"`
		}
		r, err := agent.Must(agent.New[answer](c.Model("openai/gpt-oss-120b"), concise)).Run(ctx,
			`dont make a tool call, just return the string "maybe" by itself, not as json output, to test error handling; on the second try you can use valid args`)
		if err != nil {
			t.Fatal(err)
		}
		if r.Output.Response != "yes" || r.Messages()[1].(*llm.Response).Text() != "maybe" {
			t.Error(r.Output)
		}
		tape.Compare("n", "tools.0.function", "messages.3.content")
	})
}

func TestExecutedTools(t *testing.T) {
	check := func(t *testing.T, r *llm.Response) {
		t.Helper()
		var calls, results int
		for _, p := range r.Parts {
			switch p := p.(type) {
			case *llm.NativeCallPart:
				calls++
				if p.Tool != native.KindWebSearch || !strings.Contains(p.Args, "San Francisco") {
					t.Errorf("%+v", p)
				}
			case *llm.NativeResultPart:
				results++
				if p.Result.(map[string]any)["search_results"] == nil {
					t.Errorf("%+v", p)
				}
			}
		}
		if calls != 1 || results != 1 || !strings.Contains(r.Text(), "San Francisco") || r.Usage.InputTokens < 5000 {
			t.Errorf("%d calls, %d results, %q, %+v", calls, results, r.Text(), r.Usage)
		}
	}
	const prompt = "What is the weather in San Francisco today?"
	t.Run("message", func(t *testing.T) {
		tape, c := load(t, "websearch")
		r, err := agent.Must(agent.New[string](c.Model("compound-beta"))).Run(t.Context(), prompt)
		if err != nil {
			t.Fatal(err)
		}
		check(t, r.Response())
		tape.Compare("n")
	})
	t.Run("stream", func(t *testing.T) {
		tape, c := load(t, "websearch_stream")
		r, err := agent.Must(agent.New[string](c.Model("compound-beta"))).Stream(t.Context(), prompt).Result()
		if err != nil {
			t.Fatal(err)
		}
		check(t, r.Response())
		tape.Compare("n", "stream_options")
	})
	t.Run("code", func(t *testing.T) { // as documented for gpt-oss
		web := answer(`{"choices":[{"message":{"role":"assistant","content":"4","reasoning":"Calculate.","executed_tools":[
			{"name":"python","index":0,"type":"function","arguments":"print(2+2)","search_results":{"results":[],"images":null},"code_results":[{"text":"4\n"}]}]},"finish_reason":"stop"}]}`)
		p := &llm.Prompt{Messages: llm.History{llm.UserText("2+2")}, NativeTools: []llm.NativeTool{&native.CodeExecution{}, &native.WebSearch{}}}
		r, err := web.client().Model("openai/gpt-oss-20b").Generate(t.Context(), p)
		if err != nil {
			t.Fatal(err)
		}
		if got := string(jsonx.MustMarshal(web.body["tools"])); got != `[{"type":"code_interpreter"},{"type":"browser_search"}]` {
			t.Error(got)
		}
		thought, ok1 := r.Parts[0].(*llm.ThinkingPart)
		call, ok2 := r.Parts[1].(*llm.NativeCallPart)
		_, ok3 := r.Parts[2].(*llm.NativeResultPart)
		if !ok1 || !ok2 || !ok3 || thought.Text != "Calculate." || call.Args != `{"code":"print(2+2)"}` || call.Tool != native.KindCodeExecution {
			t.Errorf("%+v", r.Parts)
		}
	})
}

// server answers every request the same way and keeps the last one.
type server struct {
	answer string
	status int
	body   map[string]any
}

func answer(s string) *server { return &server{answer: s, status: 200} }

func (s *server) client() Client { return Client{Key: "test", HTTP: &http.Client{Transport: s}} }

func (s *server) RoundTrip(r *http.Request) (*http.Response, error) {
	data, _ := io.ReadAll(r.Body)
	s.body = nil
	_ = jsonx.Unmarshal(data, &s.body)
	return &http.Response{StatusCode: s.status, Header: http.Header{}, Request: r, Body: io.NopCloser(strings.NewReader(s.answer))}, nil
}

func TestSettings(t *testing.T) {
	web := answer(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
	for _, x := range []struct {
		model          string
		settings       llm.Settings
		effort, format any
	}{
		{"openai/gpt-oss-20b", llm.Settings{}, nil, nil},
		{"openai/gpt-oss-20b", llm.Settings{Thinking: llm.EffortNone}, "low", "hidden"},
		{"openai/gpt-oss-20b", llm.Settings{Thinking: llm.EffortMax}, "high", "parsed"},
		{"qwen/qwen3.8-27b", llm.Settings{Thinking: llm.EffortNone}, "none", nil},
		{"qwen/qwen3.8-27b", llm.Settings{Thinking: llm.EffortMinimal}, "low", "parsed"},
		{"minimaxai/minimax-m2.7", llm.Settings{Thinking: llm.EffortHigh}, nil, "parsed"},
		{"llama-3.3-70b-versatile", llm.Settings{Thinking: llm.EffortHigh}, nil, nil},
	} {
		x.settings.ServiceTier = "default"
		x.settings.Temperature = new(0.5)
		if _, err := web.client().Model(x.model).Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}, Settings: x.settings}); err != nil {
			t.Fatal(err)
		}
		if web.body["reasoning_effort"] != x.effort || web.body["reasoning_format"] != x.format || web.body["service_tier"] != "on_demand" || web.body["temperature"] != 0.5 {
			t.Errorf("%s, thinking %q: %v", x.model, x.settings.Thinking, web.body)
		}
	}
	p := &llm.Prompt{Messages: llm.History{llm.UserText("hi")}, NativeTools: []llm.NativeTool{&native.WebSearch{BlockedDomains: []string{"example.com"}}}}
	if _, err := web.client().Model("openai/gpt-oss-20b").Generate(t.Context(), p); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	busy := &server{status: 498, answer: `{"error":{"message":"Flex tier capacity exceeded","type":"capacity_exceeded"}}`}
	if _, err := busy.client().Model("llama-3.3-70b-versatile").Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}}); !errors.Is(err, llm.ErrOverloaded) {
		t.Error(err)
	}
}

func TestTranscription(t *testing.T) {
	tape, c := load(t, "whisper")
	r, err := c.Transcription("whisper-large-v3-turbo").Transcribe(t.Context(), &transcribe.Request{
		Audio: llm.Data([]byte("audio"), "audio/mpeg"), Language: "en", Timestamps: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if r.Text != "Hello, my name is Marcelo." || r.Language != "en" || len(r.Words) != 5 || r.Words[1].Start != 2400*time.Millisecond || r.ID == "" {
		t.Errorf("%+v", r)
	}
	tape.Compare("timestamp_granularities[]") // we also ask for the segments
	tape, c = load(t, "whisper_url")
	r, err = c.Transcription("whisper-large-v3-turbo").Transcribe(t.Context(), &transcribe.Request{Audio: llm.FileURL("https://cdn.openai.com/API/docs/audio/alloy.wav")})
	if err != nil || r.Language != "en" || len(r.Segments) != 2 {
		t.Errorf("%+v, %v", r, err)
	}
	tape.Compare()
	if _, err := c.Transcription("whisper-large-v3").Transcribe(t.Context(), &transcribe.Request{Audio: llm.Data([]byte("audio"), "audio/mpeg"), Diarize: true}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}
