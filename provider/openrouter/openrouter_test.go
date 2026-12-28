package openrouter

import (
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

func load(t *testing.T, name, model string) (*replay.Tape, llm.Model) {
	t.Helper()
	tape := replay.Load(t, name)
	return tape, Client{Key: "test", HTTP: tape.Client()}.Model(model)
}

func run[O any](t *testing.T, m llm.Model, prompt string, opts ...agent.Option) *agent.Result[O] {
	t.Helper()
	r, err := agent.Must(agent.New[O](m, opts...)).Run(t.Context(), prompt)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func settings(s llm.Settings, o *Options) agent.Option {
	if o != nil {
		s.Extra = []llm.ProviderOptions{o}
	}
	return agent.Settings(s)
}

func TestReplay(t *testing.T) {
	t.Run("advisor", func(t *testing.T) {
		tape, m := load(t, "advisor", "openai/gpt-4o-mini")
		r := run[string](t, m, "Consult your advisor tool for a recommendation first, then answer in one sentence: what should I name a Python retry library?",
			agent.Native(&native.Advisor{Model: "~anthropic/claude-opus-latest", MaxTokens: 1024}))
		if r.Usage.Cost != 0.0160614 || r.Usage.Details["tool_calls_executed"] != 1 || r.Response().Details["served_by"] != "OpenAI" {
			t.Errorf("%+v %+v", r.Usage, r.Response().Details)
		}
		tape.Compare()
	})
	t.Run("video", func(t *testing.T) {
		tape, m := load(t, "video", "google/gemini-2.5-flash")
		run[string](t, m, "What is in this video?", agent.Attach(&llm.File{MediaType: "video/webm", URL: "https://upload.wikimedia.org/wikipedia/commons/8/8f/Panda_at_Smithsonian_zoo.webm"}))
		tape.Compare()
	})
	t.Run("document", func(t *testing.T) {
		tape, m := load(t, "pdf", "openai/gpt-5.1-codex-mini")
		r := run[string](t, m, "What does this PDF contain? Answer in one short sentence.", agent.Attach(llm.Data([]byte("%PDF-"), "application/pdf")))
		tape.Compare("messages.0.content.1.file.file_data") // too long for this test
		var parts []string
		for _, p := range r.Response().Parts {
			if p, ok := p.(*llm.ThinkingPart); ok {
				parts = append(parts, p.Text)
			}
		}
		if len(parts) != 2 || parts[0] == "" || parts[1] != "" {
			t.Errorf("%q", parts)
		}
		// What was read, and the encrypted reasoning, are sent back.
		web := &server{answer: `{"choices":[{"message":{"content":"ok"}}]}`}
		h := append(r.Messages(), llm.UserText("And now?"))
		if _, err := web.client().Model("openai/gpt-5.1-codex-mini").Generate(t.Context(), &llm.Prompt{Messages: h}); err != nil {
			t.Fatal(err)
		}
		message := web.body["messages"].([]any)[1].(map[string]any)
		details := message["reasoning_details"].([]any)
		if len(message["annotations"].([]any)) != 1 || len(details) != 2 || details[1].(map[string]any)["data"] == "" || details[0].(map[string]any)["summary"] != parts[0] {
			t.Errorf("%v", message)
		}
	})
	t.Run("schema for Google", func(t *testing.T) {
		tape, m := load(t, "google_schema", "google/gemini-2.5-flash")
		const defs = `"$defs":{"LevelType":{"enum":["ground","basement","floor","attic"],"type":"string","title":"LevelType"},
			"Level":{"type":"object","properties":{"level_name":{"type":"string"},"level_type":{"$ref":"#/$defs/LevelType"}},"required":["level_name","level_type"]},
			"Space":{"type":"object","properties":{"space_name":{"type":"string"},"space_type":{"type":"string","enum":["entryway","living-room","kitchen","bedroom","bathroom","garage"]}},"required":["space_name","space_type"]}}`
		insert := jsonschema.MustParse(`{` + defs + `,"type":"object","additionalProperties":false,"required":["level","spaces"],
			"properties":{"level":{"anyOf":[{"$ref":"#/$defs/Level"},{"type":"null"}]},"spaces":{"type":"array","items":{"$ref":"#/$defs/Space"}}}}`)
		output := jsonschema.MustParse(`{` + defs + `,"type":"object","required":["level_name","level_type","space_count"],
			"properties":{"level_name":{"type":"string"},"level_type":{"$ref":"#/$defs/LevelType"},"space_count":{"type":"integer"}}}`)
		r, err := m.Generate(t.Context(), &llm.Prompt{
			Messages: llm.History{llm.UserText("It's a house with a ground floor that has an entryway, a living room and a garage.")},
			Tools: []llm.ToolSpec{
				{Name: "insert_level_with_spaces", Description: "Insert a level with its spaces.", Parameters: insert},
				{Name: "final_result", Description: "Result of inserting a level.", Parameters: output, Output: true},
			},
			NeedsTool: true,
		})
		if err != nil || len(r.ToolCalls()) != 1 || r.Usage.Cost != 0.0003253 { // with a key for Google, who charged that
			t.Fatalf("%+v %v", r, err)
		}
		tape.Compare("tools.0.function.strict", "tools.1.function.strict") // which promises too much with such schemas
	})
	t.Run("JSON schema", func(t *testing.T) {
		type person struct {
			Name string `json:"name"`
			Role string `json:"role" enum:"architect,engineer,planner"`
		}
		tape, m := load(t, "kimi_native", "moonshotai/kimi-k3")
		if r := run[person](t, m, "Dana Reyes is a structural engineer.", agent.OutputMode(llm.OutputNative)); r.Output != (person{"Dana Reyes", "engineer"}) {
			t.Error(r.Output)
		}
		tape.Compare("response_format.json_schema.name", "response_format.json_schema.description")
	})
	t.Run("routing", func(t *testing.T) {
		tape, m := load(t, "routing", "z-ai/glm-5.3-flash")
		_, err := agent.Must(agent.New[string](m, settings(llm.Settings{MaxTokens: 300}, &Options{Routing: &Routing{Quantizations: []string{"nvfp4"}, Sort: "exacto"}}))).
			Run(t.Context(), "Who are you? One sentence.")
		if err == nil { // the limit was reached before there was an answer
			t.Error("no error")
		}
		tape.Compare()
	})
	t.Run("cannot stop thinking", func(t *testing.T) {
		tape, m := load(t, "always_on", "openai/o3")
		run[string](t, m, "Reply with exactly: OK", agent.Thinking(llm.EffortNone))
		tape.Compare("reasoning.enabled")
	})
	t.Run("tool choice", func(t *testing.T) {
		tape, m := load(t, "tool_choice", "qwen/qwen3.8-flash")
		spec := func(name string) llm.ToolSpec { return llm.ToolSpec{Name: name} }
		r, err := m.Generate(t.Context(), &llm.Prompt{
			Messages: llm.History{llm.UserText("What's the weather in Zurich?")}, Tools: []llm.ToolSpec{spec("get_weather"), spec("final_result")},
			NeedsTool: true, Settings: llm.Settings{Thinking: llm.EffortLow},
		})
		if err != nil || len(r.ToolCalls()) != 1 {
			t.Error(r, err)
		}
		tape.Compare("tools.0.function.parameters", "tools.1.function.parameters", "tools.0.function.strict", "tools.1.function.strict")
	})
}

func TestStreams(t *testing.T) {
	stream := func(t *testing.T, m llm.Model, prompt string, opts ...agent.Option) *llm.Response {
		t.Helper()
		r, err := agent.Must(agent.New[string](m, opts...)).Stream(t.Context(), prompt).Result()
		if err != nil {
			t.Fatal(err)
		}
		return r.Response()
	}
	t.Run("reasoning", func(t *testing.T) {
		tape, m := load(t, "stream_reasoning", "anthropic/claude-sonnet-5")
		r := stream(t, m, "How many prime numbers are there between 100 and 150? Reply with just the number.", agent.Thinking(llm.EffortMedium))
		thought, ok := r.Parts[0].(*llm.ThinkingPart)
		if !ok || !strings.HasPrefix(thought.Text, "Listing out primes between 100 and 150") || thought.Signature == "" || r.Text() != "10" {
			t.Errorf("%+v", r.Parts)
		}
		tape.Compare("reasoning.effort") // not given in the recording
	})
	t.Run("fallback", func(t *testing.T) {
		tape, m := load(t, "stream_options", "google/gemini-2.0-flash-exp:free")
		r := stream(t, m, "Who are you", settings(llm.Settings{Body: map[string]any{"transforms": []string{"middle-out"}}},
			&Options{Fallbacks: []string{"x-ai/grok-4"}, Routing: &Routing{Only: []string{"xai"}}}))
		if r.Model != "x-ai/grok-4" || r.Details["served_by"] != "xAI" || r.Details["native_finish_reason"] != "completed" || r.Usage.Cost != 0.00333825 {
			t.Errorf("%s %+v %+v", r.Model, r.Details, r.Usage)
		}
		tape.Compare()
	})
	t.Run("citations", func(t *testing.T) {
		tape, m := load(t, "citations_stream", "deepseek/deepseek-chat")
		r := stream(t, m, "Use web search to find Pydantic AI's GitHub repository and answer with its URL only.",
			agent.Native(&native.WebSearch{ContextSize: "medium", MaxUses: 1}))
		var citations []llm.Citation
		for _, p := range r.Parts {
			if p, ok := p.(*llm.TextPart); ok {
				citations = append(citations, p.Citations...)
			}
		}
		if len(citations) == 0 || citations[0].URL != "https://github.com/pydantic/pydantic-ai" || !strings.Contains(citations[0].Quote, "Stars") {
			t.Errorf("%+v", citations)
		}
		tape.Compare()
	})
	t.Run("late error", func(t *testing.T) {
		tape, m := load(t, "stream_error", "minimax/minimax-m2:free")
		// The error came after the end of the answer, whose length was limited.
		var r *llm.Response
		for ev, err := range m.Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("Hello there")}, Settings: llm.Settings{MaxTokens: 10}}) {
			if err != nil {
				t.Fatal(err)
			}
			if end, ok := ev.(*llm.Finished); ok {
				r = end.Response
			}
		}
		if r == nil || r.FinishReason != llm.FinishLength || !strings.HasPrefix(r.Thinking(), "We need to respond") {
			t.Errorf("%+v", r)
		}
		tape.Compare("max_tokens", "max_completion_tokens")
	})
}

func TestErrors(t *testing.T) {
	_, m := load(t, "errors", "google/gemini-2.0-flash-exp:free")
	_, err := m.Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("Tell me a joke.")}})
	if !errors.Is(err, llm.ErrRateLimited) || !strings.Contains(err.Error(), "temporarily rate-limited upstream") {
		t.Error(err)
	}
	for _, x := range []struct {
		status int
		answer string
		kind   error
	}{
		{200, `{"error":{"code":502,"message":"Provider returned error"},"choices":null}`, llm.ErrOverloaded},
		{200, `{"id":"gen-1","choices":null,"provider":null}`, llm.ErrOverloaded},
		{200, `{"error":{"code":403,"message":"Flagged","metadata":{"reasons":["violence"],"flagged_input":"…"}}}`, llm.ErrContentFiltered},
		{403, `{"error":{"code":403,"message":"Flagged","metadata":{"reasons":["violence"],"flagged_input":"…"}}}`, llm.ErrContentFiltered},
		{403, `{"error":{"code":403,"message":"Key limit exceeded"}}`, llm.ErrAuth},
		{400, `{"error":{"code":400,"message":"Provider returned error","metadata":{"raw":"{\"error\":{\"message\":\"This model's maximum context length is 1000 tokens\"}}"}}}`, llm.ErrContextTooLong},
		{402, `{"error":{"code":402,"message":"Insufficient credits"}}`, llm.ErrQuota},
	} {
		web := &server{answer: x.answer, status: x.status}
		_, err := web.client().Model("openai/gpt-5.6-sol").Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}})
		if !errors.Is(err, x.kind) {
			t.Errorf("%s: %v", x.answer, err)
		}
	}
}

func TestCaching(t *testing.T) {
	t.Run("Anthropic", func(t *testing.T) {
		tape, m := load(t, "cache_all", "anthropic/claude-sonnet-5.5")
		calculator := tool.New("calculator", "Evaluate a math expression.", func(context.Context, struct {
			Expression string `json:"expression"`
		}) (string, error) {
			return "result", nil
		})
		instructions := strings.TrimSpace(strings.Repeat("You are an assistant that specializes in mathematics and calculations. Always show your work step by step. ", 100))
		a := agent.Must(agent.New[string](m, agent.Instructions(instructions), agent.Tools(calculator),
			settings(llm.Settings{Cache: llm.CacheShort, MaxTokens: 4096}, &Options{Routing: &Routing{Order: []string{"anthropic"}, Fallbacks: new(false)}})))
		for i, question := range []string{"What is 123 * 456?", "What is 789 + 321?"} {
			r, err := a.Run(t.Context(), question)
			if err != nil {
				t.Fatal(err)
			}
			if r.Usage.CacheReadTokens == 0 || i == 0 && r.Usage.CacheWriteTokens == 0 {
				t.Errorf("%+v", r.Usage)
			}
		}
		for i, x := range tape.Exchanges {
			// The recordings begin with a system message about system messages.
			var recorded, sent struct {
				Messages []map[string]any `json:"messages"`
			}
			if err := errors.Join(jsonx.Unmarshal(x.Request, &recorded), jsonx.Unmarshal(tape.Sent(i), &sent)); err != nil {
				t.Fatal(err)
			}
			for j, m := range recorded.Messages[1:] {
				if want, got := string(jsonx.MustMarshal(m)), string(jsonx.MustMarshal(sent.Messages[j])); m["role"] != "assistant" && want != got {
					t.Errorf("request %d: sent\n%s, recorded\n%s", i, got, want)
				}
			}
		}
		tape.Compare("messages")
	})
	t.Run("OpenAI", func(t *testing.T) {
		tape, m := load(t, "cache_openai", "openai/gpt-5.6-sol")
		reference := llm.Text(strings.TrimSpace(strings.Repeat("Distributed databases trade consistency against availability and latency under partitions. ", 200)))
		for _, question := range []string{"Name one tradeoff in five words.", "Name another tradeoff in five words."} {
			p := &llm.Prompt{
				Messages: llm.History{&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{reference, llm.CachePoint{}, llm.Text(question)}}}}},
				Settings: llm.Settings{Extra: []llm.ProviderOptions{&Options{Routing: &Routing{Only: []string{"openai"}}}}},
			}
			if _, err := m.Generate(t.Context(), p); err != nil {
				t.Fatal(err)
			}
		}
		tape.Compare()
	})

	user := func(ttl time.Duration, texts ...string) *llm.Request {
		var c []llm.Content
		for _, s := range texts {
			c = append(c, llm.Text(s), llm.CachePoint{TTL: ttl})
		}
		return &llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: c}}}
	}
	system := []llm.Instruction{{Text: "Stable."}, {Text: "It is noon.", Dynamic: true}}
	for _, x := range []struct{ name, model, cache, want string }{
		// Four marks at most, and those before one for an hour last as long.
		{"limits", "anthropic/claude-opus-5.5", "5m", `[{"content":[{"cache_control":{"ttl":"1h","type":"ephemeral"},"text":"Stable.","type":"text"},{"text":"It is noon.","type":"text"}],"role":"system"},` +
			`{"content":[{"text":"a","type":"text"},{"cache_control":{"ttl":"1h","type":"ephemeral"},"text":"b","type":"text"},{"cache_control":{"ttl":"1h","type":"ephemeral"},"text":"c","type":"text"}],"role":"user"},` +
			`{"content":"ok","role":"assistant"},{"content":[{"cache_control":{"ttl":"5m","type":"ephemeral"},"text":"d","type":"text"}],"role":"user"}]`},
		// A mark at the very end would double the price.
		{"Google", "google/gemini-3.8-flash", "5m", `[{"content":"Stable.\n\nIt is noon.","role":"system"},` +
			`{"content":[{"cache_control":{"type":"ephemeral"},"text":"a","type":"text"},{"cache_control":{"type":"ephemeral"},"text":"b","type":"text"},{"cache_control":{"type":"ephemeral"},"text":"c","type":"text"}],"role":"user"},` +
			`{"content":"ok","role":"assistant"},{"content":[{"text":"d","type":"text"}],"role":"user"}]`},
		{"others", "deepseek/deepseek-v4", "1h", `[{"content":"Stable.\n\nIt is noon.","role":"system"},` +
			`{"content":[{"text":"a","type":"text"},{"text":"b","type":"text"},{"text":"c","type":"text"}],"role":"user"},` +
			`{"content":"ok","role":"assistant"},{"content":"d","role":"user"}]`},
	} {
		t.Run(x.name, func(t *testing.T) {
			web := &server{answer: `{"choices":[{"message":{"content":"ok"}}]}`}
			_, err := web.client().Model(x.model).Generate(t.Context(), &llm.Prompt{
				Instructions: system, Settings: llm.Settings{Cache: llm.Cache(x.cache)},
				Messages: llm.History{user(time.Hour, "a", "b", "c"), &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "ok"}}}, user(0, "d")},
			})
			if err != nil {
				t.Fatal(err)
			}
			if got := string(jsonx.MustMarshal(web.body["messages"])); got != x.want {
				t.Errorf("sent\n%s, want\n%s", got, x.want)
			}
		})
	}
}

// server answers every request the same way and keeps the last one.
type server struct {
	answer string
	status int // 0 means 200
	path   string
	body   map[string]any
}

func (s *server) client() Client { return Client{Key: "test", HTTP: &http.Client{Transport: s}} }

func (s *server) RoundTrip(r *http.Request) (*http.Response, error) {
	data, _ := io.ReadAll(r.Body)
	s.path, s.body = r.URL.String(), nil
	_ = jsonx.Unmarshal(data, &s.body)
	return &http.Response{StatusCode: max(s.status, 200), Header: http.Header{}, Request: r, Body: io.NopCloser(strings.NewReader(s.answer))}, nil
}

func TestNativeTools(t *testing.T) {
	web := &server{answer: `{"choices":[{"message":{"content":"ok"}}]}`}
	ask := func(model string, tools ...llm.NativeTool) (string, error) {
		_, err := web.client().Model(model).Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}, NativeTools: tools})
		return string(jsonx.MustMarshal(web.body["tools"])), err
	}
	got, err := ask("google/gemini-3.8-flash", &native.WebSearch{BlockedDomains: []string{"example.com"}, Location: &native.Location{Country: "GB"}},
		&native.WebFetch{AllowedDomains: []string{"go.dev"}, MaxTokens: 100})
	want := `[{"parameters":{"engine":"exa","excluded_domains":["example.com"],"user_location":{"country":"GB","type":"approximate"}},"type":"openrouter:web_search"},` +
		`{"parameters":{"allowed_domains":["go.dev"],"max_content_tokens":100},"type":"openrouter:web_fetch"}]`
	if err != nil || got != want {
		t.Error(got, err)
	}
	if got, err := ask("openai/gpt-6.2-sol", &native.WebSearch{AllowedDomains: []string{"go.dev"}}); err != nil || strings.Contains(got, "engine") {
		t.Error(got, err)
	}
	if _, err := ask("openai/gpt-6.2-sol", &native.WebSearch{AllowedDomains: []string{"a.com"}, BlockedDomains: []string{"b.com"}}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	if _, err := ask("openai/gpt-6.2-sol", &native.CodeExecution{}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}

func TestOptions(t *testing.T) {
	web := &server{answer: `{"choices":[{"message":{"content":"ok","images":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}}]}`}
	for _, x := range []struct {
		model  string
		effort llm.Effort
		o      Options
		want   string
	}{
		{"deepseek/deepseek-v4", llm.EffortNone, Options{}, `{"effort":"none"}`},
		{"google/gemini-3.8-flash", llm.EffortNone, Options{}, `{"effort":"minimal","enabled":true}`},
		{"anthropic/claude-opus-5.6", llm.EffortMinimal, Options{HideThinking: true}, `{"effort":"low","enabled":true,"exclude":true}`},
		{"openai/gpt-6.2-sol", llm.EffortMax, Options{}, `{"effort":"max","enabled":true}`},
		{"qwen/qwen3.8-flash", llm.EffortHigh, Options{MaxThinkingTokens: 2000}, `{"max_tokens":2000}`},
		{"x-ai/grok-4.7", llm.EffortDefault, Options{Preset: "@preset/comedian"}, `null`},
	} {
		r, err := web.client().Model(x.model).Generate(t.Context(), &llm.Prompt{
			Messages: llm.History{llm.UserText("hi")}, WantsImage: true, Settings: llm.Settings{Thinking: x.effort, TopK: 3, Extra: []llm.ProviderOptions{&x.o}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if got := string(jsonx.MustMarshal(web.body["reasoning"])); got != x.want {
			t.Errorf("%s: %s, want %s", x.model, got, x.want)
		}
		if web.body["top_k"] != 3.0 || x.o.Preset != "" && web.body["preset"] != x.o.Preset || len(r.Files()) != 1 {
			t.Error(web.body, r.Parts)
		}
	}
}

func TestImages(t *testing.T) {
	web := &server{answer: `{"created":1,"data":[{"b64_json":"iVBORw0KGgo=","media_type":"image/png"}],"usage":{"prompt_tokens":0,"completion_tokens":4175,"cost":0.04}}`}
	r, err := web.client().Images("openai/gpt-image-2").Images(t.Context(), &imagegen.Request{Prompt: "a cat", Input: []*llm.File{llm.Data([]byte("x"), "image/png")}, AspectRatio: "16:9"})
	if err != nil || len(r.Images) != 1 || r.Images[0].MediaType != "image/png" || r.Usage.Cost != 0.04 {
		t.Fatal(r, err)
	}
	want := `{"aspect_ratio":"16:9","input_references":[{"image_url":{"url":"data:image/png;base64,eA=="},"type":"image_url"}],"model":"openai/gpt-image-2","prompt":"a cat"}`
	if got := string(jsonx.MustMarshal(web.body)); got != want || web.path != "https://openrouter.ai/api/v1/images" {
		t.Error(web.path, got)
	}
}

func TestOpen(t *testing.T) {
	t.Setenv(keyVariable, "")
	os.Unsetenv(keyVariable)
	if _, err := llm.Open("openrouter:openai/gpt-6.2-sol"); !errors.Is(err, llm.ErrAuth) {
		t.Error(err)
	}
	t.Setenv(keyVariable, "test")
	m, err := llm.Open("openrouter:openai/gpt-6.2-sol")
	if err != nil || m.Info().ID() != "openrouter:openai/gpt-6.2-sol" {
		t.Error(m, err)
	}
}
