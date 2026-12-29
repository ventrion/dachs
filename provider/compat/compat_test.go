package compat

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

type city struct {
	City    string `json:"city"`
	Country string `json:"country"`
}

func replayed(t *testing.T, tape, model string) (*replay.Tape, llm.Model) {
	t.Helper()
	x := replay.Load(t, tape)
	name, id, _ := strings.Cut(model, ":")
	s := Service{Name: name, Key: "test", HTTP: x.Client()}
	switch name {
	case "cloudflare":
		t.Setenv("CLOUDFLARE_ACCOUNT_ID", "ACCOUNT")
	case "snowflake":
		t.Setenv("SNOWFLAKE_ACCOUNT", "myorg-myaccount")
	case "huggingface": // recorded with a provider chosen by the address
		s.BaseURL = "https://router.huggingface.co/groq/openai/v1"
	}
	c, err := s.Client()
	if err != nil {
		t.Fatal(err)
	}
	return x, c.Chat(id)
}

func thinkingSetting(e llm.Effort) agent.Option { return agent.Settings(llm.Settings{Thinking: e}) }

func TestReplay(t *testing.T) {
	ctx := t.Context()
	weather := func(answer string) tool.Tool {
		return tool.New("get_weather", "", func(_ context.Context, in struct {
			City string `json:"city"`
		}) (string, error) {
			return strings.ReplaceAll(answer, "CITY", in.City), nil
		})
	}
	// text runs an agent with these options and expects want in its answer.
	text := func(name, model, prompt, want string, expected []string, options ...agent.Option) {
		t.Run(name, func(t *testing.T) {
			tape, m := replayed(t, name, model)
			r, err := agent.Must(agent.New[string](m, options...)).Run(ctx, prompt)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(r.Output, want) {
				t.Error(r.Output)
			}
			tape.Compare(expected...)
		})
	}
	text("snowflake_replay", "snowflake:claude-sonnet-4-6", "What is the weather in Mexico City? Reply with a short sentence.", "sunny", nil, // a signature is sent back
		agent.Tools(weather("Sunny, 25°C")), thinkingSetting(llm.EffortLow))
	text("meta_chat", "meta:muse-spark-1.3", "What is the weather in Paris? Use the tool.", "21°C", nil, agent.Tools(weather("Sunny and 21C in CITY.")))
	text("cloudflare_tools", "cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct", "Use lookup_order to find the shipping status of order A123. Report the result.", "dispatched", nil,
		agent.Tools(tool.New("lookup_order", "Look up an order's shipping status.", func(_ context.Context, in struct {
			ID string `json:"order_id"`
		}) (string, error) {
			return "dispatched", nil
		})))
	text("huggingface_thinking", "huggingface:openai/gpt-oss-120b", "What is 6 times 7? Reply with just the number.", "42", nil)

	where := func(name, model, prompt string, expected ...string) {
		t.Run(name, func(t *testing.T) {
			tape, m := replayed(t, name, model)
			r, err := agent.Must(agent.New[city](m, agent.OutputMode(llm.OutputNative))).Run(ctx, prompt)
			if err != nil {
				t.Fatal(err)
			}
			if r.Output != (city{"Paris", "France"}) {
				t.Error(r.Output)
			}
			tape.Compare(append(expected, "response_format.json_schema.name")...)
		})
	}
	where("crusoe_native", "crusoe:zai/GLM-5.2", "Where is the Eiffel Tower?")
	where("fireworks_native", "fireworks:accounts/fireworks/models/kimi-k3", "Where is the Eiffel Tower?")
	where("ollama_native", "ollama:qwen3:0.6b", "What is the capital of France?", "response_format.json_schema.schema.title", "response_format.json_schema.schema.additionalProperties")

	t.Run("cerebras_tags", func(t *testing.T) {
		tape, m := replayed(t, "cerebras_tags", "cerebras:zai-glm-4.7")
		a := agent.Must(agent.New[string](m))
		r, err := a.Run(ctx, "What is 25 * 4? Think briefly first.")
		if err != nil {
			t.Fatal(err)
		}
		if r, err = a.Run(ctx, "Now divide that by 2.", agent.History(r.Messages())); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(r.Output, "50") {
			t.Error(r.Output)
		}
		// Recorded before Cerebras had the field, which its documentation asks for.
		tape.Compare("clear_thinking")
	})
	t.Run("zai_effort", func(t *testing.T) {
		tape, m := replayed(t, "zai_effort", "zai:glm-5.3")
		for _, e := range []llm.Effort{llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax, llm.EffortDefault} {
			r, err := agent.Must(agent.New[string](m, thinkingSetting(e))).Run(ctx, "What is 2 + 2?")
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(r.Output, "4") {
				t.Error(e, r.Output)
			}
		}
		// The recording has a request without an effort instead of one with max.
		for i := range 7 {
			if d := tape.Diff(i); len(d) > 0 && i != 5 {
				t.Error(i, d)
			}
		}
	})
}

func TestStreams(t *testing.T) {
	ctx := t.Context()
	t.Run("zai_tool_stream", func(t *testing.T) {
		tape, m := replayed(t, "zai_tool_stream", "zai:glm-5.2")
		calls := 0
		a := agent.Must(agent.New[string](m, agent.Tools(tool.New("weather", "", func(_ context.Context, in struct {
			City string `json:"city"`
		}) (string, error) {
			calls++
			return "sunny", nil
		}))))
		s := a.Stream(ctx, "Use the weather tool to look up the weather in Paris.")
		if _, err := s.Result(); err != nil || calls == 0 {
			t.Fatal(err, calls)
		}
		// Z.AI does not document strict. Arguments differ by a space.
		tape.Compare("tools.0.function.strict", "messages.1.tool_calls.0.function.arguments")
	})
	t.Run("snowflake_thinking", func(t *testing.T) {
		tape, m := replayed(t, "snowflake_thinking", "snowflake:claude-sonnet-4-6")
		s := agent.Must(agent.New[string](m, thinkingSetting(llm.EffortLow))).Stream(ctx, "What is 15 * 27?")
		r, err := s.Result()
		if err != nil {
			t.Fatal(err)
		}
		thought, ok := r.Response().Parts[0].(*llm.ThinkingPart)
		if !ok || thought.Text != "15 * 27 = 405" || !strings.Contains(r.Output, "405") {
			t.Errorf("%+v %q", thought, r.Output)
		}
		tape.Compare()
	})
}

func TestDeepSeek(t *testing.T) {
	ctx := t.Context()
	off := thinkingSetting(llm.EffortNone)
	const slide = "What is the exact title of the first slide in the slideshow from that JSON page?"

	t.Run("forced output tool", func(t *testing.T) {
		tape, m := replayed(t, "deepseek_choice", "deepseek:deepseek-flash")
		type answer struct {
			Text string `json:"text"`
		}
		r, err := agent.Must(agent.New[answer](m, off)).Run(ctx, "Say hi.")
		if err != nil || r.Output.Text == "" {
			t.Fatal(err, r)
		}
		// DeepSeek ignores strict here, and refuses it beside its own tools.
		tape.Compare("tools.0.function.strict", "tools.0.function.description")
	})
	t.Run("fetch", func(t *testing.T) {
		tape, m := replayed(t, "deepseek_fetch", "deepseek:deepseek-flash")
		type slideshow struct {
			Title string `json:"title"`
		}
		r, err := agent.Must(agent.New[slideshow](m, off, agent.Native(&native.WebFetch{}))).Run(ctx, "Read https://httpbin.org/json and give the title of the slideshow.")
		if err != nil {
			t.Fatal(err)
		}
		if r.Output.Title != "Sample Slide Show" || r.Usage.Details["tool_fetch"] != 1 {
			t.Error(r.Output, r.Usage)
		}
		next, err := agent.Must(agent.New[string](m, off)).Run(ctx, slide, agent.History(r.Messages()))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(next.Output, "WonderWidgets") {
			t.Error(next.Output)
		}
		// An empty field for reasoning is needed as soon as the model thinks.
		tape.Compare("tools.1.function.description", "messages.1.tool_calls.0.function.arguments", "messages.1.reasoning_content")
	})
	t.Run("streamed fetch", func(t *testing.T) {
		tape, m := replayed(t, "deepseek_fetch_stream", "deepseek:deepseek-flash")
		s := agent.Must(agent.New[string](m, off, agent.Native(&native.WebFetch{}))).Stream(ctx, "Read https://httpbin.org/json using the URL reading tool. Reply only READY, without quoting the page.")
		r, err := s.Result()
		if err != nil {
			t.Fatal(err)
		}
		if got := kinds(r.Response()); got != "NativeCall NativeResult Text" {
			t.Error(got)
		}
		// Histories are stored as JSON between runs.
		var history llm.History
		if err := jsonx.Unmarshal(jsonx.MustMarshal(r.Messages()), &history); err != nil {
			t.Fatal(err)
		}
		if _, err := agent.Must(agent.New[string](m, off)).Run(ctx, slide, agent.History(history)); err != nil {
			t.Fatal(err)
		}
		tape.Compare()
	})
	t.Run("search in steps", func(t *testing.T) {
		tape, m := replayed(t, "deepseek_search", "deepseek:deepseek-flash")
		a := agent.Must(agent.New[string](m, thinkingSetting(llm.EffortHigh), agent.Native(&native.WebSearch{})))
		r, err := a.Run(ctx, "Search the web for RFC 9110. After you have the results, open its rfc-editor.org page and find the publication date on it. Answer in one short sentence.")
		if err != nil {
			t.Fatal(err)
		}
		if r, err = a.Run(ctx, "Which RFC was that?", agent.History(r.Messages())); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(r.Output, "9110") {
			t.Error(r.Output)
		}
		// Medium was recorded, which is not among the documented efforts.
		tape.Compare("reasoning_effort")
	})
	t.Run("domains", func(t *testing.T) {
		c, _ := Service{Name: "deepseek", Key: "test"}.Client()
		_, err := c.Chat("deepseek-flash").Generate(ctx, &llm.Prompt{
			Messages: llm.History{llm.UserText("hi")}, NativeTools: []llm.NativeTool{&native.WebSearch{AllowedDomains: []string{"go.dev"}}},
		})
		if !errors.Is(err, llm.ErrUnsupported) {
			t.Error(err)
		}
	})
}

// kinds returns the types of the parts of a response.
func kinds(r *llm.Response) string {
	var out []string
	for _, p := range r.Parts {
		out = append(out, strings.TrimSuffix(strings.TrimPrefix(fmt.Sprintf("%T", p), "*llm."), "Part"))
	}
	return strings.Join(out, " ")
}

// answerer is a transport that answers every request with "ok" and keeps the last one.
type answerer struct {
	last *http.Request
	body map[string]any
}

func (a *answerer) RoundTrip(r *http.Request) (*http.Response, error) {
	data, _ := io.ReadAll(r.Body)
	a.last, a.body = r, nil
	if err := jsonx.Unmarshal(data, &a.body); err != nil {
		return nil, err
	}
	return &http.Response{StatusCode: 200, Header: http.Header{}, Request: r, Body: io.NopCloser(strings.NewReader(
		`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))}, nil
}

func hello() *llm.Prompt { return &llm.Prompt{Messages: llm.History{llm.UserText("hi")}} }

func TestTable(t *testing.T) {
	addresses := map[string]string{
		"alibaba":     "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
		"cerebras":    "https://api.cerebras.ai/v1",
		"cloudflare":  "https://api.cloudflare.com/client/v4/accounts/acc/ai/v1",
		"crusoe":      "https://api.inference.crusoecloud.com/v1",
		"deepseek":    "https://api.deepseek.com",
		"fireworks":   "https://api.fireworks.ai/inference/v1",
		"heroku":      "https://us.inference.heroku.com/v1",
		"huggingface": "https://router.huggingface.co/v1",
		"litellm":     "http://proxy:4000",
		"llamacpp":    "http://127.0.0.1:9931/v1",
		"lmstudio":    "http://localhost:1234/v1",
		"meta":        "https://api.meta.ai/v1",
		"minimax":     "https://api.minimax.io/v1",
		"moonshotai":  "https://api.moonshot.ai/v1",
		"nebius":      "https://api.studio.nebius.com/v1",
		"ollama":      "http://localhost:11434/v1",
		"otari":       "https://api.otari.ai/api/v1",
		"ovhcloud":    "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
		"sambanova":   "https://api.sambanova.ai/v1",
		"snowflake":   "https://org-acc.snowflakecomputing.com/api/v2/cortex/v1",
		"stav":        "https://api.stav.ai/v1",
		"together":    "https://api.together.xyz/v1",
		"vercel":      "https://ai-gateway.vercel.sh/v1",
		"vllm":        "http://gpu:8000/v1",
		"zai":         "https://api.z.ai/api/paas/v4",
	}
	if got, want := slices.Sorted(maps.Keys(services)), slices.Sorted(maps.Keys(addresses)); !slices.Equal(got, want) {
		t.Fatalf("services are %v, the test knows %v", got, want)
	}
	for name, s := range services {
		t.Run(name, func(t *testing.T) {
			for _, s := range services {
				for _, k := range append(s.keys, s.urlEnv) {
					if k != "" {
						t.Setenv(k, "")
					}
				}
			}
			t.Setenv("OPENAI_API_KEY", "must not be sent to others")
			t.Setenv("OPENAI_BASE_URL", "http://must.not.be.used")
			t.Setenv("CLOUDFLARE_ACCOUNT_ID", "acc")
			t.Setenv("SNOWFLAKE_ACCOUNT", "org-acc")
			if s.url == "" {
				if _, err := llm.Open(name + ":some-model"); err == nil {
					t.Error("opened without an address")
				}
				t.Setenv(s.urlEnv, addresses[name]+"/")
			}

			_, err := llm.Open(name + ":some-model")
			if s.keyless != (err == nil) || !s.keyless && !errors.Is(err, llm.ErrAuth) {
				t.Error("without a key:", err)
			}
			web := &answerer{}
			client := func() llm.Model {
				c, err := Service{Name: name, HTTP: &http.Client{Transport: web}}.Client()
				if err != nil {
					t.Fatal(err)
				}
				return c.Chat("some-model")
			}
			_, err = client().Generate(t.Context(), hello())
			if s.keyless != (err == nil) {
				t.Error("without a key:", err)
			}
			if s.keyless && web.last.Header.Get("Authorization") != "" {
				t.Error("an empty key was sent")
			}

			for _, k := range s.keys {
				t.Setenv(k, "secret")
				m, err := llm.Open(name + ":some-model")
				if err != nil {
					t.Fatal(err)
				}
				if id := m.Info().ID(); id != name+":some-model" {
					t.Error(id)
				}
				if _, err := client().Generate(t.Context(), hello()); err != nil {
					t.Fatal(err)
				}
				if got := web.last.URL.String(); got != addresses[name]+"/chat/completions" {
					t.Error(got)
				}
				if got := web.last.Header.Get("Authorization"); got != "Bearer secret" {
					t.Errorf("%s: %q", k, got)
				}
				t.Setenv(k, "")
			}
			if s.urlEnv != "" {
				t.Setenv(s.urlEnv, "http://elsewhere/v1/")
				_, _ = client().Generate(t.Context(), hello())
				if s.keyless && web.last.URL.String() != "http://elsewhere/v1/chat/completions" {
					t.Error(web.last.URL)
				}
			}
		})
	}
	t.Run("placeholders", func(t *testing.T) {
		t.Setenv("SNOWFLAKE_ACCOUNT", "evil.example/")
		if _, err := (Service{Name: "snowflake"}).Client(); err == nil {
			t.Error("accepted an account that changes the host")
		}
		t.Setenv("SNOWFLAKE_ACCOUNT", "")
		if _, err := (Service{Name: "snowflake"}).Client(); err == nil || !strings.Contains(err.Error(), "SNOWFLAKE_ACCOUNT") {
			t.Error(err)
		}
	})
	if _, err := (Service{Name: "nobody"}).Client(); !errors.Is(err, llm.ErrNotFound) {
		t.Error(err)
	}
}

func TestAzure(t *testing.T) {
	for _, k := range []string{"AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "OPENAI_API_VERSION"} {
		t.Setenv(k, "")
	}
	if _, err := llm.Open("azure:gpt-5.6"); err == nil {
		t.Error("opened without an endpoint")
	}
	t.Setenv("AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/")
	if _, err := llm.Open("azure:gpt-5.6"); !errors.Is(err, llm.ErrAuth) {
		t.Error(err)
	}
	t.Setenv("AZURE_OPENAI_API_KEY", "secret")
	if _, err := llm.Open("azure:gpt-5.6"); err != nil {
		t.Error(err)
	}
	token := func(context.Context) (string, error) { return "entra", nil }
	for _, x := range []struct {
		azure               Azure
		url, header, secret string
	}{
		{Azure{}, "https://res.openai.azure.com/openai/v1/chat/completions", "api-key", "secret"},
		{Azure{Token: token}, "https://res.openai.azure.com/openai/v1/chat/completions", "Authorization", "Bearer entra"},
		{Azure{Endpoint: "https://res.services.ai.azure.com/openai/v1/"}, "https://res.services.ai.azure.com/openai/v1/chat/completions", "api-key", "secret"},
		{Azure{APIVersion: "2024-10-21"}, "https://res.openai.azure.com/openai/deployments/prod-chat/chat/completions?api-version=2024-10-21", "api-key", "secret"},
		{Azure{Endpoint: "https://m.eastus.models.ai.azure.com", Key: "own"}, "https://m.eastus.models.ai.azure.com/v1/chat/completions", "Authorization", "Bearer own"},
	} {
		web := &answerer{}
		x.azure.HTTP = &http.Client{Transport: web}
		c, err := x.azure.Client()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := c.Chat("prod-chat").Generate(t.Context(), hello()); err != nil {
			t.Fatal(err)
		}
		if got := web.last.URL.String(); got != x.url {
			t.Errorf("%s, want %s", got, x.url)
		}
		if got := web.last.Header.Get(x.header); got != x.secret {
			t.Errorf("%s: %s is %q", x.url, x.header, got)
		}
	}
}

// The API depends on the model and on the address.
func TestAzureOpen(t *testing.T) {
	t.Setenv("AZURE_OPENAI_API_KEY", "secret")
	for _, x := range []struct{ id, path, version, want string }{
		{"azure:gpt-6.1-sol", "", "", "/openai/v1/responses"},
		{"azure:prod", "/openai/v1/", "", "/openai/v1/responses"},
		{"azure:DeepSeek-V3.2", "", "", "/openai/v1/chat/completions"},
		{"azure:gpt-6.1-sol", "", "2024-10-21", "/openai/deployments/gpt-6.1-sol/chat/completions"},
		{"azure-chat:gpt-6.1-sol", "", "", "/openai/v1/chat/completions"},
	} {
		var got string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			got = r.URL.Path
			w.WriteHeader(http.StatusBadRequest)
		}))
		t.Setenv("AZURE_OPENAI_ENDPOINT", srv.URL+x.path)
		t.Setenv("OPENAI_API_VERSION", x.version)
		m, err := llm.Open(x.id)
		if err != nil {
			t.Fatal(err)
		}
		m.Generate(t.Context(), hello())
		srv.Close()
		if got != x.want {
			t.Errorf("%s: %s, want %s", x.id, got, x.want)
		}
	}
}

func TestNormalize(t *testing.T) {
	for name, want := range map[string]string{
		"Qwen/Qwen3.8-27B":                        "qwen3.8-27b",
		"accounts/fireworks/models/kimi-k2p5":     "kimi-k2.5",
		"accounts/fireworks/models/glm-5p2":       "glm-5.2",
		"zai-glm-4-7":                             "glm-4.7",
		"glm-5":                                   "glm-5",
		"kimi-k2-thinking":                        "kimi-k2-thinking",
		"deepseek/r1":                             "deepseek-r1",
		"qwen-3-235b-a22b":                        "qwen3-235b-a22b",
		"meta-llama-3.1-8b":                       "llama-3.1-8b",
		"@cf/meta/llama-4-scout-17b-16e-instruct": "llama-4-scout-17b-16e-instruct",
		"qwen3:0.6b":                              "qwen3:0.6b",
		"openai:gpt-5.6":                          "gpt-5.6",
		"something-else":                          "something-else",
		"nvidia/nvidia-nemotron-3-super-120b":     "nemotron-3-super-120b",
		"mistralai-mistral-small":                 "mistral-small",
	} {
		if got := normalize(name); got != want {
			t.Errorf("%s became %s, not %s", name, got, want)
		}
	}
}

func TestDescribe(t *testing.T) {
	p, q := Describe("openai/gpt-oss-120b")
	if !p.ThinkingAlwaysOn || !q.NoRequiredTool || !q.InlineRefs || q.ReplayThinking != "field" {
		t.Errorf("%+v %+v", p, q)
	}
	if p, _ := Describe("gpt-5.6"); !p.StrictTools {
		t.Errorf("%+v", p)
	}
	if p, q := Describe("unheard-of"); p.Thinking || !p.Tools || q.MaxTokensField != "max_tokens" {
		t.Errorf("%+v %+v", p, q)
	}
}

// TestBodies checks how settings are expressed where there is no recording of it.
func TestBodies(t *testing.T) {
	t.Setenv("VLLM_BASE_URL", "http://gpu:8000/v1")
	none, high := llm.Settings{Thinking: llm.EffortNone}, llm.Settings{Thinking: llm.EffortHigh}
	unwanted := func(p *llm.Prompt) {
		p.Tools, p.ToolChoice = []llm.ToolSpec{{Name: "f"}}, llm.ToolChoice{Mode: llm.ChooseNone}
	}
	native := func(p *llm.Prompt) {
		p.Instructions = []llm.Instruction{{Text: "Be kind."}}
		p.Output = &llm.OutputSpec{Mode: llm.OutputNative, Name: "o", Schema: jsonschema.MustParse(`{"type":"string"}`)}
	}
	for _, x := range []struct {
		model    string
		settings llm.Settings
		change   func(*llm.Prompt)
		want     string // the body without model and messages
	}{
		{"alibaba:qwen3.8-plus", none, nil, `{"enable_thinking":false}`},
		{"alibaba:qwen-plus", high, nil, `{"enable_thinking":true}`},
		{"alibaba:qwq-plus", high, nil, `{}`},
		{"alibaba:qwen3-coder-plus", llm.Settings{Thinking: llm.EffortHigh, MaxTokens: 5}, nil, `{"max_completion_tokens":5}`},
		{"cerebras:zai-glm-4.7", none, nil, `{"clear_thinking":false,"reasoning_effort":"none"}`},
		{"cerebras:zai-glm-4.7", high, nil, `{"clear_thinking":false}`},
		{"cerebras:gpt-oss-120b", none, nil, `{"reasoning_effort":"low"}`},
		{"deepseek:deepseek-flash", llm.Settings{Thinking: llm.EffortMedium}, nil, `{"reasoning_effort":"high"}`},
		{"minimax:MiniMax-M3", none, nil, `{"thinking":{"type":"disabled"}}`},
		{"minimax:MiniMax-M3", high, nil, `{"thinking":{"type":"adaptive"}}`},
		{"minimax:MiniMax-M4", llm.Settings{Thinking: llm.EffortMax}, nil, `{"reasoning_effort":"max"}`},
		{"minimax:MiniMax-M2.5", llm.Settings{Thinking: llm.EffortMax, PresencePenalty: new(1.0)}, nil, `{}`},
		{"moonshotai:kimi-k2.6", none, nil, `{"thinking":{"type":"disabled"}}`},
		{"moonshotai:kimi-k3", llm.Settings{Thinking: llm.EffortMedium, Temperature: new(0.5)}, nil, `{"reasoning_effort":"high"}`},
		{"meta:muse-spark-1.3", llm.Settings{}, unwanted, `{}`},
		{"zai:glm-5.2", none, nil, `{"thinking":{"clear_thinking":false,"type":"disabled"}}`},
		{"zai:glm-5.2", high, nil, `{"reasoning_effort":"high","thinking":{"clear_thinking":false,"type":"enabled"}}`},
		{"together:Qwen/Qwen3-Coder-480B", llm.Settings{TopK: 5, MaxTokens: 5}, nil, `{"max_tokens":5,"top_k":5}`},
		{"nebius:Qwen/Qwen3-Coder-480B", llm.Settings{TopK: 5}, nil, `{}`},
		{"vllm:Qwen/Qwen3-8B", none, nil, `{"reasoning_effort":"none"}`},
		{"vllm:Qwen/Qwen3-8B", llm.Settings{}, native, `{"response_format":{"json_schema":{"name":"o","schema":{"type":"string"},"strict":true},"type":"json_schema"}}`},
	} {
		name, id, _ := strings.Cut(x.model, ":")
		web := &answerer{}
		c, err := Service{Name: name, Key: "test", HTTP: &http.Client{Transport: web}}.Client()
		if err != nil {
			t.Fatal(err)
		}
		p := hello()
		if p.Settings = x.settings; x.change != nil {
			x.change(p)
		}
		if _, err := c.Chat(id).Generate(t.Context(), p); err != nil {
			t.Fatal(x.model, err)
		}
		messages := string(jsonx.MustMarshal(web.body["messages"]))
		delete(web.body, "model")
		delete(web.body, "messages")
		if got := string(jsonx.MustMarshal(web.body)); got != x.want {
			t.Errorf("%s %+v: sent %s, want %s", x.model, x.settings.Thinking, got, x.want)
		}
		if p.Output != nil && !strings.Contains(messages, `Be kind.\n\nGive your final answer as JSON`) {
			t.Error(messages)
		}
	}
}
