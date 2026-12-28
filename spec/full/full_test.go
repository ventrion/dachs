package full

import (
	"context"
	"encoding/json/jsontext"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/workspace"
)

// Configurations for the abilities that need one, or that show more of them.
var configs = map[string]string{
	"research":           `{"web":{"search":"duckduckgo"}}`,
	"budget":             `{"cost": 5, "per": "month", "per_user": true}`,
	"call_limits":        `{"total": 20, "tools": {"search": 3}, "once": ["read"]}`,
	"stop_loops":         `{"same_result": 2, "end_run": true}`,
	"wrap_up":            `{"reserve": "30s"}`,
	"compaction":         `{"at": 0.8, "strategies": ["clear_results", {"outdated": {"tools": ["read"]}}, {"judge": {"keep": 2}}, {"summarize": {"model": "openai:gpt-5.2-mini", "length": 500}}, "drop", "native"]}`,
	"limit_results":      `{"over": 1000, "part": "head"}`,
	"goal":               `{"text": "Say ok", "judge": "openai:gpt-5.2-mini"}`,
	"check_work":         `{"commands": ["^make test"]}`,
	"managed_prompt":     `{"name": "greeting", "default": "Say hello."}`,
	"model_router":       `{"model": "openai:gpt-5.2-mini", "choices": [{"name": "big", "model": "openai:gpt-5.2", "use": "Everything"}], "default": "big"}`,
	"advisor":            `{"model": "openai:gpt-5.2"}`,
	"team":               `{"members": [{"name": "a", "description": "Does it."}], "manage": {}}`,
	"background_tools":   `{"always": ["render"], "after": "1m"}`,
	"bridge":             `{"about": "GitHub", "max": 3}`,
	"check_text":         `{"in": ["text", "results"], "find": ["secrets"]}`,
	"judge_text":         `{"in": ["results"], "rules": "No poems."}`,
	"reminders":          `[{"text": "Be brief.", "every": 2}]`,
	"describe_files":     `{"model": "openai:gpt-5.2"}`,
	"media_tools":        `{"files": true}`,
	"skills":             `{}`,
	"native_mcp":         `{"name": "x", "url": "https://example.com/mcp"}`,
	"native_file_search": `{"stores": ["vs_1"]}`,
}

func options(t *testing.T, r *spec.Registry, use string) ([]agent.Option, error) {
	t.Helper()
	s, err := spec.Parse([]byte(`{"use": [` + use + `]}`))
	if err != nil {
		return nil, err
	}
	return r.Options(t.Context(), s)
}

func TestAbilities(t *testing.T) {
	r := New(Config{Chats: &chat.Store{Data: &store.Memory{}}, Workspace: &workspace.Local{Dir: t.TempDir()}})
	ok := agenttest.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
		return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "ok"}}, FinishReason: llm.FinishStop}, nil
	})
	r.Open = func(context.Context, spec.Model) (llm.Model, error) { return ok, nil }
	names := r.Names()
	for n := range configs {
		if !slices.Contains(names, n) {
			t.Errorf("there is no ability %s", n)
		}
	}
	for _, n := range names {
		use := string(jsonx.MustMarshal(n))
		if c := configs[n]; c != "" {
			use = `{` + use + `: ` + c + `}`
		}
		opts, err := options(t, r, use)
		if err != nil {
			t.Errorf("%s: %v", n, err)
			continue
		}
		if strings.HasPrefix(n, "native_") || n == "goal" || n == "designed_output" {
			continue // needs a model that can do it
		}
		a, err := agent.New[any](ok, append(opts, agent.UserID("u"))...)
		if err != nil {
			t.Errorf("%s: %v", n, err)
			continue
		}
		if res, err := a.Run(t.Context(), "Hi"); err != nil || res.Output != "ok" {
			t.Errorf("%s: %v", n, err)
		}
	}
	schema, err := r.Schema()
	if err != nil {
		t.Fatal(err)
	}
	if data := string(jsonx.MustMarshal(schema)); !strings.Contains(data, "strategies") || !strings.Contains(data, `"enum":["head","tail","ends"]`) {
		t.Error(data)
	}
}

func TestMistakes(t *testing.T) {
	r := New(Config{})
	for use, want := range map[string]string{
		`{"compaction": {"strategies": ["magic"]}}`:                         "no such strategy",
		`{"compaction": {"strategies": [{"drop": {"kep": 1}}]}}`:            "kep",
		`{"compaction": {"strategies": [{"summarize": {"model": "x:y"}}]}}`: `"x"`,
		`{"check_work": {"commands": ["("]}}`:                               "missing closing",
		`"goal"`:                                                            "text",
		`{"budget": {"per": "week"}}`:                                       "week",
	} {
		if _, err := options(t, r, use); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", use, err)
		}
	}
}

func TestOpen(t *testing.T) {
	t.Setenv("SPEC_KEY", "secret")
	t.Setenv("AWS_REGION", "eu-west-1")
	t.Setenv("GOOGLE_CLOUD_PROJECT", "p")
	var got *http.Request
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r
		w.WriteHeader(http.StatusTeapot)
	}))
	defer srv.Close()
	for _, p := range []string{"anthropic", "anthropic-foundry", "bedrock", "cohere", "google", "google-cloud", "groq", "mistral", "openai", "openai-chat", "openrouter", "xai", "ollama", "deepseek", "azure", "openai-decisions", "google-decisions", "typesafe"} {
		got = nil
		data := `{"name": "` + p + `:some-model", "base_url": ` + string(quote(srv.URL)) + `, "key": {"env": "SPEC_KEY"}, "headers": {"X-Team": "blue"}}`
		var m spec.Model
		if err := jsonx.Unmarshal([]byte(data), &m); err != nil {
			t.Fatal(err)
		}
		model, err := Open(t.Context(), m)
		if err != nil {
			t.Errorf("%s: %v", p, err)
			continue
		}
		_, err = agent.Must(agent.New[struct{ Urgent bool }](model)).Run(t.Context(), "Hi")
		if err == nil || got == nil {
			t.Errorf("%s: no request: %v", p, err)
			continue
		}
		sent := got.Header.Get("Authorization") + got.Header.Get("X-Api-Key") + got.Header.Get("X-Goog-Api-Key") + got.Header.Get("Api-Key")
		if !strings.Contains(sent, "secret") || got.Header.Get("X-Team") != "blue" {
			t.Errorf("%s: %v", p, got.Header)
		}
	}
	for name, want := range map[string]string{"gpt": "needs a provider", "nobody:x": "nobody"} {
		if _, err := Open(t.Context(), spec.Model{Name: name, BaseURL: "http://x"}); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := Open(t.Context(), spec.Model{Name: "openai:x", Key: &spec.Env{Env: "NOT_SET"}}); err == nil {
		t.Error("no error for a missing key")
	}
}

func quote(s string) []byte { b, _ := jsontext.AppendQuote(nil, s); return b }
