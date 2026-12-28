package pricing_test

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/pricing"
)

// TestReference compares costs with those the Python library calculates.
func TestReference(t *testing.T) {
	data, err := os.ReadFile(cmp.Or(os.Getenv("PRICING_CASES"), "testdata/cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Provider, Model      string
		Usage                map[string]int
		At                   time.Time
		Context              map[string]string
		Input, Output, Total float64
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	bad := 0
	for _, c := range cases {
		u := llm.Usage{
			InputTokens: c.Usage["input_tokens"], CacheReadTokens: c.Usage["cache_read_tokens"], CacheWriteTokens: c.Usage["cache_write_tokens"], InputAudioTokens: c.Usage["input_audio_tokens"],
			OutputTokens: c.Usage["output_tokens"], ThinkingTokens: c.Usage["output_reasoning_tokens"], OutputAudioTokens: c.Usage["output_audio_tokens"],
			Details: map[string]int{"cache_write_1h_tokens": c.Usage["cache_write_1h_tokens"], "web_searches": c.Usage["web_searches"]},
		}
		got, err := pricing.Default().Cost(c.Provider, c.Model, u, c.At, c.Context)
		near := func(a, b float64) bool { return math.Abs(a-b) < 1e-9+1e-9*b }
		if err != nil || !near(got.Input, c.Input) || !near(got.Output, c.Output) || !near(got.Total, c.Total) {
			if bad++; bad < 10 {
				t.Errorf("%+v: got %+v, %v", c, got, err)
			}
		}
	}
	t.Logf("%d of %d cases differ", bad, len(cases))
}

func TestFind(t *testing.T) {
	for _, c := range [][2]string{{"openai", "gpt-4o"}, {"bedrock", "anthropic.claude-3-5-haiku-20241022-v1:0"}, {"", "claude-sonnet-4-5"}, {"xai", "grok-4"}, {"vertex", "gemini-2.5-pro"}} {
		m, err := pricing.Default().Find(c[0], c[1])
		if err != nil {
			t.Error(err)
			continue
		}
		t.Log(c, m.ID, m.ContextWindow)
	}
	if _, err := pricing.Default().Find("openai", "nonsense"); !errors.Is(err, pricing.ErrUnknown) {
		t.Error(err)
	}
}

func TestModels(t *testing.T) {
	known := map[string]bool{}
	for _, m := range pricing.Default().Models("bedrock") {
		if known[m.ID] = true; m.Deprecated {
			t.Errorf("%s is out of date", m.ID)
		}
	}
	if len(known) < 10 || pricing.Default().Models("nobody") != nil {
		t.Errorf("%d models", len(known))
	}
}

func TestTrack(t *testing.T) {
	model := agenttest.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
		return &llm.Response{Provider: "openai", Model: "house-model-7", Parts: []llm.ResponsePart{&llm.TextPart{Text: "x"}}, Usage: llm.Usage{InputTokens: 1000, OutputTokens: 100}}, nil
	})
	info := model.Info()
	table := pricing.Default().With("openai", "house-*", pricing.Prices{Input: 1000, Output: 10000})
	a := agent.Must(agent.New[string](model))
	r, err := a.Run(t.Context(), "x", pricing.Track(table))
	if err != nil || r.Usage.Cost != 2 {
		t.Error(r, err)
	}
	var limit *agent.LimitError
	if _, err := a.Run(t.Context(), "x", pricing.Track(table), agent.Limit(agent.Limits{Cost: 1})); !errors.As(err, &limit) {
		t.Error(err)
	}
	if r, err := a.Run(t.Context(), "x", pricing.Track(nil)); err != nil || r.Usage.Cost != 0 {
		t.Error(r, err)
	}
	if _, err := a.Run(t.Context(), "x", pricing.Require(table)); !errors.Is(err, pricing.ErrUnknown) {
		t.Errorf("model %s: %v", info.Name, err)
	}
}

type transport func(*http.Request) (*http.Response, error)

func (f transport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestFetch(t *testing.T) {
	answer := func(status int, body string) *http.Client {
		return &http.Client{Transport: transport(func(r *http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: status, Status: http.StatusText(status), Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
		})}
	}
	table, err := pricing.Fetch(t.Context(), answer(200, `{"providers":[{"id":"p","models":[{"id":"m","match":{"equals":"m"},"prices":{"input_mtok":"2.5"}}]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if c, err := table.Cost("p", "m", llm.Usage{InputTokens: 2e6}, time.Time{}, nil); err != nil || c.Total != 5 {
		t.Error(c, err)
	}
	for _, c := range []*http.Client{answer(500, ""), answer(200, "[]"), answer(200, "<html>")} {
		if _, err := pricing.Fetch(t.Context(), c); err == nil {
			t.Error("no error")
		}
	}
}
