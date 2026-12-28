package cohere

import (
	"context"
	"strings"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

// Embeddings returns a model that turns text into vectors, such as
// "embed-v4.0". It implements embedding.TokenCounter.
func (c Client) Embeddings(name string) embedding.Model {
	return &embeddings{client: c.http(), name: name}
}

type embeddings struct {
	client *httpx.Client
	name   string
}

func (m *embeddings) Info() embedding.Info {
	info := embedding.Info{Provider: provider, Name: m.name, MaxInputs: 96}
	switch {
	case strings.HasPrefix(m.name, "embed-v4"):
		info.Dimensions, info.MaxTokens = 1536, 128_000
	case strings.HasPrefix(m.name, "embed-") && strings.Contains(m.name, "light"):
		info.Dimensions, info.MaxTokens = 384, 512
	case strings.HasPrefix(m.name, "embed-"):
		info.Dimensions, info.MaxTokens = 1024, 512
	}
	return info
}

func (m *embeddings) Embed(ctx context.Context, r *embedding.Request) (*embedding.Result, error) {
	body := map[string]any{"model": m.name, "texts": r.Texts, "input_type": "search_document", "embedding_types": []string{"float"}, "truncate": "NONE"}
	if r.Purpose == embedding.ForQuery {
		body["input_type"] = "search_query"
	}
	if r.Truncate {
		body["truncate"] = "END"
	}
	if r.Dimensions > 0 {
		body["output_dimension"] = r.Dimensions
	}
	var out struct {
		ID         string `json:"id"`
		Embeddings struct {
			Float [][]float32 `json:"float"`
		} `json:"embeddings"`
		Meta struct {
			Billed struct {
				Input float64 `json:"input_tokens"`
			} `json:"billed_units"`
		} `json:"meta"`
	}
	if _, err := m.client.JSON(ctx, httpx.Request{Path: "/v2/embed", Body: body, Settings: r.Settings, Model: m.name}, &out); err != nil {
		return nil, err
	}
	return &embedding.Result{
		Vectors: out.Embeddings.Float, Usage: llm.Usage{Requests: 1, InputTokens: int(out.Meta.Billed.Input)},
		Provider: provider, Model: m.name, ID: out.ID,
	}, nil
}

func (m *embeddings) CountTokens(ctx context.Context, text string) (int, error) {
	var out struct {
		Tokens []int `json:"tokens"`
	}
	_, err := m.client.JSON(ctx, httpx.Request{Path: "/v1/tokenize", Body: map[string]any{"model": m.name, "text": text}, Model: m.name}, &out)
	return len(out.Tokens), err
}
