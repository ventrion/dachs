// Package voyage turns text into vectors with the models of Voyage AI.
//
//	m := voyage.New("voyage-4")
//	docs, err := embedding.Documents(ctx, m, "Go is a language.", "Paris is a city.")
//
// The key is taken from VOYAGE_API_KEY unless it is set. Importing the package
// makes the provider "voyage" available to embedding.Open.
package voyage

import (
	"cmp"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"net/http"
	"strings"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

const (
	provider    = "voyage"
	keyVariable = "VOYAGE_API_KEY"
)

func init() {
	embedding.Register(provider, func(name string) (embedding.Model, error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			return nil, err
		}
		return New(name), nil
	})
}

// New returns a model by Voyage AI.
func New(model string) embedding.Model { return Client{}.Embeddings(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable VOYAGE_API_KEY.
	Key string
	// BaseURL defaults to https://api.voyageai.com/v1.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Embeddings returns a model that turns text into vectors, such as "voyage-4".
func (c Client) Embeddings(name string) embedding.Model {
	return &model{
		client: httpx.Client{
			Provider: provider, BaseURL: cmp.Or(c.BaseURL, "https://api.voyageai.com/v1"), HTTP: c.HTTP, Header: c.Header,
			Authorize: httpx.Bearer(c.Key, keyVariable), Classify: classify,
		},
		name: name,
	}
}

type model struct {
	client httpx.Client
	name   string
}

func classify(e *llm.APIError) {
	if e.Status == http.StatusBadRequest && strings.HasPrefix(e.Message, "Model ") && strings.Contains(e.Message, " is not supported") {
		e.Kind = llm.ErrNotFound
	}
}

func (m *model) Info() embedding.Info {
	info := embedding.Info{Provider: provider, Name: m.name, MaxInputs: 1000}
	switch m.name {
	case "voyage-4-large", "voyage-4", "voyage-4-lite", "voyage-3-large", "voyage-3.5", "voyage-3.5-lite", "voyage-code-4", "voyage-code-3", "voyage-finance-2":
		info.Dimensions, info.MaxTokens = 1024, 32_000
	case "voyage-law-2":
		info.Dimensions, info.MaxTokens = 1024, 16_000
	case "voyage-code-2":
		info.Dimensions, info.MaxTokens = 1536, 16_000
	}
	return info
}

func (m *model) Embed(ctx context.Context, r *embedding.Request) (*embedding.Result, error) {
	body := map[string]any{"model": m.name, "input": r.Texts, "encoding_format": "base64", "truncation": r.Truncate}
	if r.Purpose != "" {
		body["input_type"] = r.Purpose
	}
	if r.Dimensions > 0 {
		body["output_dimension"] = r.Dimensions
	}
	var out struct {
		Model string `json:"model"`
		Data  []struct {
			Index int    `json:"index"`
			Bytes []byte `json:"embedding"`
		} `json:"data"`
		Usage struct {
			Tokens int `json:"total_tokens"`
		} `json:"usage"`
	}
	if _, err := m.client.JSON(ctx, httpx.Request{Path: "/embeddings", Body: body, Settings: r.Settings, Model: m.name}, &out); err != nil {
		return nil, err
	}
	res := &embedding.Result{
		Vectors: make([][]float32, len(r.Texts)), Usage: llm.Usage{Requests: 1, InputTokens: out.Usage.Tokens},
		Provider: provider, Model: out.Model,
	}
	for _, d := range out.Data {
		if d.Index >= 0 && d.Index < len(res.Vectors) {
			res.Vectors[d.Index] = floats(d.Bytes)
		}
	}
	for i, v := range res.Vectors {
		if len(v) == 0 {
			return nil, &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrBadResponse, Message: fmt.Sprintf("there is no vector for text %d", i)}
		}
	}
	return res, nil
}

func floats(data []byte) []float32 {
	list := make([]float32, len(data)/4)
	for i := range list {
		list[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
	}
	return list
}
