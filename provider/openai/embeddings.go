package openai

import (
	"context"
	"encoding/binary"
	"encoding/json/jsontext"
	"fmt"
	"math"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// Embeddings returns a model that turns text into vectors, such as
// text-embedding-3-small.
func (c Client) Embeddings(model string) embedding.Model {
	return &embeddings{client: c.http(), name: model}
}

type embeddings struct {
	client *httpx.Client
	name   string
}

func (m *embeddings) Info() embedding.Info {
	info := embedding.Info{Provider: m.client.Provider, Name: m.name, MaxInputs: 2048}
	switch m.name {
	case "text-embedding-3-small", "text-embedding-ada-002":
		info.Dimensions, info.MaxTokens = 1536, 8192
	case "text-embedding-3-large":
		info.Dimensions, info.MaxTokens = 3072, 8192
	}
	return info
}

// vector is a list of numbers, or their bytes in base64. OpenAI sends what it
// is asked for; some compatible services only know lists.
type vector []float32

func (v *vector) UnmarshalJSON(data []byte) error {
	if jsontext.Value(data).Kind() != '"' {
		return jsonx.Unmarshal(data, (*[]float32)(v))
	}
	var raw []byte // decoded from base64
	if err := jsonx.Unmarshal(data, &raw); err != nil {
		return err
	}
	*v = make(vector, len(raw)/4)
	for i := range *v {
		(*v)[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return nil
}

func (m *embeddings) Embed(ctx context.Context, r *embedding.Request) (*embedding.Result, error) {
	if r.Truncate {
		return nil, llm.Unsupportedf("cutting off long texts for an embedding with %s", m.client.Provider)
	}
	body := map[string]any{"model": m.name, "input": r.Texts, "encoding_format": "base64"}
	if r.Dimensions > 0 {
		body["dimensions"] = r.Dimensions
	}
	if u := options(r.Settings).User; u != "" {
		body["user"] = u
	}
	var out struct {
		Model string `json:"model"`
		Data  []struct {
			Index  int    `json:"index"`
			Vector vector `json:"embedding"`
		} `json:"data"`
		Usage struct {
			Tokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if _, err := m.client.JSON(ctx, httpx.Request{Path: "/embeddings", Body: body, Settings: r.Settings, Model: m.name}, &out); err != nil {
		return nil, err
	}
	res := &embedding.Result{
		Vectors: make([][]float32, len(r.Texts)), Usage: llm.Usage{Requests: 1, InputTokens: out.Usage.Tokens},
		Provider: m.client.Provider, Model: out.Model,
	}
	for _, d := range out.Data {
		if d.Index >= 0 && d.Index < len(res.Vectors) {
			res.Vectors[d.Index] = d.Vector
		}
	}
	for i, v := range res.Vectors {
		if len(v) == 0 {
			return nil, &llm.APIError{Provider: m.client.Provider, Model: m.name, Kind: llm.ErrBadResponse, Message: fmt.Sprintf("there is no vector for text %d", i)}
		}
	}
	return res, nil
}
