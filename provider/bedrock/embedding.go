package bedrock

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"strconv"
	"strings"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// Embeddings returns an embedding model by Amazon (Titan, Nova) or Cohere.
// Settings.Body can set fields of the model's own request, such as "normalize"
// for Titan, and Options.InferenceProfile works as with other models.
func (c Client) Embeddings(name string) embedding.Model {
	m := &embedder{info: embedding.Info{Provider: provider, Name: name}}
	m.client, m.err = c.connect()
	id := foundation(name)
	for _, k := range embedders {
		if strings.HasPrefix(id, k.prefix) {
			m.kind = k
			m.info.Dimensions, m.info.MaxInputs, m.info.MaxTokens = k.dimensions, k.inputs, k.tokens
			return m
		}
	}
	m.err = cmp.Or(m.err, llm.Unsupportedf("embeddings with %s", name))
	return m
}

type embedder struct {
	client *httpx.Client
	err    error
	info   embedding.Info
	kind   embedderKind
}

// embedderKind describes the models whose IDs start with a prefix.
type embedderKind struct {
	prefix                     string
	dimensions, inputs, tokens int
	fixed                      bool // the length of the vectors cannot be chosen
	whole                      bool // long texts cannot be cut off
	body                       func(*embedding.Request) map[string]any
}

var embedders = []embedderKind{
	{"amazon.titan-embed-text-v1", 1536, 1, 8192, true, true, titanBody},
	{"amazon.titan-embed-text-v2", 1024, 1, 8192, false, true, titanBody},
	{"amazon.nova-2-multimodal-embeddings", 3072, 1, 8192, false, false, novaBody},
	{"cohere.embed-english-v3", 1024, 96, 512, true, false, cohereBody},
	{"cohere.embed-multilingual-v3", 1024, 96, 512, true, false, cohereBody},
	{"cohere.embed-v4", 1536, 96, 128_000, false, false, cohereBody},
}

func titanBody(r *embedding.Request) map[string]any {
	b := map[string]any{"inputText": r.Texts[0]}
	if r.Dimensions > 0 {
		b["dimensions"] = r.Dimensions
	}
	return b
}

func novaBody(r *embedding.Request) map[string]any {
	params := map[string]any{
		"embeddingPurpose": "GENERIC_INDEX",
		"text":             map[string]any{"value": r.Texts[0], "truncationMode": truncation(r)},
	}
	if r.Purpose == embedding.ForQuery {
		params["embeddingPurpose"] = "GENERIC_RETRIEVAL"
	}
	if r.Dimensions > 0 {
		params["embeddingDimension"] = r.Dimensions
	}
	return map[string]any{"taskType": "SINGLE_EMBEDDING", "singleEmbeddingParams": params}
}

func cohereBody(r *embedding.Request) map[string]any {
	b := map[string]any{"texts": r.Texts, "input_type": "search_document", "truncate": truncation(r)}
	if r.Purpose == embedding.ForQuery {
		b["input_type"] = "search_query"
	}
	if r.Dimensions > 0 {
		b["output_dimension"] = r.Dimensions
	}
	return b
}

func truncation(r *embedding.Request) string {
	if r.Truncate {
		return "END"
	}
	return "NONE"
}

func (m *embedder) Info() embedding.Info { return m.info }

func (m *embedder) Embed(ctx context.Context, r *embedding.Request) (*embedding.Result, error) {
	switch {
	case m.err != nil:
		return nil, m.err
	case len(r.Texts) == 0 || len(r.Texts) > m.info.MaxInputs:
		return nil, llm.Unsupportedf("%d texts in a request to %s", len(r.Texts), m.info.Name)
	case r.Dimensions > 0 && m.kind.fixed:
		return nil, llm.Unsupportedf("choosing the length of vectors with %s", m.info.Name)
	case r.Truncate && m.kind.whole:
		return nil, llm.Unsupportedf("cutting off long texts for an embedding with %s", m.info.Name)
	}
	var out struct {
		ID         string         `json:"id"`
		Embedding  []float32      `json:"embedding"`  // Titan
		Embeddings jsontext.Value `json:"embeddings"` // Nova: objects; Cohere: vectors, or an object with them
	}
	id := cmp.Or(options(r.Settings).InferenceProfile, m.info.Name)
	h, err := m.client.JSON(ctx, httpx.Request{Path: path(id, "invoke"), Body: m.kind.body(r), Settings: r.Settings, Model: m.info.Name}, &out)
	if err != nil {
		return nil, err
	}
	res := &embedding.Result{Provider: provider, Model: m.info.Name, ID: cmp.Or(out.ID, h.Get("X-Amzn-Requestid")), Usage: llm.Usage{Requests: 1}}
	res.Usage.InputTokens, _ = strconv.Atoi(h.Get("X-Amzn-Bedrock-Input-Token-Count"))

	var objects []struct {
		Embedding []float32 `json:"embedding"`
	}
	var typed struct {
		Float [][]float32 `json:"float"`
	}
	switch {
	case out.Embedding != nil:
		res.Vectors = [][]float32{out.Embedding}
	case jsonx.Unmarshal(out.Embeddings, &objects) == nil:
		for _, o := range objects {
			res.Vectors = append(res.Vectors, o.Embedding)
		}
	case jsonx.Unmarshal(out.Embeddings, &typed) == nil:
		res.Vectors = typed.Float
	default:
		err = jsonx.Unmarshal(out.Embeddings, &res.Vectors)
	}
	if err != nil || len(res.Vectors) != len(r.Texts) {
		return nil, &llm.APIError{Provider: provider, Model: m.info.Name, Kind: llm.ErrBadResponse, Message: "the response does not have a vector for each text"}
	}
	return res, nil
}
