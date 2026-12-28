package google

import (
	"context"
	"strings"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

// Embeddings returns a model that turns text into vectors, such as
// "gemini-embedding-2". It tells queries and documents apart, so set the
// purpose of a request when searching. The Gemini API does not say how it
// treats texts that are too long unless a request asks to truncate them.
func (c Client) Embeddings(name string) embedding.Model { return &embedder{c.service(), name} }

type embedder struct {
	service *service
	name    string
}

// predicts reports whether the model is one of Google Cloud's older ones,
// which have a method of their own.
func (m *embedder) predicts() bool {
	return m.service.cloud && (m.name == "gemini-embedding-001" || !strings.Contains(m.name, "gemini") && !strings.HasSuffix(m.name, "-maas"))
}

// prefixed reports whether the model learns the purpose of a text from words
// in front of it, and not from a field of the request.
func (m *embedder) prefixed() bool {
	return strings.HasPrefix(m.name, "gemini-embedding-") && m.name != "gemini-embedding-001" && !strings.HasSuffix(m.name, "-preview")
}

func (m *embedder) Info() embedding.Info {
	i := embedding.Info{Provider: m.service.Provider, Name: m.name, MaxInputs: 100, MaxTokens: 2048}
	if strings.HasPrefix(m.name, "gemini-embedding-") {
		i.Dimensions = 3072
	}
	if strings.HasPrefix(m.name, "gemini-embedding-2") {
		i.MaxTokens = 8192
	}
	if m.predicts() {
		i.MaxInputs = 5
		if m.name == "gemini-embedding-001" {
			i.MaxInputs = 1
		} else if strings.HasPrefix(m.name, "text-") {
			i.Dimensions = 768
		}
	}
	return i
}

var (
	taskTypes    = map[embedding.Purpose]string{embedding.ForDocument: "RETRIEVAL_DOCUMENT", embedding.ForQuery: "RETRIEVAL_QUERY"}
	taskPrefixes = map[embedding.Purpose]string{embedding.ForDocument: "title: none | text: ", embedding.ForQuery: "task: search result | query: "}
)

func (m *embedder) Embed(ctx context.Context, r *embedding.Request) (*embedding.Result, error) {
	if m.predicts() {
		return m.predict(ctx, r)
	}
	requests := make([]map[string]any, len(r.Texts))
	for i, text := range r.Texts {
		fields := map[string]any{} // on Google Cloud they are in an object of their own
		if r.Dimensions > 0 {
			fields["outputDimensionality"] = r.Dimensions
		}
		if m.prefixed() {
			text = taskPrefixes[r.Purpose] + text
		} else if task := taskTypes[r.Purpose]; task != "" {
			fields["taskType"] = task
		}
		request := fields
		if m.service.cloud {
			fields["autoTruncate"] = r.Truncate
			request = map[string]any{"embedContentConfig": fields}
		} else {
			request["model"] = resource(m.name, false)
			if r.Truncate {
				request["embedContentConfig"] = map[string]any{"autoTruncate": true}
			}
		}
		request["content"] = content{Parts: []part{{"text": text}}}
		requests[i] = request
	}
	var out struct {
		Embeddings []struct {
			Values []float32 `json:"values"`
		} `json:"embeddings"`
		Usage usage `json:"usageMetadata"`
	}
	err := m.call(ctx, "batchEmbedContents", map[string]any{"requests": requests}, r.Settings, &out)
	if err != nil {
		return nil, err
	}
	res := m.result(out.Usage.Prompt)
	for _, e := range out.Embeddings {
		res.Vectors = append(res.Vectors, e.Values)
	}
	return res, nil
}

func (m *embedder) predict(ctx context.Context, r *embedding.Request) (*embedding.Result, error) {
	instances := make([]map[string]any, len(r.Texts))
	for i, text := range r.Texts {
		instances[i] = map[string]any{"content": text}
		if task := taskTypes[r.Purpose]; task != "" {
			instances[i]["task_type"] = task
		}
	}
	parameters := map[string]any{"autoTruncate": r.Truncate}
	if r.Dimensions > 0 {
		parameters["outputDimensionality"] = r.Dimensions
	}
	var out struct {
		Predictions []struct {
			Embeddings struct {
				Values     []float32 `json:"values"`
				Statistics struct {
					Tokens float64 `json:"token_count"`
				} `json:"statistics"`
			} `json:"embeddings"`
		} `json:"predictions"`
	}
	err := m.call(ctx, "predict", map[string]any{"instances": instances, "parameters": parameters}, r.Settings, &out)
	if err != nil {
		return nil, err
	}
	res := m.result(0)
	for _, p := range out.Predictions {
		res.Vectors = append(res.Vectors, p.Embeddings.Values)
		res.Usage.InputTokens += int(p.Embeddings.Statistics.Tokens)
	}
	return res, nil
}

func (m *embedder) result(tokens int) *embedding.Result {
	return &embedding.Result{Provider: m.service.Provider, Model: m.name, Usage: llm.Usage{Requests: 1, InputTokens: tokens}}
}

func (m *embedder) call(ctx context.Context, method string, body any, s llm.Settings, out any) error {
	path, err := m.service.path(ctx, m.name, method)
	if err != nil {
		return err
	}
	_, err = m.service.JSON(ctx, httpx.Request{Path: path, Body: body, Settings: s, Model: m.name}, out)
	return err
}

// CountTokens implements embedding.TokenCounter.
func (m *embedder) CountTokens(ctx context.Context, text string) (int, error) {
	var out struct {
		Total int `json:"totalTokens"`
	}
	body := map[string]any{"contents": []content{{"user", []part{{"text": text}}}}}
	err := m.call(ctx, "countTokens", body, llm.Settings{}, &out)
	return out.Total, err
}
