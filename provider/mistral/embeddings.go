package mistral

import (
	"context"
	"maps"
	"strings"

	"github.com/ventrion/dachs/embedding"
)

// Embeddings returns a model that turns text into vectors, such as
// "mistral-embed" or "codestral-embed".
func (c Client) Embeddings(name string) embedding.Model {
	return embeddings{c.openai().Embeddings(name)}
}

// embeddings has other names for some fields than OpenAI.
type embeddings struct{ embedding.Model }

func (m embeddings) Info() embedding.Info {
	info := m.Model.Info()
	info.MaxInputs = 0 // not documented
	switch {
	case strings.HasPrefix(info.Name, "mistral-embed"):
		info.Dimensions, info.MaxTokens = 1024, 8192
	case strings.HasPrefix(info.Name, "codestral-embed"):
		info.Dimensions, info.MaxTokens = 1536, 8192
	}
	return info
}

func (m embeddings) Embed(ctx context.Context, r *embedding.Request) (*embedding.Result, error) {
	request := *r
	body := map[string]any{"encoding_format": "float"}
	if r.Dimensions > 0 {
		body["output_dimension"], request.Dimensions = r.Dimensions, 0
	}
	maps.Copy(body, r.Settings.Body)
	request.Settings.Body = body
	return m.Model.Embed(ctx, &request)
}
