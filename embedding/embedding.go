// Package embedding turns text into vectors whose distance reflects how close
// texts are in meaning.
//
//	m := openai.Client{}.Embeddings("text-embedding-3-small")
//	docs, err := embedding.Documents(ctx, m, "Go is a language.", "Paris is a city.")
//	query, err := embedding.Query(ctx, m, "programming")
//	score := embedding.Cosine(query, docs[0])
package embedding

import (
	"context"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/ventrion/dachs/internal/registry"
	"github.com/ventrion/dachs/llm"
)

// Model computes embeddings. Implementations are safe for concurrent use.
type Model interface {
	Info() Info
	// Embed returns one vector per input, in order. The request has at most
	// Info().MaxInputs inputs; [Embed] splits larger ones.
	Embed(ctx context.Context, r *Request) (*Result, error)
}

// Info describes a model.
type Info struct {
	Provider, Name string
	Dimensions     int // default length of the vectors; 0 if not known
	MaxInputs      int // per request; 0 if not limited
	MaxTokens      int // per input; 0 if not known
}

// Purpose says what an embedding is for. Some models embed a question so that
// it is close to texts that answer it.
type Purpose string

const (
	ForDocument Purpose = "document"
	ForQuery    Purpose = "query"
)

// Request asks for the embeddings of some texts.
type Request struct {
	Texts   []string
	Purpose Purpose // empty if it does not matter
	// Dimensions shortens the vectors, with models that can do so.
	Dimensions int
	// Truncate cuts off texts that are too long, instead of failing.
	Truncate bool
	// Settings provides Headers, Body, Timeout and Extra; the rest is ignored.
	Settings llm.Settings
}

// Result holds the vectors for a request.
type Result struct {
	Vectors  [][]float32
	Usage    llm.Usage
	Provider string
	Model    string
	ID       string         // the provider's ID of the response
	Details  map[string]any // what else the provider reported
}

// TokenCounter is implemented by models that can count tokens.
type TokenCounter interface {
	CountTokens(ctx context.Context, text string) (int, error)
}

// maxParallel limits how many parts of a large request run at once.
const maxParallel = 4

// Embed sends r to m, in several requests if it is too large for one.
func Embed(ctx context.Context, m Model, r *Request) (*Result, error) {
	n := m.Info().MaxInputs
	if len(r.Texts) == 0 {
		return &Result{Provider: m.Info().Provider, Model: m.Info().Name}, nil
	}
	if n <= 0 || len(r.Texts) <= n {
		return embed(ctx, m, r)
	}
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	chunks := slices.Collect(slices.Chunk(r.Texts, n))
	results := make([]*Result, len(chunks))
	slots := make(chan struct{}, maxParallel)
	var wg sync.WaitGroup
	for i, texts := range chunks {
		wg.Go(func() {
			select {
			case slots <- struct{}{}:
				defer func() { <-slots }()
			case <-ctx.Done():
				return
			}
			part := *r
			part.Texts = texts
			var err error
			if results[i], err = embed(ctx, m, &part); err != nil {
				cancel(err)
			}
		})
	}
	wg.Wait()
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	total := *results[0]
	for _, part := range results[1:] {
		total.Vectors = append(total.Vectors, part.Vectors...)
		total.Usage = total.Usage.Add(part.Usage)
	}
	return &total, nil
}

func embed(ctx context.Context, m Model, r *Request) (*Result, error) {
	res, err := m.Embed(ctx, r)
	if err != nil {
		return nil, err
	}
	if len(res.Vectors) != len(r.Texts) {
		return nil, fmt.Errorf("embedding: %s returned %d vectors for %d texts", m.Info().Name, len(res.Vectors), len(r.Texts))
	}
	return res, nil
}

// Documents returns the vectors of texts that are to be found.
func Documents(ctx context.Context, m Model, texts ...string) ([][]float32, error) {
	r, err := Embed(ctx, m, &Request{Texts: texts, Purpose: ForDocument})
	if err != nil {
		return nil, err
	}
	return r.Vectors, nil
}

// Query returns the vector of a search query.
func Query(ctx context.Context, m Model, text string) ([]float32, error) {
	r, err := Embed(ctx, m, &Request{Texts: []string{text}, Purpose: ForQuery})
	if err != nil {
		return nil, err
	}
	return r.Vectors[0], nil
}

// Cosine returns the cosine similarity of two vectors: 1 for the same
// direction, 0 for unrelated ones. Vectors of different length have none.
func Cosine(a, b []float32) float64 {
	if len(a) != len(b) {
		return 0
	}
	var dot, aa, bb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		aa += x * x
		bb += y * y
	}
	if aa == 0 || bb == 0 {
		return 0
	}
	return dot / math.Sqrt(aa*bb)
}

var models = registry.Registry[Model]{Package: "embedding"}

// Register makes a provider available to [Open]. Provider packages call it
// from an init function. It panics if the name is taken.
func Register(provider string, open func(name string) (Model, error)) {
	models.Register(provider, open)
}

// Providers returns the names of the registered providers.
func Providers() []string { return models.Providers() }

// Open returns the model with an ID such as "openai:text-embedding-3-small".
// The provider's package must be linked in.
func Open(id string) (Model, error) { return models.Open(id) }
