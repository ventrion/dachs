package voyage

import (
	"errors"
	"math"
	"testing"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
)

func TestReplay(t *testing.T) {
	for _, x := range []struct {
		name, model string
		request     embedding.Request
		tokens      int
	}{
		{"documents", "voyage-3.5", embedding.Request{Texts: []string{"hello", "world"}, Purpose: embedding.ForDocument}, 0}, // as recorded
		{"query", "voyage-3.5", embedding.Request{Texts: []string{"Hello, world!"}, Purpose: embedding.ForQuery}, 3},
		{"voyage_4", "voyage-4", embedding.Request{Texts: []string{"Hello, world!"}, Purpose: embedding.ForQuery}, 3},
		{"truncate", "voyage-3.5", embedding.Request{Texts: []string{"Hello, world!"}, Purpose: embedding.ForQuery, Truncate: true}, 3},
	} {
		t.Run(x.name, func(t *testing.T) {
			tape := replay.Load(t, x.name)
			m := Client{Key: "test", HTTP: tape.Client()}.Embeddings(x.model)
			r, err := embedding.Embed(t.Context(), m, &x.request)
			if err != nil {
				t.Fatal(err)
			}
			tape.Compare()
			if r.Model != x.model || r.Usage.InputTokens != x.tokens {
				t.Errorf("%s, %+v", r.Model, r.Usage)
			}
			for _, v := range r.Vectors {
				// All vectors have the length 1.
				if length := math.Sqrt(dot(v, v)); len(v) != m.Info().Dimensions || math.Abs(length-1) > 1e-3 {
					t.Errorf("%d dimensions, length %f", len(v), length)
				}
			}
		})
	}
}

func dot(a, b []float32) (sum float64) {
	for i := range a {
		sum += float64(a[i]) * float64(b[i])
	}
	return sum
}

func TestUnknownModel(t *testing.T) {
	tape := replay.Load(t, "error")
	_, err := embedding.Query(t.Context(), Client{Key: "test", HTTP: tape.Client()}.Embeddings("nonexistent"), "Hello, world!")
	tape.Compare()
	if !errors.Is(err, llm.ErrNotFound) {
		t.Error(err)
	}
}

func TestOpen(t *testing.T) {
	t.Setenv(keyVariable, "")
	if _, err := embedding.Open("voyage:voyage-4"); err == nil {
		t.Error("opened without a key")
	}
	t.Setenv(keyVariable, "test")
	if m, err := embedding.Open("voyage:voyage-4"); err != nil || m.Info().Name != "voyage-4" {
		t.Error(m, err)
	}
}
