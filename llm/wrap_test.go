package llm

import (
	"context"
	"testing"
)

type able struct {
	Model
	seen []int
}

func (a *able) see(ps ...*Prompt) {
	for _, p := range ps {
		a.seen = append(a.seen, p.Settings.MaxTokens)
	}
}

func (a *able) CountTokens(_ context.Context, p *Prompt) (int, error) { a.see(p); return 1, nil }
func (a *able) Compact(_ context.Context, p *Prompt) (*Response, error) {
	a.see(p)
	return &Response{}, nil
}

type batching struct{ Batcher }

func (b *batching) SubmitBatch(_ context.Context, ps []*Prompt) (*Batch, error) {
	return &Batch{ID: string(rune('0' + ps[0].Settings.MaxTokens))}, nil
}

func TestSettingsForOptionalAbilities(t *testing.T) {
	a := &able{}
	m := WithRetry(WithSettings(WithSettings(a, Settings{MaxTokens: 1, TopK: 2}), Settings{MaxTokens: 7}), RetryPolicy{})
	counter, ok := As[TokenCounter](m)
	if !ok {
		t.Fatal("no counter")
	}
	compactor, ok := As[Compactor](m)
	if !ok {
		t.Fatal("no compactor")
	}
	counter.CountTokens(t.Context(), &Prompt{})
	compactor.Compact(t.Context(), &Prompt{Settings: Settings{MaxTokens: 9}})
	if len(a.seen) != 2 || a.seen[0] != 7 || a.seen[1] != 9 {
		t.Error(a.seen)
	}
	if _, ok := As[Batcher](m); ok {
		t.Error("the model cannot do batches")
	}
	b, ok := As[Batcher](WithSettings(&batching{}, Settings{MaxTokens: 3}))
	if !ok {
		t.Fatal("no batcher")
	}
	if job, err := b.SubmitBatch(t.Context(), []*Prompt{{}}); err != nil || job.ID != "3" {
		t.Error(job, err)
	}
	if got, ok := As[*able](m); !ok || got != a {
		t.Error("the model itself is not found")
	}
}
