package llm

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

type fakeBatcher struct {
	Model
	mu        sync.Mutex
	jobs      [][]*Prompt
	polls     int
	cancelled atomic.Int32
}

func (*fakeBatcher) Info() Info { return Info{Provider: "fake", Name: "m"} }

func (f *fakeBatcher) SubmitBatch(_ context.Context, p []*Prompt) (*Batch, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.jobs = append(f.jobs, p)
	return &Batch{ID: fmt.Sprint(len(f.jobs) - 1), State: BatchRunning}, nil
}

func (f *fakeBatcher) Batch(_ context.Context, id string) (*Batch, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.polls++
	if f.polls < 3 {
		return nil, &APIError{Kind: ErrOverloaded}
	}
	return &Batch{ID: id, State: BatchDone}, nil
}

func (f *fakeBatcher) BatchResults(_ context.Context, b *Batch) iter.Seq2[BatchResult, error] {
	return func(yield func(BatchResult, error) bool) {
		var id int
		fmt.Sscan(b.ID, &id)
		for i := len(f.jobs[id]) - 1; i >= 0; i-- {
			r := BatchResult{Index: i}
			switch text := f.jobs[id][i].SystemText(); text {
			case "bad":
				r.Err = errors.New("refused")
			case "lost":
				continue
			default:
				r.Response = &Response{Parts: []ResponsePart{&TextPart{Text: "re: " + text}}}
			}
			if !yield(r, nil) {
				return
			}
		}
	}
}

func (f *fakeBatcher) CancelBatch(context.Context, string) error { f.cancelled.Add(1); return nil }

func TestBatched(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := &fakeBatcher{}
		m, err := Batched(f, BatchPolicy{Size: 4})
		if err != nil {
			t.Fatal(err)
		}
		var wg sync.WaitGroup
		for i, text := range []string{"a", "b", "bad", "lost", "e"} {
			time.Sleep(time.Millisecond)
			wg.Go(func() {
				r, err := m.Generate(t.Context(), &Prompt{Instructions: []Instruction{{Text: text}}})
				switch {
				case i == 2 && err != nil && err.Error() == "refused":
				case i == 3 && err != nil:
				case err != nil || r.Text() != "re: "+text:
					t.Error(i, r, err)
				}
			})
		}
		wg.Wait()
		if len(f.jobs) != 2 || len(f.jobs[0]) != 4 || len(f.jobs[1]) != 1 {
			t.Error(f.jobs)
		}
	})
}

func TestBatchedAbandoned(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := &fakeBatcher{polls: -1000}
		m, _ := Batched(f, BatchPolicy{})
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		if _, err := m.Generate(ctx, &Prompt{}); !errors.Is(err, context.DeadlineExceeded) {
			t.Error(err)
		}
		synctest.Wait()
		if f.cancelled.Load() != 1 {
			t.Error("the batch was not cancelled")
		}
	})
	if _, err := Batched(NewFallback(), BatchPolicy{}); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
}
