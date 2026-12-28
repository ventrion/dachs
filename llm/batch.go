package llm

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"sync"
	"time"
)

// Batcher is implemented by models whose provider answers large numbers of
// prompts at a lower price if it may take its time, up to a day as a rule.
//
// To let agents use it without a change, wrap the model with [Batched].
type Batcher interface {
	Model
	// SubmitBatch sends the prompts as one job.
	SubmitBatch(ctx context.Context, prompts []*Prompt) (*Batch, error)
	// Batch returns the current state of a job.
	Batch(ctx context.Context, id string) (*Batch, error)
	// BatchResults yields the answers of a job that is done, in any order.
	BatchResults(ctx context.Context, b *Batch) iter.Seq2[BatchResult, error]
	// CancelBatch asks the provider to stop a job.
	CancelBatch(ctx context.Context, id string) error
}

// Batch describes a job. It can be stored, to collect the results in another
// process.
type Batch struct {
	ID       string         `json:"id"`
	Provider string         `json:"provider"`
	Model    string         `json:"model"`
	State    BatchState     `json:"state"`
	Created  time.Time      `json:"created,omitzero"`
	Requests int            `json:"requests,omitzero"`
	Details  map[string]any `json:"details,omitempty"` // such as the names of result files
}

// BatchState is how far a job is. A job that is done can have failed requests.
type BatchState string

const (
	BatchRunning   BatchState = "running"
	BatchCanceling BatchState = "canceling"
	BatchDone      BatchState = "done"
)

// BatchResult is the answer to one prompt of a batch.
type BatchResult struct {
	Index    int // position of the prompt
	Response *Response
	Err      error // set if this prompt failed, was cancelled or has expired
}

// BatchPolicy says how [Batched] collects requests.
type BatchPolicy struct {
	// Size submits a batch as soon as it has that many requests. Default 1000.
	Size int
	// Window submits a batch when its first request has waited that long.
	// Default one second.
	Window time.Duration
	// Poll is the time between checks whether a batch is done. Default 30 s.
	Poll time.Duration
}

// Batched returns a model that gathers concurrent requests and sends them as
// batches. A request then takes minutes or hours, so run many agents at the
// same time. If the caller of a request gives up, its batch goes on for the
// others and is cancelled when nobody is left. It fails if m has no batch API.
func Batched(m Model, policy BatchPolicy) (Model, error) {
	b, ok := As[Batcher](m)
	if !ok {
		return nil, Unsupportedf("batches with %s", m.Info().ID())
	}
	if policy.Size <= 0 {
		policy.Size = 1000
	}
	if policy.Window <= 0 {
		policy.Window = time.Second
	}
	if policy.Poll <= 0 {
		policy.Poll = 30 * time.Second
	}
	return &batched{Model: m, api: b, policy: policy}, nil
}

type batched struct {
	Model
	api    Batcher
	policy BatchPolicy

	mu      sync.Mutex
	current *collection
}

func (b *batched) Unwrap() Model { return b.Model }

// collection is a batch that still accepts requests or is being processed.
type collection struct {
	prompts []*Prompt
	replies []chan BatchResult
	waiting int
	full    chan struct{} // closed when Size is reached
	ctx     context.Context
	cancel  context.CancelFunc
}

func (b *batched) Generate(ctx context.Context, p *Prompt) (*Response, error) {
	reply := make(chan BatchResult, 1)
	b.mu.Lock()
	c := b.current
	if c == nil {
		c = &collection{full: make(chan struct{})}
		// The batch outlives the request that happens to start it.
		c.ctx, c.cancel = context.WithCancel(context.WithoutCancel(ctx))
		b.current = c
		go b.process(c)
	}
	c.prompts = append(c.prompts, p)
	c.replies = append(c.replies, reply)
	c.waiting++
	if len(c.prompts) == b.policy.Size {
		b.current = nil
		close(c.full)
	}
	b.mu.Unlock()

	select {
	case r := <-reply:
		return r.Response, r.Err
	case <-ctx.Done():
		b.mu.Lock()
		if c.waiting--; c.waiting == 0 {
			if b.current == c {
				b.current = nil
			}
			c.cancel()
		}
		b.mu.Unlock()
		return nil, context.Cause(ctx)
	}
}

func (b *batched) process(c *collection) {
	defer c.cancel()
	timer := time.NewTimer(b.policy.Window)
	defer timer.Stop()
	select {
	case <-c.full:
	case <-timer.C:
	case <-c.ctx.Done():
	}
	b.mu.Lock()
	if b.current == c {
		b.current = nil
	}
	b.mu.Unlock() // nothing is added from here on
	answered := make([]bool, len(c.prompts))
	err := b.run(c, answered)
	if err == nil {
		err = errors.New("the batch ended without an answer to this request")
	}
	for i, reply := range c.replies {
		if !answered[i] {
			reply <- BatchResult{Index: i, Err: err}
		}
	}
}

func (b *batched) run(c *collection, answered []bool) error {
	if err := c.ctx.Err(); err != nil {
		return err
	}
	job, err := b.api.SubmitBatch(c.ctx, c.prompts)
	if err != nil {
		return err
	}
	for failures := 0; job.State != BatchDone; {
		select {
		case <-c.ctx.Done():
			ctx, cancel := context.WithTimeout(context.WithoutCancel(c.ctx), 30*time.Second)
			defer cancel()
			return errors.Join(c.ctx.Err(), b.api.CancelBatch(ctx, job.ID))
		case <-time.After(b.policy.Poll):
		}
		next, err := b.api.Batch(c.ctx, job.ID)
		if err != nil {
			if failures++; !IsTransient(err) || failures > 10 {
				return fmt.Errorf("checking on batch %s: %w", job.ID, err)
			}
			continue
		}
		job, failures = next, 0
	}
	for r, err := range b.api.BatchResults(c.ctx, job) {
		if err != nil {
			return fmt.Errorf("reading the results of batch %s: %w", job.ID, err)
		}
		if r.Index >= 0 && r.Index < len(answered) && !answered[r.Index] {
			answered[r.Index] = true
			c.replies[r.Index] <- r
		}
	}
	return nil
}

func (b *batched) Stream(ctx context.Context, p *Prompt) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		r, err := b.Generate(ctx, p)
		if err != nil {
			yield(nil, err)
			return
		}
		Replay(r)(yield)
	}
}
