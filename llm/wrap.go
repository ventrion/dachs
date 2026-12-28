package llm

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"math/rand/v2"
	"slices"
	"time"
)

// Unfiltered returns [ErrContentFiltered] if a content filter of the provider
// has cut the response short, even if there is a part of an answer. It can be
// the Accept function of a [Fallback].
func Unfiltered(r *Response) error {
	if r.FinishReason == FinishContentFilter {
		return fmt.Errorf("the response is incomplete: %w", ErrContentFiltered)
	}
	return nil
}

// Fallback is a model that asks several models in order until one answers.
//
// It advertises only what all of its models can do, so a prompt prepared for
// the fallback is valid for each of them.
type Fallback struct {
	Models []Model
	// OnError decides whether to go on to the next model after err. By default
	// any provider or network error does; a cancelled context never does.
	OnError func(error) bool
	// Accept, when set, inspects a complete response; an error rejects it and
	// moves on. Streamed responses are not checked, because their events have
	// already been delivered.
	Accept func(*Response) error
}

// NewFallback returns a model that tries the given models in order.
func NewFallback(models ...Model) *Fallback { return &Fallback{Models: models} }

// Info describes the first model, limited to abilities all models share.
func (f *Fallback) Info() Info {
	if len(f.Models) == 0 {
		return Info{Provider: "fallback", Name: "empty"}
	}
	info := f.Models[0].Info()
	p := &info.Profile
	for _, m := range f.Models[1:] {
		q := m.Info().Profile
		p.Tools = p.Tools && q.Tools
		p.ParallelTool = p.ParallelTool && q.ParallelTool
		p.StrictTools = p.StrictTools && q.StrictTools
		p.JSONSchema = p.JSONSchema && q.JSONSchema
		p.JSONObject = p.JSONObject && q.JSONObject
		p.SchemaWithTools = p.SchemaWithTools && q.SchemaWithTools
		p.ImageOutput = p.ImageOutput && q.ImageOutput
		p.RequiredToolChoice = p.RequiredToolChoice && q.RequiredToolChoice
		p.DeferredToolLoading = p.DeferredToolLoading && q.DeferredToolLoading
		p.NativeAlone = p.NativeAlone || q.NativeAlone
		if q.ContextWindow > 0 && (p.ContextWindow == 0 || q.ContextWindow < p.ContextWindow) {
			p.ContextWindow = q.ContextWindow
		}
		if p.DefaultOutput != q.DefaultOutput {
			p.DefaultOutput = OutputAuto
		}
		p.NativeTools = slices.DeleteFunc(slices.Clone(p.NativeTools), func(k string) bool { return !q.Supports(k) })
	}
	return info
}

func (f *Fallback) next(ctx context.Context, err error) bool {
	if ctx.Err() != nil {
		return false
	}
	if f.OnError != nil {
		return f.OnError(err)
	}
	if _, ok := errors.AsType[*APIError](err); ok {
		return true
	}
	return IsTransient(err)
}

func (f *Fallback) failed(errs []error) error {
	if len(errs) == 1 {
		return errs[0]
	}
	return fmt.Errorf("all %d fallback models failed: %w", len(errs), errors.Join(errs...))
}

// Generate implements [Model].
func (f *Fallback) Generate(ctx context.Context, p *Prompt) (*Response, error) {
	if len(f.Models) == 0 {
		return nil, errors.New("llm: fallback without models")
	}
	var errs []error
	for _, m := range f.Models {
		r, err := m.Generate(ctx, p)
		if err == nil && f.Accept != nil {
			err = f.Accept(r)
			if err == nil {
				return r, nil
			}
			errs = append(errs, fmt.Errorf("%s: response rejected: %w", m.Info().ID(), err))
			continue
		}
		if err == nil {
			return r, nil
		}
		errs = append(errs, err)
		if !f.next(ctx, err) {
			break
		}
	}
	return nil, f.failed(errs)
}

// Stream implements [Model]. It moves on only while nothing has been yielded.
func (f *Fallback) Stream(ctx context.Context, p *Prompt) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		if len(f.Models) == 0 {
			yield(nil, errors.New("llm: fallback without models"))
			return
		}
		var errs []error
		for _, m := range f.Models {
			started := false
			var failure error
			for ev, err := range m.Stream(ctx, p) {
				if err != nil {
					failure = err
					break
				}
				started = true
				if !yield(ev, nil) {
					return
				}
			}
			if failure == nil {
				return
			}
			if started {
				yield(nil, failure)
				return
			}
			errs = append(errs, failure)
			if !f.next(ctx, failure) {
				break
			}
		}
		yield(nil, f.failed(errs))
	}
}

// RetryPolicy says when and how often to repeat a failed request.
type RetryPolicy struct {
	Attempts int           // in total; zero means 3
	Wait     time.Duration // before the second attempt, doubling after; zero means 500ms
	MaxWait  time.Duration // zero means 30s; a longer wait requested by the provider is an error
	// If decides whether an error is worth another attempt. Nil means [IsTransient].
	If func(error) bool
}

// WithRetry returns a model that repeats failed requests. It waits as long as
// the provider asked for, or else backs off exponentially with jitter.
func WithRetry(m Model, policy RetryPolicy) Model {
	if policy.Attempts == 0 {
		policy.Attempts = 3
	}
	if policy.Wait == 0 {
		policy.Wait = 500 * time.Millisecond
	}
	if policy.MaxWait == 0 {
		policy.MaxWait = 30 * time.Second
	}
	if policy.If == nil {
		policy.If = IsTransient
	}
	return &retrying{m, policy}
}

type retrying struct {
	Model
	policy RetryPolicy
}

func (r *retrying) Unwrap() Model { return r.Model }

// wait blocks before the attempt after the given one. It returns false if there should be none.
func (r *retrying) wait(ctx context.Context, attempt int, err error) bool {
	if attempt >= r.policy.Attempts || ctx.Err() != nil || !r.policy.If(err) {
		return false
	}
	d := r.policy.Wait
	for range attempt - 1 {
		if d >= r.policy.MaxWait {
			break
		}
		d *= 2
	}
	d = min(d, r.policy.MaxWait)
	d = d/2 + rand.N(d/2+1)
	if e, ok := errors.AsType[*APIError](err); ok && e.RetryAfter > 0 {
		if e.RetryAfter > r.policy.MaxWait {
			return false
		}
		d = e.RetryAfter
	}
	t := time.NewTimer(min(d, r.policy.MaxWait))
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}

func (r *retrying) Generate(ctx context.Context, p *Prompt) (*Response, error) {
	for attempt := 1; ; attempt++ {
		resp, err := r.Model.Generate(ctx, p)
		if err == nil || !r.wait(ctx, attempt, err) {
			return resp, err
		}
	}
}

func (r *retrying) Stream(ctx context.Context, p *Prompt) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		for attempt := 1; ; attempt++ {
			started := false
			var failure error
			for ev, err := range r.Model.Stream(ctx, p) {
				if err != nil {
					failure = err
					break
				}
				started = true
				if !yield(ev, nil) {
					return
				}
			}
			if failure == nil {
				return
			}
			if started || !r.wait(ctx, attempt, failure) {
				yield(nil, failure)
				return
			}
		}
	}
}

// Limit returns a model that runs at most n requests at a time. Share one
// limited model between agents to share the limit.
func Limit(m Model, n int) Model { return &limited{m, make(chan struct{}, n)} }

type limited struct {
	Model
	slots chan struct{}
}

func (l *limited) Unwrap() Model { return l.Model }

func (l *limited) acquire(ctx context.Context) error {
	select {
	case l.slots <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (l *limited) Generate(ctx context.Context, p *Prompt) (*Response, error) {
	if err := l.acquire(ctx); err != nil {
		return nil, err
	}
	defer func() { <-l.slots }()
	return l.Model.Generate(ctx, p)
}

func (l *limited) Stream(ctx context.Context, p *Prompt) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		if err := l.acquire(ctx); err != nil {
			yield(nil, err)
			return
		}
		defer func() { <-l.slots }()
		l.Model.Stream(ctx, p)(yield)
	}
}

// WithSettings returns a model with default settings. Settings of a prompt
// take precedence over them.
func WithSettings(m Model, s Settings) Model {
	return &configured{m, func(p *Prompt) { p.Settings = s.Merge(p.Settings) }}
}

// WithInstructions returns a model that is given additional instructions, such
// as a sentence against something this model tends to do. Where models take
// turns, as in a [Fallback], each gets its own.
func WithInstructions(m Model, text string) Model {
	return &configured{m, func(p *Prompt) {
		// Before those that change, to keep the prompt cache useful.
		i := slices.IndexFunc(p.Instructions, func(i Instruction) bool { return i.Dynamic })
		if i < 0 {
			i = len(p.Instructions)
		}
		p.Instructions = slices.Insert(slices.Clone(p.Instructions), i, Instruction{Text: text})
	}}
}

type configured struct {
	Model
	configure func(p *Prompt) // may replace fields, but not change what they refer to
}

func (c *configured) Unwrap() Model { return c.Model }

func (c *configured) with(p *Prompt) *Prompt {
	q := *p
	c.configure(&q)
	return &q
}

func (c *configured) Generate(ctx context.Context, p *Prompt) (*Response, error) {
	return c.Model.Generate(ctx, c.with(p))
}

func (c *configured) Stream(ctx context.Context, p *Prompt) iter.Seq2[StreamEvent, error] {
	return c.Model.Stream(ctx, c.with(p))
}

// as provides optional abilities of the model such that they are configured too.
func (c *configured) as(target any) (ok bool) {
	switch target := target.(type) {
	case *TokenCounter:
		var m TokenCounter
		if m, ok = As[TokenCounter](c.Model); ok {
			*target = &configuredCounter{m, c}
		}
	case *Compactor:
		var m Compactor
		if m, ok = As[Compactor](c.Model); ok {
			*target = &configuredCompactor{m, c}
		}
	case *Batcher:
		var m Batcher
		if m, ok = As[Batcher](c.Model); ok {
			*target = &configuredBatcher{m, c}
		}
	}
	return ok
}

type configuredCounter struct {
	TokenCounter
	c *configured
}

func (m *configuredCounter) CountTokens(ctx context.Context, p *Prompt) (int, error) {
	return m.TokenCounter.CountTokens(ctx, m.c.with(p))
}

type configuredCompactor struct {
	Compactor
	c *configured
}

func (m *configuredCompactor) Compact(ctx context.Context, p *Prompt) (*Response, error) {
	return m.Compactor.Compact(ctx, m.c.with(p))
}

type configuredBatcher struct {
	Batcher
	c *configured
}

func (m *configuredBatcher) SubmitBatch(ctx context.Context, prompts []*Prompt) (*Batch, error) {
	with := make([]*Prompt, len(prompts))
	for i, p := range prompts {
		with[i] = m.c.with(p)
	}
	return m.Batcher.SubmitBatch(ctx, with)
}
