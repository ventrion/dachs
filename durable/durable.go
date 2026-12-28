// Package durable runs functions that survive crashes, deployments and long waits.
//
// A workflow is an ordinary function. What it does to the outside world it does
// in steps, whose results are written to a store. When the process dies, the
// function starts again from the top in another one; finished steps then
// return what they returned before, without doing it again, until the function
// gets to where it was.
//
//	engine := &durable.Engine{Store: store}
//
//	onboard := engine.Workflow("onboard", func(ctx context.Context, email string) (string, error) {
//		user, err := durable.Step(ctx, "create user", func(ctx context.Context) (User, error) { … })
//		…
//		if err := durable.Sleep(ctx, 24*time.Hour); err != nil { … }
//		result, err := welcome.Run(ctx, "Greet "+user.Name)  // an agent
//		…
//	})
//
//	go engine.Recover(ctx) // at the start of the program: continue what was interrupted
//	text, err := onboard.Run(ctx, "onboard-"+email, email)
//
// An agent with the option [Agent] is durable when it runs in a workflow: each
// request to the model and each tool call is a step.
//
// Between steps, a workflow must do the same thing each time it is run. So
// take the time from [Now], put everything random or external into a step, and
// give steps that run in parallel different names. A step that was interrupted
// is run again, so it should tolerate that, for example by using [Key] as
// idempotency key.
//
// The package comes with an engine that needs nothing but a store. Agents can
// also be run on other engines; see [Backend].
package durable

import (
	"context"
	"crypto/sha256"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"time"
	"uuid"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Backend is a durable execution engine, as far as steps and agents need it.
// The [Engine] of this package is one; others are connected by implementing it
// and passing it to [With].
type Backend interface {
	// Do returns the stored result of the step with the given key, or calls fn
	// and stores what it returns. Keys are unique within a workflow. If fn fails
	// and the workflow goes on nevertheless, that is part of its history too;
	// [EncodeError] helps to store it. Do can be called concurrently and from
	// within fn; an engine that cannot store steps inside of steps just calls fn
	// then.
	Do(ctx context.Context, key string, fn func(ctx context.Context) (jsontext.Value, error)) (result jsontext.Value, err error)
	// Now, Go and Wait are those of agent.Runtime.
	Now(ctx context.Context) time.Time
	Go(ctx context.Context, fn func())
	Wait(ctx context.Context, wake <-chan struct{}, ready func() bool) error
}

// scope names the steps of a stretch of code.
type scope struct {
	backend  Backend
	workflow string
	prefix   string

	mu    sync.Mutex
	times map[string]int
}

type scopeKey struct{}

func scopeOf(ctx context.Context) *scope {
	s, _ := ctx.Value(scopeKey{}).(*scope)
	return s
}

// With returns a context for the code of a workflow with the given ID that
// runs on another engine.
func With(ctx context.Context, b Backend, workflow string) context.Context {
	return context.WithValue(ctx, scopeKey{}, &scope{backend: b, workflow: workflow})
}

// In reports whether ctx belongs to a workflow.
func In(ctx context.Context) bool { return scopeOf(ctx) != nil }

// next returns a key for the next step with the given name.
func (s *scope) next(name string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.times == nil {
		s.times = map[string]int{}
	}
	s.times[name]++
	if n := s.times[name]; n > 1 {
		name += "#" + strconv.Itoa(n)
	}
	return s.prefix + name
}

func (s *scope) inside(ctx context.Context, key string) context.Context {
	return context.WithValue(ctx, scopeKey{}, &scope{backend: s.backend, workflow: s.workflow, prefix: key + "/"})
}

// Scope returns a context in which the names of steps are independent of those
// elsewhere. Use it when goroutines run steps with the same names.
func Scope(ctx context.Context, name string) context.Context {
	s := scopeOf(ctx)
	if s == nil {
		return ctx
	}
	return s.inside(ctx, s.next(name))
}

// Key returns a value that is the same whenever the current step is repeated
// and different for every other step. Pass it to services that accept an
// idempotency key. It is empty outside of a workflow.
func Key(ctx context.Context) string {
	s := scopeOf(ctx)
	if s == nil {
		return ""
	}
	return derive(s.workflow, s.prefix)
}

func derive(parts ...string) string {
	h := sha256.New()
	for _, p := range parts {
		fmt.Fprintf(h, "%d:%s", len(p), p)
	}
	var id uuid.UUID
	copy(id[:], h.Sum(nil))
	id[6], id[8] = id[6]&0x0f|0x80, id[8]&0x3f|0x80 // version 8, for custom schemes
	return id.String()
}

// Step runs fn, unless it has been done before in this workflow; then it
// returns the stored result. The result must survive being encoded as JSON.
//
// If fn fails, the workflow can handle the error like any other, and will get
// to see it again when it is repeated: as an [*Error], unless it is one that
// [EncodeError] knows. An error that ends the workflow is not remembered, so
// that [Engine.Restart] tries the step again.
//
// Steps inside of fn are stored too, which saves work when a long step is
// interrupted.
//
// Outside of a workflow Step just calls fn, so code that uses it can be tested
// and used without one.
func Step[T any](ctx context.Context, name string, fn func(ctx context.Context) (T, error)) (T, error) {
	var out T
	s := scopeOf(ctx)
	if s == nil {
		return fn(ctx)
	}
	key := s.next(name)
	data, err := s.backend.Do(ctx, key, func(ctx context.Context) (jsontext.Value, error) {
		v, err := fn(s.inside(ctx, key))
		if err != nil {
			return nil, err
		}
		data, err := jsonx.Marshal(v)
		if err != nil {
			return nil, fmt.Errorf("durable: encoding the result of %q: %w", key, err)
		}
		return data, nil
	})
	if err != nil {
		return out, err
	}
	if err := jsonx.Unmarshal(data, &out); err != nil {
		return out, fmt.Errorf("durable: decoding the result of %q: %w", key, err)
	}
	return out, nil
}

// Retry returns a function that calls fn up to n times, waiting twice as long
// after each failure, beginning with pause. Use it with [Step].
func Retry[T any](n int, pause time.Duration, fn func(ctx context.Context) (T, error)) func(ctx context.Context) (T, error) {
	return func(ctx context.Context) (out T, err error) {
		for i := range max(n, 1) {
			if i > 0 {
				select {
				case <-time.After(pause << (i - 1)):
				case <-ctx.Done():
					return out, errors.Join(context.Cause(ctx), err)
				}
			}
			if out, err = fn(ctx); err == nil {
				break
			}
		}
		return out, err
	}
}

// Now is a step that returns the current time.
func Now(ctx context.Context) (time.Time, error) {
	return Step(ctx, "now", func(context.Context) (time.Time, error) { return time.Now(), nil })
}

// Sleep waits, also across restarts: a workflow that slept while its process
// was down does not sleep again.
func Sleep(ctx context.Context, d time.Duration) error {
	until, err := Step(ctx, "sleep", func(context.Context) (time.Time, error) { return time.Now().Add(d), nil })
	if err != nil {
		return err
	}
	timer := time.NewTimer(time.Until(until))
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}
