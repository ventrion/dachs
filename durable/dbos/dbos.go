// Package dbos runs durable functions and agents of Dachs in workflows of DBOS
// Transact, which keeps them in PostgreSQL or SQLite.
//
//	support := agent.Must(agent.New[string](model, agent.Name("support"), agent.Tools(refund), durable.Agent()))
//
//	func handle(ctx sdk.Context, ticket string) (string, error) {
//		return dbos.Run(ctx, func(ctx context.Context) (string, error) {
//			r, err := support.Run(ctx, ticket)
//			if p, ok := errors.AsType[*agent.Paused](err); ok {
//				decisions, err := dbos.Receive[agent.Decisions](ctx, "decisions") // sent with sdk.Send
//				…
//				r, err = support.Run(ctx, "", agent.Resume(p.Conversation, decisions))
//			}
//			…
//		})
//	}
//
//	sdk.RegisterWorkflow(app, handle)
//	…
//	sdk.RunWorkflow(app, handle, ticket, sdk.WithWorkflowID("ticket-17"))
//
// Inside of [Run], each durable.Step, each model request and each tool call of
// an agent is a step of the workflow. Outside of it, and before and after it, a
// workflow can use DBOS as usual.
//
// DBOS identifies steps by their order, which is not the same each time when
// some of them run in parallel. Run therefore first reads what has been
// recorded and answers steps by name, and only then continues to record.
//
// Some things are different from durable.Engine:
//
//   - The functions of DBOS must not be used inside of Run, except through
//     [Receive]. durable.Sleep works.
//   - DBOS has no steps inside of steps. A tool is one step, including the
//     agents it calls. Wrap the tool in durable.Volatile to make their requests
//     and calls steps instead. An agent that is called by a tool and waits for
//     approvals needs that.
//   - A step that failed is not tried again, unless it was interrupted. Use
//     llm.WithRetry for models, or durable.Retry.
package dbos

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	sdk "github.com/dbos-inc/dbos-transact-golang/dbos"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
)

// Names of steps that are not steps of the function. Between them and those,
// names are unique in a call of Run.
const (
	receiving   = "dachs: receiving " // followed by the name of the step that receives
	interrupted = "dachs: interrupted"
	finished    = "dachs: finished"
)

// forever is how long to wait for a message. DBOS wants a limit.
const forever = 100 * 365 * 24 * time.Hour

// Run calls fn as a part of a workflow. It can be used several times in a
// workflow, one after the other.
func Run[T any](ctx sdk.Context, fn func(ctx context.Context) (T, error)) (T, error) {
	var none T
	id, err := sdk.GetWorkflowID(ctx)
	if err != nil {
		return none, err
	}
	last, err := sdk.GetStepID(ctx)
	if err != nil {
		return none, err
	}
	b := &backend{ctx: ctx, done: map[string]entry{}}
	if err := b.load(id, last+1); err != nil {
		return none, err
	}
	run := context.WithValue(ctx, backendKey{}, b)
	out, err := fn(durable.With(run, b, fmt.Sprintf("%s/%d", id, last+1)))
	b.mu.Lock()
	defer b.mu.Unlock()
	if _, end := sdk.RunAsStep(ctx, nothing, sdk.WithStepName(finished)); err == nil && end != nil {
		return none, end
	}
	return out, err
}

func nothing(context.Context) (string, error) { return "", nil }

// Receive waits for a message sent to the workflow with the given topic, and
// decodes it from JSON. The workflow starts no other steps while it waits. The
// serializer of DBOS has to be one that writes JSON, as by default.
func Receive[T any](ctx context.Context, topic string) (T, error) {
	var none T
	if b, _ := ctx.Value(backendKey{}).(*backend); b == nil {
		return none, errors.New("dbos: Receive needs a context from Run")
	}
	return durable.Step(context.WithValue(ctx, topicKey{}, topic), "receive "+topic, func(context.Context) (T, error) {
		return none, errors.New("dbos: Receive cannot be used inside of a step")
	})
}

type (
	backendKey struct{}
	topicKey   struct{} // in the context of a step that receives a message
	insideKey  struct{} // in the context of all other steps
)

// entry is a finished step.
type entry struct {
	Value jsontext.Value    `json:"value,omitzero"`
	Error jsontext.Value    `json:"error,omitzero"` // made by durable.EncodeError
	Limit *agent.LimitError `json:"limit,omitempty"`
	// Cancelled means that the context of the step had ended before the step did.
	Cancelled bool `json:"cancelled,omitzero"`
}

func (e entry) result() (jsontext.Value, error) {
	switch {
	case e.Limit != nil:
		return nil, e.Limit
	case e.Error != nil:
		return nil, durable.DecodeError(e.Error)
	}
	return e.Value, nil
}

type backend struct {
	ctx  sdk.Context
	mu   sync.Mutex // held while DBOS numbers a step
	done map[string]entry
	over bool // everything has been recorded
}

// load has DBOS replay the steps from the given number on, up to the end of
// this call of Run or to where the workflow was interrupted.
func (b *backend) load(id string, first int) error {
	outside := sdk.From(b.ctx, context.Background()) // or else DBOS makes this a step
	steps, err := sdk.GetWorkflowSteps(outside, id, sdk.WithStepsLoadOutput(false))
	if err != nil {
		return fmt.Errorf("dbos: reading the steps of %s: %w", id, err)
	}
	names, end := map[int]string{}, first
	for _, s := range steps {
		names[s.StepID] = s.StepName
		end = max(end, s.StepID+1)
	}
	for i := first; i < end; {
		name, ok := names[i]
		switch key, receives := strings.CutPrefix(name, receiving); {
		case name == finished:
			b.over = true
			return nil
		case !ok:
			// Another step was running at the same time when the workflow was interrupted.
			_, err = sdk.RunAsStep(b.ctx, nothing, sdk.WithStepName(interrupted))
		case receives:
			b.done[key], err = b.receive(b.ctx, key, "")
		default:
			var data string
			if data, err = sdk.RunAsStep(b.ctx, nothing, sdk.WithStepName(name)); err != nil || name == interrupted {
				break
			}
			var e entry
			if err = jsonx.Unmarshal([]byte(data), &e); err == nil {
				b.done[name] = e
			}
		}
		if err != nil {
			return fmt.Errorf("dbos: replaying step %d (%s) of %s: %w", i, name, id, err)
		}
		if i, err = sdk.GetStepID(b.ctx); err != nil {
			return err
		}
		i++
	}
	return nil
}

// receive takes three numbers, and the same when it is repeated: one says which
// step receives, the others are from DBOS.
func (b *backend) receive(ctx sdk.Context, key, topic string) (entry, error) {
	topic, err := sdk.RunAsStep(ctx, func(context.Context) (string, error) { return topic, nil }, sdk.WithStepName(receiving+key))
	if err != nil {
		return entry{}, err
	}
	message, err := sdk.Recv[jsontext.Value](ctx, topic, forever)
	return entry{Value: message}, err
}

// Do implements durable.Backend.
func (b *backend) Do(ctx context.Context, key string, fn func(context.Context) (jsontext.Value, error)) (jsontext.Value, error) {
	if ctx.Value(insideKey{}) != nil {
		return fn(ctx)
	}
	b.mu.Lock()
	// A step that was cancelled is done again, and cancelled again by what did it
	// the last time. If nothing more can be recorded it is enough to wait for that.
	if e, ok := b.done[key]; ok && (b.over || !e.Cancelled) {
		b.mu.Unlock()
		if e.Cancelled {
			<-ctx.Done()
			return nil, context.Cause(ctx)
		}
		return e.result()
	}
	if err := ctx.Err(); err != nil {
		b.mu.Unlock()
		return nil, context.Cause(ctx)
	}
	if topic, ok := ctx.Value(topicKey{}).(string); ok {
		defer b.mu.Unlock()
		e, err := b.receive(sdk.From(b.ctx, ctx), key, topic)
		return e.Value, err
	}
	var value jsontext.Value
	var failure error
	result, err := sdk.Go(sdk.From(b.ctx, ctx), func(ctx context.Context) (string, error) {
		value, failure = fn(context.WithValue(ctx, insideKey{}, true))
		if p, ok := errors.AsType[*agent.Paused](failure); ok {
			failure = fmt.Errorf("dbos: an agent called by a tool waits for a decision; wrap the tool in durable.Volatile, so that the agent becomes a part of the workflow (%v)", p)
		}
		e := entry{Value: value}
		if failure != nil {
			e = entry{Error: durable.EncodeError(failure), Cancelled: ctx.Err() != nil}
			e.Limit, _ = errors.AsType[*agent.LimitError](failure)
		}
		data, err := jsonx.Marshal(e)
		return string(data), err
	}, sdk.WithStepName(key))
	b.mu.Unlock()
	if err != nil {
		return nil, err
	}
	if r := <-result; r.Err != nil {
		return nil, r.Err
	}
	return value, failure
}

// Now implements durable.Backend.
func (b *backend) Now(context.Context) time.Time { return time.Now() }

// Go implements durable.Backend.
func (b *backend) Go(_ context.Context, fn func()) { go fn() }

// Wait implements durable.Backend.
func (b *backend) Wait(ctx context.Context, wake <-chan struct{}, ready func() bool) error {
	for !ready() {
		select {
		case <-wake:
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
	return nil
}
