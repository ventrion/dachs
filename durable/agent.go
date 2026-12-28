package durable

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Agent makes the runs of an agent durable when they are part of a workflow.
// Elsewhere it has no effect, so it can always be among the agent's options.
//
//	support := agent.Must(agent.New[string](model, agent.Tools(refund), durable.Agent()))
//
// Each request to the model and each tool call is a step. Agents called by
// tools need the option as well, or else are repeated from their beginning
// when they are interrupted. Tools that change what is held in memory, such as
// a variable the application shares with them, do so only the first time;
// mark them with [Volatile] if they must run again after a restart.
//
// Runs that happen at the same time in a workflow need different names or a
// [Scope] of their own. A tool cannot leave work in the background with
// agent.Run.Go, unless it is [Volatile]. Content given to a run from outside of the workflow,
// with agent.Run.Steer for example, is lost when the workflow is repeated; send
// it to the workflow with [Engine.Send] instead.
func Agent() agent.Option {
	return func(s *agent.Setup) error {
		outer := scopeOf(s.Context())
		if outer == nil {
			return nil
		}
		install := func(s *agent.Setup) error {
			r := &run{}
			name := "agent"
			if n := s.Name(); n != "" {
				name += " " + n
			}
			r.scope = &scope{backend: outer.backend, workflow: outer.workflow, prefix: outer.next(name) + "/"}
			return s.Apply(
				agent.WithRuntime(&runtime{ctx: s.Context(), scope: r.scope}),
				agent.Use(agent.Hooks{Run: r.around, Request: r.request, Tool: r.tool}),
			)
		}
		s.Last(func(s *agent.Setup) error {
			s.Last(install) // behind those of others, so closest to the model and the tools
			return nil
		})
		return nil
	}
}

const volatileMeta = "durable.volatile"

// Volatile marks tools that are not to be skipped when a workflow is repeated.
// They can use [Step] for the parts of their work that are.
func Volatile(s tool.Set) tool.Set {
	return tool.Map(s, func(_ context.Context, t *tool.Tool) (bool, error) {
		t.Meta = maps.Clone(t.Meta)
		if t.Meta == nil {
			t.Meta = map[string]any{}
		}
		t.Meta[volatileMeta] = true
		return true, nil
	})
}

// runtime makes the IDs of a run repeatable.
type runtime struct {
	ctx   context.Context
	scope *scope
	ids   atomic.Int64
}

func (r *runtime) Now() time.Time { return r.scope.backend.Now(r.ctx) }
func (r *runtime) NewID() string {
	return derive(r.scope.workflow, r.scope.prefix, "id", strconv.FormatInt(r.ids.Add(1), 10))
}
func (r *runtime) Go(ctx context.Context, fn func()) { r.scope.backend.Go(ctx, fn) }
func (r *runtime) Background(ctx context.Context) error {
	if ctx.Value(callKey{}) == r.scope {
		return fmt.Errorf("durable: work that a tool leaves in the background with agent.Run.Go would be lost when the workflow is repeated: %w; wrap the tool in durable.Volatile", errors.ErrUnsupported)
	}
	return nil
}
func (r *runtime) Wait(ctx context.Context, wake <-chan struct{}, ready func() bool) error {
	return r.scope.backend.Wait(ctx, wake, ready)
}
func (r *runtime) Deliver(ctx context.Context, key string, queued func() []agent.QueuedMessage) (list []agent.QueuedMessage, err error) {
	data, err := r.scope.backend.Do(ctx, r.scope.next(key), func(context.Context) (jsontext.Value, error) {
		return jsonx.Marshal(queued())
	})
	if err != nil {
		return nil, err
	}
	return list, jsonx.Unmarshal(data, &list)
}

type run struct{ scope *scope }

// callKey marks the context of a tool whose result is stored, with the scope of
// the run that has called it.
type callKey struct{}

func (r *run) around(ctx context.Context, next func(context.Context) error) error {
	return next(context.WithValue(ctx, scopeKey{}, r.scope))
}

func (r *run) request(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
	var live *llm.Response
	key := r.scope.next("request")
	data, err := r.scope.backend.Do(ctx, key, func(ctx context.Context) (jsontext.Value, error) {
		resp, err := next(r.scope.inside(ctx, key), p)
		if err != nil {
			return nil, err
		}
		live = resp
		return jsonx.Marshal(resp)
	})
	if err != nil || live != nil {
		return live, err
	}
	resp := &llm.Response{}
	if err := jsonx.Unmarshal(data, resp); err != nil {
		return nil, err
	}
	run := agent.RunFrom(ctx)
	run.Emit(&agent.RequestStarted{Step: run.Step(), Prompt: p})
	for ev := range llm.Replay(resp) {
		if _, last := ev.(*llm.Finished); !last {
			run.Emit(ev)
		}
	}
	run.Flush()
	return resp, run.Spend(resp.Usage)
}

// outcome is what a tool call has led to.
type outcome struct {
	Text    string         `json:"text,omitzero"`
	Files   []*llm.File    `json:"files,omitempty"`
	Meta    map[string]any `json:"meta,omitempty"`
	Failed  bool           `json:"failed,omitzero"`
	Retry   string         `json:"retry,omitzero"`   // the message of an llm.RetryError
	Failure string         `json:"failure,omitzero"` // the message of an llm.FailureError
	Denied  bool           `json:"denied,omitzero"`
	Effects agent.Effects  `json:"effects,omitzero"`
}

func (r *run) tool(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	if c.Tool.Meta[volatileMeta] == true {
		return next(ctx, c)
	}
	s := scopeOf(ctx)
	// Calls may happen in parallel, so their order cannot be part of the key.
	name := "tool " + c.Tool.Name + " "
	if s == r.scope { // called by the model, whose response is stored
		name += c.ID
	} else {
		name += derive(string(c.Args))[:13]
	}
	key := s.next(name)
	run := agent.RunFrom(ctx)
	var live any
	var liveErr error
	done := false
	data, err := s.backend.Do(ctx, key, func(ctx context.Context) (jsontext.Value, error) {
		live, liveErr = next(context.WithValue(s.inside(ctx, key), callKey{}, r.scope), c)
		var o outcome
		retry, isRetry := errors.AsType[*llm.RetryError](liveErr)
		failure, isFailure := errors.AsType[*llm.FailureError](liveErr)
		switch {
		case isRetry:
			o.Retry = retry.Error()
		case isFailure:
			o.Failure, o.Denied = failure.Message, failure.Denied
		case liveErr != nil:
			return nil, liveErr
		default:
			res, text, err := tool.Render(live)
			if err != nil {
				return nil, err
			}
			o = outcome{Text: text, Files: res.Files, Meta: res.Meta, Failed: res.Failed}
		}
		done = true
		o.Effects = run.Effects()
		return jsonx.Marshal(o)
	})
	if err != nil {
		return nil, err
	}
	if done {
		return live, liveErr
	}
	var o outcome
	if err := jsonx.Unmarshal(data, &o); err != nil {
		return nil, err
	}
	if err := run.Apply(ctx, o.Effects); err != nil {
		return nil, err
	}
	switch {
	case o.Retry != "":
		return nil, llm.Retryf("%s", o.Retry)
	case o.Failure != "":
		return nil, &llm.FailureError{Message: o.Failure, Denied: o.Denied}
	}
	return &tool.Result{Value: o.Text, Files: o.Files, Meta: o.Meta, Failed: o.Failed}, nil
}
