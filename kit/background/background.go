// Package background lets an agent go on working while a slow tool is running.
//
//	a, err := agent.New[string](model,
//		agent.Tools(render, crawl, search),
//		background.Tools(background.Config{
//			Always: []string{"render"},
//			Choice: []string{"crawl"},
//			After:  time.Minute,
//		}),
//	)
//
// The model is told at once that the work has started, and gets the result as a
// message when it is there. The run does not end before that. Everything that
// is checked before a call, such as whether it needs approval, is checked while
// the model waits; everything that is done with results, such as shortening
// them, is done with the later one.
package background

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/tool"
)

// Config configures [Tools].
type Config struct {
	// Always has the tools that run in the background.
	Always []string `json:"always,omitempty" description:"Tools that run in the background"`
	// Choice has tools for which the model decides each time.
	Choice []string `json:"choice,omitempty" description:"Tools for which the model decides each time"`
	// After moves calls of any tool to the background when they have taken that
	// long. Zero means never.
	After time.Duration `json:"after,omitzero" description:"Moves calls of any tool to the background when they have taken that long"`
	// Calls lets the application see calls while they are running, and move them
	// to the background or cancel them.
	Calls *Calls `json:"-"`
}

// Finished is the event for a call that has ended in the background. The event
// [agent.ToolFinished] came when it was moved there.
type Finished struct {
	Result   *llm.ToolResultPart
	Duration time.Duration
}

// EventKind implements [agent.Event].
func (*Finished) EventKind() string { return "background_finished" }

const choiceArg = "run_in_background"

// Tools lets tools run in the background.
//
// Calls run as usual if they must not overlap with others (see tool.Exclusive),
// if they are made by another tool, or if the run is part of a workflow, where
// they could not be repeated.
func Tools(c Config) agent.Option {
	return func(s *agent.Setup) error {
		for _, name := range c.Always {
			if slices.Contains(c.Choice, name) {
				return fmt.Errorf("background: %s cannot both always run in the background and leave the choice", name)
			}
		}
		b := &option{Config: c, chosen: map[string]bool{}, refused: map[string]bool{}}
		if text := b.guide(); text != "" {
			if err := s.Apply(agent.Instructions(text)); err != nil {
				return err
			}
		}
		if err := s.Apply(agent.Use(agent.Hooks{Tools: b.offer, Args: b.args})); err != nil {
			return err
		}
		s.Last(func(s *agent.Setup) error {
			s.Surround(agent.Hooks{Tool: b.outer})
			return s.Apply(agent.Use(agent.Hooks{Tool: b.inner}))
		})
		return nil
	}
}

// Register adds the ability background_tools to a registry, for agents that are
// described by a spec. calls shows the application what is running, and can be
// nil.
func Register(r *spec.Registry, calls *Calls) {
	r.Add("background_tools", "Lets the agent go on while slow tools are running.", func(_ context.Context, c struct {
		Config
		After spec.Duration `json:"after,omitzero" description:"Moves calls of any tool to the background when they have taken that long"`
	}) (agent.Option, error) {
		c.Config.After, c.Config.Calls = time.Duration(c.After), calls
		return Tools(c.Config), nil
	})
}

type option struct {
	Config
	mu      sync.Mutex
	chosen  map[string]bool // calls the model wants in the background
	refused map[string]bool // tools that turned out to need a decision
}

func (b *option) guide() string {
	var t strings.Builder
	if len(b.Always) > 0 {
		t.WriteString("These tools run in the background: " + strings.Join(b.Always, ", ") + ". ")
	}
	if len(b.Choice) > 0 {
		t.WriteString("These tools run in the background if you set " + choiceArg + ": " + strings.Join(b.Choice, ", ") + ". ")
	}
	if b.After > 0 {
		t.WriteString("Other calls that take long are moved to the background. ")
	}
	if t.Len() == 0 {
		return ""
	}
	return t.String() + "The result of such a call arrives later as a message. Do not repeat the call, and do not make up its result. Do something else in the meantime, or end your turn if there is nothing else to do; you are called again when the result is there."
}

// offer adds the argument with which the model chooses.
func (b *option) offer(_ context.Context, tools []tool.Tool) ([]tool.Tool, error) {
	tools = slices.Clone(tools)
	for i, t := range tools {
		if !slices.Contains(b.Choice, t.Name) || t.Exclusive || t.External {
			continue
		}
		p := &jsonschema.Schema{Types: []string{"object"}}
		if t.Parameters != nil {
			p = t.Parameters.Clone()
		}
		if p.Property(choiceArg) != nil {
			return nil, fmt.Errorf("background: %s has an argument %s of its own", t.Name, choiceArg)
		}
		p.Properties = append(p.Properties, jsonschema.Property{Name: choiceArg, Schema: &jsonschema.Schema{Types: []string{"boolean"}, Description: "Go on without waiting for the result; it arrives later as a message"}})
		tools[i].Parameters = p
	}
	return tools, nil
}

// args takes the argument out again, since the tool does not know it.
func (b *option) args(_ context.Context, c *agent.ToolCall) error {
	if !slices.Contains(b.Choice, c.Tool.Name) {
		return nil
	}
	var args map[string]jsontext.Value
	if jsonx.Unmarshal(c.Args, &args) != nil || args[choiceArg] == nil {
		return nil // the validation says what is wrong
	}
	var chosen bool
	if jsonx.Unmarshal(args[choiceArg], &chosen) != nil {
		return llm.Retryf("%s must be true or false.", choiceArg)
	}
	delete(args, choiceArg)
	c.Args = jsonx.MustMarshal(args)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.chosen[c.ID] = chosen
	return nil
}

func (b *option) wanted(c *agent.ToolCall) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return !b.refused[c.Tool.Name] && (slices.Contains(b.Always, c.Tool.Name) || b.chosen[c.ID])
}

type callKey struct{}

// inner is the hook closest to the tool. When it is reached, nothing stands in
// the way of the call any more.
func (b *option) inner(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	if r, ok := ctx.Value(callKey{}).(*running); ok && r.Call.ID == c.ID {
		r.enter(b.wanted(c))
		if b.Calls != nil {
			b.Calls.add(r)
		}
	}
	return next(ctx, c)
}

// outer surrounds all other hooks. It runs them in the background and waits for
// the result, or until it is clear that the call takes its time.
func (b *option) outer(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	run := agent.RunFrom(ctx)
	if c.Tool.Exclusive || durable.In(ctx) || !c.ByModel || !b.wanted(c) && b.After <= 0 && b.Calls == nil {
		return next(ctx, c)
	}
	r := &running{wake: make(chan struct{}, 1), Call: Call{
		ID: c.ID, Tool: c.Tool.Name, Args: string(c.Args), RunID: run.ID(), ConversationID: run.ConversationID(), Started: run.Runtime().Now(),
	}}
	err := run.Go(context.WithValue(ctx, callKey{}, r), func(ctx context.Context) error {
		ctx, cancel := context.WithCancelCause(ctx)
		defer cancel(nil)
		r.begin(cancel)
		returned := false
		defer func() {
			if !returned { // it has panicked, which ends the run
				b.forget(r)
				r.finish(nil, errors.New("the tool has panicked"))
			}
		}()
		v, err := next(ctx, c)
		returned = true
		b.forget(r)
		if err != nil && context.Cause(ctx) == errCancelled {
			err = llm.Failf("The call was cancelled by the user.")
		}
		if !r.finish(v, err) {
			return nil // the call returns it
		}
		return b.report(run, r)
	})
	if err != nil {
		return nil, err
	}
	if b.After > 0 {
		defer time.AfterFunc(b.After, func() { r.move() }).Stop()
	}
	if err := run.Runtime().Wait(ctx, r.wake, r.settled); err != nil {
		return nil, err // the run ends, and the call with it
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.background {
		return tool.Result{Value: "Started. The result arrives later as a message.", Meta: map[string]any{"background": true}}, nil
	}
	return r.value, r.err
}

func (b *option) forget(r *running) {
	if b.Calls != nil {
		b.Calls.remove(r)
	}
}

// report tells the model about the result.
func (b *option) report(run *agent.Run, r *running) error {
	now := run.Runtime().Now()
	part := &llm.ToolResultPart{Tool: r.Call.Tool, CallID: r.Call.ID, Time: now}
	retry, isRetry := errors.AsType[*llm.RetryError](r.err)
	failure, isFailure := errors.AsType[*llm.FailureError](r.err)
	_, paused := errors.AsType[*agent.Paused](r.err) // an agent behind the tool
	head := "The call has returned:"
	switch {
	case r.err == nil:
		res, text, err := tool.Render(r.value)
		if err != nil {
			return fmt.Errorf("tool %s: %w", r.Call.Tool, err)
		}
		part.Text, part.Files, part.Meta = cmp.Or(text, "(nothing)"), res.Files, res.Meta
		if res.Failed {
			part.Outcome, head = llm.Failed, "The call has failed:"
		}
	case isRetry:
		part.Outcome, part.Text, head = llm.Retried, retry.Message, "The call has failed. You can correct it and try again:"
	case isFailure:
		part.Outcome, part.Text, head = failure.Outcome(), failure.Message, "The call has failed:"
	case tool.IsSignal(r.err) || paused:
		b.mu.Lock()
		b.refused[r.Call.Tool] = true
		b.mu.Unlock()
		part.Outcome, part.Text, head = llm.Failed, "It needs a decision of the user, for which the call cannot wait in the background. Make it again; it runs in the foreground then.", "The call was not executed."
	default:
		return &agent.ToolError{Tool: r.Call.Tool, CallID: r.Call.ID, Err: r.err}
	}
	run.Emit(&Finished{Result: part, Duration: now.Sub(r.Call.Started)})
	parts := []llm.RequestPart{&llm.ContextPart{Source: "tool", Key: r.Call.Tool + " " + r.Call.ID, Text: head + "\n\n" + part.Text, Time: now}}
	if len(part.Files) > 0 {
		files := &llm.UserPart{Author: "tool " + r.Call.Tool, Time: now, Content: []llm.Content{llm.Text("Files returned by " + r.Call.Tool + ":")}}
		for _, f := range part.Files {
			files.Content = append(files.Content, f)
		}
		parts = append(parts, files)
	}
	_, err := run.Enqueue(parts...)
	return err
}
