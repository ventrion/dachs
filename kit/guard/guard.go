// Package guard checks what goes into an agent and what comes out of it: what
// the user says, what the model writes, and what tools are given and return.
//
//	a, err := agent.New[string](model,
//		guard.Input(guard.Redact(guard.PersonalData), onTopic), // what the user says
//		guard.Text(guard.Redact(guard.Secrets)),                // what the model writes
//		guard.Results(guard.Warn(guard.Injections)),            // what tools return
//		guard.JudgeCalls(guard.Reviewer{}),                     // a model reads calls before they are made
//	)
//
// A [Check] is a function that gets a text. It can let it pass, change it,
// refuse it, have the model try again, or have a person decide:
//
//	func onTopic(ctx context.Context, text string) (string, error) {
//		if strings.Contains(text, "horoscope") {
//			return "", guard.Refuse("I only answer questions about your order.")
//		}
//		return text, nil
//	}
//
// Checks that look for something consist of a [Detector], such as [Secrets],
// and what to do about it: [Redact], [Warn], [Forbid] or [Retry]. [Judge] makes
// a check from rules that a model applies.
//
// Patterns find what looks like a secret or an attack, and models can be
// talked into something. Neither is a wall: an agent that must not do something
// should not have a tool for it. Package permit decides about tools by rules.
//
// # Workflows
//
// In a durable workflow, checks run again when it is repeated. A check that asks
// a service must do so in a durable.Step. The ones in this package do.
package guard

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"path"
	"slices"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Check looks at a text and returns it, or another one to replace it.
//
// Its error says what else should happen. [Refuse] blocks the text.
// [llm.Retryf] asks the model for another one, where a model has written it or
// caused it. [tool.AskApproval] lets a person decide about the arguments of a
// tool. Any other error ends the run.
//
// Checks can be called concurrently. In the context of a tool,
// [tool.CallFrom] says which call the text belongs to.
type Check func(ctx context.Context, text string) (string, error)

// Refuse returns an error with which a check blocks a text. The reason is told
// to the model, if it is about a tool, and to the caller of the agent
// otherwise. It should not repeat what must not be seen.
func Refuse(reason string) error { return &Refusal{Reason: reason} }

// Refusal is why a run has ended, if a check has refused a text. The text is
// not part of the conversation then. Use errors.AsType to get it from the error
// of a run, or [Reply] to have the agent answer with it.
type Refusal struct {
	Place  Place
	Reason string
}

func (r *Refusal) Error() string {
	if r.Place == "" {
		return "refused: " + r.Reason
	}
	return fmt.Sprintf("%s refused: %s", r.Place, r.Reason)
}

// Place says where a text was checked.
type Place string

const (
	AtInput    Place = "input"     // what the user says
	AtText     Place = "text"      // what the model writes
	AtOutput   Place = "output"    // the final output
	AtArgs     Place = "arguments" // what a tool is given
	AtResult   Place = "result"    // what a tool returns
	AtFile     Place = "file"      // a file that a tool returns
	AtProgress Place = "progress"  // the course of a run
)

// Action is what happens to a text.
type Action string

const (
	// Refusing blocks it.
	Refusing Action = "refuse"
	// Warning puts a warning for the model in front of it.
	Warning Action = "warn"
	// Retrying has the model write another one.
	Retrying Action = "retry"
	// Asking has a person decide.
	Asking Action = "ask"
	// Changing replaces it.
	Changing Action = "change"
)

// Acted is the event that a check has done something about a text.
type Acted struct {
	Place  Place
	Action Action // Refusing, Retrying, Asking or Changing
	Reason string
	// Tool and CallID are set for texts that belong to a tool call.
	Tool, CallID string
}

// EventKind implements [agent.Event].
func (*Acted) EventKind() string { return "guard_acted" }

// All combines checks. Each gets the text that the one before has returned, and
// an error ends it, except that a person is only asked if no other check objects.
// A check that would ask is skipped for calls that were approved.
func All(checks ...Check) Check {
	return func(ctx context.Context, text string) (string, error) {
		var ask error
		for _, c := range checks {
			out, err := c(ctx, text)
			if pause, ok := errors.AsType[*tool.PauseError](err); ok {
				if !tool.CallFrom(ctx).Approved && ask == nil {
					ask = pause
				}
				continue
			}
			if err != nil {
				return "", err
			}
			text = out
		}
		return text, ask
	}
}

// ForTools limits checks to the calls of some tools. Names can be patterns such
// as "web_*", see [path.Match]. It is meant for [Args] and [Results]; elsewhere
// the check does nothing.
func ForTools(names []string, checks ...Check) Check {
	check := All(checks...)
	return func(ctx context.Context, text string) (string, error) {
		if !anyMatch(names, tool.CallFrom(ctx).Tool) {
			return text, nil
		}
		return check(ctx, text)
	}
}

func anyMatch(patterns []string, name string) bool {
	return slices.ContainsFunc(patterns, func(p string) bool {
		ok, err := path.Match(p, name)
		return ok || err != nil && p == name
	})
}

type reviewing struct{}

// option returns an option made of checks. It does nothing for the agents with
// which a check asks a model, which would otherwise be checked themselves if
// the option was given with agent.Override.
func option(name string, checks []Check, apply func(s *agent.Setup, check Check) error) agent.Option {
	return func(s *agent.Setup) error {
		if len(checks) == 0 || slices.ContainsFunc(checks, func(c Check) bool { return c == nil }) {
			return fmt.Errorf("guard.%s needs a check", name)
		}
		if s.Context().Value(reviewing{}) != nil {
			return nil
		}
		return apply(s, All(checks...))
	}
}

// at applies the check to a text, and tells about it if something happens.
func (c Check) at(ctx context.Context, place Place, text string) (string, error) {
	if text == "" {
		return text, nil
	}
	out, err := c(scope(ctx, place, text), text)
	if err == nil && out == text {
		return text, nil
	}
	ev := &Acted{Place: place, Action: Changing}
	if err != nil {
		ev.Reason = err.Error()
	}
	refusal, refused := errors.AsType[*Refusal](err)
	_, retry := errors.AsType[*llm.RetryError](err)
	_, pause := errors.AsType[*tool.PauseError](err)
	switch {
	case refused:
		ev.Action, ev.Reason = Refusing, refusal.Reason
		err = &Refusal{place, refusal.Reason}
	case retry:
		ev.Action = Retrying
	case pause:
		ev.Action = Asking
	case err != nil:
		return "", err
	}
	if call := tool.CallFrom(ctx); place != AtInput && place != AtText {
		ev.Tool, ev.CallID = call.Tool, call.ID
	}
	if run := agent.RunFrom(ctx); run != nil {
		run.Emit(ev)
	}
	return out, err
}

// scope gives the steps of a check names of their own in a workflow. They depend
// on the text, because it can be another one when a request that was interrupted
// is made again, and on the call, because calls are made at the same time.
func scope(ctx context.Context, place Place, text string) context.Context {
	if !durable.In(ctx) {
		return ctx
	}
	sum := sha256.Sum256([]byte(text))
	return durable.Scope(ctx, fmt.Sprintf("guard %s %s%x", place, tool.CallFrom(ctx).ID, sum[:8]))
}

// inJSON applies the check to every string in a JSON value, apart from the names
// of members. What is not JSON is checked as it is.
func (c Check) inJSON(ctx context.Context, place Place, raw string) (string, error) {
	opts := []jsontext.Options{jsontext.AllowDuplicateNames(true), jsontext.AllowInvalidUTF8(true)}
	var out bytes.Buffer
	dec, enc := jsontext.NewDecoder(bytes.NewReader([]byte(raw)), opts...), jsontext.NewEncoder(&out, opts...)
	changed := false
	var ask error
	for {
		tok, err := dec.ReadToken()
		if err == io.EOF {
			break
		}
		if err != nil {
			return c.at(ctx, place, raw)
		}
		if kind, n := dec.StackIndex(dec.StackDepth()); tok.Kind() == '"' && (kind != '{' || n%2 == 0) {
			before := tok.String()
			after, err := c.at(ctx, place, before)
			if _, ok := errors.AsType[*tool.PauseError](err); ok { // unless something else is refused
				ask = err
			} else if err != nil {
				return "", err
			} else if after != before {
				tok, changed = jsontext.String(after), true
			}
		}
		if err := enc.WriteToken(tok); err != nil {
			return c.at(ctx, place, raw)
		}
	}
	if ask != nil || !changed {
		return raw, ask
	}
	return string(bytes.TrimSpace(out.Bytes())), nil
}

// Reply has an agent answer with a text when a check has refused something,
// where the run would otherwise end with an error. The answer becomes part of
// the conversation. It is for agents whose output is a string.
//
//	guard.Reply(func(r *guard.Refusal) string { return "Sorry: " + r.Reason })
func Reply(text func(r *Refusal) string) agent.Option {
	return agent.Use(agent.Hooks{Run: func(ctx context.Context, next func(context.Context) error) error {
		err := next(ctx)
		refusal, ok := errors.AsType[*Refusal](err)
		if !ok {
			return err
		}
		run := agent.RunFrom(ctx)
		answer := &llm.TextPart{Text: text(refusal)}
		if failed := run.SubmitOutput(context.WithoutCancel(ctx), answer.Text); failed != nil {
			return errors.Join(err, failed)
		}
		resp := &llm.Response{Parts: []llm.ResponsePart{answer}, Time: run.Runtime().Now()}
		run.Record(resp)
		run.Emit(&llm.PartStart{Index: 0, Part: answer})
		run.Emit(&llm.PartEnd{Index: 0, Part: answer})
		run.Emit(&agent.ResponseReceived{Step: run.Step(), Response: resp})
		return nil
	}})
}

// Output has a function check the final output, which can be of any type. It
// returns the output or another one to replace it; its errors are those of a
// [Check]. If an agent has several kinds of output, those of other types are
// not checked.
//
// The output is checked at the end, when its text may have been seen already. To
// prevent that use [Text], which also covers the texts in structured output.
func Output[T any](check func(ctx context.Context, output T) (T, error)) agent.Option {
	return agent.Use(agent.Hooks{Output: func(ctx context.Context, o *agent.OutputCall, next agent.OutputFunc) (any, error) {
		v, err := next(ctx, o)
		if err != nil {
			return v, err
		}
		output, ok := v.(T)
		if !ok {
			return v, nil
		}
		output, err = check(durable.Scope(ctx, "guard output "+o.CallID), output)
		if refusal, ok := errors.AsType[*Refusal](err); ok {
			agent.RunFrom(ctx).Emit(&Acted{Place: AtOutput, Action: Refusing, Reason: refusal.Reason})
			err = &Refusal{AtOutput, refusal.Reason}
		}
		if err != nil {
			return nil, err
		}
		return output, nil
	}})
}
