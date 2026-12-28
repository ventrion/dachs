package tool

import (
	"context"
	"fmt"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// Call describes the call a tool is serving.
type Call struct {
	ID   string
	Tool string
	// Attempt counts from 1. It increases when the model corrects a call after
	// a retry.
	Attempt int
	// LastAttempt is set when another retry would fail the run.
	LastAttempt bool
	// Approved is set when a person consented to the call.
	Approved bool
	// Meta is what came with the approval.
	Meta map[string]any
}

type callKey struct{}

// CallFrom returns the call that a tool's context belongs to. Outside of a
// tool it returns the zero Call.
func CallFrom(ctx context.Context) Call {
	c, _ := ctx.Value(callKey{}).(Call)
	return c
}

// WithCall returns a context for serving c. Agents use it, and so do tests of
// tools that call [CallFrom].
func WithCall(ctx context.Context, c Call) context.Context {
	return context.WithValue(ctx, callKey{}, c)
}

// PauseError says that a call cannot be completed now. The agent either gets
// the answer from a handler or pauses until it is resumed with one.
type PauseError struct {
	Kind PauseKind
	// Meta tells whoever answers what the question is about.
	Meta map[string]any
}

// PauseKind says what a paused call is waiting for.
type PauseKind string

const (
	// ForApproval waits for a person's consent to run the tool.
	ForApproval PauseKind = "approval"
	// ForResult waits for a result produced elsewhere.
	ForResult PauseKind = "result"
	// ForAnswer waits for the answer to a question put to the user.
	ForAnswer PauseKind = "answer"
)

func (e *PauseError) Error() string { return "tool call is waiting for " + string(e.Kind) }

// AskApproval returns an error with which a tool asks for consent depending on
// its arguments. After approval the tool is called again, with
// [Call.Approved] set.
//
//	if in.Amount > 100 && !tool.CallFrom(ctx).Approved {
//		return nil, tool.AskApproval(map[string]any{"amount": in.Amount})
//	}
func AskApproval(meta map[string]any) error { return &PauseError{ForApproval, meta} }

// AwaitResult returns an error with which a tool says that its result will be
// delivered later, for example by a job it has just started.
func AwaitResult(meta map[string]any) error { return &PauseError{ForResult, meta} }

// AskUser returns an error with which a tool puts a question to the user.
func AskUser(meta map[string]any) error { return &PauseError{ForAnswer, meta} }

// Result lets a tool say more than a plain return value does.
type Result struct {
	// Value is what the model reads; see [Render].
	Value any
	// Files are shown to the model along with the value.
	Files []*llm.File
	// Meta is kept in the history for the application and not sent to the model.
	Meta map[string]any
	// Failed marks the result as an error.
	Failed bool
}

// Render returns the text and files a model gets for a tool's return value. A
// string is passed on as it is, files are attached, nil becomes "Done.", and
// anything else is encoded as JSON.
func Render(v any) (Result, string, error) {
	r, ok := v.(Result)
	if p, isPtr := v.(*Result); isPtr && p != nil {
		r, ok = *p, true
	}
	if !ok {
		r = Result{Value: v}
	}
	switch v := r.Value.(type) {
	case nil:
		if len(r.Files) > 0 {
			return r, attached(r.Files), nil
		}
		return r, "Done.", nil
	case string:
		return r, v, nil
	case llm.Text:
		return r, string(v), nil
	case *llm.File:
		r.Files = append([]*llm.File{v}, r.Files...)
		return r, attached(r.Files), nil
	case llm.File:
		r.Files = append([]*llm.File{&v}, r.Files...)
		return r, attached(r.Files), nil
	case []*llm.File:
		r.Files = append(v[:len(v):len(v)], r.Files...)
		return r, attached(r.Files), nil
	case struct{}:
		return r, "Done.", nil
	case error:
		return r, v.Error(), nil
	}
	b, err := jsonx.Marshal(r.Value)
	if err != nil {
		return r, "", fmt.Errorf("result of type %T cannot be encoded: %w", r.Value, err)
	}
	return r, string(b), nil
}

func attached(files []*llm.File) string {
	if len(files) == 1 {
		return "See the attached file " + files[0].Label() + "."
	}
	return fmt.Sprintf("See the %d attached files.", len(files))
}
