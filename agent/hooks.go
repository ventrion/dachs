package agent

import (
	"context"
	"encoding/json/jsontext"
	"slices"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Hooks intercept an agent's work. All fields are optional. A function with a
// parameter next is middleware in the style of net/http: do something before
// calling next, change what it is given or what it returns, call it again, or
// do not call it at all.
//
// Hooks run in the order in which they were added, the first being outermost.
// All hooks of a run are called from one goroutine, except Args, Tool and
// Output, which can be called concurrently by tools running in parallel.
type Hooks struct {
	// Run surrounds the whole run. The context it passes on reaches everything else.
	Run func(ctx context.Context, next func(context.Context) error) error

	// Compose may add parts to a request before it joins the history.
	Compose func(ctx context.Context, r *llm.Request) error

	// History may replace the conversation before a request is sent, for
	// example with a shorter one. The change is permanent.
	History func(ctx context.Context, h llm.History) (llm.History, error)

	// TooLong may return a shorter conversation after the model has refused h
	// because it exceeds the context window. The request is then made again. If
	// it returns nil, the next hook is asked, and without any the run fails.
	TooLong func(ctx context.Context, h llm.History) (llm.History, error)

	// Inform returns what the model must know at this moment but cannot see in
	// known, which is all it is going to read. It is called when the
	// conversation has its final form for a request, and again if that has to be
	// shortened. For most purposes [State] is enough.
	Inform func(ctx context.Context, known llm.History) ([]llm.RequestPart, error)

	// Tools may change the tools offered in the next request.
	Tools func(ctx context.Context, tools []tool.Tool) ([]tool.Tool, error)

	// Request surrounds a model request. Changes to the prompt affect only
	// this request.
	Request func(ctx context.Context, p *llm.Prompt, next RequestFunc) (*llm.Response, error)

	// Args sees a tool call before its arguments are validated and may repair them.
	Args func(ctx context.Context, c *ToolCall) error

	// Tool surrounds the execution of a tool call whose arguments are valid.
	// Return llm.Retryf, llm.Failf or llm.Denyf to answer the model without
	// running the tool, or tool.AskApproval to have a person decide.
	Tool func(ctx context.Context, c *ToolCall, next ToolFunc) (any, error)

	// Output surrounds the decoding and validation of the final output. Return
	// llm.Retryf to have it corrected or [KeepGoing] to have the model continue
	// without using up a retry.
	Output func(ctx context.Context, o *OutputCall, next OutputFunc) (any, error)

	// Event sees every event, and may change it or drop it by not calling next.
	Event func(ctx context.Context, ev Event, next func(Event))

	// Paused decides about tool calls that wait for approval or a result. See
	// [OnPaused].
	Paused func(ctx context.Context, calls []PendingCall) (Decisions, error)
}

// RequestFunc sends a prompt to the model.
type RequestFunc func(ctx context.Context, p *llm.Prompt) (*llm.Response, error)

// ToolFunc runs a tool call and returns the tool's result.
type ToolFunc func(ctx context.Context, c *ToolCall) (any, error)

// OutputFunc decodes and validates output.
type OutputFunc func(ctx context.Context, o *OutputCall) (any, error)

// ToolCall is a call the model made to one of the agent's tools.
type ToolCall struct {
	ID   string
	Tool tool.Tool
	Args jsontext.Value
	// ByModel says that the model has made the call, and not another tool with
	// [Run.Call].
	ByModel  bool
	Attempt  int
	Approved bool
	// Meta is what came with the approval.
	Meta map[string]any
}

// OutputCall is output of the model that may end the run.
type OutputCall struct {
	// Name is the kind of output, which is also the name of the output tool.
	// It is empty for plain text.
	Name string
	// CallID is set if the output was delivered with a tool call.
	CallID string
	// Raw is the JSON or text the model wrote.
	Raw     string
	Attempt int
}

// KeepGoingError has the run continue although the model produced an output.
type KeepGoingError struct{ Message string }

func (e *KeepGoingError) Error() string { return "output not accepted yet: " + e.Message }

// KeepGoing returns an error with which an Output hook sends the model back to
// work. Unlike llm.Retryf it does not count as a mistake of the model.
func KeepGoing(message string) error { return &KeepGoingError{message} }

func (s *Setup) hookRun(ctx context.Context, do func(context.Context) error) error {
	next := do
	for _, h := range slices.Backward(s.hooks) {
		if f := h.Run; f != nil {
			inner := next
			next = func(ctx context.Context) error { return f(ctx, inner) }
		}
	}
	return next(ctx)
}

func (s *Setup) hookRequest(do RequestFunc) RequestFunc {
	for _, h := range slices.Backward(s.hooks) {
		if f := h.Request; f != nil {
			inner := do
			do = func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) { return f(ctx, p, inner) }
		}
	}
	return do
}

func (s *Setup) hookTool(do ToolFunc) ToolFunc {
	for _, h := range slices.Backward(s.hooks) {
		if f := h.Tool; f != nil {
			inner := do
			do = func(ctx context.Context, c *ToolCall) (any, error) { return f(ctx, c, inner) }
		}
	}
	return do
}

func (s *Setup) hookOutput(do OutputFunc) OutputFunc {
	for _, h := range slices.Backward(s.hooks) {
		if f := h.Output; f != nil {
			inner := do
			do = func(ctx context.Context, o *OutputCall) (any, error) { return f(ctx, o, inner) }
		}
	}
	return do
}

func (s *Setup) hookEvent(ctx context.Context, do func(Event)) func(Event) {
	for _, h := range slices.Backward(s.hooks) {
		if f := h.Event; f != nil {
			inner := do
			do = func(ev Event) { f(ctx, ev, inner) }
		}
	}
	return do
}

func (s *Setup) wantsEvents() bool {
	for _, h := range s.hooks {
		if h.Event != nil {
			return true
		}
	}
	return false
}
