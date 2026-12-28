package agent

import (
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// RunError is the error of a run that failed or was cancelled. It keeps what
// the run did, so that nothing is lost and the conversation can be continued.
type RunError struct {
	Agent        string
	RunID        string
	Conversation Conversation
	Usage        llm.Usage
	Err          error

	forwarded bool // to the run whose tool has called the agent
}

func (e *RunError) Error() string {
	if e.Agent != "" {
		return "agent " + e.Agent + ": " + e.Err.Error()
	}
	return "agent: " + e.Err.Error()
}

// Unwrap returns the reason.
func (e *RunError) Unwrap() error { return e.Err }

// RetriesError reports that the model did not manage to correct itself.
type RetriesError struct {
	Tool    string // empty if the final output was the problem
	Retries int
	Err     error // what was wrong with the last attempt
}

func (e *RetriesError) Error() string {
	what := "output"
	if e.Tool != "" {
		what = "call of tool " + e.Tool
	}
	return fmt.Sprintf("%s still invalid after %d retries: %v", what, e.Retries, e.Err)
}

// Unwrap returns what was wrong with the last attempt.
func (e *RetriesError) Unwrap() error { return e.Err }

// ErrTruncated is matched by the error of a run whose response was cut off by
// the limit for output tokens before it was usable. Asking again would hit the
// same limit, so raise llm.Settings.MaxTokens.
var ErrTruncated = errors.New("the response was cut off by the limit for output tokens")

// ToolError wraps an error returned by a tool that ended the run.
type ToolError struct {
	Tool   string
	CallID string
	Err    error
}

func (e *ToolError) Error() string { return "tool " + e.Tool + ": " + e.Err.Error() }

// Unwrap returns the tool's error.
func (e *ToolError) Unwrap() error { return e.Err }

// Paused is returned by a run that cannot go on until somebody approves tool
// calls or delivers their results. It is an error so that it cannot be
// overlooked:
//
//	res, err := a.Run(ctx, prompt)
//	if p, ok := errors.AsType[*agent.Paused](err); ok {
//		decisions := ask(p.Calls)
//		res, err = a.Run(ctx, "", agent.Resume(p.Conversation, decisions))
//	}
//
// The conversation can be stored as JSON and resumed much later by another
// process.
type Paused struct {
	Calls        []PendingCall
	Conversation Conversation
	Usage        llm.Usage

	forwarded bool // on its way through a tool of the calling agent
}

func (p *Paused) Error() string {
	names := make([]string, len(p.Calls))
	for i, c := range p.Calls {
		names[i] = c.Tool + " waits for " + string(c.Kind)
	}
	return "agent: run paused: " + strings.Join(names, ", ")
}

// PendingCall is a tool call that waits for a decision.
type PendingCall struct {
	CallID string         `json:"call_id"`
	Tool   string         `json:"tool"`
	Args   jsontext.Value `json:"args"`
	Kind   tool.PauseKind `json:"kind"`
	// Meta is what the tool or hook has to say about the question.
	Meta map[string]any `json:"meta,omitempty"`
	// External says that the tool is a [tool.Tool.External] one. Whoever talks to
	// the agent is meant to run it, while other results come from the application.
	External bool `json:"external,omitzero"`
	// Agent is the agent that made the call, if it was called by a tool of the
	// agent that has paused.
	Agent string `json:"agent,omitzero"`
	// Nested is the state of the agent behind the called tool. It is only set
	// in [Conversation.Pending]; [Paused.Calls] has the calls that agent is
	// waiting for instead.
	Nested *Conversation `json:"nested,omitzero"`
}

// ByClient reports whether the answer is for whoever talks to the agent to
// give: a decision, an answer, or the result of a tool that is external. It is
// not for the result of a job that a tool of the application has started, see
// [tool.AwaitResult].
func (c PendingCall) ByClient() bool { return c.Kind != tool.ForResult || c.External }

// Decode decodes the arguments of the call into v.
func (c PendingCall) Decode(v any) error { return jsonx.Unmarshal(c.Args, v) }

// Decisions says what to do with pending calls, by call ID.
type Decisions map[string]Decision

// Decision settles a pending call. Make one with [Approve], [Deny], [Answer],
// [AnswerError] or [AskAgain].
type Decision struct {
	Action DecisionAction `json:"action"`
	// Args replace the arguments of an approved call.
	Args jsontext.Value `json:"args,omitzero"`
	// Text tells the model why a call was denied, failed or has to be corrected.
	Text string `json:"text,omitzero"`
	// Result is the result of the call; see tool.Render.
	Result any `json:"result,omitzero"`
	// Meta is available to the tool as tool.Call.Meta.
	Meta map[string]any `json:"meta,omitempty"`
}

// DecisionAction is the kind of a [Decision].
type DecisionAction string

// The actions of a decision.
const (
	ActionApprove DecisionAction = "approve"
	ActionDeny    DecisionAction = "deny"
	ActionAnswer  DecisionAction = "answer"
	ActionFail    DecisionAction = "fail"
	ActionRetry   DecisionAction = "retry"
)

// Approve lets a tool call proceed.
func Approve() Decision { return Decision{Action: ActionApprove} }

// WithArgs replaces the arguments of an approved call. args is encoded as
// JSON.
func (d Decision) WithArgs(args any) Decision { d.Args = jsonx.MustMarshal(args); return d }

// WithMeta passes additional values to the tool.
func (d Decision) WithMeta(meta map[string]any) Decision { d.Meta = meta; return d }

// Deny refuses a tool call. The model is told the reason.
func Deny(reason string) Decision { return Decision{Action: ActionDeny, Text: reason} }

// Answer delivers the result of a tool call that was made elsewhere, or the
// user's answer to a question.
func Answer(result any) Decision { return Decision{Action: ActionAnswer, Result: result} }

// AnswerError tells the model that a tool call made elsewhere has failed.
func AnswerError(message string) Decision { return Decision{Action: ActionFail, Text: message} }

// AskAgain has the model correct its call.
func AskAgain(message string) Decision { return Decision{Action: ActionRetry, Text: message} }

// Resume continues a conversation that was [Paused]. Calls without a decision
// stay pending.
func Resume(c Conversation, d Decisions) Option {
	return Options(Continue(c), Decide(d))
}

// Decide answers the calls a conversation is waiting for. Use it when the
// conversation comes from another option, such as the session of a chat store.
func Decide(d Decisions) Option { return func(s *Setup) error { s.decisions = d; return nil } }

// Conversation is everything needed to continue: store it as JSON, and pass it
// to [Continue].
type Conversation struct {
	ID       string      `json:"id"`
	Messages llm.History `json:"messages"`
	// Usage is the usage of all runs so far.
	Usage llm.Usage `json:"usage,omitzero"`
	// Pending are the tool calls the last run was waiting for.
	Pending []PendingCall `json:"pending,omitempty"`
	// Queued are messages the last run was given but has not delivered, because
	// it paused or failed. The next one delivers them.
	Queued []QueuedMessage `json:"queued,omitempty"`
	// Output is what a tool has submitted while other calls were still waiting.
	// It becomes the output of the run once they are settled.
	Output jsontext.Value `json:"output,omitzero"`
}

// Waiting lists the calls the conversation is waiting for, like [Paused.Calls]:
// calls of an agent behind a tool have the ID of the call to that tool in front
// of their own, separated by a slash.
func (c Conversation) Waiting() []PendingCall {
	var calls []PendingCall
	for _, p := range c.Pending {
		calls = append(calls, p.flatten()...)
	}
	return calls
}
