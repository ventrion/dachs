package agent

import (
	"time"

	"github.com/ventrion/dachs/llm"
)

// Event is something that happens during a run. Besides the types in this
// package, the parts of a response arrive as [*llm.PartStart],
// [*llm.PartDelta] and [*llm.PartEnd], and tools and hooks can add events of
// their own with [Run.Emit].
type Event interface{ EventKind() string }

// RunStarted is the first event of a run.
type RunStarted struct {
	RunID          string
	ConversationID string
	Agent          string
}

// RequestStarted says that a prompt is about to be sent.
type RequestStarted struct {
	Step   int
	Prompt *llm.Prompt
}

// ResponseReceived says that a response is complete.
type ResponseReceived struct {
	Step     int
	Response *llm.Response
}

// OutputStarted says that the part now arriving is likely the final output.
// Tool is empty for text.
type OutputStarted struct {
	Tool   string
	CallID string
}

// ResponseRejected says that a response was not usable as output and the model
// is asked again. A user interface may want to withdraw what it has shown.
type ResponseRejected struct {
	Step     int
	Response *llm.Response
	Reason   string
}

// ToolStarted says that a tool is being called.
type ToolStarted struct {
	CallID string
	Tool   string
	Args   string
}

// ToolFinished says that a tool call has ended. Value is what the tool
// returned, if it ran; Result is what the model is told.
//
// Calls that never get to a tool have results in the next request, but no such
// event: those that deliver the output, that name an unknown tool, or that are
// skipped because the run is ending.
type ToolFinished struct {
	Result   *llm.ToolResultPart
	Value    any
	Duration time.Duration
}

// CallsPending says that tool calls wait for a decision.
type CallsPending struct{ Calls []PendingCall }

// MessageDelivered says that a message queued with [Run.Steer] or
// [Run.FollowUp] has become part of the conversation.
type MessageDelivered struct {
	ID    string
	Parts []llm.RequestPart
}

// Nested carries an event of an agent that was called by a tool of this run.
type Nested struct {
	Agent  string
	RunID  string
	CallID string // the tool call of this run
	Event  Event
}

// RunFinished is the last event of a successful run.
type RunFinished struct {
	Output any
	Usage  llm.Usage
}

func (*RunStarted) EventKind() string       { return "run_started" }
func (*RequestStarted) EventKind() string   { return "request_started" }
func (*ResponseReceived) EventKind() string { return "response_received" }
func (*OutputStarted) EventKind() string    { return "output_started" }
func (*ResponseRejected) EventKind() string { return "response_rejected" }
func (*ToolStarted) EventKind() string      { return "tool_started" }
func (*ToolFinished) EventKind() string     { return "tool_finished" }
func (*CallsPending) EventKind() string     { return "calls_pending" }
func (*MessageDelivered) EventKind() string { return "message_delivered" }
func (*Nested) EventKind() string           { return "nested" }
func (*RunFinished) EventKind() string      { return "run_finished" }
