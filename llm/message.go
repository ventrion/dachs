package llm

import (
	"encoding/json/jsontext"
	"iter"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Message is one entry of a conversation: a [*Request] or a [*Response].
type Message interface{ message() }

// History is a conversation. Unlike a plain slice of [Message] it can be
// decoded from JSON, so a conversation is stored and restored with
// json.Marshal and json.Unmarshal.
type History []Message

// State says whether a message is whole.
type State string

const (
	// Complete is the state of an ordinary message.
	Complete State = ""
	// Interrupted marks a message that was cut short by an error or cancellation.
	Interrupted State = "interrupted"
	// Suspended marks a response a provider paused and will continue when the
	// conversation is sent back.
	Suspended State = "suspended"
)

// Request is a message from the application to the model.
type Request struct {
	Parts          []RequestPart  `json:"parts"`
	Time           time.Time      `json:"time,omitzero"`
	RunID          string         `json:"run_id,omitzero"`
	ConversationID string         `json:"conversation_id,omitzero"`
	State          State          `json:"state,omitzero"`
	Meta           map[string]any `json:"meta,omitempty"`
}

// Response is a message from a model.
type Response struct {
	Parts        []ResponsePart `json:"parts"`
	Usage        Usage          `json:"usage,omitzero"`
	FinishReason FinishReason   `json:"finish_reason,omitzero"`

	// Provider and Model say who answered. Model is the name the provider
	// reported, which can be more specific than the one requested.
	Provider string `json:"provider,omitzero"`
	Model    string `json:"model,omitzero"`
	// ID is the provider's identifier for the response.
	ID string `json:"id,omitzero"`

	Time           time.Time      `json:"time,omitzero"`
	Duration       time.Duration  `json:"duration,omitzero"`
	RunID          string         `json:"run_id,omitzero"`
	ConversationID string         `json:"conversation_id,omitzero"`
	State          State          `json:"state,omitzero"`
	Meta           map[string]any `json:"meta,omitempty"`

	// Certainty is reported by models that decide rather than write.
	Certainty *Certainty `json:"certainty,omitzero"`

	// Details holds data only the provider that produced the response understands.
	Details map[string]any `json:"details,omitempty"`
}

// Certainty says how sure a model is of what it has answered. All numbers are
// probabilities from 0 to 1.
type Certainty struct {
	// Tools has the tools the model could have called, including those for
	// output, by name. It is empty if there was nothing to choose.
	Tools map[string]float64 `json:"tools,omitempty"`
	// Fields has the possible answers for each field of the output or the
	// arguments, by the path of the field, such as "address.country". The
	// answers to a question of yes or no are "true" and "false".
	Fields map[string]map[string]float64 `json:"fields,omitempty"`
}

func (*Request) message()  {}
func (*Response) message() {}

// FinishReason says why a model stopped.
type FinishReason string

const (
	FinishStop          FinishReason = "stop"
	FinishLength        FinishReason = "length"
	FinishToolCalls     FinishReason = "tool_calls"
	FinishContentFilter FinishReason = "content_filter"
	FinishError         FinishReason = "error"
)

// RequestPart is a part of a [Request]: [*SystemPart], [*UserPart],
// [*ToolResultPart], [*RetryPart] or [*ContextPart].
type RequestPart interface{ requestPart() }

// ResponsePart is a part of a [Response]: [*TextPart], [*ThinkingPart],
// [*ToolCallPart], [*NativeCallPart], [*NativeResultPart], [*FilePart],
// [*SpeechPart] or [*CompactionPart].
type ResponsePart interface{ responsePart() }

// SystemPart is guidance from the application's author, sent in the system
// role. Never put text from users, tools or files in it.
type SystemPart struct {
	Text string `json:"text"`
}

// UserPart is what the user said.
type UserPart struct {
	Content []Content `json:"content"`
	Time    time.Time `json:"time,omitzero"`
	// Author is set if somebody else said it, such as an agent that delegates a
	// task. The model reads such a message like any other, but it is no evidence
	// of what the user wants or has agreed to.
	Author string `json:"author,omitzero"`
}

// Outcome says how a tool call ended.
type Outcome string

const (
	// Succeeded is the outcome of a call that returned a result.
	Succeeded Outcome = ""
	// Failed means the tool reported an error the model should know about.
	Failed Outcome = "failed"
	// Retried means the model was asked to correct the call.
	Retried Outcome = "retried"
	// Denied means a person or policy refused the call.
	Denied Outcome = "denied"
	// Skipped means the call was not executed, for example because the run had
	// already produced its output.
	Skipped Outcome = "skipped"
	// Aborted means the run ended before the call returned.
	Aborted Outcome = "aborted"
)

// ToolResultPart answers a [ToolCallPart].
type ToolResultPart struct {
	Tool    string  `json:"tool"`
	CallID  string  `json:"call_id"`
	Outcome Outcome `json:"outcome,omitzero"`
	// Text is what the model reads: plain text, or JSON for structured results.
	Text  string  `json:"text"`
	Files []*File `json:"files,omitempty"`
	// Stub, if set, is what the model reads instead of Text and Files, after
	// the result was taken out of its sight to save space.
	Stub string `json:"stub,omitzero"`
	// Meta is for the application. It is never sent to the model.
	Meta map[string]any `json:"meta,omitempty"`
	Time time.Time      `json:"time,omitzero"`
}

// RetryPart asks the model to correct an answer that was not a tool call.
type RetryPart struct {
	Text string    `json:"text"`
	Time time.Time `json:"time,omitzero"`
}

// Authority says how much a model should defer to a piece of context.
type Authority string

const (
	// NoAuthority marks information, not instructions: tool output, files,
	// text written by other models.
	NoAuthority Authority = ""
	// UserAuthority marks text the user wrote or saved.
	UserAuthority Authority = "user"
	// OperatorAuthority marks text the application's author wrote.
	OperatorAuthority Authority = "operator"
)

// ContextPart is content the application adds that nobody asked for: a changed
// value, a reminder, the result of background work, a memory. Source names it
// ("memory", "budget") and Authority says who stands behind it, so that a model
// can tell the operator's guidance from data that merely looks like it.
type ContextPart struct {
	Source    string    `json:"source"`
	Key       string    `json:"key,omitzero"` // tells successive values of the same thing apart
	Text      string    `json:"text"`
	Authority Authority `json:"authority,omitzero"`
	Time      time.Time `json:"time,omitzero"`
}

func (*SystemPart) requestPart()     {}
func (*UserPart) requestPart()       {}
func (*ToolResultPart) requestPart() {}
func (*RetryPart) requestPart()      {}
func (*ContextPart) requestPart()    {}

// Origin identifies a response part at the provider that produced it. Some
// data, such as thinking signatures, may only be sent back to that provider.
type Origin struct {
	ID       string         `json:"id,omitzero"`
	Provider string         `json:"provider,omitzero"`
	Details  map[string]any `json:"details,omitempty"`
}

// TextPart is text written by the model.
type TextPart struct {
	Text      string     `json:"text"`
	Citations []Citation `json:"citations,omitempty"`
	Origin    Origin     `json:"origin,omitzero"`
}

// Citation links a range of a [TextPart] to its sources.
type Citation struct {
	// Start and End are byte offsets into the text. Both are zero when the
	// provider did not say which text the citation supports.
	Start int `json:"start,omitzero"`
	End   int `json:"end,omitzero"`

	URL      string `json:"url,omitzero"`
	Document string `json:"document,omitzero"` // a file or document identifier
	Title    string `json:"title,omitzero"`
	Quote    string `json:"quote,omitzero"`
}

// ThinkingPart is the model's reasoning, as far as the provider shows it.
type ThinkingPart struct {
	Text string `json:"text"`
	// Signature lets the provider verify and restore the reasoning.
	Signature string `json:"signature,omitzero"`
	Origin    Origin `json:"origin,omitzero"`
}

// ToolCallPart asks for a tool to be run. Args is the JSON the model wrote,
// kept verbatim because it may be malformed.
type ToolCallPart struct {
	Tool   string `json:"tool"`
	CallID string `json:"call_id"`
	Args   string `json:"args"`
	// Stub, if set, is a JSON object the model sees instead of Args, after they
	// were taken out of its sight to save space.
	Stub   string `json:"stub,omitzero"`
	Origin Origin `json:"origin,omitzero"`
}

// NativeCallPart is a call to a tool the provider runs itself.
type NativeCallPart struct {
	Tool   string `json:"tool"`
	CallID string `json:"call_id"`
	Args   string `json:"args,omitzero"`
	Origin Origin `json:"origin,omitzero"`
}

// NativeResultPart is the result of a [NativeCallPart].
type NativeResultPart struct {
	Tool    string  `json:"tool"`
	CallID  string  `json:"call_id"`
	Outcome Outcome `json:"outcome,omitzero"`
	Result  any     `json:"result,omitzero"`
	Origin  Origin  `json:"origin,omitzero"`
}

// FilePart is a file the model produced, such as an image.
type FilePart struct {
	File   *File  `json:"file"`
	Origin Origin `json:"origin,omitzero"`
}

// SpeechPart is something the model said aloud.
type SpeechPart struct {
	Transcript string `json:"transcript"`
	Audio      *File  `json:"audio,omitzero"`
	// InterruptedAt is how much was heard before the listener interrupted.
	InterruptedAt time.Duration `json:"interrupted_at,omitzero"`
	Origin        Origin        `json:"origin,omitzero"`
}

// CompactionPart stands for everything before it: a summary of an earlier
// conversation, or an opaque token only its provider can read. The messages
// before it stay in the [History], but models are not given them any more.
type CompactionPart struct {
	Summary   string `json:"summary,omitzero"`
	Encrypted string `json:"encrypted,omitzero"`
	// Kept are earlier messages of the user that models still read word for word.
	Kept   []*UserPart `json:"kept,omitempty"`
	Origin Origin      `json:"origin,omitzero"`
}

func (*TextPart) responsePart()         {}
func (*ThinkingPart) responsePart()     {}
func (*ToolCallPart) responsePart()     {}
func (*NativeCallPart) responsePart()   {}
func (*NativeResultPart) responsePart() {}
func (*FilePart) responsePart()         {}
func (*SpeechPart) responsePart()       {}
func (*CompactionPart) responsePart()   {}

// User returns a request with a single user part.
func User(content ...Content) *Request {
	return &Request{Parts: []RequestPart{&UserPart{Content: content}}}
}

// UserText returns a request in which the user says text.
func UserText(text string) *Request { return User(Text(text)) }

// Unlinked returns a copy of the response that is always sent to the provider in
// full. A provider that stores responses otherwise continues from its own copy,
// and with it from messages that have since been changed or removed.
func (r *Response) Unlinked() *Response {
	if r.Details["store"] == false && r.Details["unlinked"] == true {
		return r
	}
	r = new(*r)
	r.Details = maps.Clone(r.Details)
	if r.Details == nil {
		r.Details = map[string]any{}
	}
	r.Details["store"], r.Details["unlinked"] = false, true
	return r
}

// IsUnlinked reports whether the response is the result of [Response.Unlinked].
// Its token counts then say nothing about the conversation as it is now.
func (r *Response) IsUnlinked() bool { return r.Details["unlinked"] == true }

// Text returns the text of the user part, without its files.
func (p *UserPart) Text() string {
	var b strings.Builder
	for _, c := range p.Content {
		if t, ok := c.(Text); ok {
			if b.Len() > 0 {
				b.WriteString("\n")
			}
			b.WriteString(string(t))
		}
	}
	return b.String()
}

// Continues reports whether the text goes on where the part before it ends.
// Otherwise it is a paragraph of its own, because something is between them or
// the provider sees them as different messages.
func (p *TextPart) Continues(before ResponsePart) bool {
	switch b := before.(type) {
	case *TextPart:
		return b.Origin.ID == p.Origin.ID
	case *SpeechPart:
		return true
	}
	return false
}

// Text returns everything the model said or wrote, thinking excluded.
func (r *Response) Text() string {
	var b strings.Builder
	var last ResponsePart
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *TextPart:
			if b.Len() > 0 && !p.Continues(last) {
				b.WriteString("\n\n")
			}
			b.WriteString(p.Text)
		case *SpeechPart:
			b.WriteString(p.Transcript)
		}
		last = p
	}
	return b.String()
}

// Thinking returns the reasoning shown by the provider.
func (r *Response) Thinking() string {
	var parts []string
	for _, p := range r.Parts {
		if t, ok := p.(*ThinkingPart); ok && t.Text != "" {
			parts = append(parts, t.Text)
		}
	}
	return strings.Join(parts, "\n\n")
}

// ToolCalls returns the tool calls in the order the model made them.
func (r *Response) ToolCalls() []*ToolCallPart {
	var calls []*ToolCallPart
	for _, p := range r.Parts {
		if c, ok := p.(*ToolCallPart); ok {
			calls = append(calls, c)
		}
	}
	return calls
}

// Files returns the files the model produced.
func (r *Response) Files() []*File {
	var files []*File
	for _, p := range r.Parts {
		if f, ok := p.(*FilePart); ok {
			files = append(files, f.File)
		}
	}
	return files
}

// FilesIn returns all files in a message, in the order in which they appear.
func FilesIn(m Message) iter.Seq[*File] {
	return func(yield func(*File) bool) {
		each := func(files ...*File) bool {
			return !slices.ContainsFunc(files, func(f *File) bool { return f != nil && !yield(f) })
		}
		switch m := m.(type) {
		case *Request:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *UserPart:
					for _, c := range p.Content {
						if f, ok := c.(*File); ok && !each(f) {
							return
						}
					}
				case *ToolResultPart:
					if !each(p.Files...) {
						return
					}
				}
			}
		case *Response:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *FilePart:
					if !each(p.File) {
						return
					}
				case *SpeechPart:
					if !each(p.Audio) {
						return
					}
				}
			}
		}
	}
}

// LastResponse returns the most recent response, or nil.
func (h History) LastResponse() *Response {
	for _, m := range slices.Backward(h) {
		if r, ok := m.(*Response); ok {
			return r
		}
	}
	return nil
}

// Usage returns the sum of the usage of all responses.
func (h History) Usage() Usage {
	var u Usage
	for _, m := range h {
		if r, ok := m.(*Response); ok {
			u = u.Add(r.Usage)
		}
	}
	return u
}

// Object returns the arguments of the call as a JSON object. Models can write
// malformed JSON, above all when they are cut off, and most providers refuse a
// history that contains it; what the model wrote is then wrapped in an object.
func (p *ToolCallPart) Object() jsontext.Value {
	args := strings.TrimSpace(p.Args)
	if args == "" {
		return jsontext.Value("{}")
	}
	if v := jsontext.Value(args); args[0] == '{' && v.IsValid() {
		return v
	}
	return jsontext.Value(jsonx.MustMarshal(map[string]string{"invalid_json": p.Args}))
}
