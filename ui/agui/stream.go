package agui

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// Custom is an event of the application. Tools and hooks send it with
// [agent.Run.Emit].
type Custom struct {
	Name  string
	Value any
}

// Activity shows the user what is going on. Another one with the same ID takes
// its place. Send it like [Custom].
type Activity struct {
	ID      string
	Type    string
	Content any // an object
}

// Event is any other event of the protocol, such as
//
//	agui.Event{"type": "STEP_STARTED", "stepName": "search"}
//
// Send it like [Custom]. The client may refuse a stream in which events do not
// follow the rules of the protocol.
type Event map[string]any

// EventKind implements [agent.Event].
func (*Custom) EventKind() string { return "agui_custom" }

// EventKind implements [agent.Event].
func (*Activity) EventKind() string { return "agui_activity" }

// EventKind implements [agent.Event].
func (Event) EventKind() string { return "agui_event" }

// event is an event of the protocol that this package sends itself.
type event struct {
	Type            string   `json:"type"`
	Timestamp       int64    `json:"timestamp,omitzero"` // milliseconds
	ThreadID        string   `json:"threadId,omitzero"`
	RunID           string   `json:"runId,omitzero"`
	ProtocolVersion string   `json:"protocolVersion,omitzero"`
	Outcome         *outcome `json:"outcome,omitzero"`
	Usage           []usage  `json:"usage,omitempty"`
	Message         string   `json:"message,omitzero"`
	MessageID       string   `json:"messageId,omitzero"`
	Role            string   `json:"role,omitzero"`
	ToolCallID      string   `json:"toolCallId,omitzero"`
	ToolCallName    string   `json:"toolCallName,omitzero"`
	ParentMessageID string   `json:"parentMessageId,omitzero"`
	Delta           any      `json:"delta,omitzero"`
	Content         any      `json:"content,omitzero"`
	Subtype         string   `json:"subtype,omitzero"`
	EntityID        string   `json:"entityId,omitzero"`
	EncryptedValue  string   `json:"encryptedValue,omitzero"`
	ActivityType    string   `json:"activityType,omitzero"`
	Name            string   `json:"name,omitzero"`
	Value           any      `json:"value,omitzero"`
}

type outcome struct {
	Type       string      `json:"type"` // success, interrupt or cancelled
	Interrupts []Interrupt `json:"interrupts,omitempty"`
	Pending    []string    `json:"pendingToolCallIds,omitempty"`
}

type usage struct {
	Provider         string `json:"provider,omitzero"`
	Model            string `json:"model,omitzero"`
	InputTokens      int    `json:"inputTokens,omitzero"`
	OutputTokens     int    `json:"outputTokens,omitzero"`
	TotalTokens      int    `json:"totalTokens,omitzero"`
	ReasoningTokens  int    `json:"reasoningTokens,omitzero"`
	CachedTokens     int    `json:"cachedInputTokens,omitzero"`
	CacheWriteTokens int    `json:"cacheWriteInputTokens,omitzero"`
}

// version is a version of the protocol.
type version [3]int

// parseVersion reads "0.1.19" or "1.0". Everything else is taken for something
// newer, as the protocol asks for.
func parseVersion(s string) version {
	var v version
	parts := strings.Split(s, ".")
	if len(parts) > len(v) {
		return version{1 << 30}
	}
	for i, p := range parts {
		n, err := strconv.ParseUint(p, 10, 31)
		if err != nil {
			return version{1 << 30}
		}
		v[i] = int(n)
	}
	return v
}

func (v version) before(major, minor, patch int) bool {
	return slices.Compare(v[:], []int{major, minor, patch}) < 0
}

// writer turns the events of a run into events of the protocol.
type writer struct {
	o       *Options
	turn    *ui.Turn
	version version
	send    func(*event) error
	err     error // of send

	prefix   string // of the IDs of messages
	ids      int
	message  string // the assistant's message that tool calls belong to, if it has begun
	text     bool   // the message is open for text
	origin   llm.Origin
	parts    map[int]string  // IDs of the thoughts and calls of the response
	thinking map[string]bool // thoughts that have begun
	native   map[string]string
	answer   []*llm.Response
}

func (o *Options) writer(t *ui.Turn, prefix string, send func(*event) error) *writer {
	return &writer{o: o, turn: t, version: parseVersion(cmp.Or(o.Version, "1.0")), send: send, prefix: prefix,
		parts: map[int]string{}, thinking: map[string]bool{}, native: map[string]string{}}
}

// Write sends the answer of an agent to the client. in is the request the run was
// started with; see [Options.Start].
func (o *Options) Write[O any](w http.ResponseWriter, in *Input, s *agent.Stream[O]) {
	out := o.SSE(w)
	defer out.Close()
	turn := in.turn
	if turn == nil {
		turn = &ui.Turn{Chat: in.ThreadID}
	}
	sw := o.writer(turn, uuid.NewV7().String(), sendTo(out))
	sw.start(in)
	for ev := range o.Events(turn, s) {
		switch ev := ev.(type) {
		case Event:
			sent := Event{"timestamp": time.Now().UnixMilli()}
			for k, v := range ev {
				sent[k] = v
			}
			if sw.err == nil {
				sw.err = out.Send(sent)
			}
		case *ui.End:
			sw.end(in, ev)
		default:
			sw.event(ev)
		}
		if sw.err != nil {
			return
		}
	}
}

func sendTo(out *ui.SSE) func(*event) error {
	return func(ev *event) error {
		ev.Timestamp = time.Now().UnixMilli()
		return out.Send(ev)
	}
}

// reject answers a request with a run that has failed before it began.
func (o *Options) reject(w http.ResponseWriter, in *Input, err error) {
	out := o.SSE(w)
	defer out.Close()
	sw := o.writer(nil, "", sendTo(out))
	sw.start(in)
	sw.emit(event{Type: "RUN_ERROR", Message: o.Text(err)})
}

func (w *writer) start(in *Input) {
	ev := event{Type: "RUN_STARTED", ThreadID: in.ThreadID, RunID: in.RunID}
	if !w.version.before(1, 0, 0) {
		ev.ProtocolVersion = "1.0"
	}
	w.emit(ev)
}

func (w *writer) emit(ev event) {
	if w.err == nil {
		w.err = w.send(&ev)
	}
}

func (w *writer) newID() string {
	w.ids++
	return w.prefix + "-" + strconv.Itoa(w.ids)
}

func (w *writer) event(ev agent.Event) {
	switch ev := ev.(type) {
	case *agent.RequestStarted:
		w.closeText()
		w.message = ""
	case *llm.PartStart:
		w.partStart(ev.Index, ev.Part)
	case *llm.PartDelta:
		switch id := w.parts[ev.Index]; {
		case ev.Text != "":
			w.emit(event{Type: "TEXT_MESSAGE_CONTENT", MessageID: w.message, Delta: ev.Text})
		case ev.Thinking != "":
			w.think(id, ev.Thinking)
		case ev.Args != "":
			w.emit(event{Type: "TOOL_CALL_ARGS", ToolCallID: id, Delta: ev.Args})
		}
	case *llm.PartEnd:
		w.partEnd(ev.Index, ev.Part)
	case *agent.ResponseReceived:
		w.closeText()
		w.answer = append(w.answer, ev.Response)
	case *agent.ResponseRejected:
		value := map[string]string{"reason": ev.Reason}
		if w.message != "" {
			value["messageId"] = w.message
		}
		w.emit(event{Type: "CUSTOM", Name: rejectedEvent, Value: value})
	case *agent.ToolFinished:
		w.result(ev.Result.CallID, ev.Result)
	case *agent.MessageDelivered:
		if m, ok := w.version.user(ev.ID, ev.Parts); ok {
			w.activity(ev.ID, messageActivity, steered{[]Message{m}})
		}
	case *Custom:
		value := ev.Value
		if value == nil {
			value = jsontext.Value("null")
		}
		w.emit(event{Type: "CUSTOM", Name: ev.Name, Value: value})
	case *Activity:
		w.activity(ev.ID, ev.Type, ev.Content)
	}
}

func (w *writer) activity(id, kind string, content any) {
	if !w.version.before(0, 1, 19) {
		w.emit(event{Type: "ACTIVITY_SNAPSHOT", MessageID: id, ActivityType: kind, Content: content})
	}
}

// encrypted attaches a value to a message or a tool call.
func (w *writer) encrypted(subtype, id, value string) {
	if value != "" && !w.version.before(0, 1, 11) {
		w.emit(event{Type: "REASONING_ENCRYPTED_VALUE", Subtype: subtype, EntityID: id, EncryptedValue: value})
	}
}

// closeText ends the text of a message. Text parts that follow each other share
// one, so this is only known when something else happens.
func (w *writer) closeText() {
	if w.text {
		w.text = false
		w.emit(event{Type: "TEXT_MESSAGE_END", MessageID: w.message})
		w.encrypted("message", w.message, w.o.encrypt(w.origin, "", llm.Succeeded))
		w.origin = llm.Origin{}
	}
}

func (w *writer) partStart(index int, p llm.ResponsePart) {
	if _, ok := p.(*llm.TextPart); !ok {
		w.closeText()
	}
	switch p := p.(type) {
	case *llm.TextPart:
		if !w.text {
			w.message, w.text = w.newID(), true
			w.emit(event{Type: "TEXT_MESSAGE_START", MessageID: w.message, Role: "assistant"})
		}
		if p.Text != "" {
			w.emit(event{Type: "TEXT_MESSAGE_CONTENT", MessageID: w.message, Delta: p.Text})
		}
	case *llm.ThinkingPart:
		w.parts[index] = w.newID()
		if !w.version.before(0, 1, 11) {
			w.message = "" // what follows comes after the message with this thought
		}
		if p.Text != "" {
			w.think(w.parts[index], p.Text)
		}
	case *llm.ToolCallPart:
		w.call(index, p.CallID, p.Tool, p.Args)
	case *llm.NativeCallPart:
		w.native[p.CallID] = nativePrefix + p.Origin.Provider + "|" + p.CallID
		w.call(index, w.native[p.CallID], p.Tool, p.Args)
	}
}

func (w *writer) call(index int, id, tool, args string) {
	if w.message == "" {
		// Every call belongs to a message the client knows.
		w.message = w.newID()
		w.emit(event{Type: "TEXT_MESSAGE_START", MessageID: w.message, Role: "assistant"})
		w.emit(event{Type: "TEXT_MESSAGE_END", MessageID: w.message})
	}
	w.parts[index] = id
	w.emit(event{Type: "TOOL_CALL_START", ToolCallID: id, ToolCallName: tool, ParentMessageID: w.message})
	if args != "" {
		w.emit(event{Type: "TOOL_CALL_ARGS", ToolCallID: id, Delta: args})
	}
}

// think sends a piece of a thought, and that it begins if text is the first one.
func (w *writer) think(id, text string) {
	names, role := []string{"REASONING_START", "REASONING_MESSAGE_START", "REASONING_MESSAGE_CONTENT"}, "reasoning"
	if w.version.before(0, 1, 14) {
		role = "assistant"
	}
	begun := w.thinking[id]
	w.thinking[id] = true
	if w.version.before(0, 1, 11) {
		names, role, id = []string{"THINKING_START", "THINKING_TEXT_MESSAGE_START", "THINKING_TEXT_MESSAGE_CONTENT"}, "", ""
	}
	if !begun {
		w.emit(event{Type: names[0], MessageID: id})
		w.emit(event{Type: names[1], MessageID: id, Role: role})
	}
	if text != "" {
		w.emit(event{Type: names[2], MessageID: id, Delta: text})
	}
}

func (w *writer) partEnd(index int, p llm.ResponsePart) {
	id := w.parts[index]
	switch p := p.(type) {
	case *llm.TextPart:
		if len(p.Origin.Details) > 0 {
			w.origin = p.Origin
		}
	case *llm.ThinkingPart:
		value := w.o.encrypt(p.Origin, p.Signature, llm.Succeeded)
		if w.version.before(0, 1, 11) {
			if w.thinking[id] {
				w.emit(event{Type: "THINKING_TEXT_MESSAGE_END"})
				w.emit(event{Type: "THINKING_END"})
			}
			return
		}
		if !w.thinking[id] {
			if value == "" {
				return
			}
			w.think(id, "") // the client attaches the value to a message
		}
		w.emit(event{Type: "REASONING_MESSAGE_END", MessageID: id})
		w.encrypted("message", id, value)
		w.emit(event{Type: "REASONING_END", MessageID: id})
	case *llm.ToolCallPart:
		w.emit(event{Type: "TOOL_CALL_END", ToolCallID: id})
		w.encrypted("tool-call", id, w.o.encrypt(p.Origin, "", llm.Succeeded))
	case *llm.NativeCallPart:
		w.emit(event{Type: "TOOL_CALL_END", ToolCallID: id})
	case *llm.NativeResultPart:
		if id, ok := w.native[p.CallID]; ok {
			r := &llm.ToolResultPart{Outcome: p.Outcome}
			if s, ok := p.Result.(string); ok {
				r.Text = s
			} else if data, err := jsonx.Marshal(p.Result); err == nil {
				r.Text = string(data)
			}
			w.result(id, r)
		}
	case *llm.SpeechPart:
		w.message = w.newID()
		w.emit(event{Type: "TEXT_MESSAGE_START", MessageID: w.message, Role: "assistant"})
		if p.Transcript != "" {
			w.emit(event{Type: "TEXT_MESSAGE_CONTENT", MessageID: w.message, Delta: p.Transcript})
		}
		w.emit(event{Type: "TEXT_MESSAGE_END", MessageID: w.message})
	case *llm.CompactionPart:
		w.message = ""
		w.activity(w.newID(), compactionActivity, compaction{p.Summary, p.Encrypted, p.Origin.Provider})
	case *llm.FilePart:
		if c := w.version.contentOf([]llm.Content{p.File}); len(c) > 0 {
			w.message = ""
			w.activity(w.newID(), fileActivity, c[0])
		}
	}
}

func (w *writer) result(callID string, r *llm.ToolResultPart) {
	content := r.Text
	if len(r.Files) > 0 {
		o := output{Result: jsontext.Value(r.Text)}
		if k := o.Result.Kind(); k != '{' && k != '[' || !o.Result.IsValid() {
			o.Result = jsonx.MustMarshal(r.Text)
		}
		for _, f := range r.Files {
			o.Files = append(o.Files, w.version.contentOf([]llm.Content{f})...)
		}
		content = string(jsonx.MustMarshal(o))
	}
	id := w.newID()
	w.emit(event{Type: "TOOL_CALL_RESULT", MessageID: id, Role: "tool", ToolCallID: callID, Content: content})
	w.encrypted("message", id, w.o.encrypt(llm.Origin{}, "", r.Outcome))
}

func (w *writer) end(in *Input, end *ui.End) {
	w.closeText()
	// Clients that do not say so refuse what is new in 1.0.
	modern := !w.version.before(1, 0, 0) && in.ProtocolVersion != "" && !parseVersion(in.ProtocolVersion).before(1, 0, 0)
	done := event{Type: "RUN_FINISHED", ThreadID: in.ThreadID, RunID: in.RunID}
	if w.o.Usage && !w.version.before(1, 0, 0) {
		done.Usage = usageOf(w.answer)
	}
	switch {
	case errors.Is(end.Err, context.Canceled):
		if modern {
			done.Outcome = &outcome{Type: "cancelled"}
		}
	case end.Err != nil:
		done = event{Type: "RUN_ERROR", Message: w.o.Text(end.Err)}
	case !w.version.before(0, 1, 19):
		done.Outcome = &outcome{Type: "success"}
		if in := w.o.interrupts(w.turn, end.Conversation, end.Waiting); len(in) > 0 {
			done.Outcome = &outcome{Type: "interrupt", Interrupts: in}
		} else if modern {
			for _, c := range end.Waiting {
				done.Outcome.Pending = append(done.Outcome.Pending, c.CallID)
			}
		}
	}
	for _, c := range end.Waiting {
		if text := w.unanswerable(c); text != "" {
			done = event{Type: "RUN_ERROR", Message: text}
		}
	}
	w.emit(done)
}

// unanswerable says why the client could not answer a call.
func (w *writer) unanswerable(c agent.PendingCall) string {
	switch {
	case strings.Contains(c.CallID, "/") && w.o.Chats == nil:
		return fmt.Sprintf("The agent %s waits for the user, which is only possible if the chats are kept on the server.", c.Agent)
	case c.Kind == tool.ForApproval && w.version.before(0, 1, 19):
		return fmt.Sprintf("The tool %s needs approval, which requires version 0.1.19 of the protocol.", c.Tool)
	}
	return ""
}

// usageOf adds up the usage of each model.
func usageOf(answer []*llm.Response) []usage {
	const limit = 1 << 53 // more is not exact in JavaScript
	type key struct{ provider, model string }
	var order []key
	sums := map[key]llm.Usage{}
	for _, r := range answer {
		k := key{r.Provider, r.Model}
		if _, ok := sums[k]; !ok {
			order = append(order, k)
		}
		sums[k] = sums[k].Add(r.Usage)
	}
	var out []usage
	for _, k := range order {
		u := sums[k]
		if u.TotalTokens() == 0 || u.TotalTokens() >= limit {
			continue
		}
		out = append(out, usage{k.provider, k.model, u.InputTokens, u.OutputTokens, u.TotalTokens(), u.ThinkingTokens, u.CacheReadTokens, u.CacheWriteTokens})
	}
	return out
}
