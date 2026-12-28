package vercel

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"net/http"
	"strconv"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// Data is application data for the front end. It becomes a part of the answer
// with the type "data-" and the name. Data with the same name and ID replaces
// what was sent before. Tools and hooks send it with [agent.Run.Emit].
//
// It is not part of the conversation: a chat that is loaded from a store does
// not have it.
type Data struct {
	Name string
	ID   string
	Data any
	// Transient data is only given to the callback onData, not kept in the answer.
	Transient bool
}

// Source is a web page or, if it has a MediaType, a document the answer is based
// on. Send it like [Data]. Sources cited by the model are sent without that.
type Source struct {
	ID        string
	URL       string
	Title     string
	MediaType string
	Filename  string
}

// File is a file for the user. Send it like [Data]. Files the model has made are
// sent without that.
type File struct{ *llm.File }

// Metadata is merged into the metadata of the answer. Send it like [Data].
type Metadata map[string]any

// EventKind implements [agent.Event].
func (*Data) EventKind() string { return "vercel_data" }

// EventKind implements [agent.Event].
func (*Source) EventKind() string { return "vercel_source" }

// EventKind implements [agent.Event].
func (File) EventKind() string { return "vercel_file" }

// EventKind implements [agent.Event].
func (Metadata) EventKind() string { return "vercel_metadata" }

// chunk is an event of the stream. The AI SDK refuses fields it does not know.
type chunk struct {
	Type             string         `json:"type"`
	ID               string         `json:"id,omitzero"`
	MessageID        string         `json:"messageId,omitzero"`
	MessageMetadata  any            `json:"messageMetadata,omitzero"`
	Delta            string         `json:"delta,omitzero"`
	ToolCallID       string         `json:"toolCallId,omitzero"`
	ToolName         string         `json:"toolName,omitzero"`
	InputTextDelta   string         `json:"inputTextDelta,omitzero"`
	Input            jsontext.Value `json:"input,omitzero"`
	Output           jsontext.Value `json:"output,omitzero"`
	ProviderExecuted bool           `json:"providerExecuted,omitzero"`
	ProviderMetadata metadata       `json:"providerMetadata,omitzero"`
	ErrorText        string         `json:"errorText,omitzero"`
	ApprovalID       string         `json:"approvalId,omitzero"`
	SourceID         string         `json:"sourceId,omitzero"`
	URL              string         `json:"url,omitzero"`
	Title            string         `json:"title,omitzero"`
	MediaType        string         `json:"mediaType,omitzero"`
	Filename         string         `json:"filename,omitzero"`
	Data             any            `json:"data,omitzero"`
	Transient        bool           `json:"transient,omitzero"`
	FinishReason     string         `json:"finishReason,omitzero"`
	Reason           string         `json:"reason,omitzero"`
}

// writer turns the events of a run into chunks.
type writer struct {
	o       *Options
	turn    *ui.Turn
	out     *ui.SSE
	version int
	gone    bool // nobody reads any more

	continued string // ID of the answer that is continued
	begun     bool
	step      bool // between start-step and finish-step
	ids       int
	parts     map[int]string // what the parts of the response are called: IDs of texts and calls
	text      string         // ID of the open text part
	citations []llm.Citation
	origin    llm.Origin // of the open text part
	sources   map[string]bool
	calls     map[string]*llm.ToolCallPart // calls of this run whose input is not complete for the client
	finish    llm.FinishReason
	answer    llm.History
}

var finishReasons = map[llm.FinishReason]string{
	"": "", llm.FinishStop: "stop", llm.FinishLength: "length", llm.FinishToolCalls: "tool-calls",
	llm.FinishContentFilter: "content-filter", llm.FinishError: "error",
}

// Write sends the answer of an agent to the client. in is the request the run was
// started with; see [Options.Start].
func (o *Options) Write[O any](w http.ResponseWriter, in *Request, s *agent.Stream[O]) {
	w.Header().Set("X-Vercel-Ai-Ui-Message-Stream", "v1")
	out := o.SSE(w)
	defer out.Close()

	sw := &writer{o: o, turn: in.turn, out: out, version: cmp.Or(o.Version, 6), sources: map[string]bool{}, parts: map[int]string{}, calls: map[string]*llm.ToolCallPart{}}
	if sw.turn == nil {
		sw.turn = &ui.Turn{Chat: in.ID}
	}
	if n := len(in.Messages); n > 0 && in.Messages[n-1].Role == "assistant" {
		// With another ID the front end would show the message twice.
		sw.continued = in.Messages[n-1].ID
	}
	for ev := range o.Events(sw.turn, s) {
		sw.event(ev)
		if sw.gone {
			return
		}
	}
	out.SendRaw("[DONE]")
}

func (w *writer) send(c chunk) {
	if !w.gone {
		w.gone = w.out.Send(c) != nil
	}
}

func (w *writer) newID() string { w.ids++; return strconv.Itoa(w.ids) }

func (w *writer) begin(runID string) {
	if !w.begun {
		w.begun = true
		w.send(chunk{Type: "start", MessageID: cmp.Or(w.continued, runID)})
	}
}

// closeText ends the text part. Text parts that follow each other are sent as
// one, so this is only known when something else happens.
func (w *writer) closeText() {
	if w.text == "" {
		return
	}
	w.send(chunk{Type: "text-end", ID: w.text, ProviderMetadata: w.o.carry(w.origin, "")})
	w.text, w.origin = "", llm.Origin{}
	for _, s := range newSources(w.citations, w.sources) {
		w.send(sourceChunk(&s))
	}
	w.citations = nil
}

func (w *writer) event(ev agent.Event) {
	switch ev := ev.(type) {
	case *agent.RunStarted:
		w.begin(ev.RunID)
	case *agent.RequestStarted:
		w.closeText()
		if w.step {
			w.send(chunk{Type: "finish-step"})
		}
		w.step = true
		w.send(chunk{Type: "start-step"})
	case *llm.PartStart:
		w.partStart(ev.Index, ev.Part)
	case *llm.PartDelta:
		w.partDelta(ev)
	case *llm.PartEnd:
		w.partEnd(ev.Index, ev.Part)
	case *agent.ResponseReceived:
		w.closeText()
		w.finish = ev.Response.FinishReason
		w.answer = append(w.answer, ev.Response)
	case *agent.ResponseRejected:
		w.send(chunk{Type: rejectedData, Data: map[string]string{"reason": ev.Reason}})
	case *agent.ToolStarted:
		w.input(&llm.ToolCallPart{Tool: ev.Tool, CallID: ev.CallID, Args: ev.Args})
	case *agent.ToolFinished:
		w.result(ev.Result)
	case *agent.MessageDelivered:
		var parts []Part
		for _, p := range ev.Parts {
			if u, ok := p.(*llm.UserPart); ok && u.Author == "" {
				parts = append(parts, contentParts(u.Content)...)
			}
		}
		if len(parts) > 0 {
			w.send(chunk{Type: messageData, ID: ev.ID, Data: Message{ID: ev.ID, Role: "user", Parts: parts}})
		}
	case *Data:
		data := ev.Data
		if data == nil {
			data = jsontext.Value("null")
		}
		w.send(chunk{Type: "data-" + ev.Name, ID: ev.ID, Data: data, Transient: ev.Transient})
	case *Source:
		w.send(sourceChunk(ev))
	case File:
		w.file(ev.File)
	case Metadata:
		w.send(chunk{Type: "message-metadata", MessageMetadata: ev})
	case *ui.End:
		w.end(ev)
	}
}

func sourceChunk(s *Source) chunk {
	if s.MediaType != "" {
		return chunk{Type: "source-document", SourceID: s.ID, MediaType: s.MediaType, Title: cmp.Or(s.Title, s.Filename, s.ID), Filename: s.Filename}
	}
	return chunk{Type: "source-url", SourceID: cmp.Or(s.ID, s.URL), URL: s.URL, Title: s.Title}
}

func (w *writer) file(f *llm.File) {
	if p, ok := filePart(f); ok {
		w.send(chunk{Type: "file", URL: p.URL, MediaType: p.MediaType})
	}
}

func (w *writer) partStart(index int, p llm.ResponsePart) {
	if _, ok := p.(*llm.TextPart); !ok {
		w.closeText()
	}
	switch p := p.(type) {
	case *llm.TextPart:
		if w.text == "" {
			w.text = w.newID()
			w.send(chunk{Type: "text-start", ID: w.text})
		}
		w.parts[index] = w.text
		w.partDelta(&llm.PartDelta{Index: index, Text: p.Text})
	case *llm.ThinkingPart:
		w.parts[index] = w.newID()
		w.send(chunk{Type: "reasoning-start", ID: w.parts[index]})
		w.partDelta(&llm.PartDelta{Index: index, Thinking: p.Text})
	case *llm.ToolCallPart:
		w.parts[index], w.calls[p.CallID] = p.CallID, p
		w.send(chunk{Type: "tool-input-start", ToolCallID: p.CallID, ToolName: p.Tool})
		w.partDelta(&llm.PartDelta{Index: index, Args: p.Args})
	case *llm.NativeCallPart:
		w.parts[index] = p.CallID
		w.send(chunk{Type: "tool-input-start", ToolCallID: p.CallID, ToolName: p.Tool, ProviderExecuted: true})
		w.partDelta(&llm.PartDelta{Index: index, Args: p.Args})
	}
}

func (w *writer) partDelta(d *llm.PartDelta) {
	id := w.parts[d.Index]
	switch {
	case d.Text != "":
		w.send(chunk{Type: "text-delta", ID: id, Delta: d.Text})
	case d.Thinking != "":
		w.send(chunk{Type: "reasoning-delta", ID: id, Delta: d.Thinking})
	case d.Args != "":
		w.send(chunk{Type: "tool-input-delta", ToolCallID: id, InputTextDelta: d.Args})
	}
}

func (w *writer) partEnd(index int, p llm.ResponsePart) {
	switch p := p.(type) {
	case *llm.TextPart:
		w.citations = append(w.citations, p.Citations...)
		w.origin = p.Origin
	case *llm.ThinkingPart:
		w.send(chunk{Type: "reasoning-end", ID: w.parts[index], ProviderMetadata: w.o.carry(p.Origin, p.Signature)})
	case *llm.ToolCallPart:
		w.calls[p.CallID] = p
	case *llm.NativeCallPart:
		w.send(chunk{Type: "tool-input-available", ToolCallID: p.CallID, ToolName: p.Tool, Input: object(p.Args), ProviderExecuted: true})
	case *llm.NativeResultPart:
		w.output(nativeResult(p), true)
	case *llm.SpeechPart:
		id := w.newID()
		w.send(chunk{Type: "text-start", ID: id})
		w.send(chunk{Type: "text-delta", ID: id, Delta: p.Transcript})
		w.send(chunk{Type: "text-end", ID: id})
	case *llm.FilePart:
		w.file(p.File)
	case *llm.CompactionPart:
		w.send(chunk{Type: compactionData, Data: compactionOf(p)})
	}
}

// input tells the client that the arguments of a call are complete and valid.
func (w *writer) input(c *llm.ToolCallPart) {
	call := chunk{Type: "tool-input-available", ToolCallID: c.CallID, ToolName: c.Tool, Input: c.Object()}
	if streamed := w.calls[c.CallID]; streamed != nil {
		call.ProviderMetadata = w.o.carry(streamed.Origin, "")
		delete(w.calls, c.CallID)
	}
	w.send(call)
}

func (w *writer) result(r *llm.ToolResultPart) {
	if c := w.calls[r.CallID]; c != nil {
		// The call was not executed. Saying that its input is available would
		// make a front end execute it that has a tool of the same name.
		if w.version >= 6 && !w.declined(r) {
			delete(w.calls, r.CallID)
			w.send(chunk{Type: "tool-input-error", ToolCallID: r.CallID, ToolName: r.Tool, Input: c.Object(), ErrorText: cmp.Or(r.Text, "failed"), ProviderMetadata: w.o.carry(c.Origin, "")})
			return
		}
		w.input(c)
	}
	w.output(r, false)
}

// declined reports whether the user has declined a call. The front end knows the
// reason then. If a policy has refused a call, the reason has to be sent, which
// only an error can do.
func (w *writer) declined(r *llm.ToolResultPart) bool {
	_, answered := w.turn.Answers[r.CallID]
	return answered && r.Outcome == llm.Denied
}

func (w *writer) output(r *llm.ToolResultPart, native bool) {
	switch {
	case w.version >= 6 && w.declined(r):
		w.send(chunk{Type: "tool-output-denied", ToolCallID: r.CallID})
	case r.Outcome == llm.Succeeded || r.Outcome == llm.Skipped:
		w.send(chunk{Type: "tool-output-available", ToolCallID: r.CallID, Output: encodeOutput(r), ProviderExecuted: native})
	default:
		w.send(chunk{Type: "tool-output-error", ToolCallID: r.CallID, ErrorText: cmp.Or(r.Text, "failed"), ProviderExecuted: native})
	}
}

// pending tells the front end what a call that waits is about.
type pending struct {
	ToolCallID string         `json:"toolCallId"`
	Kind       tool.PauseKind `json:"kind"`
	Agent      string         `json:"agent,omitzero"`
	Meta       map[string]any `json:"meta,omitempty"`
	// Elsewhere says that the result does not come from the front end.
	Elsewhere bool `json:"elsewhere,omitzero"`
}

// pendingOf returns what there is to tell about a call that waits.
func pendingOf(c agent.PendingCall) (p pending, ok bool) {
	return pending{c.CallID, c.Kind, c.Agent, c.Meta, !c.ByClient()}, len(c.Meta) > 0 || c.Agent != "" || !c.ByClient()
}

func (w *writer) end(end *ui.End) {
	w.begin("")
	w.closeText()
	err := end.Err
	if err == nil {
		w.announce(end.Waiting)
		if m := w.o.metadata(w.answer); m != nil {
			w.send(chunk{Type: "message-metadata", MessageMetadata: m})
		}
		err = w.wait(end.Waiting)
	}
	reason := cmp.Or(finishReasons[w.finish], "other")
	if w.finish == "" {
		reason = ""
	}
	switch {
	case err == nil:
	case errors.Is(err, llm.ErrContentFiltered):
		reason = "content-filter"
	case errors.Is(err, context.Canceled):
		w.send(chunk{Type: "abort", Reason: w.o.Text(err)})
		reason = "aborted"
	default:
		w.send(chunk{Type: "error", ErrorText: w.o.Text(err)})
		reason = "error"
	}
	if w.step {
		w.send(chunk{Type: "finish-step"})
	}
	if reason != "aborted" {
		w.send(chunk{Type: "finish", FinishReason: reason})
	}
}

// announce completes the calls that wait. They can be executed by the client, or
// shown to the user.
func (w *writer) announce(calls []agent.PendingCall) {
	for _, c := range calls {
		if w.calls[c.CallID] != nil {
			w.input(&llm.ToolCallPart{Tool: c.Tool, CallID: c.CallID, Args: string(c.Args)})
		}
		if p, ok := pendingOf(c); ok {
			w.send(chunk{Type: pendingData, ID: c.CallID, Data: p})
		}
	}
}

// wait asks for approval of the calls that need it.
func (w *writer) wait(calls []agent.PendingCall) error {
	for _, c := range calls {
		switch {
		case strings.Contains(c.CallID, "/") && w.o.Chats == nil:
			return ui.Refuse(http.StatusNotImplemented, "The agent %s waits for the user, which is only possible if the chats are kept on the server.", c.Agent)
		case c.Kind != tool.ForApproval:
		case w.version < 6:
			return ui.Refuse(http.StatusNotImplemented, "The tool %s needs approval, which requires version 6 of the AI SDK.", c.Tool)
		default:
			w.send(chunk{Type: "tool-approval-request", ApprovalID: w.o.Token(w.turn, c), ToolCallID: c.CallID})
		}
	}
	return nil
}
