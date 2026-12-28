package vercel

import (
	"cmp"
	"encoding/json/jsontext"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// Message is a UIMessage of the AI SDK.
type Message struct {
	ID       string `json:"id"`
	Role     string `json:"role"` // system, user or assistant
	Metadata any    `json:"metadata,omitzero"`
	Parts    []Part `json:"parts"`
}

// Part is a part of a [Message]. Which fields are set depends on the type, as
// described in the documentation of UIMessage.
type Part struct {
	// Type is text, reasoning, source-url, source-document, file, step-start,
	// dynamic-tool, or begins with "tool-" or "data-".
	Type  string `json:"type"`
	State string `json:"state,omitzero"`

	Text *string `json:"text,omitzero"` // of text and reasoning

	// The fields of tool calls. Input and Output hold any JSON value.
	ToolName         string         `json:"toolName,omitzero"`
	ToolCallID       string         `json:"toolCallId,omitzero"`
	Input            jsontext.Value `json:"input,omitzero"`
	RawInput         jsontext.Value `json:"rawInput,omitzero"`
	Output           jsontext.Value `json:"output,omitzero"`
	ErrorText        string         `json:"errorText,omitzero"`
	ProviderExecuted bool           `json:"providerExecuted,omitzero"`
	Approval         *Approval      `json:"approval,omitzero"`

	// The fields of files and sources.
	URL       string `json:"url,omitzero"`
	MediaType string `json:"mediaType,omitzero"`
	Filename  string `json:"filename,omitzero"`
	SourceID  string `json:"sourceId,omitzero"`
	Title     string `json:"title,omitzero"`

	// The fields of application data.
	ID   string         `json:"id,omitzero"`
	Data jsontext.Value `json:"data,omitzero"`

	ProviderMetadata     metadata `json:"providerMetadata,omitzero"`
	CallProviderMetadata metadata `json:"callProviderMetadata,omitzero"`
}

// Approval is the state of a tool call that needs approval.
type Approval struct {
	ID       string `json:"id"`
	Approved *bool  `json:"approved,omitzero"`
	Reason   string `json:"reason,omitzero"`
}

// metadata carries what a provider needs to see again, such as the signature of
// its reasoning, through a client that holds the conversation.
type metadata struct {
	Dachs *origin `json:"dachs,omitzero"`
}

type origin struct {
	Provider  string         `json:"provider,omitzero"`
	Signature string         `json:"signature,omitzero"`
	Details   map[string]any `json:"details,omitempty"`
}

func (m metadata) origin() llm.Origin {
	if m.Dachs == nil {
		return llm.Origin{}
	}
	return llm.Origin{Provider: m.Dachs.Provider, Details: m.Dachs.Details}
}

// UnmarshalJSON accepts parts of types this package does not know, whatever they
// contain.
func (p *Part) UnmarshalJSON(data []byte) error {
	type plain Part
	*p = Part{}
	err := jsonx.Unmarshal(data, (*plain)(p))
	if err != nil {
		var known struct {
			Type string `json:"type"`
		}
		if jsonx.Unmarshal(data, &known) != nil || known.Type == "" || p.toolName() != "" ||
			slices.Contains([]string{"text", "reasoning", "file", "dynamic-tool"}, known.Type) || strings.HasPrefix(known.Type, "tool-") {
			return err
		}
		*p = Part{Type: known.Type}
	}
	return nil
}

func (p *Part) toolName() string {
	if p.Type == "dynamic-tool" {
		return p.ToolName
	}
	name, ok := strings.CutPrefix(p.Type, "tool-")
	if !ok {
		return ""
	}
	return name
}

const (
	compactionData = "data-compaction"
	messageData    = "data-user-message"
	rejectedData   = "data-response-rejected"
	pendingData    = "data-pending"
)

type compaction struct {
	Summary   string `json:"summary,omitzero"`
	Encrypted string `json:"encrypted,omitzero"`
	Provider  string `json:"provider,omitzero"`
}

// History translates messages of the AI SDK. It believes everything the messages
// say; [Options.Start] does not.
func History(messages []Message) (llm.History, error) {
	h, _, err := load(messages)
	return h, err
}

// load translates messages. It also returns what the user has decided about the
// tool calls of the last response.
func load(messages []Message) (llm.History, map[string]ui.Answer, error) {
	var h llm.History
	var answers map[string]ui.Answer
	for _, m := range messages {
		switch m.Role {
		case "system":
			var text []string
			for _, p := range m.Parts {
				if p.Type == "text" && p.Text != nil {
					text = append(text, *p.Text)
				}
			}
			h = append(h, &llm.Request{Parts: []llm.RequestPart{&llm.SystemPart{Text: strings.Join(text, "\n")}}})
		case "user":
			r := &llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: content(m.Parts)}}}
			ui.SetMessageID(r, m.ID)
			h = append(h, r)
		case "assistant":
			resp, results := &llm.Response{}, &llm.Request{}
			finish := func() {
				if len(resp.Parts) > 0 {
					h = append(h, resp)
				}
				if len(results.Parts) > 0 {
					h = append(h, results)
				}
				resp, results = &llm.Response{}, &llm.Request{}
			}
			for _, p := range m.Parts {
				if p.Type == "step-start" {
					finish()
					continue
				}
				if p.Type == messageData {
					var user Message
					if err := jsonx.Unmarshal(p.Data, &user); err != nil {
						return nil, nil, ui.Refuse(http.StatusBadRequest, "A message is malformed: %v", err)
					}
					finish()
					h = append(h, &llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: content(user.Parts)}}})
					continue
				}
				if len(resp.Parts) == 0 {
					answers = nil // only those to the last response matter
				}
				part, result, err := p.load()
				if err != nil {
					return nil, nil, err
				}
				if part != nil {
					resp.Parts = append(resp.Parts, part)
				}
				if result != nil {
					results.Parts = append(results.Parts, result)
				}
				if a := p.Approval; a != nil && p.State == "approval-responded" && a.Approved != nil {
					d := agent.Deny(a.Reason)
					if *a.Approved {
						d = agent.Approve()
					}
					if _, twice := answers[p.ToolCallID]; twice {
						return nil, nil, ui.Refuse(http.StatusBadRequest, "The tool call %q is decided about twice.", p.ToolCallID)
					}
					if answers == nil {
						answers = map[string]ui.Answer{}
					}
					answers[p.ToolCallID] = ui.Answer{Decision: d, Token: a.ID}
				}
			}
			finish()
		default:
			return nil, nil, ui.Refuse(http.StatusBadRequest, "The role %q is unknown.", m.Role)
		}
	}
	return h, answers, nil
}

func content(parts []Part) []llm.Content {
	var c []llm.Content
	for _, p := range parts {
		switch {
		case p.Type == "text" && p.Text != nil && *p.Text != "":
			c = append(c, llm.Text(*p.Text))
		case p.Type == "file":
			c = append(c, p.file())
		}
	}
	return c
}

func (p *Part) file() *llm.File {
	f := llm.FileURL(p.URL)
	f.MediaType = cmp.Or(p.MediaType, f.MediaType)
	f.Name = cmp.Or(p.Filename, f.Name)
	return f
}

func (p *Part) load() (llm.ResponsePart, *llm.ToolResultPart, error) {
	text := ""
	if p.Text != nil {
		text = *p.Text
	}
	switch p.Type {
	case "text":
		if text == "" {
			return nil, nil, nil
		}
		return &llm.TextPart{Text: text, Origin: p.ProviderMetadata.origin()}, nil, nil
	case "reasoning":
		part := &llm.ThinkingPart{Text: text, Origin: p.ProviderMetadata.origin()}
		if m := p.ProviderMetadata.Dachs; m != nil {
			part.Signature = m.Signature
		}
		if text == "" && part.Signature == "" {
			return nil, nil, nil
		}
		return part, nil, nil
	case "file":
		return &llm.FilePart{File: p.file(), Origin: p.ProviderMetadata.origin()}, nil, nil
	case compactionData:
		var c compaction
		if err := jsonx.Unmarshal(p.Data, &c); err != nil {
			return nil, nil, ui.Refuse(http.StatusBadRequest, "A message is malformed: %v", err)
		}
		return &llm.CompactionPart{Summary: c.Summary, Encrypted: c.Encrypted, Origin: llm.Origin{Provider: c.Provider}}, nil, nil
	}
	name := p.toolName()
	if name == "" || p.ProviderExecuted || p.State == "input-streaming" {
		return nil, nil, nil
	}
	if p.ToolCallID == "" {
		return nil, nil, ui.Refuse(http.StatusBadRequest, "A call of the tool %q has no ID.", name)
	}
	args := string(p.Input)
	if args == "" || args == "null" {
		args = string(p.RawInput)
		if p.RawInput.Kind() == '"' {
			jsonx.Unmarshal(p.RawInput, &args)
		}
	}
	call := &llm.ToolCallPart{Tool: name, CallID: p.ToolCallID, Args: cmp.Or(args, "{}"), Origin: p.CallProviderMetadata.origin()}
	result := &llm.ToolResultPart{Tool: name, CallID: p.ToolCallID}
	switch p.State {
	case "output-available":
		result.Text, result.Files = loadOutput(p.Output)
	case "output-error":
		result.Outcome, result.Text = llm.Failed, p.ErrorText
	case "output-denied":
		result.Outcome, result.Text = llm.Denied, "The user declined this tool call."
		if p.Approval != nil && p.Approval.Reason != "" {
			result.Text = p.Approval.Reason
		}
	default:
		return call, nil, nil
	}
	return call, result, nil
}

// output is how a result with files is sent.
type output struct {
	Result jsontext.Value `json:"result"`
	Files  []Part         `json:"files"`
}

// encodeOutput returns the result of a tool for the client: objects and arrays as
// they are, everything else as a string.
func encodeOutput(r *llm.ToolResultPart) jsontext.Value {
	out := jsontext.Value(strings.TrimSpace(r.Text))
	if k := out.Kind(); k != '{' && k != '[' || !out.IsValid() {
		out = jsonx.MustMarshal(r.Text)
	}
	if len(r.Files) == 0 {
		return out
	}
	o := output{Result: out}
	for _, f := range r.Files {
		if p, ok := filePart(f); ok {
			o.Files = append(o.Files, p)
		}
	}
	return jsonx.MustMarshal(o)
}

func loadOutput(v jsontext.Value) (string, []*llm.File) {
	var files []*llm.File
	var o output
	if v.Kind() == '{' && jsonx.Unmarshal(v, &o, jsonx.Strict) == nil && len(o.Files) > 0 && o.Result != nil {
		v = o.Result
		for _, p := range o.Files {
			files = append(files, p.file())
		}
	}
	if v.Kind() == '"' {
		var s string
		jsonx.Unmarshal(v, &s)
		return s, files
	}
	return string(v), files
}

// filePart returns a part for a file unless only its provider can read it.
func filePart(f *llm.File) (Part, bool) {
	p := Part{Type: "file", URL: f.URL, MediaType: cmp.Or(f.MediaType, "application/octet-stream"), Filename: f.Name}
	if len(f.Data) > 0 {
		p.URL = f.DataURL()
	}
	return p, p.URL != ""
}

// Messages translates a conversation for the front end, for example to show a
// stored chat:
//
//	c, err := chats.Load(ctx, user, id)
//	...
//	ui.WriteJSON(w, http.StatusOK, o.Messages(user, c.Conversation))
//
// System prompts, and what else the user has not seen, are left out.
func (o *Options) Messages(owner string, c agent.Conversation) []Message {
	var (
		out     = []Message{}
		answer  *Message    // the assistant's message that is being put together
		history llm.History // what it consists of
		tools   = map[string]int{}
		turn    = &ui.Turn{Owner: owner, Chat: c.ID}
		waiting = map[string]agent.PendingCall{}
	)
	for _, p := range ui.Waiting(c) {
		waiting[p.CallID] = p
	}
	last := c.Messages.LastResponse()
	finish := func() {
		if answer == nil {
			return
		}
		if len(answer.Parts) > 0 {
			answer.Metadata = o.metadata(history)
			out = append(out, *answer)
		}
		answer, history, tools = nil, nil, map[string]int{}
	}
	for i, m := range c.Messages {
		switch m := m.(type) {
		case *llm.Response:
			if answer == nil {
				answer = &Message{ID: cmp.Or(m.RunID, fmt.Sprint("message-", i)), Role: "assistant", Parts: []Part{}}
			}
			history = append(history, m)
			parts := o.responseParts(m)
			if len(parts) == 0 {
				continue
			}
			answer.Parts = append(answer.Parts, Part{Type: "step-start"})
			for _, p := range parts {
				call, isCall := waiting[p.ToolCallID]
				if name := p.toolName(); isCall && name != "" && m == last {
					o.wait(turn, &p, call)
				} else if name != "" && o.Sees(name) == ui.Private {
					continue
				}
				if p.ToolCallID != "" {
					tools[p.ToolCallID] = len(answer.Parts)
				}
				answer.Parts = append(answer.Parts, p)
			}
		case *llm.Request:
			user := Message{ID: cmp.Or(ui.MessageID(m), fmt.Sprint("message-", i)), Role: "user"}
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.SystemPart:
					if o.AllowSystem {
						finish()
						out = append(out, Message{ID: fmt.Sprint("system-", i), Role: "system", Parts: []Part{textPart(p.Text)}})
					}
				case *llm.ToolResultPart:
					if at, ok := tools[p.CallID]; ok && answer != nil {
						o.settle(&answer.Parts[at], p)
						history = append(history, m)
					}
				case *llm.UserPart:
					if p.Author == "" {
						user.Parts = append(user.Parts, contentParts(p.Content)...)
					}
				}
			}
			if len(user.Parts) > 0 {
				finish()
				out = append(out, user)
			}
		}
	}
	if answer != nil {
		for _, p := range ui.Waiting(c) {
			if _, shown := tools[p.CallID]; !shown {
				part := Part{Type: "tool-" + p.Tool, ToolCallID: p.CallID}
				o.wait(turn, &part, p)
				answer.Parts = append(answer.Parts, part)
			}
			if about, ok := pendingOf(p); ok {
				answer.Parts = append(answer.Parts, Part{Type: pendingData, ID: p.CallID, Data: jsonx.MustMarshal(about)})
			}
		}
		finish()
	}
	return out
}

func (o *Options) metadata(answer llm.History) any {
	if o.Metadata != nil {
		return o.Metadata(answer)
	}
	if r := answer.LastResponse(); r != nil && !r.Time.IsZero() {
		return map[string]string{"time": r.Time.UTC().Format(time.RFC3339Nano)}
	}
	return nil
}

func textPart(s string) Part { return Part{Type: "text", Text: &s, State: "done"} }

func contentParts(content []llm.Content) []Part {
	var parts []Part
	for _, c := range content {
		switch c := c.(type) {
		case llm.Text:
			parts = append(parts, textPart(string(c)))
		case *llm.File:
			if p, ok := filePart(c); ok {
				parts = append(parts, p)
			}
		}
	}
	return parts
}

// responseParts translates a response. Calls get the state they have without a
// result.
func (o *Options) responseParts(r *llm.Response) []Part {
	var parts []Part
	sources := map[string]bool{}
	native := map[string]int{}
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.TextPart:
			t := textPart(p.Text)
			t.ProviderMetadata = o.carry(p.Origin, "")
			parts = append(parts, t)
			for _, s := range newSources(p.Citations, sources) {
				parts = append(parts, Part{Type: "source-url", SourceID: s.ID, URL: s.URL, Title: s.Title})
			}
		case *llm.ThinkingPart:
			t := textPart(p.Text)
			t.Type, t.ProviderMetadata = "reasoning", o.carry(p.Origin, p.Signature)
			parts = append(parts, t)
		case *llm.SpeechPart:
			parts = append(parts, textPart(p.Transcript))
		case *llm.FilePart:
			if f, ok := filePart(p.File); ok {
				f.ProviderMetadata = o.carry(p.Origin, "")
				parts = append(parts, f)
			}
		case *llm.CompactionPart:
			parts = append(parts, Part{Type: compactionData, Data: jsonx.MustMarshal(compactionOf(p))})
		case *llm.ToolCallPart:
			parts = append(parts, Part{
				Type: "tool-" + p.Tool, ToolCallID: p.CallID, Input: p.Object(), CallProviderMetadata: o.carry(p.Origin, ""),
				State: "output-error", ErrorText: llm.AbortedText,
			})
		case *llm.NativeCallPart:
			native[p.CallID] = len(parts)
			parts = append(parts, Part{Type: "tool-" + p.Tool, ToolCallID: p.CallID, ProviderExecuted: true, State: "input-available", Input: object(p.Args)})
		case *llm.NativeResultPart:
			if at, ok := native[p.CallID]; ok {
				o.settle(&parts[at], nativeResult(p))
			}
		}
	}
	return parts
}

func object(args string) jsontext.Value { return (&llm.ToolCallPart{Args: args}).Object() }

func compactionOf(p *llm.CompactionPart) compaction {
	return compaction{Summary: p.Summary, Encrypted: p.Encrypted, Provider: p.Origin.Provider}
}

func nativeResult(p *llm.NativeResultPart) *llm.ToolResultPart {
	r := &llm.ToolResultPart{Tool: p.Tool, CallID: p.CallID, Outcome: p.Outcome}
	if s, ok := p.Result.(string); ok {
		r.Text = s
	} else if data, err := jsonx.Marshal(p.Result); err == nil {
		r.Text = string(data)
	}
	return r
}

// carry returns what the client has to send back for the provider. That is only
// needed if the client holds the conversation.
func (o *Options) carry(from llm.Origin, signature string) metadata {
	from = ui.Portable(from)
	if o.Chats != nil || signature == "" && len(from.Details) == 0 {
		return metadata{}
	}
	return metadata{&origin{Provider: from.Provider, Signature: signature, Details: from.Details}}
}

// settle puts a result into the part of its call.
func (o *Options) settle(p *Part, r *llm.ToolResultPart) {
	p.ErrorText = ""
	if o.Sees(p.toolName()) != ui.Public {
		r = &llm.ToolResultPart{Outcome: r.Outcome, Text: ui.RedactedText}
	}
	switch r.Outcome {
	case llm.Succeeded, llm.Skipped:
		p.State, p.Output = "output-available", encodeOutput(r)
	case llm.Denied:
		if o.Version == 5 {
			p.State, p.ErrorText = "output-error", r.Text
			return
		}
		p.State, p.Approval = "output-denied", &Approval{ID: p.ToolCallID, Approved: new(false), Reason: r.Text}
	default:
		p.State, p.ErrorText = "output-error", cmp.Or(r.Text, "failed")
	}
}

// wait puts a call that waits for the user into the part of the call.
func (o *Options) wait(t *ui.Turn, p *Part, c agent.PendingCall) {
	p.State, p.ErrorText, p.Input = "input-available", "", jsontext.Value(c.Args)
	if c.Kind == tool.ForApproval && o.Version != 5 {
		p.State, p.Approval = "approval-requested", &Approval{ID: o.Token(t, c)}
	}
}

// newSources returns the sources that are not in seen yet, and adds them.
func newSources(citations []llm.Citation, seen map[string]bool) []Source {
	var out []Source
	for _, c := range citations {
		if c.URL != "" && !seen[c.URL] {
			seen[c.URL] = true
			out = append(out, Source{ID: c.URL, URL: c.URL, Title: c.Title})
		}
	}
	return out
}
