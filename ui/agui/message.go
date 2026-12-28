package agui

import (
	"cmp"
	"encoding/base64"
	"encoding/json/jsontext"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/ui"
)

// Message is a message of the protocol. Which fields are set depends on the role.
type Message struct {
	ID string `json:"id"`
	// Role is user, assistant, tool, reasoning, activity, system or developer.
	Role string `json:"role"`
	Name string `json:"name,omitzero"`
	// Content is a string or, from users, a list of [Content]. That of an
	// activity is an object.
	Content jsontext.Value `json:"content,omitzero"`

	ToolCalls    []ToolCall `json:"toolCalls,omitempty"`     // of an assistant
	ToolCallID   string     `json:"toolCallId,omitzero"`     // of a tool's result
	Error        string     `json:"error,omitzero"`          // of a tool's result
	ActivityType string     `json:"activityType,omitzero"`   // of an activity
	Encrypted    string     `json:"encryptedValue,omitzero"` // for the server only
}

// ToolCall is a call made by an assistant.
type ToolCall struct {
	ID        string   `json:"id"`
	Type      string   `json:"type"` // "function"
	Function  Function `json:"function"`
	Encrypted string   `json:"encryptedValue,omitzero"`
}

// Function is what a [ToolCall] calls.
type Function struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"` // JSON
}

// Content is a part of a message.
type Content struct {
	Type     string         `json:"type"` // text, image, audio, video or document
	Text     *string        `json:"text,omitzero"`
	Source   *Source        `json:"source,omitzero"`
	Metadata jsontext.Value `json:"metadata,omitzero"`

	// Before version 0.1.15 all files had the type "binary" and these fields.
	MimeType string `json:"mimeType,omitzero"`
	Data     string `json:"data,omitzero"` // base64
	URL      string `json:"url,omitzero"`
	ID       string `json:"id,omitzero"`
	Filename string `json:"filename,omitzero"`
}

// Source is where a file in a message is.
type Source struct {
	Type     string `json:"type"`  // data, url or file
	Value    string `json:"value"` // base64, a URL, or an ID
	MimeType string `json:"mimeType,omitzero"`
	Provider string `json:"provider,omitzero"` // of an ID
}

var roles = []string{"user", "assistant", "tool", "reasoning", "activity", "system", "developer"}

// UnmarshalJSON accepts messages with roles this package does not know, whatever
// they contain.
func (m *Message) UnmarshalJSON(data []byte) error {
	type plain Message
	*m = Message{}
	err := jsonx.Unmarshal(data, (*plain)(m))
	if err != nil {
		var other struct {
			Role string `json:"role"`
		}
		if jsonx.Unmarshal(data, &other) != nil || other.Role == "" || slices.Contains(roles, other.Role) {
			return err
		}
		*m = Message{Role: other.Role}
	}
	return nil
}

const (
	compactionActivity = "dachs_compaction"
	fileActivity       = "dachs_file"
	messageActivity    = "dachs_user_message"
	rejectedEvent      = "dachs_response_rejected"
	nativePrefix       = "dachs|"
)

type compaction struct {
	Summary   string `json:"summary,omitzero"`
	Encrypted string `json:"encrypted,omitzero"`
	Provider  string `json:"provider,omitzero"`
}

type steered struct {
	Messages []Message `json:"messages"`
}

// encrypted is what the server needs to see again of a message it does not keep.
type encrypted struct {
	Dachs struct {
		Provider  string         `json:"provider,omitzero"`
		Signature string         `json:"signature,omitzero"`
		Details   map[string]any `json:"details,omitempty"`
		Outcome   llm.Outcome    `json:"outcome,omitzero"`
	} `json:"dachs"`
}

func decrypt(s string) (e encrypted) {
	if jsonx.Unmarshal([]byte(s), &e) != nil {
		return encrypted{} // written by somebody else
	}
	return e
}

func (e *encrypted) origin() llm.Origin {
	return llm.Origin{Provider: e.Dachs.Provider, Details: e.Dachs.Details}
}

// encrypt returns the value of encryptedValue, or "" if there is nothing to say.
func (o *Options) encrypt(from llm.Origin, signature string, outcome llm.Outcome) string {
	from = ui.Portable(from)
	if o.Chats != nil || signature == "" && len(from.Details) == 0 && outcome == llm.Succeeded {
		return ""
	}
	var e encrypted
	e.Dachs.Provider, e.Dachs.Signature, e.Dachs.Details, e.Dachs.Outcome = from.Provider, signature, from.Details, outcome
	return string(jsonx.MustMarshal(e))
}

// History translates messages of the protocol. It believes everything the
// messages say; [Options.Start] does not.
func History(messages []Message) (llm.History, error) {
	var h llm.History
	tools := map[string]string{} // names by call ID
	respond := func(parts ...llm.ResponsePart) {
		if len(h) > 0 {
			if r, ok := h[len(h)-1].(*llm.Response); ok {
				r.Parts = append(r.Parts, parts...)
				return
			}
		}
		h = append(h, &llm.Response{Parts: parts})
	}
	for _, m := range messages {
		if !slices.Contains(roles, m.Role) || strings.HasPrefix(m.ToolCallID, nativePrefix) {
			continue
		}
		var content []llm.Content
		var err error
		if m.Role != "activity" {
			if content, err = m.content(); err != nil {
				return nil, err
			}
		}
		e := decrypt(m.Encrypted)
		switch m.Role {
		case "user":
			if len(content) > 0 {
				r := &llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: content}}}
				ui.SetMessageID(r, m.ID)
				h = append(h, r)
			}
		case "system", "developer":
			h = append(h, &llm.Request{Parts: []llm.RequestPart{&llm.SystemPart{Text: join(content)}}})
		case "reasoning":
			if s := join(content); s != "" || e.Dachs.Signature != "" {
				respond(&llm.ThinkingPart{Text: s, Signature: e.Dachs.Signature, Origin: e.origin()})
			}
		case "assistant":
			if s := join(content); s != "" {
				respond(&llm.TextPart{Text: s, Origin: e.origin()})
			}
			for _, c := range m.ToolCalls {
				if strings.HasPrefix(c.ID, nativePrefix) {
					continue
				}
				if c.ID == "" || c.Function.Name == "" {
					return nil, ui.Refuse(http.StatusBadRequest, "A tool call has no ID or no name.")
				}
				tools[c.ID] = c.Function.Name
				e := decrypt(c.Encrypted)
				respond(&llm.ToolCallPart{Tool: c.Function.Name, CallID: c.ID, Args: cmp.Or(c.Function.Arguments, "{}"), Origin: e.origin()})
			}
		case "tool":
			r := &llm.ToolResultPart{Tool: tools[m.ToolCallID], CallID: m.ToolCallID, Text: join(content), Outcome: e.Dachs.Outcome}
			for _, c := range content {
				if f, ok := c.(*llm.File); ok {
					r.Files = append(r.Files, f)
				}
			}
			var o output
			if text := jsontext.Value(r.Text); text.Kind() == '{' && jsonx.Unmarshal(text, &o, jsonx.Strict) == nil && len(o.Files) > 0 {
				r.Text = textOf(o.Result)
				for _, c := range o.Files {
					f, err := c.file()
					if err != nil {
						return nil, err
					}
					r.Files = append(r.Files, f)
				}
			}
			switch r.Outcome {
			case llm.Failed, llm.Denied, llm.Retried, llm.Skipped, llm.Aborted:
			default:
				r.Outcome = llm.Succeeded
				if m.Error != "" {
					r.Outcome, r.Text = llm.Failed, cmp.Or(r.Text, m.Error)
				}
			}
			if len(h) > 0 {
				if last, ok := h[len(h)-1].(*llm.Request); ok {
					if _, ok := last.Parts[0].(*llm.ToolResultPart); ok {
						last.Parts = append(last.Parts, r)
						continue
					}
				}
			}
			h = append(h, &llm.Request{Parts: []llm.RequestPart{r}})
		case "activity":
			if err := loadActivity(m, &h, respond); err != nil {
				return nil, ui.Refuse(http.StatusBadRequest, "The activity %q is malformed: %v", m.ActivityType, err)
			}
		}
	}
	return h, nil
}

// loadActivity translates the activities this package sends.
func loadActivity(m Message, h *llm.History, respond func(...llm.ResponsePart)) error {
	switch m.ActivityType {
	case compactionActivity:
		var c compaction
		if err := jsonx.Unmarshal(m.Content, &c); err != nil {
			return err
		}
		respond(&llm.CompactionPart{Summary: c.Summary, Encrypted: c.Encrypted, Origin: llm.Origin{Provider: c.Provider}})
	case fileActivity:
		var c Content
		if err := jsonx.Unmarshal(m.Content, &c); err != nil {
			return err
		}
		f, err := c.file()
		if err != nil || f == nil {
			return err
		}
		respond(&llm.FilePart{File: f})
	case messageActivity:
		var s steered
		if err := jsonx.Unmarshal(m.Content, &s); err != nil {
			return err
		}
		for _, u := range s.Messages {
			content, err := u.content()
			if err != nil {
				return err
			}
			if len(content) > 0 {
				*h = append(*h, &llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: content}}})
			}
		}
	}
	return nil
}

func join(content []llm.Content) string {
	var b strings.Builder
	for _, c := range content {
		if t, ok := c.(llm.Text); ok {
			b.WriteString(string(t))
		}
	}
	return b.String()
}

// content decodes the content of a message. Parts of unknown types are skipped.
func (m *Message) content() ([]llm.Content, error) {
	switch m.Content.Kind() {
	case jsontext.KindInvalid, 'n':
		return nil, nil
	case '"':
		if s := textOf(m.Content); s != "" {
			return []llm.Content{llm.Text(s)}, nil
		}
		return nil, nil
	}
	var raw []jsontext.Value
	if err := jsonx.Unmarshal(m.Content, &raw); err != nil {
		return nil, ui.Refuse(http.StatusBadRequest, "The content of the message %q is neither a string nor a list.", m.ID)
	}
	var out []llm.Content
	for _, v := range raw {
		var kind struct {
			Type string `json:"type"`
		}
		var c Content
		if err := jsonx.Unmarshal(v, &kind); err != nil {
			return nil, ui.Refuse(http.StatusBadRequest, "The content of the message %q is malformed.", m.ID)
		}
		switch kind.Type {
		case "text", "image", "audio", "video", "document", "binary":
		default:
			continue
		}
		if err := jsonx.Unmarshal(v, &c); err != nil {
			return nil, ui.Refuse(http.StatusBadRequest, "The content of the message %q is malformed: %v", m.ID, err)
		}
		if c.Type == "text" {
			if c.Text != nil && *c.Text != "" {
				out = append(out, llm.Text(*c.Text))
			}
			continue
		}
		f, err := c.file()
		if err != nil {
			return nil, err
		}
		if f != nil {
			out = append(out, f)
		}
	}
	return out, nil
}

// file returns the file a part refers to, or nil if it is in a way this package
// does not know.
func (c *Content) file() (*llm.File, error) {
	s := Source{Value: c.Data, Type: "data", MimeType: c.MimeType}
	switch {
	case c.Source != nil:
		s = *c.Source
	case c.URL != "":
		s.Type, s.Value = "url", c.URL
	case c.Data == "" && c.ID != "":
		s.Type, s.Value = "file", c.ID
	}
	f := &llm.File{}
	switch s.Type {
	case "data":
		data, err := base64.StdEncoding.DecodeString(s.Value)
		if err != nil || len(data) == 0 {
			return nil, ui.Refuse(http.StatusBadRequest, "The data of a file is empty or not base64.")
		}
		f.Data = data
	case "url":
		f = llm.FileURL(s.Value)
	case "file":
		f.ID, f.Provider = s.Value, s.Provider
	default:
		return nil, nil
	}
	f.MediaType, f.Name = cmp.Or(s.MimeType, f.MediaType), cmp.Or(c.Filename, f.Name)
	return f, nil
}

// output is how the result of a tool with files is sent.
type output struct {
	Result jsontext.Value `json:"result"`
	Files  []Content      `json:"files"`
}

// contentOf translates content for a front end. Files only a provider can read
// are left out.
func (v version) contentOf(content []llm.Content) []Content {
	var out []Content
	for _, c := range content {
		switch c := c.(type) {
		case llm.Text:
			out = append(out, Content{Type: "text", Text: new(string(c))})
		case *llm.File:
			s := Source{Type: "url", Value: c.URL, MimeType: c.MediaType}
			if len(c.Data) > 0 {
				s.Type, s.Value = "data", c.Base64()
			} else if c.URL == "" {
				continue
			}
			part := Content{Type: "document", Source: &s}
			switch {
			case v.before(0, 1, 15):
				part = Content{Type: "binary", MimeType: s.MimeType, Filename: c.Name}
				if s.Type == "url" {
					part.URL = s.Value
				} else {
					part.Data = s.Value
				}
			case c.IsImage():
				part.Type = "image"
			case c.IsAudio():
				part.Type = "audio"
			case c.IsVideo():
				part.Type = "video"
			}
			out = append(out, part)
		}
	}
	return out
}

// user returns a message of the user, or false if a front end can show nothing of
// it.
func (v version) user(id string, parts []llm.RequestPart) (Message, bool) {
	m := Message{ID: id, Role: "user"}
	var content []Content
	for _, p := range parts {
		if u, ok := p.(*llm.UserPart); ok && u.Author == "" {
			content = append(content, v.contentOf(u.Content)...)
		}
	}
	if len(content) == 1 && content[0].Type == "text" {
		m.Content = jsonx.MustMarshal(*content[0].Text)
	} else {
		m.Content = jsonx.MustMarshal(content)
	}
	return m, len(content) > 0
}

// Messages translates a conversation for the front end, for example to show a
// stored chat. System prompts, and what else the user has not seen, are left out.
// See also [Options.Interrupts].
func (o *Options) Messages(owner string, c agent.Conversation) []Message {
	out := []Message{}
	w := o.writer(&ui.Turn{Owner: owner, Chat: c.ID}, "", func(ev *event) error { apply(&out, ev); return nil })
	last := c.Messages.LastResponse()
	waiting := map[string]agent.PendingCall{}
	for _, p := range ui.Waiting(c) {
		waiting[p.CallID] = p
	}
	seen := map[string]bool{} // calls that are shown
	for i, m := range c.Messages {
		w.prefix, w.ids = fmt.Sprint("m", i), 0
		switch m := m.(type) {
		case *llm.Response:
			w.message = ""
			for ev := range llm.Replay(m) {
				start, ok := ev.(*llm.PartStart)
				if !ok {
					continue
				}
				part := start.Part
				switch p := part.(type) {
				case *llm.ToolCallPart:
					_, waits := waiting[p.CallID]
					if seen[p.CallID] = o.Sees(p.Tool) != ui.Private || waits && m == last; !seen[p.CallID] {
						continue
					}
					copied := *p
					copied.Args = string(p.Object())
					part = &copied
				case *llm.NativeCallPart:
					if o.Sees(p.Tool) == ui.Private {
						continue
					}
				case *llm.NativeResultPart:
					switch o.Sees(p.Tool) {
					case ui.Private:
						continue
					case ui.Redacted:
						part = &llm.NativeResultPart{Tool: p.Tool, CallID: p.CallID, Outcome: p.Outcome, Result: ui.RedactedText}
					}
				}
				w.partStart(start.Index, part)
				w.partEnd(start.Index, part)
			}
			w.closeText()
		case *llm.Request:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.SystemPart:
					if o.AllowSystem {
						out = append(out, Message{ID: w.newID(), Role: "system", Content: jsonx.MustMarshal(p.Text)})
					}
				case *llm.ToolResultPart:
					if !seen[p.CallID] {
						continue
					}
					if o.Sees(p.Tool) != ui.Public {
						p = &llm.ToolResultPart{CallID: p.CallID, Outcome: p.Outcome, Text: ui.RedactedText}
					}
					w.result(p.CallID, p)
				}
			}
			if u, ok := w.version.user(cmp.Or(ui.MessageID(m), w.newID()), m.Parts); ok {
				out = append(out, u)
			}
		}
	}
	for _, p := range ui.Waiting(c) {
		if !seen[p.CallID] {
			w.prefix, w.ids = "waiting", 0
			w.partStart(0, &llm.ToolCallPart{Tool: p.Tool, CallID: p.CallID, Args: string(p.Args)})
		}
	}
	return out
}

// apply changes messages like a front end does when it receives an event.
func apply(messages *[]Message, ev *event) {
	find := func(id string) *Message {
		for i := range slices.Backward(*messages) {
			if (*messages)[i].ID == id {
				return &(*messages)[i]
			}
		}
		return &Message{}
	}
	appendTo := func(v *jsontext.Value, delta any) {
		s, _ := delta.(string)
		*v = jsonx.MustMarshal(textOf(*v) + s)
	}
	switch ev.Type {
	case "TEXT_MESSAGE_START":
		*messages = append(*messages, Message{ID: ev.MessageID, Role: "assistant"})
	case "REASONING_MESSAGE_START":
		*messages = append(*messages, Message{ID: ev.MessageID, Role: "reasoning", Content: jsontext.Value(`""`)})
	case "TEXT_MESSAGE_CONTENT", "REASONING_MESSAGE_CONTENT":
		appendTo(&find(ev.MessageID).Content, ev.Delta)
	case "REASONING_ENCRYPTED_VALUE":
		if ev.Subtype == "message" {
			find(ev.EntityID).Encrypted = ev.EncryptedValue
			return
		}
		for i := range *messages {
			for j, c := range (*messages)[i].ToolCalls {
				if c.ID == ev.EntityID {
					(*messages)[i].ToolCalls[j].Encrypted = ev.EncryptedValue
				}
			}
		}
	case "TOOL_CALL_START":
		m := find(ev.ParentMessageID)
		m.ToolCalls = append(m.ToolCalls, ToolCall{ID: ev.ToolCallID, Type: "function", Function: Function{Name: ev.ToolCallName}})
	case "TOOL_CALL_ARGS":
		for i := range *messages {
			for j, c := range (*messages)[i].ToolCalls {
				if c.ID == ev.ToolCallID {
					(*messages)[i].ToolCalls[j].Function.Arguments += ev.Delta.(string)
				}
			}
		}
	case "TOOL_CALL_RESULT":
		*messages = append(*messages, Message{ID: ev.MessageID, Role: "tool", ToolCallID: ev.ToolCallID, Content: jsonx.MustMarshal(ev.Content)})
	case "ACTIVITY_SNAPSHOT":
		*messages = append(*messages, Message{ID: ev.MessageID, Role: "activity", ActivityType: ev.ActivityType, Content: jsonx.MustMarshal(ev.Content)})
	}
}

// textOf returns what a JSON string says, and other values as they are.
func textOf(v jsontext.Value) string {
	var s string
	if v.Kind() == '"' && jsonx.Unmarshal(v, &s) == nil {
		return s
	}
	return string(v)
}
