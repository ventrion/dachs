package otel

import (
	"encoding/json/jsontext"
	"strings"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// message is one in the format of the conventions.
type message struct {
	Role         string `json:"role"`
	Parts        []part `json:"parts"`
	FinishReason string `json:"finish_reason,omitzero"`
}

type part struct {
	Type       string `json:"type"`
	ID         string `json:"id,omitzero"`
	Name       string `json:"name,omitzero"`
	Content    any    `json:"content,omitzero"`
	Arguments  any    `json:"arguments,omitzero"`
	Response   any    `json:"response,omitzero"`
	ServerCall any    `json:"server_tool_call,omitzero"`
	ServerGave any    `json:"server_tool_call_response,omitzero"`
	MimeType   string `json:"mime_type,omitzero"`
	Modality   string `json:"modality,omitzero"`
	URI        string `json:"uri,omitzero"`
	FileID     string `json:"file_id,omitzero"`
	Size       int    `json:"size,omitzero"` // of a blob without content
}

// json returns an attribute. The span API has no objects, for which the
// conventions want JSON.
func (c Config) json(key string, v any) attribute.KeyValue {
	data, err := jsonx.Marshal(v)
	if err != nil {
		data = jsonx.MustMarshal(err.Error()) // a result of a provider that cannot be encoded
	}
	return attribute.String(key, string(data))
}

// asked returns what the model is told.
func (c Config) asked(p *llm.Prompt) []attribute.KeyValue {
	var attrs []attribute.KeyValue
	if len(p.Instructions) > 0 {
		parts := make([]part, len(p.Instructions))
		for i, in := range p.Instructions {
			parts[i] = c.written("text", in.Text)
		}
		attrs = append(attrs, c.json("gen_ai.system_instructions", parts))
	}
	// Models are not shown what comes before a compaction.
	from := 0
	for i, m := range p.Messages {
		if resp, ok := m.(*llm.Response); ok {
			for _, p := range resp.Parts {
				if _, ok := p.(*llm.CompactionPart); ok {
					from = i
				}
			}
			if c.OnlyNew {
				from = i + 1
			}
		}
	}
	list := []message{}
	for _, m := range p.Messages[from:] {
		switch m := m.(type) {
		case *llm.Request:
			list = append(list, c.request(m)...)
		case *llm.Response:
			list = append(list, c.response(m))
		}
	}
	return append(attrs, c.json("gen_ai.input.messages", list))
}

// given returns the input of a model that has no conversations.
func (c Config) given(texts []string, files []*llm.File) attribute.KeyValue {
	m := message{Role: "user"}
	for _, text := range texts {
		m.Parts = append(m.Parts, c.written("text", text))
	}
	for _, f := range files {
		m.Parts = append(m.Parts, c.file(f))
	}
	return c.json("gen_ai.input.messages", []message{m})
}

// offered returns the tools the model can call.
func (c Config) offered(p *llm.Prompt) []attribute.KeyValue {
	type definition struct {
		Type        string `json:"type"`
		Name        string `json:"name"`
		Description string `json:"description,omitzero"`
		Parameters  any    `json:"parameters,omitzero"`
	}
	var list []definition
	for _, t := range p.Tools {
		d := definition{Type: "function", Name: t.Name, Description: t.Description}
		if t.Parameters != nil {
			d.Parameters = t.Parameters
		}
		list = append(list, d)
	}
	for _, t := range p.NativeTools {
		list = append(list, definition{Type: t.NativeKind(), Name: t.NativeKind()})
	}
	if list == nil {
		return nil
	}
	return []attribute.KeyValue{c.json("gen_ai.tool.definitions", list)}
}

// corrections adds an event for everything the model is asked to do again.
func (c Config) corrections(span trace.Span, p *llm.Prompt) {
	if len(p.Messages) == 0 || !span.IsRecording() {
		return
	}
	req, _ := p.Messages[len(p.Messages)-1].(*llm.Request)
	if req == nil {
		return
	}
	add := func(reason string, attrs ...attribute.KeyValue) {
		if !c.NoContent {
			attrs = append(attrs, attribute.String("dachs.retry.reason", c.text(reason)))
		}
		span.AddEvent("dachs.retry", trace.WithAttributes(attrs...))
	}
	for _, p := range req.Parts {
		switch p := p.(type) {
		case *llm.RetryPart:
			add(p.Text)
		case *llm.ToolResultPart:
			if p.Outcome == llm.Retried {
				add(p.Text, attribute.String("gen_ai.tool.name", p.Tool), attribute.String("gen_ai.tool.call.id", p.CallID))
			}
		}
	}
}

func (c Config) written(kind, text string) part { return part{Type: kind, Content: c.text(text)} }

// value is JSON that a model or tool has written, or text if it is not JSON.
func (c Config) value(s string) any {
	s = c.text(s)
	if v := jsontext.Value(s); v.IsValid() {
		return v
	}
	return s
}

func (c Config) file(f *llm.File) part {
	p := part{MimeType: f.MediaType, Modality: "document"}
	for _, kind := range []string{"image", "audio", "video"} {
		if strings.HasPrefix(f.MediaType, kind+"/") {
			p.Modality = kind
		}
	}
	switch {
	case f.ID != "":
		p.Type, p.FileID = "file", f.ID
	case f.URL != "" && len(f.Data) == 0:
		p.Type, p.URI = "uri", c.text(f.URL)
	case c.Files:
		p.Type, p.Content = "blob", f.Data // base64 in JSON
	default:
		p.Type, p.Size = "blob", len(f.Data)
	}
	return p
}

// request splits a request into messages with one role each.
func (c Config) request(r *llm.Request) []message {
	var list []message
	add := func(role string, parts ...part) {
		if n := len(list); n > 0 && list[n-1].Role == role {
			list[n-1].Parts = append(list[n-1].Parts, parts...)
			return
		}
		list = append(list, message{Role: role, Parts: parts})
	}
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.SystemPart:
			add("system", c.written("text", p.Text))
		case *llm.UserPart:
			for _, content := range p.Content {
				switch content := content.(type) {
				case llm.Text:
					add("user", c.written("text", string(content)))
				case *llm.File:
					add("user", c.file(content))
				}
			}
		case *llm.ToolResultPart:
			text, files := p.Text, p.Files
			if p.Stub != "" {
				text, files = p.Stub, nil
			}
			add("tool", part{Type: "tool_call_response", ID: p.CallID, Name: p.Tool, Response: c.value(text)})
			for _, f := range files {
				add("tool", c.file(f))
			}
		case *llm.RetryPart:
			add("user", c.written("text", p.Text))
		case *llm.ContextPart:
			add("user", c.written("text", p.Render()))
		}
	}
	return list
}

func (c Config) response(r *llm.Response) message {
	m := message{Role: "assistant", Parts: []part{}, FinishReason: string(r.FinishReason)}
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.TextPart:
			m.Parts = append(m.Parts, c.written("text", p.Text))
		case *llm.ThinkingPart:
			m.Parts = append(m.Parts, c.written("reasoning", p.Text))
		case *llm.ToolCallPart:
			args := p.Args
			if p.Stub != "" {
				args = p.Stub
			}
			m.Parts = append(m.Parts, part{Type: "tool_call", ID: p.CallID, Name: p.Tool, Arguments: c.value(args)})
		case *llm.NativeCallPart:
			m.Parts = append(m.Parts, part{Type: "server_tool_call", ID: p.CallID, Name: p.Tool, ServerCall: map[string]any{"type": p.Tool, "arguments": c.value(p.Args)}})
		case *llm.NativeResultPart:
			result := c.value(c.json("", p.Result).Value.AsString())
			m.Parts = append(m.Parts, part{Type: "server_tool_call_response", ID: p.CallID, Name: p.Tool, ServerGave: map[string]any{"type": p.Tool, "result": result}})
		case *llm.FilePart:
			m.Parts = append(m.Parts, c.file(p.File))
		case *llm.SpeechPart:
			m.Parts = append(m.Parts, c.written("transcription", p.Transcript))
			if p.Audio != nil {
				m.Parts = append(m.Parts, c.file(p.Audio))
			}
		case *llm.CompactionPart:
			m.Parts = append(m.Parts, c.written("compaction", p.Summary))
		}
	}
	return m
}
