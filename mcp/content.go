package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	"fmt"
	"path"
	"slices"
	"strings"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Keys of what the results of tools contain besides what the model reads. It is
// in tool.Result.Meta and from there in llm.ToolResultPart.Meta, as plain JSON
// values.
const (
	// MetaResult has the _meta of the result.
	MetaResult = "mcp.meta"
	// MetaContent has a list of content blocks, in the form of the protocol:
	// those that are meant for the user only, and those with annotations or
	// _meta. Of the latter, what the model reads is left out.
	MetaContent = "mcp.content"
	// MetaStructured has the structured content, if the model reads the other
	// content instead because it contains more than text.
	MetaStructured = "mcp.structured"
)

// result translates what a tool has returned.
func (s *Server) result(ctx context.Context, r *sdk.CallToolResult) (any, error) {
	out := &tool.Result{Meta: map[string]any{}}
	if m := applicationMeta(r.Meta); len(m) > 0 {
		out.Meta[MetaResult] = plain(m)
	}

	var texts []string
	var blocks []any
	for _, c := range r.Content {
		annotations, meta := detailsOf(c)
		hidden := annotations != nil && annotations.Audience != nil && !slices.Contains(annotations.Audience, "assistant")
		if hidden || annotations != nil || len(applicationMeta(meta)) > 0 {
			block, _ := plain(c).(map[string]any)
			if !hidden {
				delete(block, "text")
				delete(block, "data")
				if resource, ok := block["resource"].(map[string]any); ok {
					delete(resource, "text")
					delete(resource, "blob")
				}
			}
			blocks = append(blocks, block)
		}
		if hidden {
			continue
		}
		content, err := s.contentOf(ctx, c)
		if err != nil {
			return nil, err
		}
		for _, c := range content {
			switch c := c.(type) {
			case llm.Text:
				texts = append(texts, string(c))
			case *llm.File:
				out.Files = append(out.Files, c)
			}
		}
	}
	if blocks != nil {
		out.Meta[MetaContent] = blocks
	}
	text := strings.Join(texts, "\n")
	if len(texts) > 0 {
		out.Value = text
	}
	if r.StructuredContent != nil {
		value, err := unwrap(r.StructuredContent)
		if err != nil {
			return nil, err
		}
		switch {
		case r.IsError:
			if _, details, err := tool.Render(value); err != nil {
				return nil, err
			} else if details != text {
				text = strings.TrimSpace(text + "\n" + details)
			}
		case len(out.Files) > 0:
			out.Meta[MetaStructured] = plain(r.StructuredContent)
		default:
			// Servers repeat structured content as text for older clients.
			out.Value = value
		}
	}
	if len(out.Meta) == 0 {
		out.Meta = nil
	}
	if r.IsError {
		return s.toolError(text, out)
	}
	return out, nil
}

// unwrap returns structured content as JSON, or as a string if it is one.
// Several server libraries put results that are not objects into an object as
// "result", which is undone.
func unwrap(structured any) (any, error) {
	if m, ok := structured.(map[string]any); ok && len(m) == 1 {
		if inner, ok := m["result"]; ok {
			structured = inner
		}
	}
	if text, ok := structured.(string); ok {
		return text, nil
	}
	return encode(structured)
}

// contentOf translates a content block into text and files.
func (s *Server) contentOf(ctx context.Context, c sdk.Content) ([]llm.Content, error) {
	switch c := c.(type) {
	case *sdk.TextContent:
		return []llm.Content{llm.Text(c.Text)}, nil
	case *sdk.ImageContent:
		return []llm.Content{llm.Data(c.Data, c.MIMEType)}, nil
	case *sdk.AudioContent:
		return []llm.Content{llm.Data(c.Data, c.MIMEType)}, nil
	case *sdk.EmbeddedResource:
		if c.Resource == nil {
			return nil, nil
		}
		return []llm.Content{resourceContent(c.Resource)}, nil
	case *sdk.ResourceLink:
		if s.ReadLinks {
			return s.Read(ctx, c.URI)
		}
		return []llm.Content{llm.Text(describeLink(c))}, nil
	}
	return nil, fmt.Errorf("mcp: %s: %w: content of type %T", s.name(), llm.ErrUnsupported, c)
}

func resourceContent(r *sdk.ResourceContents) llm.Content {
	if r.Blob == nil {
		return llm.Text(r.Text)
	}
	f := llm.Data(r.Blob, r.MIMEType)
	if name := path.Base(r.URI); name != "." && name != "/" {
		f.Name = name
	}
	return f
}

func describeLink(l *sdk.ResourceLink) string {
	var b strings.Builder
	b.WriteString("Resource ")
	if name := l.Title; name != "" || l.Name != "" {
		if name == "" {
			name = l.Name
		}
		fmt.Fprintf(&b, "%q ", name)
	}
	if l.MIMEType != "" {
		fmt.Fprintf(&b, "(%s) ", l.MIMEType)
	}
	b.WriteString("at " + l.URI)
	if l.Description != "" {
		b.WriteString(": " + l.Description)
	}
	return b.String()
}

func detailsOf(c sdk.Content) (*sdk.Annotations, sdk.Meta) {
	switch c := c.(type) {
	case *sdk.TextContent:
		return c.Annotations, c.Meta
	case *sdk.ImageContent:
		return c.Annotations, c.Meta
	case *sdk.AudioContent:
		return c.Annotations, c.Meta
	case *sdk.ResourceLink:
		return c.Annotations, c.Meta
	case *sdk.EmbeddedResource:
		if len(c.Meta) == 0 && c.Resource != nil {
			return c.Annotations, c.Resource.Meta
		}
		return c.Annotations, c.Meta
	}
	return nil, nil
}

// applicationMeta returns metadata without what the protocol has reserved for
// itself: prefixes whose second label is "modelcontextprotocol" or "mcp".
func applicationMeta(m sdk.Meta) map[string]any {
	out := map[string]any{}
	for key, value := range m {
		prefix, _, ok := strings.Cut(key, "/")
		if labels := strings.Split(prefix, "."); ok && len(labels) > 1 && (labels[1] == "modelcontextprotocol" || labels[1] == "mcp") {
			continue
		}
		out[key] = value
	}
	return out
}

// encode writes JSON the way the types of the SDK need it: with version 1 of
// the package, which knows json.Number, and without escaping HTML.
func encode(v any) (jsontext.Value, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSpace(b.Bytes()), nil
}

// plain turns a value into what decoding its JSON yields, so that metadata is
// the same before and after it was stored. It returns nil if that is impossible.
func plain(v any) any {
	data, err := encode(v)
	if err != nil {
		return nil
	}
	var out any
	if json.Unmarshal(data, &out) != nil {
		return nil
	}
	return out
}
