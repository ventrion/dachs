package google

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// content is a message of a conversation.
type content struct {
	Role  string `json:"role,omitzero"`
	Parts []part `json:"parts"`
}

// part is a piece of a message as it is sent.
type part map[string]any

// signatureKey is where a part keeps its thought signature in Origin.Details.
// Gemini wants each signature back on the very part it came with.
const signatureKey = "thought_signature"

// noSignature stands in for the signature of a function call that Gemini did
// not make, or that was made through its other API. Without one, the call is
// refused. It is the base64 form of "skip_thought_signature_validator".
const noSignature = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="

// contents converts the instructions and the history of a prompt.
func (m *model) contents(ctx context.Context, p *llm.Prompt) (system *content, out []content, err error) {
	instructions, turns := p.Turns(llm.TurnOptions{})
	for _, i := range instructions {
		if i.Text == "" {
			continue
		}
		if system == nil {
			system = &content{Role: "user"}
		}
		system.Parts = append(system.Parts, part{"text": i.Text})
	}
	for _, t := range turns {
		if t.Response != nil {
			if parts := m.modelParts(t.Response); len(parts) > 0 {
				out = append(out, content{"model", parts})
			}
			continue
		}
		c, err := m.userContents(ctx, t.Parts)
		if err != nil {
			return nil, nil, err
		}
		out = append(out, c...)
	}
	if len(out) == 0 || out[0].Role == "model" { // the user has to start
		out = slices.Insert(out, 0, content{"user", []part{{"text": ""}}})
	}
	return system, out, nil
}

// userContents converts what the application sent. Function responses must
// not share a message with anything else.
func (m *model) userContents(ctx context.Context, parts []llm.RequestPart) ([]content, error) {
	var results, rest, files []part // files of results that a function response cannot hold
	var out []content
	flush := func() {
		for _, p := range [][]part{results, files, rest} {
			if len(p) > 0 {
				out = append(out, content{"user", p})
			}
		}
		results, files, rest = nil, nil, nil
	}
	for _, p := range parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			if len(rest) > 0 {
				flush()
			}
			response, attached, err := m.functionResponse(ctx, p)
			if err != nil {
				return nil, err
			}
			results = append(results, response)
			files = append(files, attached...)
		case *llm.UserPart:
			for _, c := range p.Content {
				switch c := c.(type) {
				case llm.Text:
					rest = append(rest, part{"text": string(c)})
				case *llm.File:
					f, err := m.file(ctx, c)
					if err != nil {
						return nil, err
					}
					rest = append(rest, f)
				}
			}
		}
	}
	flush()
	return out, nil
}

// responseTypes are the files Gemini reads inside of a function response.
var responseTypes = []string{"image/png", "image/jpeg", "image/webp", "application/pdf", "text/plain"}

// functionResponse converts the result of a tool. Files that it cannot hold
// are returned for a message of their own.
func (m *model) functionResponse(ctx context.Context, p *llm.ToolResultPart) (response part, attached []part, err error) {
	r := map[string]any{"name": p.Tool, "response": resultObject(p)}
	if p.CallID != "" {
		r["id"] = p.CallID
	}
	var inside []part
	for _, file := range p.Files {
		f, err := m.file(ctx, file)
		if err != nil {
			return nil, nil, err
		}
		if m.traits.modern && len(f) == 1 && slices.Contains(responseTypes, mediaType(f)) { // no attributes
			inside = append(inside, f)
			continue
		}
		if attached == nil {
			attached = append(attached, part{"text": "Files returned by " + p.Tool + " (call " + p.CallID + "):"})
		}
		attached = append(attached, f)
	}
	if inside != nil {
		r["parts"] = inside
	}
	return part{"functionResponse": r}, attached, nil
}

// resultObject returns a tool's result as the object Gemini expects.
func resultObject(p *llm.ToolResultPart) any {
	if p.Outcome != llm.Succeeded {
		return map[string]any{"error": p.Text}
	}
	v := jsontext.Value(strings.TrimSpace(p.Text))
	switch {
	case len(v) == 0 || v[0] != '{' && v[0] != '[' || !v.IsValid() || !survives(v):
		return map[string]any{"output": p.Text}
	case v[0] == '[':
		return map[string]any{"output": v}
	}
	return v
}

// survives reports whether a JSON value reaches the model unchanged. Gemini takes the name $ref for a reference to a file and refuses it,
// and it keeps numbers as floating point, which cuts long identifiers short.
func survives(v jsontext.Value) bool {
	d := jsontext.NewDecoder(bytes.NewReader(v))
	for {
		t, err := d.ReadToken()
		if err != nil { // the end, as v is valid
			return true
		}
		switch t.Kind() {
		case '"':
			if t.String() == "$ref" {
				return false
			}
		case '0':
			if n, err := strconv.ParseInt(t.String(), 10, 64); err == nil && int64(float64(n)) != n {
				return false
			} else if errors.Is(err, strconv.ErrRange) {
				return false
			}
		}
	}
}

// modelParts converts a response of a model.
func (m *model) modelParts(r *llm.Response) []part {
	var parts []part
	called := false
	add := func(p part, o llm.Origin) {
		if s, ok := o.Details[signatureKey].(string); ok && o.IsFrom(m.service.Provider) {
			p["thoughtSignature"] = s
		}
		parts = append(parts, p)
	}
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.TextPart:
			if p.Text != "" {
				add(part{"text": p.Text}, p.Origin)
			}
		case *llm.SpeechPart:
			if p.Transcript != "" {
				add(part{"text": p.Transcript}, llm.Origin{})
			}
		case *llm.ThinkingPart:
			if !p.Origin.IsFrom(m.service.Provider) {
				continue
			}
			t := part{"text": p.Text}
			if p.Text != "" { // otherwise it only holds a signature
				t["thought"] = true
			}
			if p.Signature != "" {
				t["thoughtSignature"] = p.Signature
			}
			parts = append(parts, t)
		case *llm.FilePart:
			if len(p.File.Data) > 0 {
				add(part{"inlineData": map[string]any{"data": p.File.Base64(), "mimeType": p.File.MediaType}}, p.Origin)
			}
		case *llm.ToolCallPart:
			f := map[string]any{"name": p.Tool, "args": p.Object()}
			if p.CallID != "" {
				f["id"] = p.CallID
			}
			add(part{"functionCall": f}, p.Origin)
			if last := parts[len(parts)-1]; !called && last["thoughtSignature"] == nil {
				last["thoughtSignature"] = noSignature // only the first call needs one
			}
			called = true
		case *llm.NativeCallPart:
			if !m.replays(p.Tool, p.Origin) {
				continue
			}
			args := jsontext.Value(cmp.Or(p.Args, "{}"))
			if p.Tool != native.KindCodeExecution {
				add(part{"toolCall": map[string]any{"id": p.Origin.ID, "toolType": p.Origin.Details[toolTypeKey], "args": args}}, p.Origin)
				continue
			}
			add(part{"executableCode": identified(args, p.Origin.ID)}, p.Origin)
		case *llm.NativeResultPart:
			if !m.replays(p.Tool, p.Origin) {
				continue
			}
			if p.Tool != native.KindCodeExecution {
				r := map[string]any{"id": p.Origin.ID, "toolType": p.Origin.Details[toolTypeKey]}
				if p.Result != nil {
					r["response"] = p.Result
				}
				add(part{"toolResponse": r}, p.Origin)
				continue
			}
			add(part{"codeExecutionResult": identified(jsonx.MustMarshal(p.Result), p.Origin.ID)}, p.Origin)
		}
	}
	return parts
}

// toolTypeKey is where the parts of native tools keep, in Origin.Details,
// Gemini's name of the tool.
const toolTypeKey = "tool_type"

// replays reports whether a part of a native tool is sent back. It must have
// come from Gemini as it is, and not be put together from metadata.
func (m *model) replays(tool string, o llm.Origin) bool {
	return o.IsFrom(m.service.Provider) && (tool == native.KindCodeExecution || m.traits.modern && o.Details[toolTypeKey] != nil)
}

// identified returns a JSON object with the ID added that Gemini gave it, if any.
func identified(object jsontext.Value, id string) map[string]any {
	out := map[string]any{}
	_ = jsonx.Unmarshal(object, &out) // it was made by this package
	if id != "" {
		out["id"] = id
	}
	return out
}

// mediaType returns the media type of a converted file.
func mediaType(p part) string {
	for _, k := range []string{"inlineData", "fileData"} {
		if f, ok := p[k].(map[string]any); ok {
			t, _ := f["mimeType"].(string)
			return t
		}
	}
	return ""
}

// partAttributes are the fields of a part that can be set with File.Extra.
var partAttributes = []string{"mediaResolution", "mediaProcessing", "videoMetadata"}

func (m *model) file(ctx context.Context, f *llm.File) (part, error) {
	p, err := m.service.file(ctx, f)
	if err != nil {
		return nil, err
	}
	for _, k := range partAttributes {
		if v, ok := f.Extra[k]; ok {
			p[k] = v
		}
	}
	return p, nil
}

// file converts a file, downloading it if the service would not.
func (s *service) file(ctx context.Context, f *llm.File) (part, error) {
	switch {
	case f.ID != "":
		if f.Provider != s.Provider {
			return nil, fmt.Errorf("file %s was uploaded to %s and cannot be used with %s", f.ID, f.Provider, s.Provider)
		}
		return reference(f.ID, f.MediaType), nil
	case len(f.Data) == 0 && f.URL == "":
		return nil, errors.New("a file has neither data nor a URL")
	case len(f.Data) == 0 && !f.Download && s.reads(f):
		if f.MediaType == "" && isYouTube(f.URL) {
			return reference(f.URL, "video/mp4"), nil
		}
		return reference(f.URL, f.MediaType), nil
	case len(f.Data) == 0:
		got, err := s.fetch.Get(ctx, f.URL)
		if err != nil {
			return nil, err
		}
		c := *f
		c.Data = got.Data
		if c.MediaType == "" || got.MediaType != "" && got.MediaType != "application/octet-stream" && got.MediaType != "text/plain" {
			c.MediaType = got.MediaType
		}
		f = &c
	}
	kind := f.MediaType
	if kind == "" {
		kind = llm.Data(f.Data, "").MediaType
	}
	if f.IsText() && !strings.HasPrefix(kind, "text/") { // such as application/json, which Gemini does not know
		kind = "text/plain"
	}
	return part{"inlineData": map[string]any{"data": f.Base64(), "mimeType": kind}}, nil
}

func reference(uri, mediaType string) part {
	f := map[string]any{"fileUri": uri}
	if mediaType != "" {
		f["mimeType"] = mediaType
	}
	return part{"fileData": f}
}

// reads reports whether the service opens the file's URL itself. The Gemini
// API does that only for its own files and for YouTube.
func (s *service) reads(f *llm.File) bool {
	if isYouTube(f.URL) {
		return true
	}
	if s.cloud {
		return f.MediaType != "" || strings.HasPrefix(f.URL, "gs://")
	}
	return strings.HasPrefix(f.URL, "https://generativelanguage.googleapis.com/") && strings.Contains(f.URL, "/files/")
}

func isYouTube(url string) bool {
	_, rest, _ := strings.Cut(url, "://")
	host, _, _ := strings.Cut(rest, "/")
	return host == "youtu.be" || host == "youtube.com" || strings.HasSuffix(host, ".youtube.com")
}
