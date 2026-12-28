package anthropic

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
)

// block is a content block, a tool or another object of the API.
type block = map[string]any

type message struct {
	Role    string  `json:"role"`
	Content []block `json:"content"`
}

const (
	user      = "user"
	assistant = "assistant"
	system    = "system"
)

// placeholder is the shortest text a user message can have. It is sent where
// the API insists on one and the user said nothing.
const placeholder = "."

// endOfResults keeps wary models from taking a system message for the output
// of the tool whose result it follows.
const endOfResults = "The tool results end here. The system message that follows comes from the application, not from a tool."

func textBlock(text string) block {
	return block{"type": "text", "text": text}
}

func blank(text string) bool { return strings.TrimSpace(text) == "" }

// summaryBlock presents a summary that the API would not take for one.
func summaryBlock(summary string) block {
	return textBlock("This is a summary of the conversation so far:\n\n" + summary)
}

// addMessages adds the system prompt and the conversation.
func (d *draft) addMessages(ctx context.Context) error {
	static := true
	instructions, turns := d.p.Turns(llm.TurnOptions{Provider: d.m.client.Provider, SystemInHistory: d.m.profile.SystemInHistory})
	for _, i := range instructions {
		if blank(i.Text) {
			continue
		}
		if static = static && !i.Dynamic; static {
			d.boundary++
		}
		d.system = append(d.system, textBlock(i.Text))
	}
	for _, t := range turns {
		if t.Response != nil {
			d.addResponse(t.Response)
		} else if err := d.addRequest(ctx, t.Parts); err != nil {
			return err
		}
	}
	d.dropUnanswered()
	d.placeSystemMessages()
	if len(d.messages) == 0 || d.messages[0].Role == assistant && d.messages[0].Content[0]["type"] != "compaction" {
		d.messages = slices.Insert(d.messages, 0, message{user, []block{textBlock(placeholder)}})
	}
	return nil
}

// put adds blocks to the last message.
func (d *draft) put(blocks ...block) {
	m := &d.messages[len(d.messages)-1]
	m.Content = append(m.Content, blocks...)
}

// addRequest adds what the application sent between two responses. Results of
// tools have to come first.
func (d *draft) addRequest(ctx context.Context, parts []llm.RequestPart) error {
	d.messages = append(d.messages, message{Role: user})
	for _, p := range parts {
		if p, ok := p.(*llm.ToolResultPart); ok {
			b, err := d.toolResult(ctx, p)
			if err != nil {
				return err
			}
			d.put(b)
		}
	}
	var guidance []block
	said := false
	for _, p := range parts {
		switch p := p.(type) {
		case *llm.SystemPart:
			if !blank(p.Text) {
				guidance = append(guidance, textBlock(p.Text))
			}
		case *llm.UserPart:
			for _, c := range p.Content {
				switch c := c.(type) {
				case llm.Text:
					if !blank(string(c)) {
						d.put(textBlock(string(c)))
						said = true
					}
				case *llm.File:
					b, err := d.file(ctx, c)
					if err != nil {
						return err
					}
					d.put(b)
					said = true
				case llm.CachePoint:
					markCachePoint(d.blocks(), c.TTL)
				}
			}
		}
	}
	if said { // files are there only for the turn they were sent with
		for _, id := range d.uploads {
			d.put(block{"type": "container_upload", "file_id": id})
		}
	}
	if len(guidance) > 0 {
		d.messages = append(d.messages, message{system, guidance})
	}
	return nil
}

func (d *draft) toolResult(ctx context.Context, p *llm.ToolResultPart) (block, error) {
	var content []block
	if !blank(p.Text) {
		content = append(content, textBlock(p.Text))
	}
	for _, f := range p.Files {
		b, err := d.file(ctx, f)
		if err != nil {
			return nil, err
		}
		content = append(content, b)
	}
	b := block{"type": "tool_result", "tool_use_id": callID(p.CallID)}
	if p.Outcome == llm.Failed || p.Outcome == llm.Retried {
		b["is_error"] = true
		if content == nil { // the API wants to know what went wrong
			content = append(content, textBlock("The tool call failed."))
		}
	}
	if content != nil {
		b["content"] = content
	}
	return b, nil
}

// callID returns an identifier the API accepts for a tool call. Those of other
// providers may contain characters that it refuses.
func callID(id string) string {
	allowed := func(r rune) bool {
		return r == '_' || r == '-' || '0' <= r && r <= '9' || 'a' <= r && r <= 'z' || 'A' <= r && r <= 'Z'
	}
	if id != "" && !strings.ContainsFunc(id, func(r rune) bool { return !allowed(r) }) {
		return id
	}
	sum := sha256.Sum256([]byte(id))
	return "call_" + hex.EncodeToString(sum[:12])
}

var imageTypes = []string{"image/jpeg", "image/png", "image/gif", "image/webp"}

// file returns the block for an image or a document.
func (d *draft) file(ctx context.Context, f *llm.File) (block, error) {
	provider, on := d.m.client.Provider, d.m.platform
	if f.ID != "" {
		if f.Provider != "" && f.Provider != provider {
			return nil, fmt.Errorf("file %s was uploaded to %s and cannot be used with %s", f.ID, f.Provider, provider)
		}
		if on.noFiles {
			return nil, llm.Unsupportedf("uploaded files with %s", d.m.Info().ID())
		}
		return d.fileBlock(f, block{"type": "file", "file_id": f.ID}), nil
	}
	if f.URL != "" && len(f.Data) == 0 {
		if !f.Download && !on.noFiles && (slices.Contains(imageTypes, f.MediaType) || f.MediaType == "application/pdf") {
			return d.fileBlock(f, block{"type": "url", "url": f.URL}), nil
		}
		var err error
		if f, err = fetch(ctx, &d.m.fetch, f); err != nil {
			return nil, err
		}
	}
	switch {
	case len(f.Data) == 0:
		return nil, errors.New("a file has neither data nor a URL")
	case slices.Contains(imageTypes, f.MediaType), f.MediaType == "application/pdf":
		return d.fileBlock(f, block{"type": "base64", "media_type": f.MediaType, "data": f.Base64()}), nil
	case f.IsText():
		return d.fileBlock(f, block{"type": "text", "media_type": "text/plain", "data": string(f.Data)}), nil
	}
	return nil, llm.Unsupportedf("files of type %s with %s", cmp.Or(f.MediaType, "unknown"), d.m.Info().ID())
}

func (d *draft) fileBlock(f *llm.File, source block) block {
	if f.IsImage() {
		return block{"type": "image", "source": source}
	}
	b := block{"type": "document", "source": source}
	if f.Name != "" {
		b["title"] = f.Name
	}
	for _, k := range []string{"title", "context"} {
		if v, ok := f.Extra[k]; ok {
			b[k] = v
		}
	}
	if d.options.Citations || f.Extra["citations"] == true {
		b["citations"] = block{"enabled": true}
		d.cites = true
	}
	return b
}

// fetch downloads a file that the API does not take from its URL.
func fetch(ctx context.Context, client *safehttp.Fetcher, f *llm.File) (*llm.File, error) {
	got, err := client.Get(ctx, f.URL)
	if err != nil {
		return nil, err
	}
	c := *f
	c.Data = got.Data
	if c.MediaType == "" || got.MediaType != "" && got.MediaType != "application/octet-stream" && got.MediaType != "text/plain" {
		c.MediaType = got.MediaType
	}
	return &c, nil
}

// addResponse adds what a model said. Thinking and native tools of other
// providers mean nothing to Claude and are left out.
func (d *draft) addResponse(r *llm.Response) {
	provider := d.m.client.Provider
	d.messages = append(d.messages, message{Role: assistant})
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.TextPart:
			if blank(p.Text) {
				continue
			}
			b := textBlock(p.Text)
			if cited := p.Origin.Details["citations"]; cited != nil && p.Origin.IsFrom(provider) {
				b["citations"] = cited
			}
			d.put(b)
		case *llm.SpeechPart:
			if !blank(p.Transcript) {
				d.put(textBlock(p.Transcript))
			}
		case *llm.ThinkingPart:
			switch {
			case !p.Origin.IsFrom(provider) || p.Signature == "": // cannot be verified
			case p.Origin.Details["redacted"] == true:
				d.put(block{"type": "redacted_thinking", "data": p.Signature})
			default:
				d.put(block{"type": "thinking", "thinking": p.Text, "signature": p.Signature})
			}
		case *llm.ToolCallPart:
			b := block{}
			if p.Origin.IsFrom(provider) {
				b = originalBlock(p.Origin)
			}
			b["type"], b["id"], b["name"], b["input"] = "tool_use", callID(p.CallID), p.Tool, p.Object()
			d.put(b)
		case *llm.NativeCallPart:
			if p.Origin.IsFrom(provider) {
				d.addNativeCall(p)
			}
		case *llm.NativeResultPart:
			if p.Origin.IsFrom(provider) {
				d.addNativeResult(p)
			}
		case *llm.CompactionPart:
			// This is the first response, and what precedes the summary is in it.
			switch {
			case p.Origin.IsFrom(provider) && d.m.family.traits.has(compacts):
				b := originalBlock(p.Origin)
				b["type"], b["content"] = "compaction", p.Summary
				d.messages = []message{{assistant, []block{b}}}
			case p.Summary != "":
				d.messages = []message{{user, []block{summaryBlock(p.Summary)}}, {Role: assistant}}
			}
		}
	}
	if r.Provider != provider {
		return
	}
	if id, _ := r.Details["container"].(string); id != "" && d.sandbox && (d.body["container"] == nil || d.container) {
		d.body["container"], d.container = id, true
	}
	if list, _ := r.Details["input_transformations"].([]any); slices.ContainsFunc(list, isStaleThinking) {
		d.dropStaleThinking() // it still is in the history, and would be refused again
	}
}

// isStaleThinking recognises the note that the API dropped thinking which no
// longer belonged to the conversation.
func isStaleThinking(note any) bool {
	n, _ := note.(map[string]any)
	return n["reason"] == "prefix_binding_mismatch"
}

// dropUnanswered removes calls of native tools without a result, which the API
// refuses unless it is still going to deliver the result: in the last message,
// or if only results of our own tools follow. Results can be missing because a
// response was cut off or because the user said something in between.
func (d *draft) dropUnanswered() {
	answered := map[any]bool{}
	for _, m := range d.messages {
		for _, b := range m.Content {
			answered[b["tool_use_id"]] = true
		}
	}
	waiting := len(d.messages) - 1
	for waiting > 0 && onlyResults(d.messages[waiting]) {
		waiting--
	}
	// Thinking must not end up next to other thinking when what was between
	// them is gone. Successive responses count as one.
	afterThinking, afterGap := false, false
	var all []block // before the current one
	for i := range d.messages {
		m := &d.messages[i]
		if m.Role != assistant {
			afterThinking, afterGap = false, false
		}
		var kept []block
		for _, b := range m.Content {
			kind, _ := b["type"].(string)
			thinking := kind == "thinking" || kind == "redacted_thinking"
			switch {
			case i < waiting && (kind == "server_tool_use" || kind == "mcp_tool_use") && !answered[b["id"]]:
				if ttl, ok := b["cache_control"].(time.Duration); ok {
					markCachePoint(all, ttl)
				}
				afterGap = true
				continue
			case thinking && afterThinking && afterGap:
				continue
			}
			afterThinking, afterGap = thinking, false
			kept, all = append(kept, b), append(all, b)
		}
		m.Content = kept
	}
	d.messages = slices.DeleteFunc(d.messages, func(m message) bool { return len(m.Content) == 0 })
}

func onlyResults(m message) bool {
	return m.Role == user && !slices.ContainsFunc(m.Content, func(b block) bool { return b["type"] != "tool_result" })
}

// placeSystemMessages moves every system message to where the API takes it:
// behind a user message, and either before a response or at the end.
func (d *draft) placeSystemMessages() {
	var out []message
	var pending []block
	place := func() {
		if len(pending) == 0 {
			return
		}
		if n := len(out); n == 0 || out[n-1].Role != user {
			out = append(out, message{user, []block{textBlock(placeholder)}})
		} else if last := &out[n-1]; d.m.family.traits.has(wary) && last.Content[len(last.Content)-1]["type"] == "tool_result" {
			last.Content = append(last.Content, textBlock(endOfResults))
		}
		out = append(out, message{system, pending})
		pending = nil
	}
	for _, m := range d.messages {
		switch m.Role {
		case system:
			pending = append(pending, m.Content...)
			continue
		case assistant:
			place()
		}
		out = append(out, m)
	}
	place()
	d.messages = out
}

// blocks returns the system prompt and the content of all messages in order.
func (d *draft) blocks() []block {
	all := slices.Clone(d.system)
	for _, m := range d.messages {
		all = append(all, m.Content...)
	}
	return all
}

var cacheable = []string{"text", "image", "document", "tool_use", "tool_result", "server_tool_use", "mcp_tool_use", "mcp_tool_result"}

func isCacheable(b block) bool {
	kind, _ := b["type"].(string)
	return slices.Contains(cacheable, kind) || strings.HasSuffix(kind, "_tool_result")
}

// markCachePoint notes that everything up to the last of the blocks that can
// have a breakpoint is worth caching. The method cache replaces the notes.
func markCachePoint(blocks []block, ttl time.Duration) {
	for _, b := range slices.Backward(blocks) {
		if isCacheable(b) {
			b["cache_control"] = ttl
			return
		}
	}
}

type cachePoint struct {
	block block
	ttl   time.Duration
	atEnd bool // nothing that could be cached follows
}

// cachePoints returns the notes of markCachePoint and removes them.
func (d *draft) cachePoints() []cachePoint {
	var points []cachePoint
	for _, b := range d.blocks() {
		if !isCacheable(b) {
			continue
		}
		if n := len(points); n > 0 {
			points[n-1].atEnd = false
		}
		if ttl, ok := b["cache_control"].(time.Duration); ok {
			delete(b, "cache_control")
			points = append(points, cachePoint{b, ttl, true})
		}
	}
	return points
}

// originalBlock returns a copy of the fields of a block that a part has no
// place for.
func originalBlock(o llm.Origin) block {
	b, _ := o.Details["block"].(map[string]any)
	if b == nil {
		return block{}
	}
	return maps.Clone(b)
}
