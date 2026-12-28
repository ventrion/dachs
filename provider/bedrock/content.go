package bedrock

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// block is an element of a list in a request: an object whose only field says
// what it is, such as {"text": "Hello"}.
type block = map[string]any

type message struct {
	Role    string  `json:"role"`
	Content []block `json:"content"`
}

// filler stands for a message that has to be there but has nothing to say.
// Blank text is refused.
var filler = []block{{"text": "."}}

// conversation builds the messages of a request.
type conversation struct {
	model  string // for errors
	family family
	fetch  *safehttp.Fetcher
	cite   bool // ask for citations of documents
	code   bool // the code interpreter is available

	messages  []message
	documents []string // labels of the files that are called Document 1 and so on
	cited     bool     // there is a document to cite
	called    []string // names of the tools in the history
}

func (c *conversation) build(ctx context.Context, turns []llm.Turn) error {
	for _, t := range turns {
		if t.Response != nil {
			c.add("assistant", c.assistant(t.Response))
			continue
		}
		// Results of tools have to come first, all in one message.
		var results, attached []block
		for _, p := range t.Parts {
			if p, ok := p.(*llm.ToolResultPart); ok {
				result, files, err := c.result(ctx, p)
				if err != nil {
					return err
				}
				results, attached = append(results, result), append(attached, files...)
			}
		}
		c.add("user", results)
		c.add("user", attached)
		for _, p := range t.Parts {
			if p, ok := p.(*llm.UserPart); ok {
				if err := c.user(ctx, p); err != nil {
					return err
				}
			}
		}
	}
	for i, m := range c.messages { // a document must not come without text
		isDocument := func(b block) bool { return b["document"] != nil }
		isText := func(b block) bool { return b["text"] != nil }
		if at := slices.IndexFunc(m.Content, isDocument); at >= 0 && !slices.ContainsFunc(m.Content, isText) {
			c.messages[i].Content = slices.Insert(m.Content, at, block{"text": "See attached document(s)."})
		}
	}
	if len(c.messages) == 0 || c.messages[0].Role == "assistant" && !c.family.traits.has(leads) {
		c.messages = slices.Insert(c.messages, 0, message{"user", filler})
	}
	return nil
}

// add appends blocks to the conversation. Consecutive blocks of the same role
// share a message, unless they may not be next to the result of a tool.
func (c *conversation) add(role string, blocks []block) {
	if len(blocks) == 0 {
		return
	}
	if n := len(c.messages); n > 0 && c.messages[n-1].Role == role {
		all := slices.Concat(c.messages[n-1].Content, blocks)
		if role == "assistant" || c.together(all) {
			c.messages[n-1].Content = all
			return
		}
		c.messages = append(c.messages, message{"assistant", filler})
	}
	c.messages = append(c.messages, message{role, blocks})
}

// together reports whether the model accepts the blocks in one message.
func (c *conversation) together(blocks []block) bool {
	results, files, others := false, false, false
	for _, b := range blocks {
		switch {
		case b["toolResult"] != nil:
			results = true
		case b["document"] != nil || b["video"] != nil || b["audio"] != nil:
			files, others = true, true
		case b["cachePoint"] == nil:
			others = true
		}
	}
	t := c.family.traits
	return !results || !(t.has(loneResults) && others || t.has(fewBeside) && files)
}

func (c *conversation) user(ctx context.Context, p *llm.UserPart) error {
	var blocks []block
	for _, content := range p.Content {
		switch content := content.(type) {
		case llm.Text:
			if strings.TrimSpace(string(content)) != "" {
				blocks = append(blocks, block{"text": string(content)})
			}
		case *llm.File:
			b, err := c.file(ctx, content)
			if err != nil {
				return err
			}
			blocks = append(blocks, b)
		case llm.CachePoint:
			c.add("user", blocks)
			blocks = nil
			if i := c.lastUser(len(c.messages)); i >= 0 {
				c.mark(i, content.TTL)
			}
		}
	}
	c.add("user", blocks)
	return nil
}

// lastUser returns the index of the last message of the user before the given
// one, or -1.
func (c *conversation) lastUser(before int) int {
	for before--; before >= 0 && c.messages[before].Role != "user"; before-- {
	}
	return before
}

// result returns the result of a tool, and what cannot be a part of it but has
// to follow.
func (c *conversation) result(ctx context.Context, p *llm.ToolResultPart) (block, []block, error) {
	t := c.family.traits
	var content, beside []block
	var data any
	if t.has(jsonResults) && jsonx.Unmarshal([]byte(p.Text), &data) == nil {
		if _, ok := data.(map[string]any); !ok { // nothing else is accepted
			data = map[string]any{"return_value": data}
		}
		content = append(content, block{"json": data})
	} else if strings.TrimSpace(p.Text) != "" {
		content = append(content, block{"text": p.Text})
	}
	for _, f := range p.Files {
		b, err := c.file(ctx, f)
		if err != nil {
			return nil, nil, err
		}
		if b["text"] != nil || b["image"] != nil && t.has(imageResults) || b["document"] != nil && t.has(documentResults) {
			content = append(content, b)
			continue
		}
		if len(beside) == 0 {
			beside = append(beside, block{"text": "Files returned by " + p.Tool + " (call " + c.callID(p.CallID) + "):"})
		}
		beside = append(beside, b)
	}
	switch {
	case len(content) > 0:
	case len(beside) > 0:
		content = []block{{"text": "The files returned follow below."}}
	default:
		content = []block{{"text": "(no output)"}}
	}
	result := block{"toolUseId": c.callID(p.CallID), "content": content}
	if !t.has(noStatus) {
		result["status"] = "success"
		if p.Outcome == llm.Failed || p.Outcome == llm.Retried || p.Outcome == llm.Aborted {
			result["status"] = "error"
		}
	}
	return block{"toolResult": result}, beside, nil
}

func (c *conversation) assistant(r *llm.Response) []block {
	var out []block
	answered := map[string]bool{} // calls of native tools that have a result
	for _, p := range r.Parts {
		if p, ok := p.(*llm.NativeResultPart); ok {
			answered[p.CallID] = true
		}
	}
	text := func(s string) {
		if strings.TrimSpace(s) != "" {
			out = append(out, block{"text": s})
		}
	}
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.TextPart:
			text(p.Text)
		case *llm.SpeechPart:
			text(p.Transcript)
		case *llm.ThinkingPart:
			// Other models take no reasoning back, and Claude only its own.
			vendor, _ := split(r.Model)
			if !c.family.traits.has(claude) || vendor != c.family.vendor || !p.Origin.IsFrom(provider) || p.Signature == "" {
				continue
			}
			if p.Origin.ID == redacted {
				out = append(out, block{"reasoningContent": block{"redactedContent": p.Signature}})
			} else {
				out = append(out, block{"reasoningContent": block{"reasoningText": block{"text": p.Text, "signature": p.Signature}}})
			}
		case *llm.ToolCallPart:
			c.called = append(c.called, toolName(p.Tool))
			out = append(out, block{"toolUse": block{"toolUseId": c.callID(p.CallID), "name": toolName(p.Tool), "input": p.Object()}})
		case *llm.NativeCallPart:
			if c.code && p.Tool == native.KindCodeExecution && p.Origin.IsFrom(provider) && answered[p.CallID] {
				out = append(out, block{"toolUse": block{"toolUseId": p.CallID, "name": codeInterpreter, "input": (&llm.ToolCallPart{Args: p.Args}).Object(), "type": serverTool}})
			}
		case *llm.NativeResultPart:
			if c.code && p.Tool == native.KindCodeExecution && p.Origin.IsFrom(provider) {
				status := "success"
				if p.Outcome == llm.Failed {
					status = "error"
				}
				out = append(out, block{"toolResult": block{"toolUseId": p.CallID, "content": []block{{"json": p.Result}}, "type": codeInterpreter + resultSuffix, "status": status}})
			}
		}
	}
	return out
}

var (
	invalidInName = regexp.MustCompile(`[^a-zA-Z0-9_-]`)
	claudeID      = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)
	otherID       = regexp.MustCompile(`^[a-zA-Z0-9_.:-]{1,64}$`)
)

func toolName(s string) string { return invalidInName.ReplaceAllString(s, "_") }

// callID replaces IDs from other providers that Bedrock does not accept.
func (c *conversation) callID(id string) string {
	valid := otherID
	if c.family.traits.has(claude) {
		valid = claudeID
	}
	if valid.MatchString(id) {
		return id
	}
	sum := sha256.Sum256([]byte(id))
	return "call_" + hex.EncodeToString(sum[:12])
}

// formats are the names Bedrock has for the types of files. Other text is sent
// as txt.
var formats = map[string]struct{ kind, format string }{
	"image/jpeg": {"image", "jpeg"}, "image/png": {"image", "png"}, "image/gif": {"image", "gif"}, "image/webp": {"image", "webp"},

	"video/mp4": {"video", "mp4"}, "video/quicktime": {"video", "mov"}, "video/x-matroska": {"video", "mkv"}, "video/webm": {"video", "webm"},
	"video/x-flv": {"video", "flv"}, "video/mpeg": {"video", "mpeg"}, "video/x-ms-wmv": {"video", "wmv"}, "video/3gpp": {"video", "three_gp"},

	"audio/mpeg": {"audio", "mp3"}, "audio/wav": {"audio", "wav"}, "audio/x-wav": {"audio", "wav"}, "audio/flac": {"audio", "flac"},
	"audio/ogg": {"audio", "ogg"}, "audio/opus": {"audio", "opus"}, "audio/aac": {"audio", "aac"}, "audio/mp4": {"audio", "m4a"}, "audio/webm": {"audio", "webm"},

	"application/pdf": {"document", "pdf"}, "text/csv": {"document", "csv"}, "text/html": {"document", "html"}, "text/markdown": {"document", "md"},
	"application/msword": {"document", "doc"}, "application/vnd.openxmlformats-officedocument.wordprocessingml.document": {"document", "docx"},
	"application/vnd.ms-excel": {"document", "xls"}, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {"document", "xlsx"},
}

// file returns the block for a file, downloading it unless it is in S3.
func (c *conversation) file(ctx context.Context, f *llm.File) (block, error) {
	if f.ID != "" {
		return nil, llm.Unsupportedf("files uploaded to %s with Bedrock, which reads them from S3", cmp.Or(f.Provider, "a provider"))
	}
	inS3 := len(f.Data) == 0 && strings.HasPrefix(f.URL, "s3://")
	if len(f.Data) == 0 && !inS3 {
		if f.URL == "" {
			return nil, errors.New("a file has neither data nor a URL")
		}
		got, err := c.fetch.Get(ctx, f.URL)
		if err != nil {
			return nil, err
		}
		f = new(*f)
		f.Data = got.Data
		if f.MediaType == "" || got.MediaType != "" && got.MediaType != "application/octet-stream" && got.MediaType != "text/plain" {
			f.MediaType = got.MediaType
		}
	}
	format, ok := formats[f.MediaType]
	if !ok && f.IsText() {
		format.kind, format.format = "document", "txt"
	} else if !ok {
		return nil, llm.Unsupportedf("files of the type %q with Bedrock", f.MediaType)
	}
	readable := map[string]trait{"image": images, "document": documents, "video": video, "audio": audio}[format.kind]
	if !c.family.traits.has(readable) {
		if f.IsText() && !inS3 {
			return block{"text": fmt.Sprintf("-----BEGIN FILE id=%q type=%q-----\n%s\n-----END FILE id=%q-----", f.Label(), f.MediaType, f.Data, f.Label())}, nil
		}
		return nil, llm.Unsupportedf("%s input with %s", format.kind, c.model)
	}

	source := block{"bytes": f.Data}
	if inS3 {
		u, err := url.Parse(f.URL)
		if err != nil {
			return nil, err
		}
		location := block{"uri": "s3://" + u.Host + u.Path}
		if owner := u.Query().Get("bucketOwner"); owner != "" {
			location["bucketOwner"] = owner
		}
		source = block{"s3Location": location}
	}
	content := block{"format": format.format, "source": source}
	if format.kind == "document" {
		// The name is neutral because models may take it for an instruction.
		c.documents = append(c.documents, f.Label())
		content["name"] = documentName(len(c.documents))
		if c.cite && !inS3 && (format.format == "pdf" || format.format == "txt") {
			c.cited = true
			content["citations"] = block{"enabled": true}
			if format.format == "txt" {
				content["source"] = block{"text": string(f.Data)}
			}
		}
	}
	return block{format.kind: content}, nil
}

func documentName(n int) string { return fmt.Sprint("Document ", n) }

// cachePoint returns the end of a prefix to cache for at least the given time.
func (f family) cachePoint(ttl time.Duration) block {
	point := block{"type": "default"} // five minutes
	if ttl > 5*time.Minute && f.traits.has(cacheHour) {
		point["ttl"] = "1h"
	}
	return block{"cachePoint": point}
}

// mark puts a cache point at the end of a message, or as close to it as
// Bedrock accepts: not after documents and videos, except for those that
// Claude reads in their place.
func (c *conversation) mark(i int, ttl time.Duration) {
	t, content := c.family.traits, c.messages[i].Content
	if !t.has(cacheMessages) {
		return
	}
	inPlace := func(b block) bool {
		d, ok := b["document"].(block)
		return ok && t.has(claude) && (d["format"] == "pdf" || d["citations"] != nil)
	}
	isPoint := func(b block) bool { return b["cachePoint"] != nil }
	end := len(content)
	for end > 0 && (content[end-1]["document"] != nil || content[end-1]["video"] != nil) && !inPlace(content[end-1]) {
		end--
	}
	if end == 0 || isPoint(content[end-1]) {
		return
	}
	// Other documents are moved to the front of the message for Claude, unless a
	// cache point precedes them. Later requests will not have this cache point,
	// so for them to find the same prefix the documents have to be moved here.
	if t.has(claude) && end < len(content) && !inPlace(content[end-1]) && !slices.ContainsFunc(content, isPoint) {
		last := content[end-1]
		content = append(slices.Delete(slices.Clone(content), end-1, end), last)
		end = len(content)
	}
	c.messages[i].Content = slices.Insert(content, end, c.family.cachePoint(ttl))
}

// markEnds puts cache points where a later request is going to look for them:
// at the end of the conversation, and at the end of the previous request if
// that is so far back that it would not be found.
func (c *conversation) markEnds(ttl time.Duration) {
	const lookback = 18 // blocks; Bedrock documents about 20
	last := c.lastUser(len(c.messages))
	previous := c.lastUser(last)
	if previous >= 0 && last == len(c.messages)-1 {
		blocks := 0
		for _, m := range c.messages[previous+1:] {
			blocks += len(m.Content)
		}
		if blocks >= lookback {
			c.mark(previous, ttl)
		}
	}
	c.mark(last, ttl)
}

// limitCachePoints keeps the number of cache points within what Bedrock
// accepts, dropping the oldest in messages, and makes those with a longer
// duration come first, as Bedrock demands.
func limitCachePoints(tools, system []block, messages []message) {
	const limit = 4
	var points []block
	for _, l := range [][]block{tools, system} {
		for _, b := range l {
			if p, ok := b["cachePoint"].(block); ok {
				points = append(points, p)
			}
		}
	}
	excess := len(points) - limit
	for _, m := range messages {
		for _, b := range m.Content {
			if b["cachePoint"] != nil {
				excess++
			}
		}
	}
	for i := range messages {
		messages[i].Content = slices.DeleteFunc(messages[i].Content, func(b block) bool {
			p, ok := b["cachePoint"].(block)
			if ok && excess > 0 {
				excess--
				return true
			}
			if ok {
				points = append(points, p)
			}
			return false
		})
	}
	long := false
	for _, p := range slices.Backward(points) {
		if long = long || p["ttl"] != nil; long {
			p["ttl"] = "1h"
		}
	}
}
