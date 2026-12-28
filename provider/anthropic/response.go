package anthropic

import (
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"strconv"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// reply is a complete message, or what is known of it when a stream starts.
type reply struct {
	ID                   string           `json:"id"`
	Model                string           `json:"model"`
	Content              []jsontext.Value `json:"content"`
	Usage                map[string]any   `json:"usage"`
	InputTransformations []any            `json:"input_transformations"`
	Ending               ending           `json:",embed"`
}

// ending says how a message ended.
type ending struct {
	StopReason   string         `json:"stop_reason"`
	StopSequence string         `json:"stop_sequence"`
	StopDetails  map[string]any `json:"stop_details"`
	Container    struct {
		ID string `json:"id"`
	} `json:"container"`
}

// event is any event of a stream.
type event struct {
	Type         string         `json:"type"`
	Message      reply          `json:"message"`
	Index        int            `json:"index"`
	ContentBlock jsontext.Value `json:"content_block"`
	Delta        delta          `json:"delta"`
	Usage        map[string]any `json:"usage"`
}

type delta struct {
	Type             string         `json:"type"`
	Text             string         `json:"text"`
	Thinking         string         `json:"thinking"`
	Signature        string         `json:"signature"`
	PartialJSON      string         `json:"partial_json"`
	Citation         map[string]any `json:"citation"`
	Content          string         `json:"content"`
	EncryptedContent string         `json:"encrypted_content"`
	Ending           ending         `json:",embed"`
}

// reader turns the events of a message into a response. A message that arrives
// in one piece is read as if it had been streamed.
type reader struct {
	m      *model
	a      *llm.Assembler
	ending ending
	usage  map[string]any
	inputs map[string]*input // of the tool calls that have not ended
	void   int               // number of parts written before a safety classifier intervened
	done   bool
}

// input is what a tool is called with.
type input struct {
	whole    jsontext.Value // as it was when the block started
	streamed bool           // more has arrived since
	native   bool
	mcp      bool
}

func newReader(m *model, yield func(llm.StreamEvent, error) bool) *reader {
	r := &reader{m: m, a: llm.NewAssembler(yield), usage: map[string]any{}, inputs: map[string]*input{}}
	r.a.Response.Provider = m.client.Provider
	r.a.Response.Model = m.name
	return r
}

// read returns the response for a complete message.
func (m *model) read(msg *reply) (*llm.Response, error) {
	var failure error
	r := newReader(m, func(_ llm.StreamEvent, err error) bool {
		failure = err
		return err == nil
	})
	r.begin(msg)
	for i, raw := range msg.Content {
		r.start(i, raw)
		r.stop(i)
	}
	r.end(msg.Ending, msg.Usage)
	r.finish()
	if failure != nil {
		return nil, failure
	}
	return r.a.Response, nil
}

// event reads an event of a stream.
func (r *reader) event(data []byte) {
	var e event
	if err := jsonx.Unmarshal(data, &e); err != nil {
		r.a.Fail(r.m.malformed(err.Error(), data))
		return
	}
	switch e.Type {
	case "message_start":
		r.begin(&e.Message)
	case "content_block_start":
		r.start(e.Index, e.ContentBlock)
	case "content_block_delta":
		r.delta(e.Index, &e.Delta)
	case "content_block_stop":
		r.stop(e.Index)
	case "message_delta":
		r.end(e.Delta.Ending, e.Usage)
	case "message_stop":
		r.finish()
	case "error":
		r.a.Fail(r.m.lateError(data))
	}
}

// lateError reads an error that arrived after the response had started, or in
// the results of a batch.
func (m *model) lateError(data []byte) error {
	var e struct {
		Error struct {
			Type string `json:"type"`
		} `json:"error"`
	}
	_ = jsonx.Unmarshal(data, &e) // the error is reported either way
	err := m.client.Error(statuses[e.Error.Type], nil, data, m.name)
	if e, ok := errors.AsType[*llm.APIError](err); ok {
		e.Status = 0
	}
	return err
}

func (r *reader) begin(msg *reply) {
	resp := r.a.Response
	resp.ID = msg.ID
	if msg.Model != "" {
		resp.Model = msg.Model
	}
	if len(msg.InputTransformations) > 0 {
		r.detail("input_transformations", msg.InputTransformations)
	}
	r.addUsage(msg.Usage)
}

func (r *reader) detail(key string, value any) {
	if r.a.Response.Details == nil {
		r.a.Response.Details = map[string]any{}
	}
	r.a.Response.Details[key] = value
}

// addUsage takes over the numbers of an event. They are totals, but not every
// event has all of them.
func (r *reader) addUsage(usage map[string]any) {
	for k, v := range usage {
		if v != nil {
			r.usage[k] = v
		}
	}
}

func (r *reader) origin(details map[string]any) llm.Origin {
	return llm.Origin{Provider: r.m.client.Provider, Details: details}
}

func (r *reader) start(index int, raw jsontext.Value) {
	var b block
	var call struct { // verbatim, for the sake of large numbers
		Input jsontext.Value `json:"input"`
	}
	if err := errors.Join(jsonx.Unmarshal(raw, &b), jsonx.Unmarshal(raw, &call)); err != nil {
		r.a.Fail(r.m.malformed(err.Error(), raw))
		return
	}
	key := strconv.Itoa(index)
	text := func(name string) string { s, _ := b[name].(string); return s }
	keep := func(part llm.ResponsePart) {
		r.a.Update(key, func() llm.ResponsePart { return part }, func(llm.ResponsePart) {})
	}

	kind := text("type")
	switch {
	case kind == "text":
		r.a.Text(key, text("text"))
		citations, _ := b["citations"].([]any)
		for _, c := range citations {
			if c, ok := c.(map[string]any); ok {
				r.cite(key, c)
			}
		}
	case kind == "thinking":
		keep(&llm.ThinkingPart{Signature: text("signature"), Origin: r.origin(nil)})
		r.a.Thinking(key, text("thinking"))
	case kind == "redacted_thinking":
		keep(&llm.ThinkingPart{Signature: text("data"), Origin: r.origin(map[string]any{"redacted": true})})
	case kind == "tool_use":
		part := &llm.ToolCallPart{Tool: text("name"), CallID: text("id"), Origin: r.origin(nil)}
		if rest := withoutFields(b, "type", "id", "name", "input"); len(rest) > 0 {
			part.Origin = r.origin(map[string]any{"block": rest})
		}
		keep(part)
		r.inputs[key] = &input{whole: call.Input}
	case kind == "server_tool_use" || kind == "mcp_tool_use":
		tool := nativeKind(text("name"))
		if kind == "mcp_tool_use" {
			tool = nativeKinds["mcp"]
		}
		keep(&llm.NativeCallPart{Tool: tool, CallID: text("id"), Origin: r.origin(map[string]any{"block": withoutFields(b, "id", "input")})})
		r.inputs[key] = &input{whole: call.Input, native: true, mcp: kind == "mcp_tool_use"}
		if kind == "mcp_tool_use" {
			r.a.NativeCall(key, "", "", mcpArgs(b))
		}
	case kind == "compaction":
		part := &llm.CompactionPart{Summary: text("content"), Origin: r.origin(map[string]any{"block": withoutFields(b, "content")})}
		part.Encrypted = text("signature") + text("encrypted_content") // a block has one of them
		keep(part)
	case strings.HasSuffix(kind, "_tool_result"):
		part := &llm.NativeResultPart{
			Tool: nativeKind(strings.TrimSuffix(kind, "_tool_result")), CallID: text("tool_use_id"), Result: b["content"],
			Origin: r.origin(map[string]any{"block": withoutFields(b, "tool_use_id", "content")}),
		}
		content, _ := b["content"].(map[string]any)
		if problem, _ := content["type"].(string); b["is_error"] == true || strings.HasSuffix(problem, "_error") {
			part.Outcome = llm.Failed
		}
		keep(part)
	default:
		if kind == "fallback" { // another model goes on from here
			r.void = len(r.a.Response.Parts)
			if to, _ := b["to"].(map[string]any); to["model"] != nil {
				r.a.Response.Model = fmt.Sprint(to["model"])
			}
		}
		keep(&llm.NativeResultPart{Tool: kind, Result: b, Origin: r.origin(nil)})
	}
}

func (r *reader) delta(index int, d *delta) {
	key := strconv.Itoa(index)
	switch d.Type {
	case "text_delta":
		r.a.Text(key, d.Text)
	case "thinking_delta":
		r.a.Thinking(key, d.Thinking)
	case "signature_delta":
		r.a.Update(key, nil, func(p llm.ResponsePart) {
			if p, ok := p.(*llm.ThinkingPart); ok {
				p.Signature += d.Signature
			}
		})
	case "citations_delta":
		r.cite(key, d.Citation)
	case "input_json_delta":
		if in := r.inputs[key]; in != nil && d.PartialJSON != "" {
			in.streamed = true
			r.addInput(key, in, d.PartialJSON)
		}
	case "compaction_delta":
		r.a.Update(key, nil, func(p llm.ResponsePart) {
			if p, ok := p.(*llm.CompactionPart); ok {
				p.Summary += d.Content
				for field, v := range map[string]string{"signature": d.Signature, "encrypted_content": d.EncryptedContent} {
					if v != "" {
						p.Encrypted = v
						p.Origin.Details["block"].(block)[field] = v
					}
				}
			}
		})
	}
}

func (r *reader) addInput(key string, in *input, fragment string) {
	if in.native {
		r.a.NativeCall(key, "", "", fragment)
	} else {
		r.a.ToolCall(key, "", "", fragment)
	}
}

// stop ends a content block.
func (r *reader) stop(index int) {
	key := strconv.Itoa(index)
	if in := r.inputs[key]; in != nil {
		delete(r.inputs, key)
		if !in.streamed {
			args := string(in.whole)
			if args == "" || args == "null" {
				args = "{}"
			}
			r.addInput(key, in, args)
		}
		if in.mcp {
			r.addInput(key, in, "}")
		}
	}
	var files []string
	r.a.Update(key, nil, func(p llm.ResponsePart) {
		switch p := p.(type) {
		case *llm.TextPart: // a block is as long as the text that its citations support
			for i := range p.Citations {
				p.Citations[i].End = len(p.Text)
			}
		case *llm.NativeResultPart:
			files = createdFiles(p.Result)
		}
	})
	r.a.End(key)
	for i, id := range files {
		r.a.Part(fmt.Sprintf("%s/%d", key, i), &llm.FilePart{File: llm.Upload(r.m.client.Provider, id), Origin: r.origin(nil)})
	}
}

// cite adds a citation to a text.
func (r *reader) cite(key string, c map[string]any) {
	text := func(name string) string { s, _ := c[name].(string); return s }
	citation := llm.Citation{Quote: text("cited_text"), URL: text("url"), Title: text("title"), Document: text("file_id")}
	if title := text("document_title"); title != "" {
		citation.Title = title
	}
	if source := text("source"); source != "" { // of a search result
		citation.Document = source
	}
	if i, ok := c["document_index"]; ok && citation.Document == "" {
		citation.Document = fmt.Sprint(i) // position among the documents in the conversation
	}
	r.a.Update(key, func() llm.ResponsePart { return &llm.TextPart{} }, func(p llm.ResponsePart) {
		t, ok := p.(*llm.TextPart)
		if !ok {
			return
		}
		t.Citations = append(t.Citations, citation)
		// Only these are worth sending back: they let the model cite the same
		// result again.
		if c["type"] == "web_search_result_location" {
			if t.Origin.Details == nil {
				t.Origin = r.origin(map[string]any{})
			}
			sent, _ := t.Origin.Details["citations"].([]any)
			t.Origin.Details["citations"] = append(sent, c)
		}
	})
}

func (r *reader) end(e ending, usage map[string]any) {
	r.ending = e
	r.addUsage(usage)
}

var finishReasons = map[string]llm.FinishReason{
	"end_turn": llm.FinishStop, "stop_sequence": llm.FinishStop, "compaction": llm.FinishStop, "pause_turn": llm.FinishStop,
	"max_tokens": llm.FinishLength, "model_context_window_exceeded": llm.FinishLength,
	"tool_use": llm.FinishToolCalls, "refusal": llm.FinishContentFilter,
}

// finish completes the response after the last event.
func (r *reader) finish() {
	r.done = true
	resp, e := r.a.Response, r.ending
	if e.StopReason == "schema_enforcement_failed" {
		r.a.Fail(r.m.malformed("the model could not keep to the schema", nil))
		return
	}
	reason, known := finishReasons[e.StopReason]
	if !known {
		reason = llm.FinishStop
		if e.StopReason != "" {
			r.detail("stop_reason", e.StopReason)
		}
	}
	resp.FinishReason = reason
	switch e.StopReason {
	case "pause_turn":
		resp.State = llm.Suspended
	case "refusal":
		r.void = len(resp.Parts)
	}
	resp.Parts = r.usable(resp.Parts)

	if e.StopSequence != "" {
		r.detail("stop_sequence", e.StopSequence)
	}
	if len(e.StopDetails) > 0 {
		r.detail("stop_details", e.StopDetails)
	}
	if e.Container.ID != "" {
		r.detail("container", e.Container.ID)
	}
	for _, k := range []string{"service_tier", "inference_geo", "speed"} {
		if v, _ := r.usage[k].(string); v != "" {
			r.detail(k, v)
		}
	}
	resp.Usage = r.readUsage()
	r.a.Finish()
}

// usable returns the parts without a compaction that failed and, of what a
// model wrote before a safety classifier stopped it, only text and complete
// uses of native tools: tools must not be called for it, and the API refuses
// the rest when the conversation goes on.
func (r *reader) usable(parts []llm.ResponsePart) []llm.ResponsePart {
	answered := map[string]bool{}
	for _, p := range parts {
		if p, ok := p.(*llm.NativeResultPart); ok {
			answered[p.CallID] = true
		}
	}
	var kept []llm.ResponsePart
	for i, p := range parts {
		drop := false
		switch p := p.(type) {
		case *llm.ToolCallPart, *llm.ThinkingPart:
			drop = i < r.void
		case *llm.NativeCallPart:
			drop = i < r.void && !answered[p.CallID]
		case *llm.CompactionPart:
			drop = p.Summary == "" && p.Encrypted == ""
		}
		if !drop {
			kept = append(kept, p)
		}
	}
	return kept
}

// usage is what the API counts. It counts input tokens that have to do with
// the cache apart from the others.
type usage struct {
	InputTokens   int `json:"input_tokens"`
	CacheRead     int `json:"cache_read_input_tokens"`
	CacheWrite    int `json:"cache_creation_input_tokens"`
	OutputTokens  int `json:"output_tokens"`
	CacheCreation struct {
		Hour int `json:"ephemeral_1h_input_tokens"`
	} `json:"cache_creation"`
	OutputDetails struct {
		Thinking int `json:"thinking_tokens"`
	} `json:"output_tokens_details"`
	ServerToolUse map[string]int `json:"server_tool_use"`
}

func (r *reader) readUsage() llm.Usage {
	var total struct {
		Usage      usage `json:",embed"`
		Iterations []struct {
			Type  string `json:"type"`
			Usage usage  `json:",embed"`
		} `json:"iterations"`
	}
	// What cannot be read counts as zero. The answer matters more.
	_ = jsonx.Convert(r.usage, &total)
	u := llm.Usage{Requests: 1, Details: map[string]int{}}
	add := func(n usage) {
		u.InputTokens += n.InputTokens + n.CacheRead + n.CacheWrite
		u.CacheReadTokens += n.CacheRead
		u.CacheWriteTokens += n.CacheWrite
		u.OutputTokens += n.OutputTokens
		u.ThinkingTokens += n.OutputDetails.Thinking
		u.Details["cache_write_1h_tokens"] += n.CacheCreation.Hour
	}
	add(total.Usage)
	maps.Copy(u.Details, total.Usage.ServerToolUse)
	for _, i := range total.Iterations {
		switch i.Type { // the others are part of the total
		case "compaction":
			add(i.Usage)
			u.Details["compaction_input_tokens"] += i.Usage.InputTokens + i.Usage.CacheRead + i.Usage.CacheWrite
			u.Details["compaction_output_tokens"] += i.Usage.OutputTokens
		case "advisor_message": // another model, with other prices
			u.Details["advisor_input_tokens"] += i.Usage.InputTokens + i.Usage.CacheRead + i.Usage.CacheWrite
			u.Details["advisor_output_tokens"] += i.Usage.OutputTokens
		}
	}
	maps.DeleteFunc(u.Details, func(_ string, n int) bool { return n == 0 })
	if len(u.Details) == 0 {
		u.Details = nil
	}
	return u
}
