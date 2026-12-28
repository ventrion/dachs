package openai

import (
	"cmp"
	"encoding/json/jsontext"
	"fmt"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// apiResponse is the response object of the Responses API.
type apiResponse struct {
	ID         string           `json:"id"`
	Model      string           `json:"model"`
	Status     string           `json:"status"`
	Created    float64          `json:"created_at"`
	Output     []jsontext.Value `json:"output"`
	Error      jsontext.Value   `json:"error"`
	Incomplete struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Usage        *responseUsage `json:"usage"`
	ServiceTier  string         `json:"service_tier"`
	Conversation struct {
		ID string `json:"id"`
	} `json:"conversation"`
	Previous   string `json:"previous_response_id"`
	Background bool   `json:"background"`
	Store      *bool  `json:"store"`
	Moderation any    `json:"moderation"`
	ToolUsage  struct {
		WebSearch struct {
			Requests int `json:"num_requests"`
		} `json:"web_search"`
	} `json:"tool_usage"`
}

// pending reports whether OpenAI still works on a response in the background.
func (r *apiResponse) pending() bool { return r.Status == "queued" || r.Status == "in_progress" }

type responseUsage struct {
	Input        int `json:"input_tokens"`
	Output       int `json:"output_tokens"`
	InputDetails struct {
		Cached     int `json:"cached_tokens"`
		CacheWrite int `json:"cache_write_tokens"`
	} `json:"input_tokens_details"`
	OutputDetails struct {
		Reasoning int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	Ticks float64 `json:"cost_in_usd_ticks"` // only xAI says what a response costs
}

func (u *responseUsage) convert() llm.Usage {
	return llm.Usage{
		Requests: 1, InputTokens: u.Input, OutputTokens: u.Output, CacheReadTokens: u.InputDetails.Cached,
		CacheWriteTokens: u.InputDetails.CacheWrite, ThinkingTokens: u.OutputDetails.Reasoning,
		Cost: u.Ticks / 1e10,
	}
}

// outputItem has the fields of the items that are not from native tools.
type outputItem struct {
	Type      string         `json:"type"`
	ID        string         `json:"id"`
	Phase     string         `json:"phase"`
	Name      string         `json:"name"`
	Namespace string         `json:"namespace"`
	CallID    string         `json:"call_id"`
	Arguments jsontext.Value `json:"arguments"`
	Encrypted string         `json:"encrypted_content"`
	Summary   []struct {
		Text string `json:"text"`
	} `json:"summary"`
	Content []struct {
		Type        string           `json:"type"`
		Text        string           `json:"text"`
		Refusal     string           `json:"refusal"`
		Annotations []map[string]any `json:"annotations"`
		Logprobs    []any            `json:"logprobs"`
	} `json:"content"`
}

// itemReader turns output items, whole or in pieces, into a response.
type itemReader struct {
	model    *responses
	a        *llm.Assembler
	phases   map[string]string // of messages that have begun
	done     map[string]bool   // items that are complete
	search   string            // ID of the last tool search
	logprobs []any
	refused  bool
	streamed bool // text has arrived in pieces
	sequence int  // number of the last event
	finished bool // the response is complete or has failed
}

func (m *responses) reader(yield func(llm.StreamEvent, error) bool) *itemReader {
	a := llm.NewAssembler(yield)
	a.Tags = m.profile.ThinkingTags
	a.Response.Provider, a.Response.Model = m.client.Provider, m.name
	return &itemReader{model: m, a: a, phases: map[string]string{}, done: map[string]bool{}, sequence: -1}
}

func (r *itemReader) fail(err error) {
	r.finished = true
	r.a.Fail(err)
}

func (r *itemReader) detail(k string, v any) {
	if r.a.Response.Details == nil {
		r.a.Response.Details = map[string]any{}
	}
	r.a.Response.Details[k] = v
}

// event evaluates an event of a stream.
func (r *itemReader) event(data []byte) {
	var e struct {
		Type     string         `json:"type"`
		Sequence *int           `json:"sequence_number"`
		Response jsontext.Value `json:"response"`
		Item     jsontext.Value `json:"item"`
		ItemID   string         `json:"item_id"`
		Content  int            `json:"content_index"`
		Summary  int            `json:"summary_index"`
		Delta    jsontext.Value `json:"delta"` // a string, except for events of no interest
		Image    string         `json:"partial_image_b64"`
	}
	if err := jsonx.Unmarshal(data, &e); err != nil {
		r.fail(r.model.malformed(err.Error(), data))
		return
	}
	if e.Sequence != nil {
		r.sequence = *e.Sequence
	}
	var delta string
	if len(e.Delta) > 0 && e.Delta[0] == '"' {
		_ = jsonx.Unmarshal(e.Delta, &delta)
	}
	switch e.Type {
	case "response.created", "response.queued", "response.in_progress", "response.completed", "response.incomplete", "response.failed", "response.cancelled":
		var resp apiResponse
		if err := jsonx.Unmarshal(e.Response, &resp); err != nil {
			r.fail(r.model.malformed(err.Error(), data))
			return
		}
		r.about(&resp)
		if e.Type != "response.created" && !resp.pending() {
			r.finish(&resp)
		}
	case "error":
		r.fail(r.model.failure(data, ""))
	case "response.output_item.added":
		r.begin(e.Item)
	case "response.output_item.done":
		r.item(e.Item)
	case "response.output_text.delta":
		r.streamed = true
		r.text(e.ItemID, e.Content, delta, false)
	case "response.refusal.delta":
		r.text(e.ItemID, e.Content, delta, true)
	case "response.reasoning_summary_text.delta":
		r.thinking(e.ItemID, e.Summary, delta, false)
	case "response.reasoning_text.delta":
		r.thinking(e.ItemID, e.Content, delta, true)
	case "response.function_call_arguments.delta":
		r.a.ToolCall(e.ItemID, "", "", delta)
	case "response.code_interpreter_call_code.delta":
		r.nativeDelta(e.ItemID, quoted(delta))
	case "response.mcp_call_arguments.delta":
		r.nativeDelta(e.ItemID, delta)
	case "response.image_generation_call.partial_image":
		// The first preview announces the image; there is no event for others.
		r.image(e.ItemID, 0, llm.FileURL("data:;base64,"+e.Image))
	}
}

// about records what is known of a response that may still be incomplete.
func (r *itemReader) about(in *apiResponse) {
	resp := r.a.Response
	resp.ID, resp.Model = cmp.Or(in.ID, resp.ID), cmp.Or(in.Model, resp.Model)
	if in.Created > 0 {
		r.detail("created", time.Unix(int64(in.Created), 0).UTC().Format(time.RFC3339))
	}
	for k, v := range map[string]string{"service_tier": in.ServiceTier, "conversation_id": in.Conversation.ID, "previous_response_id": in.Previous} {
		if v != "" {
			r.detail(k, v)
		}
	}
	if in.Background {
		r.detail("background", true)
	}
	if in.Store != nil && !*in.Store {
		r.detail("store", false)
	}
	if in.Moderation != nil {
		r.detail("moderation", in.Moderation)
	}
}

// finish evaluates a response that OpenAI no longer works on.
func (r *itemReader) finish(in *apiResponse) {
	resp := r.a.Response
	if in.Status == "failed" || in.Status == "cancelled" || len(in.Error) > 0 && string(in.Error) != "null" {
		r.fail(r.model.failure(in.Error, "the response has "+cmp.Or(in.Status, "failed")))
		return
	}
	if len(in.Output) > len(r.done) { // a stream can leave items out
		for _, item := range in.Output {
			r.item(item)
		}
	}
	resp.Usage = llm.Usage{Requests: 1}
	if in.Usage != nil {
		resp.Usage = in.Usage.convert()
	}
	if n := in.ToolUsage.WebSearch.Requests; n > 0 {
		resp.Usage.Details = map[string]int{"web_search_requests": n}
	}
	if r.logprobs != nil {
		r.detail("logprobs", r.logprobs)
	}
	resp.FinishReason = llm.FinishStop
	switch {
	case in.Status == "incomplete":
		r.detail("finish_reason", in.Incomplete.Reason)
		resp.FinishReason = llm.FinishLength // also when a deadline is over
		if in.Incomplete.Reason == "content_filter" {
			resp.FinishReason = llm.FinishContentFilter
		}
	case len(resp.ToolCalls()) > 0:
		resp.FinishReason = llm.FinishToolCalls
	case r.refused:
		resp.FinishReason = llm.FinishContentFilter
	}
	r.finished = true
	r.a.Finish()
}

func (r *itemReader) origin(id string) llm.Origin {
	return llm.Origin{ID: id, Provider: r.model.client.Provider}
}

// begin announces an item whose contents follow.
func (r *itemReader) begin(raw jsontext.Value) {
	var it outputItem
	_ = jsonx.Unmarshal(raw, &it)
	switch {
	case it.Type == "message":
		r.phases[it.ID] = it.Phase
	case it.Type == "function_call":
		r.a.ToolCall(cmp.Or(it.ID, it.CallID), it.Name, it.CallID, "")
	case nativeItems[it.Type].kind != "" && !strings.HasSuffix(it.Type, "_output"):
		r.nativeCall(raw)
	}
}

// contentKey names a piece of the item that is being read. Not every service
// gives its items an ID.
func (r *itemReader) contentKey(id string, index int) string {
	return fmt.Sprint(cmp.Or(id, fmt.Sprint("item ", len(r.done))), "/", index)
}

func (r *itemReader) thinkingKey(id string, index int, raw bool) string {
	key := r.contentKey(id, index)
	if raw {
		key += "/raw"
	}
	return key
}

func (r *itemReader) text(id string, index int, delta string, refusal bool) {
	key := r.contentKey(id, index)
	if delta != "" && r.a.Tags[0] == "" { // else it is not known yet whether this is thinking
		r.a.Update(key, func() llm.ResponsePart {
			o := r.origin(id)
			if phase := r.phases[id]; phase != "" {
				o.Details = map[string]any{"phase": phase}
			}
			return &llm.TextPart{Origin: o}
		}, func(llm.ResponsePart) {})
	}
	r.a.Text(key, delta)
	r.refused = r.refused || refusal
}

func (r *itemReader) thinking(id string, index int, delta string, raw bool) {
	key := r.thinkingKey(id, index, raw)
	if delta != "" {
		r.a.Update(key, func() llm.ResponsePart { return r.thought(id, raw) }, func(llm.ResponsePart) {})
	}
	r.a.Thinking(key, delta)
}

// thought returns an empty thinking part. An item of reasoning has a part for
// each summary and for each piece of the reasoning itself, which only open
// models show.
func (r *itemReader) thought(id string, raw bool) *llm.ThinkingPart {
	p := &llm.ThinkingPart{Origin: r.origin(id)}
	if raw {
		p.Origin.Details = map[string]any{"raw": true}
	}
	return p
}

func (r *itemReader) image(id string, index int, f *llm.File) {
	if len(f.Data) == 0 && f.URL == "" {
		return
	}
	r.a.Update(r.contentKey(id, index), func() llm.ResponsePart {
		return &llm.FilePart{File: f, Origin: r.origin(id)}
	}, func(p llm.ResponsePart) { p.(*llm.FilePart).File = f })
}

// nativeCall adds the call of a native tool, or completes one that has begun.
func (r *itemReader) nativeCall(raw jsontext.Value) (item map[string]any, callID string) {
	_ = jsonx.Unmarshal(raw, &item)
	kind, _ := item["type"].(string)
	id, _ := item["id"].(string)
	callID, _ = item["call_id"].(string)
	callID = cmp.Or(callID, id)
	r.a.NativeCall(id, cmp.Or(nativeItems[kind].kind, strings.TrimSuffix(kind, "_call")), callID, "")
	rest, _, _ := splitItem(item)
	r.a.Update(id, nil, func(p llm.ResponsePart) {
		c := p.(*llm.NativeCallPart)
		c.Origin = r.origin(id)
		c.Origin.Details = map[string]any{"item": rest}
	})
	return item, callID
}

// nativeDelta adds to the streamed arguments of a call.
func (r *itemReader) nativeDelta(id, delta string) {
	r.a.Update(id, nil, func(p llm.ResponsePart) {
		c, ok := p.(*llm.NativeCallPart)
		if !ok {
			return
		}
		if c.Args == "" {
			delta = argsPrefix(c.Origin.Details["item"].(map[string]any)) + delta
		}
		r.a.NativeCall(id, "", "", delta)
	})
}

// item completes an output item, of which some, all or nothing may have been
// streamed.
func (r *itemReader) item(raw jsontext.Value) {
	var it outputItem
	if err := jsonx.Unmarshal(raw, &it); err != nil {
		r.fail(r.model.malformed(err.Error(), raw))
		return
	}
	key := cmp.Or(it.ID, it.CallID, r.contentKey("", 0))
	if r.done[key] {
		return
	}
	defer func() { r.done[key] = true }()
	a := r.a
	// remaining returns what has not been streamed of a text.
	remaining := func(key, all string) string {
		if r.streamed && a.Tags[0] != "" { // the parts do not show what arrived
			return ""
		}
		var have string
		a.Update(key, nil, func(p llm.ResponsePart) {
			switch p := p.(type) {
			case *llm.TextPart:
				have = p.Text
			case *llm.ThinkingPart:
				have = p.Text
			case *llm.ToolCallPart:
				have = p.Args
			case *llm.NativeCallPart:
				have = p.Args
			}
		})
		rest, ok := strings.CutPrefix(all, have)
		if !ok {
			return ""
		}
		return rest
	}
	switch it.Type {
	case "message":
		r.phases[it.ID] = it.Phase
		for i, c := range it.Content {
			key := r.contentKey(it.ID, i)
			text, refusal := c.Text, c.Type == "refusal"
			if refusal {
				text = c.Refusal
			}
			r.text(it.ID, i, remaining(key, text), refusal)
			r.logprobs = append(r.logprobs, c.Logprobs...)
			// An empty text is kept too, since its item belongs to the reasoning before it.
			a.Update(key, func() llm.ResponsePart { return &llm.TextPart{} }, func(p llm.ResponsePart) {
				t := p.(*llm.TextPart)
				t.Origin = r.origin(it.ID)
				t.Origin.Details = map[string]any{}
				if it.Phase != "" {
					t.Origin.Details["phase"] = it.Phase
				}
				if refusal {
					t.Origin.Details["refusal"] = true
				}
				if len(c.Annotations) > 0 {
					t.Origin.Details["annotations"] = c.Annotations
				}
				t.Citations = citations(t.Text, c.Annotations)
			})
			a.End(key)
		}
	case "reasoning":
		first := true
		add := func(index int, text string, raw bool) {
			key := r.thinkingKey(it.ID, index, raw)
			r.thinking(it.ID, index, remaining(key, text), raw)
			a.Update(key, func() llm.ResponsePart { return r.thought(it.ID, raw) }, func(p llm.ResponsePart) {
				if first {
					p.(*llm.ThinkingPart).Signature = it.Encrypted
				}
			})
			a.End(key)
			first = false
		}
		for i, s := range it.Summary {
			add(i, s.Text, false)
		}
		for i, c := range it.Content {
			add(i, c.Text, true)
		}
		if first {
			add(0, "", false)
		}
	case "function_call":
		args := string(it.Arguments)
		if strings.HasPrefix(args, `"`) {
			_ = jsonx.Unmarshal(it.Arguments, &args)
		}
		a.ToolCall(key, it.Name, it.CallID, remaining(key, args))
		a.Update(key, nil, func(p llm.ResponsePart) {
			c := p.(*llm.ToolCallPart)
			c.Origin = r.origin(it.ID)
			if it.Namespace != "" {
				c.Origin.Details = map[string]any{"namespace": it.Namespace}
			}
		})
		a.End(key)
	case "compaction":
		a.Part(it.ID, &llm.CompactionPart{Encrypted: it.Encrypted, Origin: r.origin(it.ID)})
	case "tool_search_output", "shell_call_output":
		var item map[string]any
		_ = jsonx.Unmarshal(raw, &item)
		r.result(item, cmp.Or(it.CallID, r.search), true)
	default:
		item, callID := r.nativeCall(raw)
		if it.Type == "tool_search_call" {
			r.search = callID
		}
		a.NativeCall(it.ID, "", "", remaining(it.ID, nativeArgs(item)))
		a.End(it.ID)
		if d := nativeItems[it.Type]; d.result != "" {
			r.result(item, callID, false)
		}
	}
}

// result adds the result of a native tool and the images it made. Some
// results are items of their own.
func (r *itemReader) result(item map[string]any, callID string, own bool) {
	id, _ := item["id"].(string)
	kind, _ := item["type"].(string)
	rest, result, images := splitItem(item)
	p := &llm.NativeResultPart{Tool: nativeItems[kind].kind, CallID: callID, Result: result, Origin: r.origin(id)}
	if own {
		p.Origin.Details = map[string]any{"item": rest}
	}
	if err := item["error"]; err != nil && kind == "mcp_call" {
		p.Outcome, p.Result = llm.Failed, err
	}
	if s := item["status"]; s == "failed" || s == "incomplete" {
		p.Outcome = llm.Failed
	}
	r.a.Part(id+"/result", p)
	for i, f := range images {
		r.image(id, i, f)
		r.a.End(r.contentKey(id, i))
	}
}

// citations converts the annotations of a text.
func citations(text string, annotations []map[string]any) []llm.Citation {
	var list []llm.Citation
	for _, a := range annotations {
		str := func(k string) string { s, _ := a[k].(string); return s }
		num := func(k string) int { n, _ := a[k].(float64); return int(n) }
		c := llm.Citation{URL: str("url"), Document: str("file_id"), Title: cmp.Or(str("title"), str("filename"))}
		if _, ok := a["end_index"]; ok {
			c.Start, c.End = byteRange(text, num("start_index"), num("end_index"))
		} else if _, ok := a["index"]; ok { // the place behind the cited text
			c.Start, c.End = byteRange(text, num("index"), num("index"))
		}
		list = append(list, c)
	}
	return list
}

func (m *responses) malformed(message string, body []byte) error {
	return &llm.APIError{Provider: m.client.Provider, Model: m.name, Kind: llm.ErrBadResponse, Message: message, Body: body}
}

// failures classifies the errors that arrive inside a response. Others mean
// that the request was at fault.
var failures = map[string]error{
	"server_error": llm.ErrOverloaded, "vector_store_timeout": llm.ErrOverloaded, "rate_limit_exceeded": llm.ErrRateLimited,
	"bio_policy": llm.ErrContentFiltered, "image_content_policy_violation": llm.ErrContentFiltered,
}

func (m *responses) failure(data jsontext.Value, message string) error {
	e := &llm.APIError{Provider: m.client.Provider, Model: m.name, Body: data}
	if len(data) > 0 {
		httpx.Describe(e, data)
	}
	e.Message = cmp.Or(e.Message, message)
	if e.Kind == nil {
		e.Kind = cmp.Or(failures[e.Code], llm.ErrInvalidRequest)
	}
	if m.quirks.Classify != nil {
		m.quirks.Classify(e)
	}
	return e
}
