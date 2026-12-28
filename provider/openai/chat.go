package openai

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"time"
	"uuid"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// Chat returns a model served by the Chat Completions API.
func (c Client) Chat(model string) llm.Model {
	m := &chat{client: c.http(), name: model}
	m.profile, m.quirks = c.describe(model)
	m.client.Classify = m.quirks.Classify
	// OpenAI's own tools belong to the Responses API, except for web search,
	// which some models have here too.
	if strings.Contains(model, "-search-") && m.quirks.NativeTools == nil {
		m.profile.NativeTools, m.quirks.NativeTools = []string{native.KindWebSearch}, WebSearch
	}
	if m.quirks.NativeTools == nil {
		m.profile.NativeTools = nil
	}
	m.profile.DeferredToolLoading = false
	m.profile.ImageOutput = m.quirks.ImageOutput
	if c.Describe == nil {
		return newBatchingChat(m)
	}
	return m
}

type chat struct {
	client  *httpx.Client
	name    string
	profile llm.Profile
	quirks  Quirks
	fetch   safehttp.Fetcher
}

func (m *chat) Info() llm.Info {
	return llm.Info{Provider: m.client.Provider, Name: m.name, Profile: m.profile}
}

func (m *chat) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	body, err := m.body(ctx, p, false)
	if err != nil {
		return nil, err
	}
	var message jsontext.Value
	_, err = m.client.JSON(ctx, httpx.Request{Path: "/chat/completions", Body: body, Settings: p.Settings, Model: m.name}, &message)
	return m.parse(message, err)
}

// parse evaluates a complete response, or an error in place of it.
func (m *chat) parse(message []byte, err error) (*llm.Response, error) {
	// A complete message is a stream with a single chunk.
	var failure error
	r := m.reader(func(_ llm.StreamEvent, err error) bool { failure = err; return true })
	if err != nil {
		r.fail(err)
	} else {
		r.read(message)
	}
	r.finish()
	if failure != nil {
		return nil, failure
	}
	return r.a.Response, nil
}

func (m *chat) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		body, err := m.body(ctx, p, true)
		if err != nil {
			yield(nil, err)
			return
		}
		r := m.reader(yield)
		for ev, err := range m.client.Events(ctx, httpx.Request{Path: "/chat/completions", Body: body, Settings: p.Settings, Model: m.name}) {
			if err != nil {
				r.fail(err)
			} else {
				r.read(ev.Data)
			}
			if r.done || r.a.Stopped() {
				return
			}
		}
		if m.quirks.NeedsFinishReason && r.a.Response.FinishReason == "" {
			r.a.Fail(m.malformed("the stream ended without a finish reason", nil))
			return
		}
		r.finish()
	}
}

func (m *chat) malformed(message string, body []byte) error {
	return &llm.APIError{Provider: m.client.Provider, Model: m.name, Kind: llm.ErrBadResponse, Message: message, Body: body}
}

// completion is a response, or a chunk of one.
type completion struct {
	ID                string         `json:"id"`
	Created           float64        `json:"created"`
	Model             string         `json:"model"`
	Choices           []choice       `json:"choices"`
	Usage             *usage         `json:"usage"`
	SystemFingerprint string         `json:"system_fingerprint"`
	ServiceTier       string         `json:"service_tier"`
	Error             jsontext.Value `json:"error"`
	Moderation        any            `json:"moderation"`
}

type choice struct {
	Index        int            `json:"index"`
	Message      jsontext.Value `json:"message"`
	Delta        jsontext.Value `json:"delta"`
	FinishReason string         `json:"finish_reason"`
	Logprobs     *struct {
		Content []any `json:"content"`
		Refusal []any `json:"refusal"`
	} `json:"logprobs"`
}

type message struct {
	Content          jsontext.Value `json:"content"` // a string, or a list of parts
	Refusal          string         `json:"refusal"`
	Reasoning        string         `json:"reasoning"`
	ReasoningContent string         `json:"reasoning_content"`

	ReasoningDetails []map[string]any `json:"reasoning_details"`

	ToolCalls []struct {
		Index    *int   `json:"index"`
		ID       string `json:"id"`
		Function struct {
			Name      string         `json:"name"`
			Arguments jsontext.Value `json:"arguments"` // a string, but some services send an object
		} `json:"function"`
		Extra jsontext.Value `json:"extra_content"` // Gemini: thought signatures
	} `json:"tool_calls"`
	Annotations []annotation `json:"annotations"`
	Images      []struct {
		URL struct {
			URL string `json:"url"`
		} `json:"image_url"`
	} `json:"images"`
}

type annotation struct {
	Type string `json:"type"`
	URL  struct {
		Start   int    `json:"start_index"`
		End     int    `json:"end_index"`
		Title   string `json:"title"`
		URL     string `json:"url"`
		Content string `json:"content"` // OpenRouter: what was found
	} `json:"url_citation"`
}

type usage struct {
	Prompt        int `json:"prompt_tokens"`
	Completion    int `json:"completion_tokens"`
	Reasoning     int `json:"reasoning_tokens"` // of services that do not have it below
	PromptDetails struct {
		Cached     int `json:"cached_tokens"`
		CacheWrite int `json:"cache_write_tokens"`
		Audio      int `json:"audio_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionDetails struct {
		Reasoning int `json:"reasoning_tokens"`
		Audio     int `json:"audio_tokens"`
		Accepted  int `json:"accepted_prediction_tokens"`
		Rejected  int `json:"rejected_prediction_tokens"`
	} `json:"completion_tokens_details"`
}

func (u *usage) convert() llm.Usage {
	out := llm.Usage{
		Requests: 1, InputTokens: u.Prompt, OutputTokens: u.Completion,
		CacheReadTokens: u.PromptDetails.Cached, CacheWriteTokens: u.PromptDetails.CacheWrite, InputAudioTokens: u.PromptDetails.Audio,
		ThinkingTokens: cmp.Or(u.CompletionDetails.Reasoning, u.Reasoning), OutputAudioTokens: u.CompletionDetails.Audio,
	}
	for k, v := range map[string]int{"accepted_prediction_tokens": u.CompletionDetails.Accepted, "rejected_prediction_tokens": u.CompletionDetails.Rejected} {
		if v != 0 {
			if out.Details == nil {
				out.Details = map[string]int{}
			}
			out.Details[k] = v
		}
	}
	return out
}

func (c *completion) failure(m *chat) error {
	if len(c.Error) == 0 || string(c.Error) == "null" {
		return nil
	}
	e := &llm.APIError{Provider: m.client.Provider, Model: m.name, Body: c.Error, Kind: llm.ErrOverloaded}
	httpx.Describe(e, jsonx.MustMarshal(map[string]any{"error": c.Error}))
	var status struct {
		Code int `json:"code"`
	}
	if jsonx.Unmarshal(c.Error, &status) == nil && llm.KindOfStatus(status.Code) != nil {
		e.Status, e.Kind = status.Code, llm.KindOfStatus(status.Code)
	}
	if m.quirks.Classify != nil {
		m.quirks.Classify(e)
	}
	return e
}

// reader turns messages and deltas into a response.
type reader struct {
	model     *chat
	a         *llm.Assembler
	logprobs  []any
	citations []annotation // sometimes sent before the text
	native    string       // finish reason in the provider's words
	calls     int
	images    int
	text      bool // text has begun
	done      bool
}

func (m *chat) reader(yield func(llm.StreamEvent, error) bool) *reader {
	a := llm.NewAssembler(yield)
	a.Tags = m.profile.ThinkingTags
	a.Response.Provider, a.Response.Model = m.client.Provider, m.name
	return &reader{model: m, a: a}
}

// fail ends the response with an error, unless the service has said enough
// for a response all the same.
func (r *reader) fail(err error) {
	if e, ok := errors.AsType[*llm.APIError](err); ok && r.model.quirks.Recover != nil && r.model.quirks.Recover(r.a, e) {
		r.finish()
		return
	}
	r.a.Fail(err)
}

// read evaluates a response or a chunk of one.
func (r *reader) read(data []byte) {
	if inspect := r.model.quirks.Inspect; inspect != nil {
		var chunk map[string]any
		if jsonx.Unmarshal(data, &chunk) == nil && chunk != nil {
			inspect(r.a, chunk, firstMessage(chunk))
			data = jsonx.MustMarshal(chunk)
		}
	}
	var c completion
	if err := jsonx.Unmarshal(data, &c); err != nil {
		r.a.Fail(r.model.malformed(err.Error(), data))
		return
	}
	if err := c.failure(r.model); err != nil {
		r.fail(err)
		return
	}
	r.add(&c)
}

// firstMessage returns the message or delta in a chunk, or an empty map.
func firstMessage(chunk map[string]any) map[string]any {
	choices, _ := chunk["choices"].([]any)
	if len(choices) > 0 {
		choice, _ := choices[0].(map[string]any)
		for _, k := range []string{"message", "delta"} {
			if m, ok := choice[k].(map[string]any); ok {
				return m
			}
		}
	}
	return map[string]any{}
}

func (r *reader) add(c *completion) {
	resp := r.a.Response
	resp.ID = cmp.Or(resp.ID, c.ID)
	resp.Model = cmp.Or(c.Model, resp.Model)
	if c.Created > 0 && resp.Time.IsZero() {
		r.detail("created", time.Unix(int64(c.Created), 0).UTC().Format(time.RFC3339))
	}
	if c.ServiceTier != "" {
		r.detail("service_tier", c.ServiceTier)
	}
	if c.SystemFingerprint != "" {
		r.detail("system_fingerprint", c.SystemFingerprint)
	}
	if c.Moderation != nil {
		r.detail("moderation", c.Moderation)
	}
	if c.Usage != nil { // repeated totals replace each other
		u := c.Usage.convert()
		u.Cost = resp.Usage.Cost // set by Inspect, like further details
		for k, v := range resp.Usage.Details {
			if u.Details == nil {
				u.Details = map[string]int{}
			}
			u.Details[k] = v
		}
		resp.Usage = u
	}
	for _, ch := range c.Choices {
		if ch.Index != 0 {
			continue
		}
		raw := ch.Message
		if len(raw) == 0 || string(raw) == "null" {
			raw = ch.Delta
		}
		if len(raw) > 0 && string(raw) != "null" {
			r.message(raw)
		}
		if ch.Logprobs != nil {
			r.logprobs = append(append(r.logprobs, ch.Logprobs.Content...), ch.Logprobs.Refusal...)
		}
		if ch.FinishReason != "" {
			r.native = ch.FinishReason
			resp.FinishReason = finishReason(ch.FinishReason)
		}
	}
}

func (r *reader) detail(k string, v any) {
	if r.a.Response.Details == nil {
		r.a.Response.Details = map[string]any{}
	}
	r.a.Response.Details[k] = v
}

func finishReason(s string) llm.FinishReason {
	switch strings.ToLower(s) {
	case "stop", "eos", "end_turn", "stop_sequence":
		return llm.FinishStop
	case "length", "max_tokens", "model_length", "model_context_window_exceeded":
		return llm.FinishLength
	case "tool_calls", "function_call", "tool_use":
		return llm.FinishToolCalls
	case "content_filter", "safety", "refusal", "sensitive":
		return llm.FinishContentFilter
	case "error", "network_error":
		return llm.FinishError
	}
	return llm.FinishReason(s)
}

func (r *reader) message(raw jsontext.Value) {
	a, name := r.a, r.model.client.Provider
	var m message
	if err := jsonx.Unmarshal(raw, &m); err != nil {
		a.Fail(r.model.malformed(err.Error(), raw))
		return
	}
	thinking, field := m.ReasoningContent, "reasoning_content"
	if thinking == "" {
		thinking, field = m.Reasoning, "reasoning"
	}
	if f := r.model.quirks.ThinkingField; f != "" && f != field {
		var fields map[string]jsontext.Value
		if jsonx.Unmarshal(raw, &fields) == nil {
			thinking, field = "", f
			_ = jsonx.Unmarshal(fields[f], &thinking)
		}
	}
	if r.model.quirks.ReasoningDetails && len(m.ReasoningDetails) > 0 {
		r.details(m.ReasoningDetails)
	} else if thinking != "" {
		a.Update("thinking", func() llm.ResponsePart {
			return &llm.ThinkingPart{Origin: llm.Origin{ID: field, Provider: name}}
		}, func(llm.ResponsePart) {})
		a.Thinking("thinking", thinking)
	}
	for _, text := range contents(m.Content) {
		if text.thinking {
			a.Thinking("thinking", text.text)
			continue
		}
		if r.model.quirks.TrimStart && !r.text {
			text.text = strings.TrimLeft(text.text, " \r\n")
			r.text = text.text != ""
		}
		a.Text("text", text.text)
	}
	if m.Refusal != "" {
		a.Text("text", m.Refusal)
		r.detail("refusal", true)
	}
	r.citations = append(r.citations, m.Annotations...)
	for _, c := range m.ToolCalls {
		i := r.calls
		switch {
		case c.Index != nil:
			i = *c.Index
		case c.ID == "" && c.Function.Name == "" && i > 0:
			i-- // more of the last call
		default:
			r.calls++
		}
		args := string(c.Function.Arguments)
		if len(args) > 0 && args[0] == '"' {
			_ = jsonx.Unmarshal(c.Function.Arguments, &args)
		} else if args == "null" {
			args = ""
		}
		key := fmt.Sprint("call ", i)
		a.ToolCall(key, c.Function.Name, c.ID, args)
		if len(c.Extra) > 0 {
			var extra any
			_ = jsonx.Unmarshal(c.Extra, &extra)
			a.Update(key, nil, func(p llm.ResponsePart) {
				p.(*llm.ToolCallPart).Origin = llm.Origin{Provider: name, Details: map[string]any{"extra_content": extra}}
			})
		}
	}
	for _, image := range m.Images {
		a.Part(fmt.Sprint("image ", r.images), &llm.FilePart{File: llm.FileURL(image.URL.URL), Origin: llm.Origin{Provider: name}})
		r.images++
	}
}

func (r *reader) finish() {
	if r.done {
		return
	}
	r.done = true
	resp := r.a.Response
	if resp.Usage.Requests == 0 {
		resp.Usage.Requests = 1
	}
	r.cite()
	if r.logprobs != nil {
		r.detail("logprobs", r.logprobs)
	}
	if r.native != "" {
		r.detail("finish_reason", r.native)
	}
	for _, c := range resp.ToolCalls() {
		if c.CallID == "" { // some services leave it out
			c.CallID = "call_" + uuid.NewV7().String()
		}
	}
	if len(resp.ToolCalls()) > 0 && (resp.FinishReason == llm.FinishStop || resp.FinishReason == "") {
		resp.FinishReason = llm.FinishToolCalls
	}
	if resp.Details["refusal"] != nil && resp.FinishReason == llm.FinishStop {
		resp.FinishReason = llm.FinishContentFilter
	}
	r.a.Finish()
}

// cite adds the citations to the text, which has to be complete to convert
// their positions.
func (r *reader) cite() {
	if len(r.citations) == 0 {
		return
	}
	r.a.Update("text", nil, func(p llm.ResponsePart) {
		t, ok := p.(*llm.TextPart)
		if !ok {
			return
		}
		for _, c := range r.citations {
			if c.Type == "url_citation" {
				start, end := byteRange(t.Text, c.URL.Start, c.URL.End)
				t.Citations = append(t.Citations, llm.Citation{Start: start, End: end, URL: c.URL.URL, Title: c.URL.Title, Quote: c.URL.Content})
			}
		}
	})
}

type content struct {
	text     string
	thinking bool
}

// contents reads message content, which is a string or a list of parts.
func contents(raw jsontext.Value) []content {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	if raw[0] == '"' {
		var s string
		_ = jsonx.Unmarshal(raw, &s)
		return []content{{text: s}}
	}
	var parts []struct {
		Type     string         `json:"type"`
		Text     string         `json:"text"`
		Thinking jsontext.Value `json:"thinking"`
	}
	_ = jsonx.Unmarshal(raw, &parts)
	var out []content
	for _, p := range parts {
		if p.Type == "thinking" {
			for _, t := range contents(p.Thinking) {
				out = append(out, content{t.text, true})
			}
			continue
		}
		out = append(out, content{text: p.Text})
	}
	return out
}

// byteRange converts offsets in characters to offsets in bytes.
func byteRange(s string, start, end int) (int, int) {
	from, to, n := len(s), len(s), 0
	for i := range s {
		if n == start {
			from = i
		}
		if n == end {
			to = i
			break
		}
		n++
	}
	return from, to
}

// body builds the request.
func (m *chat) body(ctx context.Context, p *llm.Prompt, stream bool) (map[string]any, error) {
	q, s, o := m.quirks, p.Settings, options(p.Settings)
	messages, err := m.messages(ctx, p)
	if err != nil {
		return nil, err
	}
	b := map[string]any{"model": m.name, "messages": messages}
	put := func(k string, v any, set bool) {
		if set && !slices.Contains(q.Unsupported, k) {
			b[k] = v
		}
	}
	if stream {
		b["stream"] = true
		put("stream_options", map[string]any{"include_usage": true}, !q.NoStreamOptions)
	}
	put(cmp.Or(q.MaxTokensField, "max_completion_tokens"), s.MaxTokens, s.MaxTokens > 0)

	if e := effort(s.Thinking, m.profile, q); e != "" {
		fields := map[string]any{"reasoning_effort": e}
		if q.ThinkingBody != nil {
			fields = q.ThinkingBody(e)
		}
		for k, v := range fields {
			put(k, v, true)
		}
	}
	if !m.profile.NoSampling && !(q.ThinkingBody == nil && thinks(s.Thinking, m.profile, q)) {
		put("temperature", s.Temperature, s.Temperature != nil)
		put("top_p", s.TopP, s.TopP != nil)
		put("top_k", s.TopK, q.TopK && s.TopK > 0)
		put("presence_penalty", s.PresencePenalty, s.PresencePenalty != nil)
		put("frequency_penalty", s.FrequencyPenalty, s.FrequencyPenalty != nil)
		put("logit_bias", s.LogitBias, len(s.LogitBias) > 0)
		put("logprobs", true, o.Logprobs || o.TopLogprobs > 0)
		put("top_logprobs", o.TopLogprobs, o.TopLogprobs > 0)
	}
	put("seed", s.Seed, s.Seed != nil)
	put("stop", s.Stop, len(s.Stop) > 0)
	put("service_tier", s.ServiceTier, s.ServiceTier != "")
	put("user", o.User, o.User != "")
	put("safety_identifier", o.SafetyIdentifier, o.SafetyIdentifier != "")
	put("store", o.Store, o.Store != nil)
	put("metadata", o.Metadata, len(o.Metadata) > 0)
	put("verbosity", o.Verbosity, o.Verbosity != "")
	put("prompt_cache_key", o.PromptCacheKey, o.PromptCacheKey != "")
	put("prompt_cache_retention", cmp.Or(o.PromptCacheRetention, retention(s.Cache)), o.PromptCacheRetention != "" || retention(s.Cache) != "" && !q.CacheBreakpoints)
	put("moderation", o.Moderation, len(o.Moderation) > 0)
	put("modalities", []string{"image", "text"}, p.WantsImage)
	if o.Prediction != "" {
		put("prediction", map[string]any{"type": "content", "content": o.Prediction}, true)
	}

	if err := m.tools(p, b, put); err != nil {
		return nil, err
	}
	if len(p.NativeTools) > 0 {
		for _, t := range p.NativeTools {
			if !m.profile.Supports(t.NativeKind()) {
				return nil, llm.Unsupportedf("the native tool %s with %s in the Chat Completions API", t.NativeKind(), m.Info().ID())
			}
		}
		if err := q.NativeTools(p, b); err != nil {
			return nil, err
		}
	}
	if p.Output != nil {
		b["response_format"] = m.format(p.Output)
	}
	if q.Prepare != nil {
		if err := q.Prepare(p, b); err != nil {
			return nil, err
		}
	}
	return b, nil
}

func retention(c llm.Cache) string {
	if c == llm.CacheLong {
		return "24h"
	}
	return ""
}

func (m *chat) format(o *llm.OutputSpec) any {
	if o.Mode == llm.OutputPrompted || !m.profile.JSONSchema {
		if !m.profile.JSONObject {
			return map[string]any{"type": "text"}
		}
		return map[string]any{"type": "json_object"}
	}
	schema, strict := Parameters(o.Schema, always(o.Strict), m.quirks)
	f := map[string]any{"name": o.Name, "schema": schema}
	if !m.quirks.NoStrict {
		f["strict"] = strict
	}
	if o.Description != "" {
		f["description"] = o.Description
	}
	return map[string]any{"type": "json_schema", "json_schema": f}
}

// WebSearch is a value for Quirks.NativeTools. It asks for a web search in the
// way of OpenAI's search models, with the field web_search_options.
func WebSearch(p *llm.Prompt, body map[string]any) error {
	for _, t := range p.NativeTools {
		w, ok := t.(*native.WebSearch)
		if !ok {
			return llm.Unsupportedf("the native tool %s in the Chat Completions API", t.NativeKind())
		}
		if len(w.AllowedDomains) > 0 || len(w.BlockedDomains) > 0 {
			return llm.Unsupportedf("limiting a web search to domains in the Chat Completions API")
		}
		o := map[string]any{}
		if w.ContextSize != "" {
			o["search_context_size"] = w.ContextSize
		}
		if w.Location != nil {
			o["user_location"] = map[string]any{"type": "approximate", "approximate": w.Location}
		}
		body["web_search_options"] = o
	}
	return nil
}

func (m *chat) tools(p *llm.Prompt, b map[string]any, put func(string, any, bool)) error {
	tools, choice := p.Tools, p.ToolChoice
	if len(choice.Names) > 0 && (len(choice.Names) > 1 || choice.Mode == llm.ChooseAuto) {
		// Several names cannot be expressed, so offer only those tools.
		tools = slices.DeleteFunc(slices.Clone(tools), func(t llm.ToolSpec) bool { return !slices.Contains(choice.Names, t.Name) })
	}
	if len(tools) == 0 {
		return nil
	}
	q := m.quirks
	q.NoStrict = q.NoStrict || !m.profile.StrictTools // which may be possible for output only
	var list []any
	for _, t := range tools {
		schema, strict := Parameters(t.Parameters, toolStrict(t), q)
		f := map[string]any{"name": t.Name, "description": describeTool(t), "parameters": schema}
		if strict {
			f["strict"] = true
		}
		list = append(list, map[string]any{"type": "function", "function": f})
	}
	b["tools"] = list
	put("parallel_tool_calls", p.Settings.ParallelTools, p.Settings.ParallelTools != nil)

	mode, err := toolMode(p, m.Info(), m.quirks)
	if err != nil {
		return err
	}
	if mode == "required" && len(choice.Names) == 1 {
		b["tool_choice"] = map[string]any{"type": "function", "function": map[string]any{"name": choice.Names[0]}}
		return nil
	}
	b["tool_choice"] = mode
	return nil
}

// describeTool adds the return type to a tool's description if it is to be shown.
func describeTool(t llm.ToolSpec) string {
	if t.Returns == nil {
		return t.Description
	}
	return strings.TrimSpace(t.Description + "\n\nReturns JSON with this schema: " + string(jsonx.MustMarshal(t.Returns)))
}

func (m *chat) messages(ctx context.Context, p *llm.Prompt) ([]any, error) {
	q := m.quirks
	system, turns := p.Turns(llm.TurnOptions{SystemInHistory: m.profile.SystemInHistory && !q.OneSystemMessage})
	role := cmp.Or(q.SystemRole, "system")
	var out []any
	var instructions []string
	for _, i := range system {
		if i.Text != "" {
			instructions = append(instructions, i.Text)
		}
	}
	if len(instructions) > 0 {
		out = append(out, map[string]any{"role": role, "content": strings.Join(instructions, "\n\n")})
	}
	for _, t := range turns {
		if t.Response != nil {
			if msg := m.assistant(t.Response); msg != nil {
				out = append(out, msg)
			}
			continue
		}
		var user, attached []any
		for _, part := range t.Parts {
			switch part := part.(type) {
			case *llm.SystemPart:
				out = append(out, map[string]any{"role": role, "content": part.Text})
			case *llm.ToolResultPart:
				out = append(out, map[string]any{"role": "tool", "tool_call_id": m.callID(part.CallID), "content": part.Text})
				if len(part.Files) > 0 { // only text is possible in the role tool
					attached = append(attached, textContent("Files returned by "+part.Tool+" (call "+part.CallID+"):"))
					for _, f := range part.Files {
						c, err := m.file(ctx, f)
						if err != nil {
							return nil, err
						}
						attached = append(attached, c)
					}
				}
			case *llm.UserPart:
				c, err := m.content(ctx, part)
				if err != nil {
					return nil, err
				}
				if len(c) > 0 {
					user = append(user, userMessage(c))
				}
			}
		}
		if len(attached) > 0 {
			out = append(out, userMessage(attached))
		}
		out = append(out, user...)
	}
	return out, nil
}

func userMessage(content []any) any {
	if len(content) == 1 {
		if t, ok := content[0].(map[string]any); ok && t["type"] == "text" && len(t) == 2 {
			return map[string]any{"role": "user", "content": t["text"]}
		}
	}
	return map[string]any{"role": "user", "content": content}
}

func textContent(s string) any { return map[string]any{"type": "text", "text": s} }

func (m *chat) assistant(r *llm.Response) any {
	msg := map[string]any{"role": "assistant"}
	var text []string
	var thinking strings.Builder
	var calls, details []any
	field := m.quirks.ThinkingField
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.TextPart:
			if p.Text != "" {
				text = append(text, p.Text)
			}
		case *llm.SpeechPart:
			text = append(text, p.Transcript)
		case *llm.ThinkingPart:
			if m.quirks.ReplayThinking == "tags" && p.Text != "" {
				tags := m.profile.ThinkingTags
				if tags[0] == "" {
					tags = [2]string{"<think>", "</think>"}
				}
				text = append(text, tags[0]+"\n"+p.Text+"\n"+tags[1])
			}
			if d := detail(p); d != nil && m.quirks.ReasoningDetails && p.Origin.IsFrom(m.client.Provider) {
				details = append(details, d)
			} else if p.Origin.IsFrom(m.client.Provider) {
				thinking.WriteString(p.Text)
				field = cmp.Or(field, p.Origin.ID)
			}
		case *llm.ToolCallPart:
			call := map[string]any{"id": m.callID(p.CallID), "type": "function", "function": map[string]any{"name": p.Tool, "arguments": string(p.Object())}}
			if x := p.Origin.Details["extra_content"]; x != nil && p.Origin.IsFrom(m.client.Provider) {
				call["extra_content"] = x
			}
			calls = append(calls, call)
		}
	}
	if len(text) > 0 {
		msg["content"] = strings.Join(text, "\n\n")
	}
	if len(calls) > 0 {
		msg["tool_calls"] = calls
	}
	if m.quirks.ReplayThinking == "field" && (thinking.Len() > 0 || m.quirks.ReplayAlways && len(calls) > 0) {
		msg[cmp.Or(field, "reasoning_content")] = thinking.String()
	}
	if len(details) > 0 {
		msg["reasoning_details"] = details
	}
	if m.quirks.Replay != nil {
		m.quirks.Replay(r, msg)
	}
	if len(msg) == 1 { // nothing but the role
		return nil
	}
	return msg
}

func (m *chat) content(ctx context.Context, p *llm.UserPart) ([]any, error) {
	var out []any
	for _, c := range p.Content {
		switch c := c.(type) {
		case llm.Text:
			out = append(out, textContent(string(c)))
		case llm.CachePoint:
			if len(out) == 0 {
				continue
			}
			if last := out[len(out)-1].(map[string]any); m.quirks.CachePoint != nil {
				m.quirks.CachePoint(last, c.TTL)
			} else if m.quirks.CacheBreakpoints {
				last["prompt_cache_breakpoint"] = map[string]any{"mode": "explicit"}
			}
		case *llm.File:
			f, err := m.file(ctx, c)
			if err != nil {
				return nil, err
			}
			out = append(out, f)
		}
	}
	return out, nil
}

// fetch returns f with its bytes, downloading them if necessary.
func fetch(ctx context.Context, d *safehttp.Fetcher, f *llm.File) (*llm.File, error) {
	if len(f.Data) > 0 || f.URL == "" {
		return f, nil
	}
	got, err := d.Get(ctx, f.URL)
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

func (m *chat) file(ctx context.Context, f *llm.File) (any, error) {
	if f.ID != "" && f.Provider != m.client.Provider {
		return nil, fmt.Errorf("file %s was uploaded to %s and cannot be used with %s", f.ID, f.Provider, m.client.Provider)
	}
	var err error
	if f.Download {
		if f, err = fetch(ctx, &m.fetch, f); err != nil {
			return nil, err
		}
	}
	if m.quirks.File != nil {
		if part, err := m.quirks.File(f); part != nil || err != nil {
			return part, err
		}
	}
	if f.ID != "" {
		return map[string]any{"type": "file", "file": map[string]any{"file_id": f.ID}}, nil
	}
	remote := f.URL != "" && len(f.Data) == 0
	if f.IsImage() {
		image := map[string]any{"url": f.URL}
		if !remote {
			image["url"] = f.DataURL()
		}
		if d, ok := f.Extra["detail"]; ok {
			image["detail"] = d
		}
		return map[string]any{"type": "image_url", "image_url": image}, nil
	}
	if remote && m.quirks.FileURLs && !f.IsAudio() && !f.IsVideo() {
		return map[string]any{"type": "file", "file": map[string]any{"file_data": f.URL, "filename": f.Label()}}, nil
	}
	if f, err = fetch(ctx, &m.fetch, f); err != nil {
		return nil, err
	}
	switch {
	case f.IsImage(): // the type was not known before the download
		return map[string]any{"type": "image_url", "image_url": map[string]any{"url": f.DataURL()}}, nil
	case f.IsAudio():
		data := f.Base64()
		if m.quirks.AudioURI {
			data = f.DataURL()
		}
		return map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": data, "format": f.Extension()}}, nil
	case f.IsText():
		return textContent(TextFile(f)), nil
	case f.IsVideo():
		return nil, llm.Unsupportedf("video input with %s", m.Info().ID())
	case len(f.Data) == 0:
		return nil, errors.New("a file has neither data nor a URL")
	}
	name := f.Name
	if name == "" {
		name = "filename." + f.Extension()
	}
	return map[string]any{"type": "file", "file": map[string]any{"file_data": f.DataURL(), "filename": name}}, nil
}

// TextFile shows a text file as text, with markers around it.
func TextFile(f *llm.File) string {
	return fmt.Sprintf("-----BEGIN FILE id=%q type=%q-----\n%s\n-----END FILE id=%q-----", f.Label(), f.MediaType, f.Data, f.Label())
}
