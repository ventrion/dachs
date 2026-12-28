package openai

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// body builds the request for a response, or for the compaction of a conversation.
func (m *responses) body(ctx context.Context, p *llm.Prompt, compact bool) (map[string]any, error) {
	q, s, o := m.quirks, p.Settings, options(p.Settings)
	if o.PreviousResponse != "" && o.Conversation != "" {
		return nil, llm.Unsupportedf("continuing both a previous response and a conversation")
	}
	if compact && o.Conversation != "" {
		return nil, llm.Unsupportedf("compacting a stored conversation")
	}
	if len(s.Stop) > 0 {
		return nil, llm.Unsupportedf("stop sequences in the Responses API")
	}
	b := map[string]any{"model": m.name}
	put := func(k string, v any, set bool) {
		if set && !slices.Contains(q.Unsupported, k) {
			b[k] = v
		}
	}

	system, turns := p.Turns(llm.TurnOptions{Provider: m.client.Provider, SystemInHistory: m.profile.SystemInHistory && !q.OneSystemMessage})
	turns, previous := m.unsent(turns, o, compact)
	put("previous_response_id", previous, previous != "")
	put("conversation", o.Conversation, o.Conversation != "")
	stateful := previous != "" || o.Conversation != ""

	text := map[string]any{}
	if p.Output != nil {
		text["format"] = m.format(p.Output)
	}
	if o.Verbosity != "" {
		text["verbosity"] = o.Verbosity
	}
	put("text", text, len(text) > 0)

	cached := q.CacheBreakpoints && (s.Cache == llm.CacheShort || s.Cache == llm.CacheLong)
	input, instructions := m.instructions(system, cached, stateful, p.Output != nil && !m.schemaOutput(p.Output))
	input, err := m.input(ctx, input, turns)
	if err != nil {
		return nil, err
	}
	if len(input) == 0 && !stateful { // which is refused even if there are instructions
		input = []any{inputMessage("user", []any{inputText("")})}
	}
	b["input"] = input
	put("instructions", instructions, instructions != "")

	if err := m.tools(p, b, put); err != nil {
		return nil, err
	}

	reasoning := map[string]any{}
	if e := effort(s.Thinking, m.profile, q); e != "" {
		reasoning["effort"] = e
	}
	if o.ReasoningMode != "" && q.ReasoningMode {
		reasoning["mode"] = o.ReasoningMode
	}
	if m.profile.Thinking {
		if o.ReasoningSummary != "" && o.ReasoningSummary != "none" {
			reasoning["summary"] = o.ReasoningSummary
		}
		keep := o.ReasoningContext
		if q.ReasoningContext {
			keep = cmp.Or(keep, "all_turns") // earlier reasoning is sent back, so let the model see it
		} else if keep == "all_turns" {
			keep = ""
		}
		if keep != "" {
			reasoning["context"] = keep
		}
	}
	put("reasoning", reasoning, len(reasoning) > 0)
	if !m.profile.NoSampling && !thinks(s.Thinking, m.profile, q) {
		put("temperature", s.Temperature, s.Temperature != nil)
		put("top_p", s.TopP, s.TopP != nil)
		put("top_logprobs", o.TopLogprobs, o.TopLogprobs > 0)
	}

	put("max_output_tokens", s.MaxTokens, s.MaxTokens > 0)
	put("service_tier", s.ServiceTier, s.ServiceTier != "")
	put("user", o.User, o.User != "")
	put("safety_identifier", o.SafetyIdentifier, o.SafetyIdentifier != "")
	put("store", o.Store, o.Store != nil)
	put("metadata", o.Metadata, len(o.Metadata) > 0)
	put("truncation", o.Truncation, o.Truncation != "")
	put("background", true, o.Background)
	put("moderation", o.Moderation, len(o.Moderation) > 0)
	put("prompt_cache_key", o.PromptCacheKey, o.PromptCacheKey != "")
	if cached {
		ttl := "30m"
		if s.Cache == llm.CacheLong {
			ttl = "12h"
		}
		put("prompt_cache_options", map[string]any{"mode": "implicit", "ttl": ttl}, true)
	}
	keep := o.PromptCacheRetention
	if keep == "" && !q.CacheBreakpoints {
		keep = retention(s.Cache)
	}
	put("prompt_cache_retention", keep, keep != "")
	if o.CompactAt > 0 {
		put("context_management", []any{map[string]any{"type": "compaction", "compact_threshold": o.CompactAt}}, true)
	}
	include := m.include(p, true)
	put("include", include, len(include) > 0)
	return b, nil
}

// include lists the data that is only returned on request. Encrypted
// reasoning can be asked for only when a response is created.
func (m *responses) include(p *llm.Prompt, create bool) []string {
	o := options(p.Settings)
	var list []string
	if create && m.profile.Thinking {
		list = append(list, "reasoning.encrypted_content")
	}
	if slices.ContainsFunc(p.NativeTools, func(t llm.NativeTool) bool { return t.NativeKind() == native.KindCodeExecution }) {
		list = append(list, "code_interpreter_call.outputs")
	}
	if (o.Logprobs || o.TopLogprobs > 0) && !thinks(p.Settings.Thinking, m.profile, m.quirks) {
		list = append(list, "message.output_text.logprobs")
	}
	for _, v := range o.Include {
		if !slices.Contains(list, v) && (create || v != "reasoning.encrypted_content") {
			list = append(list, v)
		}
	}
	return list
}

// unsent returns the turns OpenAI does not have yet, with the ID of the stored
// response they follow.
func (m *responses) unsent(turns []llm.Turn, o Options, compact bool) (rest []llm.Turn, previous string) {
	if o.PreviousResponse != "" && o.PreviousResponse != "auto" {
		previous = o.PreviousResponse
	}
	start := 0
	for i, t := range turns {
		r := t.Response
		if r == nil || r.Provider != m.client.Provider || r.ID == "" || r.State != llm.Complete || r.Details["compaction"] == true {
			continue
		}
		if o.Conversation != "" {
			if r.Details["conversation_id"] == o.Conversation {
				start = i + 1
			}
			continue
		}
		if o.PreviousResponse == "" || r.Details["store"] == false || i == len(turns)-1 && !compact {
			continue
		}
		// After a certain response, only those that continue it count.
		if o.PreviousResponse == "auto" || r.ID == previous || r.Details["previous_response_id"] == previous {
			previous, start = r.ID, i+1
		}
	}
	return turns[start:], previous
}

// schemaOutput reports whether o is enforced with its schema.
func (m *responses) schemaOutput(o *llm.OutputSpec) bool {
	return o.Mode != llm.OutputPrompted && m.profile.JSONSchema || !m.profile.JSONObject
}

func (m *responses) format(o *llm.OutputSpec) any {
	if !m.schemaOutput(o) {
		return map[string]any{"type": "json_object"}
	}
	if o.Mode == llm.OutputPrompted || !m.profile.JSONSchema {
		return map[string]any{"type": "text"}
	}
	schema, strict := Parameters(o.Schema, always(o.Strict), m.quirks)
	f := map[string]any{"type": "json_schema", "name": o.Name, "schema": schema}
	if !m.quirks.NoStrict {
		f["strict"] = strict
	}
	if o.Description != "" {
		f["description"] = o.Description
	}
	return f
}

// instructions divides the system prompt between the first items of the input
// and the field for instructions. That field is the normal place, and the only
// one while OpenAI keeps the input, because it is replaced with every request.
func (m *responses) instructions(system []llm.Instruction, cached, stateful, jsonObject bool) (input []any, field string) {
	join := func(list []llm.Instruction) string { return (&llm.Prompt{Instructions: list}).SystemText() }
	add := func(text string) {
		if text != "" {
			input = append(input, inputMessage(m.role(), []any{inputText(text)}))
		}
	}
	switch {
	case jsonObject: // which is refused unless the input mentions JSON
		add(join(system))
		return input, ""
	case stateful || !cached && !m.quirks.InstructionsLast:
		return nil, join(system)
	}
	static := slices.IndexFunc(system, func(i llm.Instruction) bool { return i.Dynamic })
	if static < 0 {
		static = len(system)
	}
	if add(join(system[:static])); cached {
		breakpoint(input)
	}
	if m.quirks.InstructionsLast {
		return input, join(system[static:])
	}
	add(join(system[static:]))
	return input, ""
}

func (m *responses) role() string { return cmp.Or(m.quirks.SystemRole, "system") }

func inputText(s string) map[string]any { return map[string]any{"type": "input_text", "text": s} }

// plain returns the text of content that is nothing but a text.
func plain(content []any) (string, bool) {
	if len(content) != 1 {
		return "", false
	}
	c := content[0].(map[string]any)
	s, ok := c["text"].(string)
	return s, ok && len(c) == 2
}

func inputMessage(role string, content []any) map[string]any {
	if s, ok := plain(content); ok {
		return map[string]any{"role": role, "content": s}
	}
	return map[string]any{"role": role, "content": content}
}

// breakpoint has the cache end after the last item that can be marked.
func breakpoint(input []any) {
	for _, item := range slices.Backward(input) {
		item := item.(map[string]any)
		field := "content"
		if item["type"] == "function_call_output" {
			field = "output"
		} else if item["role"] == nil || item["role"] == "assistant" {
			continue
		}
		content, ok := item[field].([]any)
		if !ok {
			content = []any{inputText(item[field].(string))}
			item[field] = content
		}
		if len(content) > 0 {
			mark(content[len(content)-1])
			return
		}
	}
}

func mark(content any) {
	content.(map[string]any)["prompt_cache_breakpoint"] = map[string]any{"mode": "explicit"}
}

// input appends the items for the turns to those at the start of the input.
func (m *responses) input(ctx context.Context, input []any, turns []llm.Turn) ([]any, error) {
	for _, t := range turns {
		if t.Response != nil {
			input = append(input, m.output(t.Response)...)
			continue
		}
		for _, part := range t.Parts {
			switch part := part.(type) {
			case *llm.SystemPart:
				input = append(input, inputMessage(m.role(), []any{inputText(part.Text)}))
			case *llm.ToolResultPart:
				var content []any
				if part.Text != "" || len(part.Files) == 0 {
					content = append(content, inputText(part.Text))
				}
				for _, f := range part.Files {
					c, err := m.file(ctx, f)
					if err != nil {
						return nil, err
					}
					content = append(content, c)
				}
				result := map[string]any{"type": "function_call_output", "call_id": part.CallID, "output": content}
				if s, ok := plain(content); ok {
					result["output"] = s
				}
				input = append(input, result)
			case *llm.UserPart:
				var content []any
				for _, c := range part.Content {
					switch c := c.(type) {
					case llm.Text:
						content = append(content, inputText(string(c)))
					case llm.CachePoint:
						switch {
						case !m.quirks.CacheBreakpoints:
						case len(content) > 0:
							mark(content[len(content)-1])
						default:
							breakpoint(input)
						}
					case *llm.File:
						f, err := m.file(ctx, c)
						if err != nil {
							return nil, err
						}
						content = append(content, f)
					}
				}
				if len(content) > 0 {
					input = append(input, inputMessage("user", content))
				}
			}
		}
	}
	return input, nil
}

func (m *responses) file(ctx context.Context, f *llm.File) (any, error) {
	if f.ID != "" && f.Provider != m.client.Provider {
		return nil, fmt.Errorf("file %s was uploaded to %s and cannot be used with %s", f.ID, f.Provider, m.client.Provider)
	}
	// OpenAI downloads images and documents itself.
	if remote := f.ID == "" && f.URL != ""; remote && (f.Download || f.IsAudio() || f.IsVideo()) {
		var err error
		if f, err = fetch(ctx, &m.fetch, f); err != nil {
			return nil, err
		}
	}
	id, data := f.ID != "", len(f.Data) > 0
	if !id && !data && f.URL == "" {
		return nil, errors.New("a file has neither data nor a URL")
	}
	switch {
	case f.IsVideo():
		return nil, llm.Unsupportedf("video input with %s", m.Info().ID())
	case f.IsAudio():
		if !slices.Contains(m.profile.InputTypes, "audio/") {
			return nil, llm.Unsupportedf("audio input with %s in the Responses API", m.Info().ID())
		}
		if id {
			return map[string]any{"type": "input_audio", "file_id": f.ID}, nil
		}
		return map[string]any{"type": "input_audio", "audio_url": f.DataURL()}, nil
	case f.IsImage():
		image := map[string]any{"type": "input_image"}
		switch {
		case id:
			image["file_id"] = f.ID
		case data:
			image["image_url"] = f.DataURL()
		default:
			image["image_url"] = f.URL
		}
		if d, ok := f.Extra["detail"]; ok {
			image["detail"] = d
		}
		return image, nil
	case id:
		return map[string]any{"type": "input_file", "file_id": f.ID}, nil
	case !data:
		return map[string]any{"type": "input_file", "file_url": f.URL}, nil
	case f.IsText():
		return inputText(TextFile(f)), nil
	}
	return map[string]any{"type": "input_file", "file_data": f.DataURL(), "filename": cmp.Or(f.Name, "filename."+f.Extension())}, nil
}

// output returns the items that send a response back.
func (m *responses) output(r *llm.Response) []any {
	if r.State == llm.Suspended && r.Provider == m.client.Provider {
		return nil // the response that completed it has everything
	}
	identified := m.identified(r)
	var items []any
	var last map[string]any // the last item with an ID, which can consist of several parts
	calls := map[string]map[string]any{}
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.TextPart:
			own := p.Origin.IsFrom(m.client.Provider)
			var phase any
			if own && m.quirks.Phases {
				phase = p.Origin.Details["phase"]
			}
			if !identified || !own || p.Origin.ID == "" {
				if p.Text != "" {
					items = append(items, assistant(p.Text, phase))
				}
				continue
			}
			c := map[string]any{"type": "output_text", "text": p.Text, "annotations": []any{}}
			if a, ok := p.Origin.Details["annotations"]; ok {
				c["annotations"] = a
			}
			if p.Origin.Details["refusal"] == true {
				c = map[string]any{"type": "refusal", "refusal": p.Text}
			}
			if last != nil && last["id"] == p.Origin.ID {
				last["content"] = append(last["content"].([]any), c)
				continue
			}
			last = map[string]any{"type": "message", "role": "assistant", "id": p.Origin.ID, "status": "completed", "content": []any{c}}
			if phase != nil {
				last["phase"] = phase
			}
			items = append(items, last)
		case *llm.SpeechPart:
			if p.Transcript != "" {
				items = append(items, assistant(p.Transcript, nil))
			}
		case *llm.ThinkingPart:
			if !identified || !p.Origin.IsFrom(m.client.Provider) || p.Origin.ID == "" {
				continue
			}
			if last == nil || last["id"] != p.Origin.ID {
				last = map[string]any{"type": "reasoning", "id": p.Origin.ID, "summary": []any{}}
				items = append(items, last)
			}
			if p.Signature != "" {
				last["encrypted_content"] = p.Signature
			}
			field, kind := "summary", "summary_text"
			if p.Origin.Details["raw"] == true {
				field, kind = "content", "reasoning_text"
			}
			if p.Text != "" {
				list, _ := last[field].([]any)
				last[field] = append(list, map[string]any{"type": kind, "text": p.Text})
			}
		case *llm.ToolCallPart:
			call := map[string]any{"type": "function_call", "name": p.Tool, "arguments": string(p.Object()), "call_id": p.CallID}
			if p.Origin.IsFrom(m.client.Provider) {
				if identified && p.Origin.ID != "" {
					call["id"] = p.Origin.ID
				}
				if ns, ok := p.Origin.Details["namespace"]; ok {
					call["namespace"] = ns
				}
			}
			items = append(items, call)
		case *llm.NativeCallPart:
			item := nativeItem(p.Origin, m.client.Provider)
			if item == nil || !identified || r.Details["store"] == false && item["type"] == "image_generation_call" {
				continue // OpenAI finds an image only by its ID
			}
			calls[p.CallID] = item
			items = append(items, item)
		case *llm.NativeResultPart:
			item := nativeItem(p.Origin, m.client.Provider)
			if item == nil {
				item = calls[p.CallID]
			} else if identified {
				items = append(items, item)
			}
			if item != nil {
				setResult(item, p.Result)
			}
		case *llm.CompactionPart:
			switch {
			case p.Encrypted != "" && p.Origin.IsFrom(m.client.Provider):
				// It stands for all that was before, except for the items returned with it.
				kept, _ := p.Origin.Details["kept"].([]any)
				items = append(slices.Clone(kept), map[string]any{"type": "compaction", "id": p.Origin.ID, "encrypted_content": p.Encrypted})
			case p.Summary != "":
				items = append(items, assistant(p.Summary, nil))
			}
		}
	}
	return items
}

func assistant(text string, phase any) map[string]any {
	item := map[string]any{"role": "assistant", "content": text}
	if phase != nil {
		item["phase"] = phase
	}
	return item
}

// storedFor is how long OpenAI is trusted to have a background response, which
// it keeps for about ten minutes.
const storedFor = 5 * time.Minute

// identified reports whether the items of a response are sent back with their
// IDs. OpenAI then insists that reasoning is there with the items that followed
// it and that it can read or find that reasoning, which is not so if a response
// was interrupted, and for models that do not reason. Items of native tools
// are always sent with their ID, or not at all.
func (m *responses) identified(r *llm.Response) bool {
	if r.State != llm.Complete {
		return false
	}
	var usesTool, reasons, byID bool
	reasoning := ""
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.NativeCallPart:
			usesTool = true
		case *llm.ThinkingPart:
			reasons = true
			// The first part of an item has the signature.
			if p.Origin.ID != reasoning && p.Signature == "" && p.Origin.Details["raw"] == nil {
				byID = true
			}
			reasoning = p.Origin.ID
		}
	}
	if byID && r.Details["background"] == true && time.Since(r.Time.Add(r.Duration)) > storedFor {
		return false
	}
	return m.profile.Thinking || usesTool && !reasons
}
