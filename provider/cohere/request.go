package cohere

import (
	"cmp"
	"context"
	"slices"
	"strings"

	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/openai"
)

// budgets are the numbers of thinking tokens for the efforts of llm. The
// highest leaves room for an answer within the limit of 32000.
var budgets = map[llm.Effort]int{
	llm.EffortMinimal: 512, llm.EffortLow: 2048, llm.EffortMedium: 8192, llm.EffortHigh: 16384, llm.EffortXHigh: 31000, llm.EffortMax: 31000,
}

func (m *chat) body(ctx context.Context, p *llm.Prompt, stream bool) (map[string]any, error) {
	if len(p.NativeTools) > 0 {
		return nil, llm.Unsupportedf("the native tool %s with %s", p.NativeTools[0].NativeKind(), m.Info().ID())
	}
	if p.WantsImage {
		return nil, llm.Unsupportedf("image output with %s", m.Info().ID())
	}
	s := p.Settings
	b := map[string]any{"model": m.name, "stream": stream}
	put := func(k string, v any, set bool) {
		if set {
			b[k] = v
		}
	}
	put("max_tokens", s.MaxTokens, s.MaxTokens > 0)
	put("temperature", s.Temperature, s.Temperature != nil)
	put("p", s.TopP, s.TopP != nil)
	put("k", s.TopK, s.TopK > 0)
	put("seed", s.Seed, s.Seed != nil)
	put("stop_sequences", s.Stop, len(s.Stop) > 0)
	put("presence_penalty", s.PresencePenalty, s.PresencePenalty != nil)
	put("frequency_penalty", s.FrequencyPenalty, s.FrequencyPenalty != nil)
	if m.profile.Thinking && s.Thinking == llm.EffortNone {
		b["thinking"] = map[string]any{"type": "disabled"}
	} else if m.profile.Thinking && s.Thinking != llm.EffortDefault {
		b["thinking"] = map[string]any{"type": "enabled", "token_budget": budgets[s.Thinking]}
	}
	if err := m.tools(p, b); err != nil {
		return nil, err
	}
	o := llm.OptionsOf[*Options](s)
	if o != nil {
		put("documents", o.Documents, len(o.Documents) > 0)
		put("citation_options", map[string]any{"mode": o.Citations}, o.Citations != "")
		put("safety_mode", o.SafetyMode, o.SafetyMode != "")
	}
	if p.Output != nil {
		if b["tools"] != nil || b["documents"] != nil {
			return nil, llm.Unsupportedf("JSON output together with tools or documents with %s", m.Info().ID())
		}
		format := map[string]any{"type": "json_object"}
		if p.Output.Mode != llm.OutputPrompted {
			format["json_schema"] = p.Output.Schema
		}
		b["response_format"] = format
	}
	messages, err := m.messages(ctx, p)
	b["messages"] = messages
	return b, err
}

func (m *chat) tools(p *llm.Prompt, b map[string]any) error {
	tools, choice := p.Tools, p.ToolChoice
	if len(choice.Names) > 0 { // a tool cannot be named, so offer only those
		tools = slices.DeleteFunc(slices.Clone(tools), func(t llm.ToolSpec) bool { return !slices.Contains(choice.Names, t.Name) })
	}
	if choice.Mode == llm.ChooseNone && !m.profile.RequiredToolChoice {
		tools = nil
	}
	if len(tools) == 0 {
		return nil
	}
	var list []any
	strict := true // which is a setting for all tools
	for _, t := range tools {
		description, parameters := t.Description, t.Parameters
		if t.Returns != nil {
			description = strings.TrimSpace(description + "\n\nReturns JSON with this schema: " + t.Returns.String())
		}
		if parameters == nil {
			parameters = jsonschema.Object()
		}
		strict = strict && t.Strict != nil && *t.Strict
		list = append(list, map[string]any{"type": "function", "function": map[string]any{
			"name": t.Name, "description": description, "parameters": parameters,
		}})
	}
	b["tools"] = list
	if strict {
		b["strict_tools"] = true
	}
	switch {
	case choice.Mode == llm.ChooseNone:
		b["tool_choice"] = "NONE"
	case choice.Mode == llm.ChooseRequired && !m.profile.RequiredToolChoice:
		return llm.Unsupportedf("forcing a tool call with %s", m.Info().ID())
	case choice.Mode == llm.ChooseRequired, choice.Mode == llm.ChooseDefault && p.NeedsTool && m.profile.RequiredToolChoice:
		b["tool_choice"] = "REQUIRED"
	}
	return nil
}

func (m *chat) messages(ctx context.Context, p *llm.Prompt) ([]any, error) {
	system, turns := p.Turns(llm.TurnOptions{SystemInHistory: true})
	instructions := (&llm.Prompt{Instructions: system}).SystemText()
	if p.Output != nil && p.Output.Mode != llm.OutputPrompted {
		// Unless they are told to write JSON, the models may never end.
		instructions = strings.TrimSpace(instructions + "\n\nAnswer with a JSON object.")
	}
	var out []any
	add := func(role string, content any) { out = append(out, map[string]any{"role": role, "content": content}) }
	if instructions != "" {
		add("system", instructions)
	}
	for _, t := range turns {
		if t.Response != nil {
			if message := assistant(t.Response); message != nil {
				out = append(out, message)
			}
			continue
		}
		var user [][]llm.Content // after all results, which have to follow the calls
		for _, part := range t.Parts {
			switch part := part.(type) {
			case *llm.SystemPart:
				add("system", part.Text)
			case *llm.UserPart:
				user = append(user, part.Content)
			case *llm.ToolResultPart:
				out = append(out, map[string]any{"role": "tool", "tool_call_id": part.CallID, "content": part.Text})
				if len(part.Files) > 0 {
					files := []llm.Content{llm.Text("Files returned by " + part.Tool + " (call " + part.CallID + "):")}
					for _, f := range part.Files {
						files = append(files, f)
					}
					user = append(user, files)
				}
			}
		}
		for _, content := range user {
			blocks, err := m.content(ctx, content)
			if err != nil {
				return nil, err
			}
			if len(blocks) == 1 && blocks[0]["type"] == "text" {
				add("user", blocks[0]["text"])
			} else if len(blocks) > 0 {
				add("user", blocks)
			}
		}
	}
	return out, nil
}

func (m *chat) content(ctx context.Context, content []llm.Content) ([]map[string]any, error) {
	var out []map[string]any
	for _, c := range content {
		switch c := c.(type) {
		case llm.Text:
			out = append(out, map[string]any{"type": "text", "text": c})
		case *llm.File:
			if len(c.Data) == 0 && c.URL != "" && (c.Download || c.IsText()) {
				got, err := m.fetch.Get(ctx, c.URL)
				if err != nil {
					return nil, err
				}
				c = &llm.File{Name: c.Name, MediaType: cmp.Or(c.MediaType, got.MediaType), Data: got.Data, Extra: c.Extra}
			}
			switch {
			case c.ID != "":
				return nil, llm.Unsupportedf("uploaded files with %s", m.Info().ID())
			case c.IsText():
				out = append(out, map[string]any{"type": "text", "text": openai.TextFile(c)})
			case c.IsImage():
				image := map[string]any{"url": c.URL}
				if len(c.Data) > 0 {
					image["url"] = c.DataURL()
				}
				if d, ok := c.Extra["detail"]; ok {
					image["detail"] = d
				}
				out = append(out, map[string]any{"type": "image_url", "image_url": image})
			default:
				return nil, llm.Unsupportedf("the file %s of type %q with %s", c.Label(), c.MediaType, m.Info().ID())
			}
		}
	}
	return out, nil
}

// planKey marks the thinking that Cohere calls a tool plan in Origin.Details.
const planKey = "tool_plan"

func assistant(r *llm.Response) any {
	var content, calls []any
	var plan strings.Builder
	var thoughts []string
	hasCalls := len(r.ToolCalls()) > 0
	for _, p := range r.Parts {
		text := ""
		switch p := p.(type) {
		case *llm.ThinkingPart:
			if p.Origin.IsFrom(provider) && p.Origin.Details[planKey] != nil && hasCalls {
				plan.WriteString(p.Text)
			} else if p.Text != "" {
				thoughts = append(thoughts, p.Text)
			}
		case *llm.TextPart:
			text = p.Text
		case *llm.SpeechPart:
			text = p.Transcript
		case *llm.ToolCallPart:
			calls = append(calls, map[string]any{"id": p.CallID, "type": "function", "function": map[string]any{"name": p.Tool, "arguments": string(p.Object())}})
		}
		if text != "" {
			content = append(content, map[string]any{"type": "text", "text": text})
		}
	}
	if len(thoughts) > 0 {
		content = slices.Insert(content, 0, any(map[string]any{"type": "thinking", "thinking": strings.Join(thoughts, "\n\n")}))
	}
	message := map[string]any{"role": "assistant"}
	if len(content) > 0 {
		message["content"] = content
	}
	if len(calls) > 0 {
		message["tool_calls"] = calls
	}
	if plan.Len() > 0 {
		message["tool_plan"] = plan.String()
	}
	if len(message) == 1 {
		return nil
	}
	return message
}
