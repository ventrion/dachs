package compat

import (
	"fmt"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

func deepseek(m *model) {
	m.JSONSchema = false
	m.ThinkingField, m.ReplayAlways = "reasoning_content", true
	flash := m.id == "deepseek-flash"
	if flash || m.is("deepseek-v4") {
		think(&m.Profile, &m.Quirks, unasked, lowHighMax)
		m.ForcedToolStopsThinking = true
	}
	if m.is("deepseek-reasoner") {
		m.NoRequiredTool = true
	}
	if flash {
		m.Profile.NativeTools = []string{native.KindWebSearch, native.KindWebFetch}
		m.Quirks.NativeTools = deepseekTools
		m.Inspect = readServerTools
		m.Replay = replayServerTools
	}
}

const (
	deepseekSearch = "deepseek_web_search"
	deepseekFetch  = "deepseek_read_url"

	// serverTool is the key in Origin.Details of a native call under which
	// everything is kept that DeepSeek wants back.
	serverTool = "server_tool"
)

func deepseekTools(p *llm.Prompt, body map[string]any) error {
	var tools []any
	for _, t := range p.NativeTools {
		switch t := t.(type) {
		case *native.WebSearch:
			if len(t.AllowedDomains) > 0 || len(t.BlockedDomains) > 0 {
				return llm.Unsupportedf("limiting a web search to domains at DeepSeek")
			}
			tools = append(tools, map[string]any{"type": deepseekSearch})
		case *native.WebFetch:
			if len(t.AllowedDomains) > 0 || len(t.BlockedDomains) > 0 {
				return llm.Unsupportedf("limiting web fetch to domains at DeepSeek")
			}
			tools = append(tools, map[string]any{"type": deepseekFetch})
		}
	}
	functions, _ := body["tools"].([]any)
	if choice, ok := body["tool_choice"].(map[string]any); ok {
		// A tool cannot be named beside these, so offer only that one.
		name := choice["function"].(map[string]any)["name"]
		for _, f := range functions {
			if f.(map[string]any)["function"].(map[string]any)["name"] == name {
				functions = []any{f}
				break
			}
		}
		body["tool_choice"] = "required"
	}
	body["tools"] = append(tools, functions...)
	return nil
}

// readServerTools turns the calls of server tools into parts. In a stream they
// are announced by events, and repeated at the end with signatures.
func readServerTools(a *llm.Assembler, chunk, message map[string]any) {
	if u, ok := chunk["usage"].(map[string]any); ok {
		counts, _ := u["server_tool_use"].(map[string]any)
		for k, v := range counts {
			if n, ok := v.(float64); ok && n > 0 {
				if a.Response.Usage.Details == nil {
					a.Response.Usage.Details = map[string]int{}
				}
				a.Response.Usage.Details[k] = int(n)
			}
		}
	}
	if choices, _ := chunk["choices"].([]any); len(choices) > 0 {
		choice, _ := choices[0].(map[string]any)
		if event, ok := choice["server_tool_event"].(map[string]any); ok {
			if call, ok := event["call"].(map[string]any); ok {
				addServerCall(a, event["step"], call)
			}
		}
	}
	steps, _ := message["server_tool_calls"].([]any)
	for _, s := range steps {
		step, _ := s.(map[string]any)
		if text, _ := step["reasoning_content"].(string); text != "" {
			key := fmt.Sprint("step ", step["index"])
			a.Update(key, func() llm.ResponsePart {
				return &llm.ThinkingPart{Origin: llm.Origin{ID: "reasoning_content", Provider: a.Response.Provider}}
			}, func(llm.ResponsePart) {})
			a.Thinking(key, text)
		}
		calls, _ := step["calls"].([]any)
		for _, c := range calls {
			if call, ok := c.(map[string]any); ok {
				addServerCall(a, step["index"], call)
			}
		}
	}
}

// addServerCall adds what is known of a call: all of it, or only its beginning
// or its result.
func addServerCall(a *llm.Assembler, step any, call map[string]any) {
	id, _ := call["id"].(string)
	tool := native.KindWebSearch
	if call["type"] == deepseekFetch {
		tool = native.KindWebFetch
	}
	key := "server " + id
	known := false
	a.Update(key, nil, func(p llm.ResponsePart) {
		known = true
		tool = p.(*llm.NativeCallPart).Tool
		if s := call["signature"]; s != nil {
			p.(*llm.NativeCallPart).Origin.Details[serverTool].(map[string]any)["signature"] = s
		}
	})
	if !known {
		details := map[string]any{"step": step}
		for _, k := range []string{"type", "kind", "signature"} {
			if call[k] != nil {
				details[k] = call[k]
			}
		}
		a.Part(key, &llm.NativeCallPart{
			Tool: tool, CallID: id, Args: string(jsonx.MustMarshal(call["action"])),
			Origin: llm.Origin{Provider: a.Response.Provider, Details: map[string]any{serverTool: details}},
		})
	}
	if call["status"] == nil {
		return
	}
	known = false
	a.Update(key+" result", nil, func(llm.ResponsePart) { known = true })
	if known {
		return
	}
	result := map[string]any{}
	for _, k := range serverResult {
		if call[k] != nil {
			result[k] = call[k]
		}
	}
	part := &llm.NativeResultPart{Tool: tool, CallID: id, Result: result, Origin: llm.Origin{Provider: a.Response.Provider}}
	if call["status"] == "failed" {
		part.Outcome = llm.Failed
	}
	a.Part(key+" result", part)
}

// serverResult lists the fields of a call that are its result.
var serverResult = []string{"status", "sources", "page", "error"}

// replayServerTools adds the calls of server tools to an earlier message. The
// reasoning before a call belongs to its step, and only the rest to the
// message.
func replayServerTools(r *llm.Response, message map[string]any) {
	results := map[string]map[string]any{}
	for _, p := range r.Parts {
		if p, ok := p.(*llm.NativeResultPart); ok {
			results[p.CallID], _ = p.Result.(map[string]any)
		}
	}
	var steps []map[string]any
	var last any // the step of the last call as DeepSeek counts it
	thinking := ""
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.ThinkingPart:
			if p.Origin.IsFrom(r.Provider) {
				thinking += p.Text
			}
		case *llm.NativeCallPart:
			details, _ := p.Origin.Details[serverTool].(map[string]any)
			result := results[p.CallID]
			if details == nil || result == nil || p.Origin.Provider != "deepseek" {
				continue
			}
			var action any
			if jsonx.Unmarshal([]byte(p.Args), &action) != nil {
				continue
			}
			if len(steps) == 0 || thinking != "" || details["step"] != last {
				step := map[string]any{"index": len(steps), "calls": []any{}}
				if thinking != "" {
					step["reasoning_content"] = thinking
				}
				steps, last, thinking = append(steps, step), details["step"], ""
			}
			step := steps[len(steps)-1]
			calls := step["calls"].([]any)
			call := map[string]any{"index": len(calls), "id": p.CallID, "action": action, "type": details["type"], "kind": details["kind"]}
			if s := details["signature"]; s != nil {
				call["signature"] = s
			}
			for _, k := range serverResult {
				if result[k] != nil {
					call[k] = result[k]
				}
			}
			step["calls"] = append(calls, call)
		}
	}
	if len(steps) == 0 {
		return
	}
	message["server_tool_calls"] = steps
	delete(message, "reasoning_content")
	if thinking != "" || message["tool_calls"] != nil {
		message["reasoning_content"] = thinking
	}
	if message["content"] == nil && message["tool_calls"] == nil {
		message["content"] = "" // null is refused
	}
}
