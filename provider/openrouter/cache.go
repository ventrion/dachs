package openrouter

import (
	"github.com/ventrion/dachs/llm"
)

// maxMarkers is how many places a request to Anthropic or OpenAI may mark as
// the end of a prefix to cache.
const maxMarkers = 4

// control returns the value of the field cache_control. Only Anthropic lets
// one choose how long to keep the prefix.
func control(maker string, long bool) map[string]any {
	c := map[string]any{"type": "ephemeral"}
	if maker == "anthropic" {
		c["ttl"] = "5m"
		if long {
			c["ttl"] = "1h"
		}
	}
	return c
}

// cache marks the prefixes to cache for models that do not cache by
// themselves, and corrects the marks of cache points where they would do harm.
func cache(maker string, p *llm.Prompt, body map[string]any) {
	messages, _ := body["messages"].([]any)
	wanted, long := p.Settings.Cache == llm.CacheShort || p.Settings.Cache == llm.CacheLong, p.Settings.Cache == llm.CacheLong
	var fixed, others []map[string]any // what is marked, in the order in which the model reads it
	tools, _ := body["tools"].([]any)
	if wanted && maker == "anthropic" {
		for _, t := range tools {
			if t := t.(map[string]any); t["type"] == "function" {
				fixed = []map[string]any{t}
			}
		}
	}
	if wanted && (maker == "anthropic" || maker == "google") && len(messages) > 0 {
		if first := messages[0].(map[string]any); first["role"] == "system" {
			static, dynamic := instructions(p)
			// Google uses only the last mark, and has to have all instructions before it.
			if static != "" && (dynamic == "" || maker == "anthropic") {
				part := text(static)
				content := []any{part}
				if dynamic != "" {
					content = append(content, text(dynamic))
				}
				first["content"] = content
				fixed = append(fixed, part)
			}
		}
	}
	for _, part := range fixed {
		part["cache_control"] = control(maker, long)
	}

	if wanted && maker == "anthropic" && len(messages) > 0 {
		last := messages[len(messages)-1].(map[string]any)
		if s, ok := last["content"].(string); ok && s != "" && last["role"] != "system" {
			last["content"] = []any{text(s)}
		}
		if content, ok := last["content"].([]any); ok && last["role"] != "system" {
			if part := content[len(content)-1].(map[string]any); part["cache_control"] == nil {
				part["cache_control"] = control(maker, long)
			}
		}
	}
	for i, m := range messages {
		if i == 0 && m.(map[string]any)["role"] == "system" {
			continue
		}
		content, _ := m.(map[string]any)["content"].([]any)
		for j, part := range content {
			part := part.(map[string]any)
			if part["cache_control"] == nil {
				continue
			}
			if maker == "google" && i == len(messages)-1 && j == len(content)-1 {
				delete(part, "cache_control") // it would be charged twice
				continue
			}
			others = append(others, part)
		}
	}
	if maker == "google" {
		return
	}
	for len(fixed)+len(others) > maxMarkers {
		delete(others[0], "cache_control")
		others = others[1:]
	}
	if maker == "anthropic" { // a prefix has to be kept at least as long as those that contain it
		keep := false
		marked := append(fixed, others...)
		for i := range marked {
			c := marked[len(marked)-1-i]["cache_control"].(map[string]any)
			keep = keep || c["ttl"] == "1h"
			if keep {
				c["ttl"] = "1h"
			}
		}
	}
}

func text(s string) map[string]any { return map[string]any{"type": "text", "text": s} }

// instructions returns the system prompt in two pieces: up to the first
// instruction that changes between requests, and from there on.
func instructions(p *llm.Prompt) (static, dynamic string) {
	system, _ := p.Turns(llm.TurnOptions{SystemInHistory: true})
	n := 0
	for n < len(system) && !system[n].Dynamic {
		n++
	}
	return (&llm.Prompt{Instructions: system[:n]}).SystemText(), (&llm.Prompt{Instructions: system[n:]}).SystemText()
}
