package openrouter

import (
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/compat"
	"github.com/ventrion/dachs/provider/openai"
)

// mustThink lists the models OpenRouter does not let answer without reasoning,
// by maker. Most of them can at their own APIs (December 2026).
var mustThink = map[string][]string{
	"aion-labs": {"aion-2.0", "aion-3.0", "aion-3.5"},
	"anthropic": {"claude-opus-5.6", "claude-sonnet-5.5", "claude-sonnet-5.6", "claude-fable-latest", "claude-opus-latest", "claude-sonnet-latest"},
	"google":    {"gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-4-argon", "gemini-flash-latest"},
	"liquid":    {"lfm-2.5-2.6b", "lfm-2.5-24b-a2b"},
	"meta":      {"muse-glimmer-30b", "muse-spark-1.1", "muse-spark-1.2", "muse-spark-1.3", "muse-spark-open", "muse-wonder"},
	"minimax":   {"minimax-m2.5", "minimax-m2.7", "minimax-m3.1-flash"},
	"mistralai": {"mistral-large-4-0"},

	"moonshotai": {"kimi-k2.7-code", "kimi-k2-thinking"},
	"openai":     {"gpt-5.2-codex", "gpt-oss-", "gpt-6.1-terra-pro", "gpt-astra-latest", "gpt-sol-latest"},
	"perplexity": {"sonar-deep-research", "sonar-pro-search", "sonar-reasoning-pro"},
	"qwen":       {"qwen3.8-max", "qwen3.8-2.4t", "qwen3-vl-30b-a3b-thinking", "qwen3-next-80b-a3b-thinking", "qwen3-235b-a22b-thinking"},
	"recursive":  {"flint-v1.0"},
	"reflection": {"beam-1.0-501b-a23b"},
	"rekaai":     {"reka-flash-3"},
	"sakana":     {"fugu-max", "fugu-ultra"},
	"stepfun":    {"step-3.5-flash", "step-3.7-flash", "step-5-preview"},
	"x-ai":       {"grok-4.20-multi-agent", "grok-build", "grok-latest"},
	"z-ai":       {"glm-5.3", "glm-latest", "glm-flash-latest"},
}

// noMinimal lists those of mustThink that do not know the effort "minimal".
var noMinimal = []string{"claude-opus-5.6", "claude-sonnet-5.6", "sonar-deep-research"}

func hasPrefix(s string, prefixes []string) bool {
	return slices.ContainsFunc(prefixes, func(p string) bool { return strings.HasPrefix(s, p) })
}

// split returns the maker and the name of a model. A leading ~ marks an alias
// for the latest version.
func split(model string) (maker, name string) {
	maker, name, _ = strings.Cut(strings.TrimPrefix(strings.ToLower(model), "~"), "/")
	name, _, _ = strings.Cut(name, ":") // a variant such as :free
	return maker, name
}

func describe(model string) (llm.Profile, openai.Quirks) {
	maker, name := split(model)
	p, q := compat.Describe(name)

	p.InputTypes = nil // OpenRouter answers that there is no endpoint if the model cannot read a file
	p.StrictTools, q.NoStrict = true, false
	p.SystemInHistory = maker == "openai" && !strings.HasPrefix(name, "gpt-oss")
	p.NativeTools, q.NativeTools = []string{native.KindWebSearch, native.KindWebFetch, native.KindAdvisor}, func(p *llm.Prompt, body map[string]any) error {
		return nativeTools(maker, p, body)
	}
	q.PlainSchema = maker == "google"
	q.MaxTokensField = "max_tokens"
	q.TopK = true
	q.FileURLs, q.File = true, video
	q.ImageOutput = true

	q.ThinkingField, q.ReplayThinking, q.ReasoningDetails = "reasoning", "field", true
	lowest := llm.EffortLow
	if hasPrefix(name, mustThink[maker]) {
		p.ThinkingAlwaysOn = true
		if !hasPrefix(name, noMinimal) {
			lowest = llm.EffortMinimal
		}
	}
	p.Thinking = true // or OpenRouter ignores that it was asked for
	q.Efforts = []llm.Effort{lowest, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax}
	if lowest == llm.EffortMinimal {
		q.Efforts = slices.Insert(q.Efforts, 1, llm.EffortLow)
	}
	q.ThinkingBody = func(e llm.Effort) map[string]any {
		reasoning := map[string]any{"effort": e}
		if e != llm.EffortNone {
			reasoning["enabled"] = true // which some models need
		}
		return map[string]any{"reasoning": reasoning}
	}
	switch {
	case maker == "anthropic":
		q.ForcedToolStopsThinking = true
	case strings.HasPrefix(name, "qwen3.8-flash"):
		q.ForcedToolStopsThinking, q.ThinksUnasked = true, true
	}

	q.Unsupported = append(slices.Clone(q.Unsupported), "prompt_cache_retention")
	if maker == "anthropic" || maker == "google" || q.CacheBreakpoints {
		q.CachePoint = func(part map[string]any, ttl time.Duration) {
			part["cache_control"] = control(maker, ttl > 5*time.Minute)
		}
	}
	q.Prepare = func(p *llm.Prompt, body map[string]any) error {
		options(p, body)
		cache(maker, p, body)
		return nil
	}
	q.Inspect = inspect
	q.Replay = replayFiles
	q.Classify = classify
	q.Recover = func(a *llm.Assembler, _ *llm.APIError) bool {
		return a.Response.FinishReason == llm.FinishLength // some report the limit again, as an error
	}
	return p, q
}

func options(p *llm.Prompt, body map[string]any) {
	o := llm.OptionsOf[*Options](p.Settings)
	if o == nil {
		return
	}
	put := func(k string, v any, set bool) {
		if set {
			body[k] = v
		}
	}
	put("models", o.Fallbacks, len(o.Fallbacks) > 0)
	put("provider", o.Routing, o.Routing != nil)
	put("preset", o.Preset, o.Preset != "")
	put("plugins", o.Plugins, len(o.Plugins) > 0)
	put("session_id", o.Session, o.Session != "")
	put("image_config", o.Image, len(o.Image) > 0)
	if o.MaxThinkingTokens > 0 || o.HideThinking {
		reasoning, _ := body["reasoning"].(map[string]any)
		if reasoning == nil || o.MaxThinkingTokens > 0 {
			reasoning = map[string]any{}
			body["reasoning"] = reasoning
		}
		if o.MaxThinkingTokens > 0 {
			reasoning["max_tokens"] = o.MaxThinkingTokens
		}
		if o.HideThinking {
			reasoning["exclude"] = true
		}
	}
}

func video(f *llm.File) (map[string]any, error) {
	if !f.IsVideo() || f.ID != "" {
		return nil, nil
	}
	url := f.URL
	if len(f.Data) > 0 {
		url = f.DataURL()
	}
	return map[string]any{"type": "video_url", "video_url": map[string]any{"url": url}}, nil
}

func nativeTools(maker string, p *llm.Prompt, body map[string]any) error {
	tools, _ := body["tools"].([]any)
	for _, t := range p.NativeTools {
		params := map[string]any{}
		put := func(k string, v any, set bool) {
			if set {
				params[k] = v
			}
		}
		switch t := t.(type) {
		case *native.WebSearch:
			if len(t.AllowedDomains) > 0 && len(t.BlockedDomains) > 0 {
				return llm.Unsupportedf("a web search with both allowed and blocked domains at OpenRouter")
			}
			put("search_context_size", t.ContextSize, t.ContextSize != "")
			put("max_uses", t.MaxUses, t.MaxUses > 0)
			put("allowed_domains", t.AllowedDomains, len(t.AllowedDomains) > 0)
			put("excluded_domains", t.BlockedDomains, len(t.BlockedDomains) > 0)
			// Without this, other makers might search by themselves and ignore the domains.
			put("engine", "exa", len(t.AllowedDomains)+len(t.BlockedDomains) > 0 && !slices.Contains([]string{"anthropic", "openai", "x-ai"}, maker))
			if l := t.Location; l != nil {
				at := map[string]any{"type": "approximate"}
				for k, v := range map[string]string{"city": l.City, "region": l.Region, "country": l.Country, "timezone": l.Timezone} {
					if v != "" {
						at[k] = v
					}
				}
				params["user_location"] = at
			}
		case *native.WebFetch:
			put("allowed_domains", t.AllowedDomains, len(t.AllowedDomains) > 0)
			put("blocked_domains", t.BlockedDomains, len(t.BlockedDomains) > 0)
			put("max_uses", t.MaxUses, t.MaxUses > 0)
			put("max_content_tokens", t.MaxTokens, t.MaxTokens > 0)
		case *native.Advisor:
			put("model", t.Model, t.Model != "")
			put("max_completion_tokens", t.MaxTokens, t.MaxTokens > 0)
		}
		tool := map[string]any{"type": "openrouter:" + t.NativeKind()}
		if len(params) > 0 {
			tool["parameters"] = params
		}
		tools = append(tools, tool)
	}
	body["tools"] = tools
	return nil
}
