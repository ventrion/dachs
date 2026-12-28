package openai

import (
	"strings"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// reasoning describes what a family of models accepts. The facts are those
// verified against the live API by the Pydantic AI project (October 2026).
type reasoning struct {
	unasked bool         // thinks unless told otherwise
	off     bool         // can be told not to think
	mode    bool         // has the mode "pro"
	context bool         // can think about reasoning of earlier turns
	efforts []llm.Effort // nil if not known
}

var (
	lowToHigh  = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh}
	lowToXHigh = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh}
	lowToMax   = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax}
	proEfforts = []llm.Effort{llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh}

	optional = reasoning{off: true, efforts: lowToXHigh}
	chatOnly = reasoning{unasked: true, efforts: []llm.Effort{llm.EffortMedium}}
	oSeries  = reasoning{unasked: true, efforts: lowToHigh}
	gpt6     = reasoning{unasked: true, mode: true, context: true, efforts: lowToMax}
	gpt56    = reasoning{unasked: true, off: true, mode: true, context: true, efforts: lowToMax}
)

// families is searched from the top, so longer prefixes come first.
var families = []struct {
	prefix string
	reasoning
}{
	{"gpt-6.3-astra", reasoning{unasked: true, context: true, efforts: lowToMax}},
	{"gpt-6.2-", gpt6}, {"gpt-6.1-sol", gpt6}, {"gpt-6.1-terra", gpt56},
	{"gpt-6-astra", gpt6}, {"gpt-6-", gpt56},
	{"gpt-5.6", gpt56},
	{"gpt-5.5-pro", reasoning{unasked: true, context: true, efforts: proEfforts}},
	{"gpt-5.5", reasoning{unasked: true, off: true, context: true, efforts: lowToXHigh}},
	{"gpt-5.4-pro", reasoning{unasked: true, context: true, efforts: proEfforts}},
	{"gpt-5.4", reasoning{off: true, context: true, efforts: lowToXHigh}},
	{"gpt-5.3-chat", chatOnly}, {"gpt-5.3", optional},
	{"gpt-5.2-pro", reasoning{unasked: true, efforts: proEfforts}}, {"gpt-5.2-chat", chatOnly}, {"gpt-5.2", optional},
	{"gpt-5.1-codex", reasoning{unasked: true}}, {"gpt-5.1-chat", chatOnly}, {"gpt-5.1", reasoning{off: true, efforts: lowToHigh}},
	{"gpt-5-chat", reasoning{}}, {"gpt-5-pro", reasoning{unasked: true, efforts: []llm.Effort{llm.EffortHigh}}}, {"gpt-5-codex", reasoning{unasked: true}},
	{"gpt-5", reasoning{unasked: true, efforts: []llm.Effort{llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh}}},
	{"o1", oSeries}, {"o3", oSeries}, {"o4", oSeries},
}

func hasPrefix(s string, prefixes ...string) bool {
	for _, p := range prefixes {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	return false
}

// Describe returns the profile and quirks of a model by its name. For a model
// that OpenAI has not made it assumes a server that implements the well-known
// part of the Chat Completions API.
func Describe(model string) (llm.Profile, Quirks) {
	if !hasPrefix(model, "gpt-", "o1", "o3", "o4", "chatgpt", "codex", "ft:", "computer-use") {
		return Compatible()
	}
	var r reasoning
	for _, f := range families {
		if strings.HasPrefix(model, f.prefix) {
			r = f.reasoning
			break
		}
	}
	p := llm.Profile{
		Tools: true, ParallelTool: true, StrictTools: true, JSONSchema: true, JSONObject: true, SchemaWithTools: true,
		RequiredToolChoice: true, SystemInHistory: true,
		ImageOutput:      hasPrefix(model, "gpt-5", "gpt-6", "o3", "gpt-4.1", "gpt-4o"),
		Thinking:         r.unasked || r.off,
		ThinkingAlwaysOn: r.unasked && !r.off,
		InputTypes:       []string{"image/", "application/pdf", "text/", "audio/"},
		NativeTools: []string{
			native.KindWebSearch, native.KindCodeExecution, native.KindFileSearch, native.KindImageGeneration, native.KindMCP, native.KindShell,
		},
	}
	recent := hasPrefix(model, "gpt-5.4", "gpt-5.5", "gpt-5.6", "gpt-6")
	if recent && !strings.HasPrefix(model, "gpt-5.4-nano") {
		p.DeferredToolLoading = true
		p.NativeTools = append(p.NativeTools, native.KindToolSearch)
	}
	switch {
	case hasPrefix(model, "gpt-6", "gpt-5.4", "gpt-5.5", "gpt-5.6"):
		p.ContextWindow, p.MaxOutput = 1_050_000, 128_000
	case hasPrefix(model, "gpt-5-chat", "gpt-5.1-chat", "gpt-5.2-chat", "gpt-5.3-chat"):
		p.ContextWindow, p.MaxOutput = 128_000, 16_384
	case hasPrefix(model, "gpt-5"):
		p.ContextWindow, p.MaxOutput = 400_000, 128_000
	case hasPrefix(model, "gpt-4.1"):
		p.ContextWindow, p.MaxOutput = 1_047_576, 32_768
	case hasPrefix(model, "o1", "o3", "o4"):
		p.ContextWindow, p.MaxOutput = 200_000, 100_000
	case hasPrefix(model, "gpt-4o"):
		p.ContextWindow, p.MaxOutput = 128_000, 16_384
	}
	q := Quirks{
		Efforts: r.efforts, ThinksUnasked: r.unasked, ReasoningMode: r.mode, ReasoningContext: r.context,
		Phases:           recent || strings.HasPrefix(model, "gpt-5.3-codex"),
		CacheBreakpoints: hasPrefix(model, "gpt-5.6", "gpt-6"),
		InstructionsLast: hasPrefix(model, "gpt-6.2-", "gpt-6.3-"),
	}
	if strings.HasPrefix(model, "o1-mini") {
		q.SystemRole = "user"
	}
	if strings.HasPrefix(model, "gpt-oss") {
		p.SystemInHistory = false
		q.OneSystemMessage, q.InlineRefs = true, true
	}
	return p, q
}

// nearest returns the lowest effort in the ascending list that is at least e, or else the highest.
func nearest(e llm.Effort, accepted []llm.Effort) llm.Effort {
	order := []llm.Effort{llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax}
	rank := func(e llm.Effort) int {
		for i, o := range order {
			if o == e {
				return i
			}
		}
		return -1
	}
	if len(accepted) == 0 || rank(e) < 0 {
		return e
	}
	for _, a := range accepted {
		if rank(a) >= rank(e) {
			return a
		}
	}
	return accepted[len(accepted)-1]
}

// effort returns the value for reasoning_effort, or "" to leave it out.
func effort(e llm.Effort, p llm.Profile, q Quirks) llm.Effort {
	switch {
	case e == llm.EffortDefault || !p.Thinking:
		return ""
	case e == llm.EffortNone && p.ThinkingAlwaysOn && len(q.Efforts) > 0:
		return q.Efforts[0] // cannot be turned off, so as little as possible
	case e == llm.EffortNone && p.ThinkingAlwaysOn:
		return ""
	case e == llm.EffortNone:
		return e
	}
	return nearest(e, q.Efforts)
}

// thinks reports whether the model reasons with these settings. It then
// refuses sampling parameters.
func thinks(e llm.Effort, p llm.Profile, q Quirks) bool {
	if !p.Thinking {
		return false
	}
	if p.ThinkingAlwaysOn {
		return true
	}
	return e != llm.EffortNone && (e != llm.EffortDefault || q.ThinksUnasked)
}

// Compatible describes a server about which nothing else is known.
func Compatible() (llm.Profile, Quirks) {
	return llm.Profile{
		Tools: true, ParallelTool: true, JSONSchema: true, JSONObject: true, SchemaWithTools: true, RequiredToolChoice: true,
		ThinkingTags: [2]string{"<think>", "</think>"},
		InputTypes:   []string{"image/", "text/", "audio/"},
	}, Quirks{
		MaxTokensField: "max_tokens", NoStrict: true, OneSystemMessage: true,
	}
}
