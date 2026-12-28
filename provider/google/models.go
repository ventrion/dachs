package google

import (
	"slices"
	"strings"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// traits says what a model accepts, beyond what its profile tells. The facts
// are those verified against the live APIs by the Pydantic AI project
// (December 2026).
type traits struct {
	// modern models, from Gemini 3 on, combine native tools, functions and a
	// schema for the output in one request, and read files in tool results.
	modern bool
	// levels are the amounts of thinking the model can be asked for, in
	// ascending order. If there are none, a thinking model takes a budget.
	levels []llm.Effort
	// zeroBudget is set if a budget of zero turns thinking off, although the
	// model otherwise takes levels.
	zeroBudget bool
	// smallest and off are the budgets for minimal and for no thinking.
	smallest, off int
	// validated is set if arguments of functions can be made to match their schema.
	validated bool
	// noPenalties is set if presence and frequency penalties are refused.
	noPenalties bool
}

var (
	lowToHigh  = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh}
	lowToXHigh = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh}
	allLevels  = []llm.Effort{llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh}
)

// thinkingLevels is searched from the top, so longer prefixes come first.
var thinkingLevels = []struct {
	prefix  string
	apiOnly bool // Google Cloud accepts all but the last of allLevels
	levels  []llm.Effort
}{
	{"gemini-3.1-flash-lite-image", false, []llm.Effort{llm.EffortMinimal, llm.EffortHigh}},
	{"gemini-3.1-flash-image", true, []llm.Effort{llm.EffortMinimal, llm.EffortHigh}},
	{"gemini-nano-banana-2.1", true, []llm.Effort{llm.EffortMinimal, llm.EffortMedium, llm.EffortHigh}},
	{"gemini-nano-banana-3", false, []llm.Effort{llm.EffortMinimal, llm.EffortMedium, llm.EffortHigh}},
	{"gemini-3.7-flash", false, lowToHigh}, {"gemini-3.8-flash", false, lowToHigh}, {"gemini-3.1-pro-preview", false, lowToHigh},
	{"gemini-3-pro-preview", false, []llm.Effort{llm.EffortLow, llm.EffortHigh}},
	{"gemini-4-argon", false, lowToHigh}, {"gemini-4-carbon", false, lowToHigh},
	{"gemini-4-hydrogen", false, lowToXHigh}, {"gemini-4-neon", false, lowToXHigh},
	{"gemini-helium", false, allLevels},
	{"gemma-4", false, []llm.Effort{llm.EffortMinimal, llm.EffortHigh}},
	{"", false, allLevels[:4]},
}

func hasPrefix(s string, prefixes ...string) bool {
	return slices.ContainsFunc(prefixes, func(p string) bool { return strings.HasPrefix(s, p) })
}

// describe returns what a model can do by its name. A model it does not know
// is taken for a new one.
func describe(model string, cloud bool) (llm.Profile, traits) {
	name := model[strings.LastIndex(model, "/")+1:]
	gemma := strings.Contains(name, "gemma")
	gemini25 := strings.Contains(name, "gemini-2.5")
	older := gemini25 || strings.Contains(name, "gemini-1") || strings.Contains(name, "gemini-2.") || name == "gemini-pro"
	banana := hasPrefix(name, "gemini-nano-banana") // an image model that does not say so
	image := banana || strings.Contains(name, "image")

	t := traits{modern: !older && !gemma}
	thinking := t.modern || strings.HasPrefix(name, "gemma-4") || gemini25 && !image
	pro := strings.Contains(name, "pro") && !strings.Contains(name, "flash")
	p := llm.Profile{
		Tools: !image, ParallelTool: !image, RequiredToolChoice: !image,
		ImageOutput: image,
		JSONSchema:  !banana && (t.modern || !image), JSONObject: !banana && (t.modern || !image),
		SchemaWithTools:  t.modern && !image,
		Thinking:         thinking,
		ThinkingAlwaysOn: thinking && pro,
		NoSampling:       hasPrefix(name, "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-4") || !cloud && hasPrefix(name, "gemini-3.5-flash"),
		InputTypes:       []string{"image/", "audio/", "video/", "text/", "application/"},
	}
	p.NativeAlone = !t.modern
	switch {
	case image:
		p.NativeTools = []string{native.KindWebSearch, native.KindImageGeneration}
	case !gemma || thinking:
		p.NativeTools = []string{native.KindWebSearch, native.KindWebFetch, native.KindCodeExecution}
		if !cloud {
			p.NativeTools = append(p.NativeTools, native.KindFileSearch)
		}
		if gemini25 || strings.HasPrefix(name, "gemini-3") {
			p.ContextWindow, p.MaxOutput = 1_048_576, 65_536
		}
	}

	t.validated = thinking && !image && !gemma
	p.StrictTools = t.validated
	if thinking && !gemini25 {
		for _, l := range thinkingLevels {
			if strings.HasPrefix(name, l.prefix) && !(cloud && l.apiOnly) {
				t.levels = l.levels
				break
			}
		}
		if cloud && strings.HasPrefix(name, "gemini-3.1-pro-preview") {
			t.zeroBudget, p.ThinkingAlwaysOn = true, false
		}
	}
	t.smallest = 128
	if !cloud && name == "gemini-2.5-flash-lite" {
		t.smallest = 512
	}
	if p.ThinkingAlwaysOn || !cloud && name == "gemini-2.5-flash" {
		t.off = 128
	}
	t.noPenalties = !cloud || banana || image && strings.HasPrefix(name, "gemini-3") ||
		hasPrefix(name, "gemini-3.5-flash-lite", "gemini-3.6", "gemini-3.7", "gemini-3.8", "gemini-4", "gemini-helium")
	return p, t
}

// budgets are the tokens Gemini 2.5 may think with.
var budgets = map[llm.Effort]int{llm.EffortLow: 2048, llm.EffortMedium: 8192, llm.EffortHigh: 24576, llm.EffortXHigh: 24576, llm.EffortMax: 24576}

// thinkingConfig returns the thinkingConfig for a request, or nil to leave the
// amount of thinking to the model.
func (m *model) thinkingConfig(e llm.Effort, o Options) map[string]any {
	c := map[string]any{}
	switch t := m.traits; {
	case o.ThinkingBudget != nil:
		c["thinkingBudget"] = *o.ThinkingBudget
	case !m.profile.Thinking:
		return nil
	case e == llm.EffortDefault:
	case t.levels == nil || t.zeroBudget && e == llm.EffortNone:
		switch e {
		case llm.EffortNone:
			c["thinkingBudget"] = t.off
		case llm.EffortMinimal:
			c["thinkingBudget"] = t.smallest
		default:
			c["thinkingBudget"] = budgets[e]
		}
	default:
		c["thinkingLevel"] = strings.ToUpper(string(nearest(e, t.levels)))
	}
	switch {
	case o.Thoughts != nil:
		c["includeThoughts"] = *o.Thoughts
	case o.ThinkingBudget != nil && *o.ThinkingBudget != 0, o.ThinkingBudget == nil && e != llm.EffortDefault && e != llm.EffortNone:
		c["includeThoughts"] = true
	}
	if len(c) == 0 {
		return nil
	}
	return c
}

// nearest returns the level closest to e, preferring the lower of two. No
// thinking at all is below every level.
func nearest(e llm.Effort, levels []llm.Effort) llm.Effort {
	order := append([]llm.Effort{llm.EffortNone}, append(slices.Clone(allLevels), llm.EffortMax)...)
	rank := slices.Index(order, e)
	distance := func(l llm.Effort) int {
		d := slices.Index(order, l) - rank
		return max(d, -d)
	}
	return slices.MinFunc(levels, func(a, b llm.Effort) int { return distance(a) - distance(b) })
}
