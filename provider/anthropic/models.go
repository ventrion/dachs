package anthropic

import (
	"slices"
	"strings"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// trait is something that distinguishes Claude models from each other.
type trait uint

const (
	schemas       trait = 1 << iota // enforces schemas of tools and output
	fewLimits                       // has hardly any limits on the size of schemas
	adaptive                        // decides itself how much to think
	budgets                         // accepts a number of tokens to think with
	thinksUnasked                   // thinks unless it is told not to
	calmWithout                     // takes no effort above high while thinking is off
	noForcing                       // cannot be forced to call a tool
	oneSampling                     // takes temperature or top_p, but not both
	noSampling                      // takes neither
	midSystem                       // accepts system messages between turns
	wary                            // mistakes system messages after tool results for output of the tool
	filtersWeb                      // filters web content with code before reading it
	newSandbox                      // runs code_execution_20260120
	findsTools                      // searches deferred tools
	advised                         // can consult an advisor
	compacts                        // can summarise the conversation
	fast                            // has a fast mode

	claude46 = schemas | adaptive | filtersWeb | newSandbox | findsTools | advised | compacts
	claude5  = claude46 | thinksUnasked | noSampling
)

func (t trait) has(u trait) bool { return t&u != 0 }

// family describes the models whose names start with a prefix.
type family struct {
	prefix string
	traits trait
	// off is the type of thinking that turns it off. It is empty for models
	// that always think, and for those that do not think unasked.
	off             string
	efforts         []llm.Effort // accepted for output_config.effort, in ascending order
	context, output int          // limits in tokens, or 0 if they are not known
}

var (
	allEfforts = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax}
	noXHigh    = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortMax}
	upToHigh   = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh}
)

const (
	disabled     = "disabled"
	betweenTools = "between_tools"
)

// families has a row for every version. A version that is not listed is taken
// for a new one that works like the first row.
var families = []family{
	{"claude-opus-5-6", claude5 | midSystem | noForcing | fewLimits, "", allEfforts, 1_000_000, 128_000},
	{"claude-opus-5-5", claude5 | midSystem | noForcing | fast, "", allEfforts, 1_000_000, 128_000},
	{"claude-opus-5", claude5 | midSystem | calmWithout | fast, disabled, allEfforts, 1_000_000, 128_000},
	{"claude-opus-4-8", claude46 | noSampling | midSystem | fast, "", allEfforts, 1_000_000, 128_000},
	{"claude-opus-4-7", claude46 | noSampling | fast, "", allEfforts, 1_000_000, 128_000},
	{"claude-opus-4-6", claude46 | budgets | oneSampling | fast, "", noXHigh, 1_000_000, 128_000},
	{"claude-opus-4-5", schemas | budgets | oneSampling | newSandbox | findsTools, "", upToHigh, 200_000, 64_000},
	{"claude-opus-4-1", schemas | budgets, "", nil, 200_000, 32_000},
	{"claude-opus-4-0", budgets, "", nil, 200_000, 32_000},
	{"claude-opus-4", budgets, "", nil, 200_000, 32_000},

	{"claude-sonnet-5-6", claude5 | midSystem | noForcing | fewLimits, "", allEfforts, 1_000_000, 128_000},
	{"claude-sonnet-5-5", claude5 | midSystem | noForcing | calmWithout | wary, betweenTools, allEfforts, 1_000_000, 128_000},
	{"claude-sonnet-5", claude5, disabled, allEfforts, 1_000_000, 128_000},
	{"claude-sonnet-4-6", claude46 | budgets | oneSampling, "", noXHigh, 1_000_000, 128_000},
	{"claude-sonnet-4-5", schemas | budgets | oneSampling | newSandbox | findsTools, "", nil, 200_000, 64_000},
	{"claude-sonnet-4-0", budgets, "", nil, 200_000, 64_000},
	{"claude-sonnet-4", budgets, "", nil, 200_000, 64_000},

	{"claude-haiku-5-5", claude5 | midSystem | calmWithout | wary, disabled, allEfforts, 1_000_000, 128_000},
	{"claude-haiku-4-5", schemas | budgets | oneSampling | findsTools | advised, "", nil, 200_000, 64_000},

	{"claude-fable-5-2", claude5 | midSystem | noForcing | fast, "", allEfforts, 1_000_000, 128_000},
	{"claude-fable-5-1", claude5 | midSystem | noForcing, "", allEfforts, 1_000_000, 128_000},
	{"claude-fable-5", claude5 | midSystem, "", allEfforts, 1_000_000, 128_000},
	{"claude-mythos-5-2", claude5 | midSystem | noForcing | fast, "", allEfforts, 1_000_000, 128_000},
	{"claude-mythos-5-1", claude5 | midSystem | noForcing, "", allEfforts, 1_000_000, 128_000},
	{"claude-mythos-5", claude5 | midSystem, "", allEfforts, 1_000_000, 128_000},
	{"claude-mythos-preview", schemas | adaptive | budgets | thinksUnasked | filtersWeb | compacts, "", noXHigh, 0, 0},

	{"claude-3-7", budgets, "", nil, 200_000, 64_000},
	{"claude-3-5", 0, "", nil, 200_000, 8_192},
	{"claude-3", 0, "", nil, 200_000, 4_096},
}

// other is what is assumed of models that are not Claude, served by something
// that speaks the same protocol. No limits are known.
var other = family{traits: budgets}

// familyOf returns the family of a model. The name can have the additions of
// other platforms, such as "anthropic.claude-opus-5-5" or a date.
func familyOf(model string) family {
	i := strings.Index(model, "claude-")
	if i < 0 {
		return other
	}
	name := strings.ReplaceAll(model[i:], ".", "-")
	for _, f := range families {
		if rest, ok := strings.CutPrefix(name, f.prefix); ok && !startsWithVersion(rest) {
			return f
		}
	}
	return families[0]
}

// startsWithVersion reports whether s goes on with a minor version, as in
// "-6", and not with a date or nothing.
func startsWithVersion(s string) bool {
	s, ok := strings.CutPrefix(s, "-")
	digits := len(s) - len(strings.TrimLeft(s, "0123456789"))
	return ok && (digits == 1 || digits == 2)
}

// effort returns the accepted effort for e: itself, or else the next higher
// one, or else the highest.
func (f family) effort(e llm.Effort) llm.Effort {
	order := append([]llm.Effort{llm.EffortMinimal}, allEfforts...)
	for _, a := range f.efforts {
		if slices.Index(order, a) >= slices.Index(order, e) {
			return a
		}
	}
	return f.efforts[len(f.efforts)-1]
}

// profile describes the family as it is served by a platform.
func (f family) profile(on platform) llm.Profile {
	t := f.traits
	p := llm.Profile{
		Tools: true, ParallelTool: true, StrictTools: t.has(schemas),
		JSONSchema: t.has(schemas), SchemaWithTools: t.has(schemas),
		RequiredToolChoice:  !t.has(noForcing),
		SystemInHistory:     t.has(midSystem),
		Thinking:            t.has(adaptive | budgets),
		ThinkingAlwaysOn:    t.has(thinksUnasked) && f.off == "",
		NoSampling:          t.has(noSampling),
		ContextWindow:       f.context,
		MaxOutput:           f.output,
		InputTypes:          []string{"image/jpeg", "image/png", "image/gif", "image/webp", "application/pdf", "text/", "application/json", "application/xml"},
		DeferredToolLoading: t.has(findsTools),
	}
	// Forcing a call to the output tool is impossible or keeps the model from
	// thinking, so output is better constrained by a schema.
	if t.has(schemas) && t.has(noForcing|thinksUnasked) {
		p.DefaultOutput = llm.OutputNative
	}
	kinds := []string{native.KindWebSearch, native.KindWebFetch, native.KindCodeExecution, native.KindMemory, native.KindMCP}
	if t.has(findsTools) {
		kinds = append(kinds, native.KindToolSearch)
	}
	if t.has(advised) {
		kinds = append(kinds, native.KindAdvisor)
	}
	p.NativeTools = slices.DeleteFunc(kinds, func(k string) bool { return slices.Contains(on.lacks, k) })
	return p
}
