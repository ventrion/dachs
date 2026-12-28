package bedrock

import (
	"regexp"
	"slices"
	"strings"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// trait is something that distinguishes the models behind Converse.
type trait uint64

const (
	claude     trait = 1 << iota // has Claude's rules for thinking, sampling, caching and citations
	schemas                      // enforces schemas of output and tools
	outputOnly                   // but only those of output, and those as they are
	inlineRefs                   // does not understand $ref

	chooses     // accepts a tool choice
	noForcing   // but cannot be forced to call a tool
	forcedCalm  // or only while it does not think, or it stops thinking then
	worseForced // or gives worse answers then

	adaptive      // decides itself how much to think
	thinksUnasked // thinks unless it is told not to
	betweenTools  // can only be told not to think with "between_tools"
	thinksAloud   // writes its thinking into the text, as <thinking>
	noSampling    // refuses temperature and topP
	oneSampling   // takes only one of the two
	noStop        // refuses stop sequences

	images // kinds of files it reads
	documents
	video
	audio
	imageResults // kinds of files it reads in tool results
	documentResults

	jsonResults // takes data in tool results only as JSON, not as text with JSON
	noStatus    // refuses the status of tool results
	loneResults // accepts nothing next to tool results
	fewBeside   // accepts only text and images next to tool results
	leads       // accepts a conversation that starts with the assistant

	cacheSystem // parts of the request that can end with a cache point
	cacheMessages
	cacheTools
	cacheHour // cache points can last an hour

	runsCode // has a code interpreter
	searches // can search the web

	elsewhere // is not available through Converse

	most = images | documents | imageResults // what is assumed of a model

	claude3  = claude | chooses | forcedCalm | most | documentResults | fewBeside | leads | cacheSystem | cacheMessages | cacheTools
	claude45 = claude3 | schemas | oneSampling | cacheHour
	claude46 = claude45 | adaptive
	claude47 = claude46&^oneSampling | noSampling
	claude5  = claude47 | thinksUnasked
	nova     = inlineRefs | chooses | forcedCalm | most | video | cacheSystem | cacheMessages
	gpt      = chooses | noSampling | noStop | images | thinksUnasked
	mistral3 = most&^imageResults | documentResults | jsonResults | schemas | noStop | fewBeside | leads
	qwen     = most&^imageResults | noStop | leads
	kimi     = most&^imageResults | noStop | leads | chooses | forcedCalm | schemas
	glm      = most | noStop | leads | chooses | forcedCalm | schemas
	mistral  = most&^imageResults | documentResults | jsonResults | loneResults
)

func (t trait) has(u trait) bool { return t&u != 0 }

// family describes the models of a vendor whose names start with a prefix.
type family struct {
	vendor, prefix string
	traits         trait
	// effort is the field of additionalModelRequestFields that says how much to
	// think, and efforts are the values it takes, in ascending order. EffortNone
	// is among them if thinking can be turned off.
	effort  string
	efforts []llm.Effort
	// output is the limit of tokens, which is also asked for by default. It is 0
	// if it is not known, and for older Claude models, which refuse a request if
	// the input and the limit together do not fit into their context.
	output int
}

var (
	allEfforts  = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax}
	orNone      = append([]llm.Effort{llm.EffortNone}, allEfforts...)
	noneNoXHigh = []llm.Effort{llm.EffortNone, llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortMax}
	upToHigh    = allEfforts[:3]
	noneToHigh  = orNone[:4]
	// Bedrock accepts all of them, but the models think only at the highest.
	noneLowHigh = []llm.Effort{llm.EffortNone, llm.EffortLow, llm.EffortHigh}
	budgets     = slices.Insert(slices.Clone(orNone), 1, llm.EffortMinimal) // each stands for a number of tokens
	budgets32k  = budgets[:5]                                               // the higher ones exceed the output of these models
	noneOrHigh  = []llm.Effort{llm.EffortNone, llm.EffortHigh}
)

// Values of family.effort. For Claude it only stands for the setting, which is
// spread over several fields.
const (
	claudeThinking = "thinking"
	novaThinking   = "reasoningConfig"  // {"type", "maxReasoningEffort"}
	nestedEffort   = "reasoning"        // {"effort"}
	flatEffort     = "reasoning_effort" // the effort itself
	qwenEffort     = "reasoning_config" // the effort itself
)

// families is searched from the top. An empty prefix stands for the rest of a
// vendor's models.
var families = []family{
	{"anthropic", "claude-opus-5-6", claude5 | noForcing, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-opus-5-5", claude5 | noForcing, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-opus-5", claude5, claudeThinking, orNone, 128_000},
	{"anthropic", "claude-opus-4-8", claude47, claudeThinking, orNone, 128_000},
	{"anthropic", "claude-opus-4-7", claude47, claudeThinking, orNone, 128_000},
	{"anthropic", "claude-opus-4-6", claude46, claudeThinking, noneNoXHigh, 128_000},
	{"anthropic", "claude-opus-4-5", claude45, claudeThinking, budgets, 64_000},
	{"anthropic", "claude-opus-4-1", claude3, claudeThinking, budgets32k, 0},
	{"anthropic", "claude-opus-4-0", claude3, claudeThinking, budgets32k, 0},
	{"anthropic", "claude-opus-4", claude3, claudeThinking, budgets32k, 0},
	{"anthropic", "claude-sonnet-5-6", claude5 | noForcing, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-sonnet-5-5", claude5 | noForcing | betweenTools, claudeThinking, orNone, 128_000},
	{"anthropic", "claude-sonnet-5", claude5, claudeThinking, orNone, 128_000},
	{"anthropic", "claude-sonnet-4-6", claude46, claudeThinking, noneNoXHigh, 128_000},
	{"anthropic", "claude-sonnet-4-5", claude45, claudeThinking, budgets, 64_000},
	{"anthropic", "claude-sonnet-4-0", claude3, claudeThinking, budgets, 0},
	{"anthropic", "claude-sonnet-4", claude3, claudeThinking, budgets, 0},
	{"anthropic", "claude-haiku-5-5", claude5, claudeThinking, orNone, 128_000},
	{"anthropic", "claude-haiku-4-5", claude45, claudeThinking, budgets, 64_000},
	{"anthropic", "claude-fable-5-2", claude5&^schemas | noForcing, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-fable-5-1", claude5&^schemas | noForcing, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-fable-5", claude5 &^ schemas, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-mythos-5-2", claude5 | noForcing, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-mythos-5-1", claude5 | noForcing, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-mythos-5", claude5, claudeThinking, allEfforts, 128_000},
	{"anthropic", "claude-mythos-preview", claude3 | adaptive | thinksUnasked, "", nil, 0},
	{"anthropic", "claude-3-7", claude3, claudeThinking, budgets, 0},
	{"anthropic", "claude-3-5", claude3, "", nil, 0},
	{"anthropic", "claude-3", claude3 &^ (cacheSystem | cacheMessages | cacheTools), "", nil, 0},
	{"anthropic", "", claude5 | noForcing, claudeThinking, allEfforts, 128_000}, // newer than this table

	{"amazon", "nova-2-omni", nova | audio | runsCode | searches, novaThinking, noneToHigh, 0},
	{"amazon", "nova-2", nova | runsCode | searches, novaThinking, noneToHigh, 0},
	{"amazon", "nova-premier", nova | searches | thinksAloud, "", nil, 0},
	{"amazon", "nova-micro", nova&^(images|documents|video) | thinksAloud, "", nil, 0},
	{"amazon", "nova", nova | thinksAloud, "", nil, 0},
	{"amazon", "ergo-1.0", inlineRefs | most | schemas | outputOnly | cacheSystem, "", nil, 0},
	{"amazon", "", inlineRefs | most, "", nil, 0},

	{"openai", "gpt-oss", most | inlineRefs | noStop | thinksUnasked, flatEffort, upToHigh, 0},
	{"openai", "gpt-5.6-sol", gpt, nestedEffort, orNone, 0},
	{"openai", "gpt-5.6-terra", gpt | worseForced, nestedEffort, orNone, 0},
	{"openai", "gpt-5.6-luna", gpt | worseForced, nestedEffort, orNone, 0},
	{"openai", "gpt-6-sol", gpt, nestedEffort, orNone, 0},
	{"openai", "gpt-6-luna", gpt | worseForced, nestedEffort, orNone, 0},
	{"openai", "gpt-6-astra", gpt, nestedEffort, allEfforts, 0},
	{"openai", "gpt-6.1-sol", gpt, nestedEffort, allEfforts, 0},
	{"openai", "gpt-6.1-terra", gpt, nestedEffort, orNone, 0},
	{"openai", "gpt-6.2-sol", gpt, nestedEffort, allEfforts, 0},
	{"openai", "gpt-6.2-astra", gpt, nestedEffort, allEfforts, 0},
	{"openai", "gpt-6.3-astra", gpt, nestedEffort, allEfforts, 0},
	{"openai", "", elsewhere, "", nil, 0},

	{"xai", "", most | chooses | noSampling | noStop | thinksUnasked, nestedEffort, allEfforts[:4], 0},

	{"qwen", "qwen3-coder", qwen | schemas, "", nil, 0},
	{"qwen", "qwen3", qwen | schemas, qwenEffort, noneLowHigh, 0},
	{"qwen", "qwq", qwen, qwenEffort, noneLowHigh, 0},
	{"qwen", "", qwen, "", nil, 0},
	{"deepseek", "v3.2", most | noStop | inlineRefs, flatEffort, noneOrHigh, 0},
	{"zai", "glm-5.3", glm | inlineRefs | thinksUnasked, flatEffort, allEfforts, 0},
	{"zai", "", glm, flatEffort, noneOrHigh, 0},

	{"deepseek", "r1", most | thinksUnasked, "", nil, 0},
	{"moonshot", "kimi-k2-thinking", kimi | thinksUnasked, "", nil, 0},
	{"moonshot", "", kimi, "", nil, 0},
	{"moonshotai", "kimi-k2-thinking", kimi | thinksUnasked, "", nil, 0},
	{"moonshotai", "", kimi, "", nil, 0},
	{"mistral", "mistral-large-3", mistral3, "", nil, 0},
	{"mistral", "ministral-3", mistral3, "", nil, 0},
	{"mistral", "magistral-small", mistral | schemas | noStop, "", nil, 0},
	{"mistral", "magistral", mistral | noStop, "", nil, 0},
	{"mistral", "devstral", mistral | noStop, "", nil, 0},
	{"mistral", "voxtral", mistral | schemas | noStop | audio, "", nil, 0},
	{"mistral", "", mistral, "", nil, 0},
	{"meta", "", most | documentResults | loneResults, "", nil, 0},
	{"google", "gemma-3-12b-it", most | schemas | noStop, "", nil, 0},
	{"google", "gemma-3-27b-it", most | schemas | noStop, "", nil, 0},
	{"google", "", most | noStop, "", nil, 0},
	{"minimax", "minimax-m2", most | schemas | noStop | inlineRefs, "", nil, 0},
	{"minimax", "", most | noStop | inlineRefs, "", nil, 0},
	{"nvidia", "nemotron-nano", most | schemas | noStop, "", nil, 0},
	{"nvidia", "", most | noStop, "", nil, 0},
	{"writer", "palmyra-vision", most | loneResults | noStatus | noStop, "", nil, 0},
	{"writer", "", most | loneResults | noStatus, "", nil, 0},
}

// familyOf returns the family of a model. The profiles of applications have
// IDs that do not tell which model they stand for; nothing is ruled out for
// those.
func familyOf(model string) family {
	vendor, name := split(model)
	for _, f := range families {
		if f.vendor != vendor {
			continue
		}
		rest, ok := strings.CutPrefix(name, f.prefix)
		if ok && (f.prefix == "" || !f.traits.has(claude) || !nextVersion.MatchString(rest)) {
			return f
		}
	}
	return family{vendor: vendor, traits: most | video | audio}
}

var (
	// nextVersion matches what follows "claude-opus-5" in the name of a later
	// model, such as "-9", but not a date.
	nextVersion = regexp.MustCompile(`^-\d{1,2}(-|$)`)

	modelARN    = regexp.MustCompile(`^arn:[^:]+:bedrock:[^:]*:[^:]*:(?:inference-profile|foundation-model)/(.+)$`)
	geography   = regexp.MustCompile(`^(us|eu|apac|jp|au|ca|in|global|us-gov)\.`)
	apiRevision = regexp.MustCompile(`-v\d+(:\d+)?$`)
)

// foundation returns the ID of a model without the region of an inference
// profile and without the rest of an ARN.
func foundation(model string) string {
	if m := modelARN.FindStringSubmatch(model); m != nil {
		model = m[1]
	}
	return geography.ReplaceAllString(model, "")
}

// split returns the vendor and the name in a model ID such as
// "us.anthropic.claude-haiku-4-5-20251001-v1:0". An ID that has no vendor
// yields two empty strings.
func split(model string) (vendor, name string) {
	vendor, name, ok := strings.Cut(foundation(model), ".")
	if !ok || strings.Contains(vendor, ":") {
		return "", ""
	}
	return vendor, apiRevision.ReplaceAllString(name, "")
}

// effortFor returns the accepted value for e: itself, or else the next higher
// one, or else the highest.
func (f family) effortFor(e llm.Effort) llm.Effort {
	for _, a := range f.efforts {
		if slices.Index(budgets, a) >= slices.Index(budgets, e) { // that has all in order
			return a
		}
	}
	return f.efforts[len(f.efforts)-1]
}

// thinks reports whether the model is going to think, given the fields it is sent.
func (f family) thinks(fields map[string]any) bool {
	switch v := fields[f.effort].(type) {
	case string:
		return v != "none"
	case map[string]any:
		return v["effort"] != "none" && v["type"] != "disabled" && v["type"] != "between_tools"
	}
	return f.traits.has(thinksUnasked)
}

func (f family) profile() llm.Profile {
	t := f.traits
	p := llm.Profile{
		Tools: true, ParallelTool: true, StrictTools: t.has(schemas) && !t.has(outputOnly),
		JSONSchema: t.has(schemas), SchemaWithTools: t.has(schemas),
		Thinking:         t.has(thinksUnasked) || len(f.efforts) > 0,
		ThinkingAlwaysOn: t.has(thinksUnasked) && !slices.Contains(f.efforts, llm.EffortNone),
		NoSampling:       t.has(noSampling),
		MaxOutput:        f.output,
	}
	p.RequiredToolChoice = t.has(chooses) && !t.has(noForcing) && !(t.has(forcedCalm) && !t.has(claude) && p.ThinkingAlwaysOn)
	// Being forced to call the output tool is refused by these or keeps them
	// from thinking, so output is better constrained by a schema.
	if t.has(claude) && t.has(schemas) && t.has(noForcing|thinksUnasked) {
		p.DefaultOutput = llm.OutputNative
	}
	if t.has(thinksAloud) {
		p.ThinkingTags = [2]string{"<thinking>", "</thinking>"}
	}
	if t.has(claude) {
		p.ContextWindow = 200_000
		if t.has(adaptive) {
			p.ContextWindow = 1_000_000
		}
	}
	for _, k := range []struct {
		trait trait
		types []string
	}{
		{images, []string{"image/jpeg", "image/png", "image/gif", "image/webp"}},
		{documents, []string{"application/pdf", "application/msword", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/vnd.ms-excel", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}},
		{video, []string{"video/"}}, {audio, []string{"audio/"}},
	} {
		if t.has(k.trait) {
			p.InputTypes = append(p.InputTypes, k.types...)
		}
	}
	p.InputTypes = append(p.InputTypes, "text/", "application/json", "application/xml")
	if t.has(runsCode) {
		p.NativeTools = append(p.NativeTools, native.KindCodeExecution)
	}
	if t.has(searches) {
		p.NativeTools = append(p.NativeTools, native.KindWebSearch)
	}
	return p
}
