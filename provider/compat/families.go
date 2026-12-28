package compat

import (
	"regexp"
	"strings"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/openai"
)

// thinking says when the models of a family reason.
type thinking int

const (
	never    thinking = iota
	onDemand          // when asked to
	unasked           // unless told not to
	always
)

// family is what is known about related models, whoever serves them. Most of
// it was verified against live APIs by the Pydantic AI project (December 2026).
type family struct {
	prefix          string
	thinking        thinking
	efforts         []llm.Effort // low to high if nil, none if empty
	inline          bool         // reads schemas badly if they have references
	noForce         bool         // cannot be forced to call a tool
	noForceThinking bool         // cannot be forced while it thinks
	trim            bool         // starts answers with blank lines
	callID          int          // length of tool call IDs
}

var (
	lowToHigh  = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh}
	lowHighMax = []llm.Effort{llm.EffortLow, llm.EffortHigh, llm.EffortMax}
	noEfforts  = []llm.Effort{}
)

// families is searched from the top, so longer prefixes come first. Names are
// normalized: lower case, without the vendor, versions with dots.
var families = []family{
	{prefix: "gpt-oss", thinking: always, inline: true, noForce: true, trim: true},

	{prefix: "claude-3-5"}, {prefix: "claude-3-haiku"}, {prefix: "claude-3-opus"}, {prefix: "claude-3-sonnet"},
	{prefix: "claude", thinking: onDemand, noForceThinking: true},
	{prefix: "gemini-2.0", inline: true}, {prefix: "gemini", thinking: unasked, inline: true},
	{prefix: "gemma", inline: true},
	{prefix: "grok-4.5", thinking: always}, {prefix: "grok-4.6", thinking: always}, {prefix: "grok-4.7", thinking: always},
	{prefix: "grok-4.3", thinking: unasked}, {prefix: "grok-3-mini", thinking: unasked, efforts: []llm.Effort{llm.EffortLow, llm.EffortHigh}},

	{prefix: "deepseek-r1", thinking: always, efforts: noEfforts, trim: true},
	{prefix: "deepseek-reasoner", thinking: always, efforts: noEfforts, trim: true},
	{prefix: "deepseek-v4", thinking: onDemand},

	{prefix: "qwen3-coder", inline: true, noForce: true, trim: true},
	{prefix: "qwen", inline: true, trim: true}, {prefix: "qwq", inline: true, trim: true},

	{prefix: "kimi-k3", thinking: onDemand, trim: true},
	{prefix: "kimi-k2.5", thinking: onDemand, trim: true}, {prefix: "kimi-k2.6", thinking: onDemand, trim: true},
	{prefix: "kimi-k2.7", thinking: onDemand, trim: true}, {prefix: "kimi-k2-thinking", thinking: onDemand, trim: true},
	{prefix: "kimi-thinking", thinking: onDemand, trim: true}, {prefix: "kimi", trim: true},

	{prefix: "glm-5.3", inline: true},

	{prefix: "minimax-m3.1-flash", thinking: always, efforts: noEfforts, inline: true},
	{prefix: "minimax-m3", thinking: unasked, inline: true}, {prefix: "minimax-m4", thinking: always, inline: true},
	{prefix: "minimax-m2-her", inline: true}, {prefix: "minimax-m2", thinking: always, efforts: noEfforts, inline: true},
	{prefix: "minimax", inline: true},

	{prefix: "llama", inline: true}, {prefix: "meta-", inline: true}, {prefix: "muse", inline: true}, {prefix: "nova", inline: true},

	{prefix: "magistral", thinking: always, efforts: noEfforts, callID: 9},
	{prefix: "mistral", callID: 9}, {prefix: "ministral", callID: 9}, {prefix: "mixtral", callID: 9}, {prefix: "open-mi", callID: 9},
	{prefix: "codestral", callID: 9}, {prefix: "devstral", callID: 9}, {prefix: "pixtral", callID: 9}, {prefix: "voxtral", callID: 9},

	{prefix: "command-a-reasoning", thinking: always, efforts: noEfforts},
	{prefix: "nemotron-3-super", thinking: unasked}, {prefix: "nemotron-3-ultra", thinking: unasked},
	{prefix: "nemotron-3.5-super", thinking: onDemand}, {prefix: "nemotron-3.5-lightning", thinking: onDemand},
	{prefix: "step-5", thinking: always}, {prefix: "step-3.7", thinking: always},
	{prefix: "hy3", thinking: unasked}, {prefix: "hy4", thinking: unasked},
	{prefix: "mimo-v2.5", thinking: onDemand}, {prefix: "mimo-v2.6", thinking: onDemand},
	{prefix: "inkling", thinking: unasked}, {prefix: "ling-3", thinking: unasked},
}

// Describe tells what a model can do by its name, such as "Qwen/Qwen3.8-27B"
// or "openai/gpt-oss-120b", when nothing is known about the server that runs
// it. It is meant for openai.Client.Describe:
//
//	c := openai.Client{Provider: "gpu", BaseURL: "http://gpu:8000/v1", Key: "none", Describe: compat.Describe}
func Describe(model string) (llm.Profile, openai.Quirks) {
	name := normalize(model)
	if isOpenAI(name) {
		return openai.Describe(name)
	}
	p, q := openai.Compatible()
	q.ReplayThinking = "field"
	q.ThinkingBody = reasoningEffort
	q.Unsupported = []string{"prompt_cache_retention"}
	if f := lookup(name); f != nil {
		think(&p, &q, f.thinking, f.efforts)
		q.InlineRefs, q.NoRequiredTool, q.ForcedToolStopsThinking = f.inline, f.noForce, f.noForceThinking
		q.TrimStart, q.CallIDLength = f.trim, f.callID
	}
	return p, q
}

// lookup returns the family of a model by its normalized name, or nil.
func lookup(name string) *family {
	for i, f := range families {
		if strings.HasPrefix(name, f.prefix) {
			return &families[i]
		}
	}
	return nil
}

// think sets when a model reasons and which efforts can be asked for: low to
// high if efforts is nil, and none if it is empty.
func think(p *llm.Profile, q *openai.Quirks, t thinking, efforts []llm.Effort) {
	p.Thinking, p.ThinkingAlwaysOn, q.ThinksUnasked = t != never, t == always, t >= unasked
	q.Efforts = efforts
	switch {
	case efforts == nil:
		q.Efforts = lowToHigh
	case len(efforts) == 0:
		q.ThinkingBody = func(llm.Effort) map[string]any { return nil }
	}
}

func reasoningEffort(e llm.Effort) map[string]any { return map[string]any{"reasoning_effort": e} }

// chatNames are the prefixes of models that OpenAI serves itself.
var chatNames = regexp.MustCompile(`^(gpt-[3-9]|o[134](-|$)|chatgpt|codex)`)

func isOpenAI(name string) bool { return chatNames.MatchString(name) }

var (
	pVersion      = regexp.MustCompile(`(\d)p(\d)`)
	hyphenVersion = regexp.MustCompile(`^(glm-|kimi-k)(\d)-(\d)(-|$)`)
)

// normalize reduces the names services give to a model to one: vendors and
// paths in front of it are removed, and version numbers get a dot.
func normalize(model string) string {
	name := strings.ToLower(model)
	name = name[strings.LastIndexAny(name, "/")+1:]
	if _, rest, ok := strings.Cut(name, ":"); ok && (isOpenAI(rest) || lookup(rest) != nil) {
		name = rest // provider:model, not model:tag
	}
	name = pVersion.ReplaceAllString(name, "$1.$2")
	for _, vendor := range []string{"nvidia-", "mistralai-", "cohere-", "openai-", "zai-", "snowflake-", "meta-llama-"} {
		if rest, ok := strings.CutPrefix(name, vendor); ok {
			if vendor == "meta-llama-" {
				rest = "llama-" + rest
			}
			name = rest
			break
		}
	}
	if name == "r1" {
		return "deepseek-r1"
	}
	name = hyphenVersion.ReplaceAllString(name, "$1$2.$3$4")
	return strings.Replace(name, "qwen-3", "qwen3", 1)
}
