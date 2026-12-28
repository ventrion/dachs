package llm

import (
	"context"
	"iter"
	"maps"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/registry"
	"github.com/ventrion/dachs/jsonschema"
)

// Model is a language model. Implementations must be safe for concurrent use.
type Model interface {
	// Info describes the model. It does no I/O.
	Info() Info
	// Generate sends the prompt and waits for the whole response.
	Generate(ctx context.Context, p *Prompt) (*Response, error)
	// Stream sends the prompt and yields the response as it arrives. The last
	// event is a [*Finished]. An error ends the sequence.
	Stream(ctx context.Context, p *Prompt) iter.Seq2[StreamEvent, error]
}

// Info describes a model.
type Info struct {
	Provider string
	Name     string
	Profile  Profile
}

// ID returns "provider:name", the form accepted by [Open].
func (i Info) ID() string { return i.Provider + ":" + i.Name }

// Profile says what a model can do and what it needs, so that the rest of the
// module never has to look at model names. The zero value describes a plain
// text model.
type Profile struct {
	Tools        bool // function tools
	ParallelTool bool // several tool calls in one response
	StrictTools  bool // constrained decoding of tool arguments

	JSONSchema          bool // output constrained by a schema
	JSONObject          bool // output constrained to be JSON
	SchemaWithTools     bool // both of the above in one request
	ImageOutput         bool
	RequiredToolChoice  bool // can be forced to call a tool
	SystemInHistory     bool // accepts system messages in the middle of a conversation
	Thinking            bool
	ThinkingAlwaysOn    bool
	ThinkingTags        [2]string // set when reasoning arrives as tagged text, such as <think></think>
	NoSampling          bool      // rejects temperature and top_p
	DefaultOutput       OutputMode
	ContextWindow       int
	MaxOutput           int
	NativeTools         []string // kinds of native tools the provider can run
	NativeAlone         bool     // cannot combine native tools with function tools
	InputTypes          []string // media type prefixes accepted as files, such as "image/"
	DeferredToolLoading bool     // finds deferred tools itself
}

// Supports reports whether the provider runs the native tool of the given kind.
func (p Profile) Supports(kind string) bool { return slices.Contains(p.NativeTools, kind) }

// Prompt is everything a model is given for one response.
type Prompt struct {
	Instructions []Instruction
	Messages     History
	Tools        []ToolSpec
	NativeTools  []NativeTool
	ToolChoice   ToolChoice
	// Output asks for structured output. Nil means text.
	Output *OutputSpec
	// NeedsTool is set when plain text would not be an acceptable answer, so
	// the model must call one of the tools.
	NeedsTool bool
	// WantsImage is set when the answer should be an image.
	WantsImage bool
	Settings   Settings
}

// Instruction is a piece of the system prompt that is not part of the history.
type Instruction struct {
	Text string
	// Dynamic instructions may differ between requests. Providers put the
	// cache boundary before the first of them.
	Dynamic bool
}

// Append adds something to the end of this prompt only: the history the prompt
// was made from does not change. Hooks use it for remarks that matter just now.
func (p *Prompt) Append(parts ...RequestPart) {
	p.Messages = slices.Clone(p.Messages)
	if n := len(p.Messages); n > 0 {
		if r, ok := p.Messages[n-1].(*Request); ok {
			r = new(*r)
			r.Parts = append(slices.Clip(r.Parts), parts...)
			p.Messages[n-1] = r
			return
		}
	}
	p.Messages = append(p.Messages, &Request{Parts: parts})
}

// SystemText returns all instructions joined by blank lines. System messages in
// the history do not belong to them; see [Prompt.Turns].
func (p *Prompt) SystemText() string {
	var parts []string
	for _, i := range p.Instructions {
		if i.Text != "" {
			parts = append(parts, i.Text)
		}
	}
	return strings.Join(parts, "\n\n")
}

// ToolSpec is what a model is told about a tool.
type ToolSpec struct {
	Name        string
	Description string
	Parameters  *jsonschema.Schema
	Returns     *jsonschema.Schema // nil unless the return type should be shown to the model
	// Strict asks for constrained decoding. Nil lets the provider decide.
	Strict *bool
	// Output marks a tool that delivers the final result.
	Output bool
	// Deferred tools are searched for instead of being shown up front.
	Deferred bool
	Meta     map[string]any
}

// OutputMode is a way of getting structured output from a model.
type OutputMode string

const (
	// OutputAuto picks the best mode the model supports.
	OutputAuto OutputMode = ""
	// OutputTool has the model deliver its answer by calling a tool.
	OutputTool OutputMode = "tool"
	// OutputNative uses the provider's schema-constrained output.
	OutputNative OutputMode = "native"
	// OutputPrompted describes the schema in the instructions.
	OutputPrompted OutputMode = "prompted"
)

// OutputSpec describes structured output for the native and prompted modes.
type OutputSpec struct {
	Mode        OutputMode
	Name        string
	Description string
	Schema      *jsonschema.Schema
	Strict      *bool
}

// ToolChoice controls which tools a model may call.
type ToolChoice struct {
	Mode ToolChoiceMode
	// Names limits the choice to these tools when Mode is [ChooseRequired] or
	// [ChooseAuto].
	Names []string
}

// ToolChoiceMode is the kind of a [ToolChoice].
type ToolChoiceMode string

const (
	ChooseDefault  ToolChoiceMode = ""         // automatic, or required when the output is a tool
	ChooseAuto     ToolChoiceMode = "auto"     // the model decides
	ChooseNone     ToolChoiceMode = "none"     // no tool calls
	ChooseRequired ToolChoiceMode = "required" // at least one tool call
)

// NativeTool is a tool the provider runs itself. Package native has them.
type NativeTool interface{ NativeKind() string }

// Effort is how much a model should think before it answers.
type Effort string

const (
	EffortDefault Effort = ""
	EffortNone    Effort = "none"
	EffortMinimal Effort = "minimal"
	EffortLow     Effort = "low"
	EffortMedium  Effort = "medium"
	EffortHigh    Effort = "high"
	EffortXHigh   Effort = "xhigh"
	EffortMax     Effort = "max"
)

// JSONSchema implements [jsonschema.Schemer].
func (Effort) JSONSchema() *jsonschema.Schema {
	return jsonschema.Enum(EffortNone, EffortMinimal, EffortLow, EffortMedium, EffortHigh, EffortXHigh, EffortMax)
}

// Settings tune a request. Zero fields are left to the provider; fields for
// which zero is a meaningful value are pointers, so write new(0.0) to set them.
//
// Settings that a model does not support are ignored when they only tune the
// answer, and are an error when ignoring them would change its meaning.
type Settings struct {
	MaxTokens        int            `json:"max_tokens,omitzero"`
	Temperature      *float64       `json:"temperature,omitzero"`
	TopP             *float64       `json:"top_p,omitzero"`
	TopK             int            `json:"top_k,omitzero"`
	Seed             *int           `json:"seed,omitzero"`
	PresencePenalty  *float64       `json:"presence_penalty,omitzero"`
	FrequencyPenalty *float64       `json:"frequency_penalty,omitzero"`
	LogitBias        map[string]int `json:"logit_bias,omitempty"`
	Stop             []string       `json:"stop,omitempty"`
	ParallelTools    *bool          `json:"parallel_tools,omitzero"`

	Thinking Effort `json:"thinking,omitzero"`
	// Cache asks for prompt caching where the provider does not do it by itself.
	Cache       Cache         `json:"cache,omitzero"`
	ServiceTier string        `json:"service_tier,omitzero"`
	Timeout     time.Duration `json:"timeout,omitzero"` // for a single request

	// Headers and Body are added to the HTTP request as they are.
	Headers http.Header    `json:"headers,omitempty"`
	Body    map[string]any `json:"body,omitempty"`

	// Extra holds options of a particular provider, such as openai.Options. A
	// provider looks for its own type and ignores the rest, so one agent can
	// carry options for every model it may run on.
	Extra []ProviderOptions `json:"-"`
}

// ProviderOptions is implemented by the option types of provider packages.
type ProviderOptions interface{ ProviderOptions() }

// Cache is a prompt caching policy.
type Cache string

// JSONSchema implements [jsonschema.Schemer].
func (Cache) JSONSchema() *jsonschema.Schema {
	return jsonschema.Enum(CacheShort, CacheLong, CacheOff)
}

const (
	CacheDefault Cache = ""     // whatever the provider does by itself
	CacheShort   Cache = "5m"   // cache with the shortest retention
	CacheLong    Cache = "1h"   // cache with a long retention
	CacheOff     Cache = "none" // do not request caching
)

// Merge returns s with every field that is set in o replaced.
func (s Settings) Merge(o Settings) Settings {
	set(&s.MaxTokens, o.MaxTokens)
	set(&s.Temperature, o.Temperature)
	set(&s.TopP, o.TopP)
	set(&s.TopK, o.TopK)
	set(&s.Seed, o.Seed)
	set(&s.PresencePenalty, o.PresencePenalty)
	set(&s.FrequencyPenalty, o.FrequencyPenalty)
	set(&s.ParallelTools, o.ParallelTools)
	set(&s.Thinking, o.Thinking)
	set(&s.Cache, o.Cache)
	set(&s.ServiceTier, o.ServiceTier)
	set(&s.Timeout, o.Timeout)
	if o.LogitBias != nil {
		s.LogitBias = o.LogitBias
	}
	if o.Stop != nil {
		s.Stop = o.Stop
	}
	if o.Headers != nil {
		h := s.Headers.Clone()
		if h == nil {
			h = http.Header{}
		}
		maps.Copy(h, o.Headers)
		s.Headers = h
	}
	if o.Body != nil {
		b := maps.Clone(s.Body)
		if b == nil {
			b = map[string]any{}
		}
		maps.Copy(b, o.Body)
		s.Body = b
	}
	if o.Extra != nil { // later options win; see OptionsOf
		s.Extra = append(slices.Clip(s.Extra), o.Extra...)
	}
	return s
}

func set[T comparable](dst *T, v T) {
	var zero T
	if v != zero {
		*dst = v
	}
}

// OptionsOf returns the last options of type T in s.Extra.
func OptionsOf[T ProviderOptions](s Settings) T {
	for _, o := range slices.Backward(s.Extra) {
		if t, ok := o.(T); ok {
			return t
		}
	}
	var zero T
	return zero
}

// As returns the first model in m's chain of wrappers that implements T, the
// way errors.As finds an error. Wrappers expose what they wrap with a method
// Unwrap() Model. Use it for optional abilities such as [TokenCounter].
func As[T any](m Model) (T, bool) {
	for m != nil {
		if t, ok := m.(T); ok {
			return t, true
		}
		var t T
		if c, ok := m.(*configured); ok && c.as(&t) {
			return t, true
		}
		u, ok := m.(interface{ Unwrap() Model })
		if !ok {
			break
		}
		m = u.Unwrap()
	}
	var zero T
	return zero, false
}

// TokenCounter is implemented by models that can count the tokens of a prompt
// without answering it.
type TokenCounter interface {
	CountTokens(ctx context.Context, p *Prompt) (int, error)
}

// Compactor is implemented by models whose provider can shorten a conversation.
type Compactor interface {
	// Compact returns a response holding a [CompactionPart] that can take the
	// place of the messages in p.
	Compact(ctx context.Context, p *Prompt) (*Response, error)
}

var models = registry.Registry[Model]{Package: "llm"}

// Register makes a provider available to [Open]. Provider packages call it
// from an init function. It panics if the name is taken.
func Register(provider string, open func(name string) (Model, error)) {
	models.Register(provider, open)
}

// Providers returns the names of the registered providers.
func Providers() []string { return models.Providers() }

// Open returns the model with an ID such as "openai:gpt-5.2". The provider's
// package must be linked in, usually with a blank import; package
// provider/all has every provider. API keys come from the environment.
func Open(id string) (Model, error) { return models.Open(id) }

// OpenFirst opens the first of several models for whose provider there is a
// key, or whatever else it needs, in the environment. It is for programs that
// run where others decide which provider to use.
//
// To have another model step in when one fails, use [Fallback].
func OpenFirst(ids ...string) (Model, error) { return registry.First(ids, Open) }
