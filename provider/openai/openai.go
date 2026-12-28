// Package openai connects to OpenAI and to the many services that speak its
// protocols.
//
//	model := openai.New("gpt-5.6")                                // Responses API
//	model := openai.Client{Key: key}.Chat("gpt-5.6")              // Chat Completions API
//	model := openai.Client{BaseURL: "http://localhost:8000/v1"}.Chat("my-model")
//
// The key is taken from OPENAI_API_KEY unless it is set. Importing the package
// makes the providers "openai" and "openai-chat" available to llm.Open, and
// "openai" to the packages embedding, imagegen and transcribe. Other services
// with known peculiarities are in package compat.
package openai

import (
	"cmp"
	"context"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

func init() {
	llm.Register("openai", open(Client.Responses))
	llm.Register("openai-chat", open(Client.Chat))
	embedding.Register("openai", open(Client.Embeddings))
	imagegen.Register("openai", open(Client.Images))
	transcribe.Register("openai", open(Client.Transcription))
}

func open[M any](model func(Client, string) M) func(name string) (M, error) {
	return func(name string) (M, error) {
		if _, err := httpx.Key("", "OPENAI_API_KEY"); err != nil {
			var none M
			return none, err
		}
		return model(Client{}, name), nil
	}
}

// New returns a model served by OpenAI's Responses API.
func New(model string) llm.Model { return Client{}.Responses(model) }

// Client holds the settings of a connection. The zero value connects to
// OpenAI with the key in the environment.
type Client struct {
	// Provider is the name used in errors, usage and message histories. The
	// default is "openai".
	Provider string
	// Key defaults to the environment variable OPENAI_API_KEY.
	Key string
	// BaseURL defaults to OPENAI_BASE_URL or OpenAI's own.
	BaseURL string
	// Organization and Project select who is billed.
	Organization, Project string
	HTTP                  *http.Client
	Header                http.Header // added to every request

	// Authorize replaces authentication with Key, for services that use
	// something other than a bearer token.
	Authorize func(ctx context.Context, r *http.Request, body []byte) error
	// Describe tells what a model can do and how its service deviates from
	// OpenAI. The default knows OpenAI's models.
	Describe func(model string) (llm.Profile, Quirks)
}

func (c Client) http() *httpx.Client {
	h := c.Header.Clone()
	if h == nil {
		h = http.Header{}
	}
	if c.Organization != "" {
		h.Set("OpenAI-Organization", c.Organization)
	}
	if c.Project != "" {
		h.Set("OpenAI-Project", c.Project)
	}
	x := &httpx.Client{Provider: c.provider(), HTTP: c.HTTP, Header: h, Authorize: c.Authorize}
	x.BaseURL = strings.TrimSuffix(cmp.Or(c.BaseURL, os.Getenv("OPENAI_BASE_URL"), "https://api.openai.com/v1"), "/")
	if x.Authorize == nil {
		x.Authorize = httpx.Bearer(c.Key, "OPENAI_API_KEY")
	}
	return x
}

func (c Client) provider() string { return cmp.Or(c.Provider, "openai") }

func (c Client) describe(model string) (llm.Profile, Quirks) {
	if c.Describe != nil {
		return c.Describe(model)
	}
	return Describe(model)
}

// Options are settings only OpenAI and some compatible services have. Put them
// in llm.Settings.Extra.
type Options struct {
	User             string // a stable identifier of the end user
	SafetyIdentifier string
	Store            *bool // keep the response at OpenAI
	Metadata         map[string]string
	Verbosity        string // low, medium or high

	// TopLogprobs asks for the probabilities of that many alternatives per
	// token. They are in Response.Details["logprobs"].
	TopLogprobs int
	Logprobs    bool

	PromptCacheKey       string
	PromptCacheRetention string // in_memory or 24h
	Prediction           string // Chat: expected output, to speed up edits

	// The following are for the Responses API.

	// PreviousResponse continues from a stored response, so that only newer
	// messages have to be sent. "auto" finds the ID in the history.
	PreviousResponse string
	Conversation     string // ID of a stored conversation
	ReasoningSummary string // auto, concise, detailed or none
	ReasoningMode    string // standard or pro
	// ReasoningContext says which reasoning the model gets to see again: auto,
	// current_turn or all_turns. The default is all_turns with models that can.
	ReasoningContext string
	Truncation       string // auto or disabled
	// CompactAt has OpenAI replace the older part of the conversation with a
	// compaction once the input is longer than that many tokens.
	CompactAt int
	// Include asks for additional data, such as "file_search_call.results".
	Include []string
	// Background lets the response continue at OpenAI when the connection
	// breaks. It is polled until it is complete.
	Background bool
	PollEvery  time.Duration
	// Moderation runs OpenAI's moderation with the request; see its documentation.
	Moderation map[string]any
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

func options(s llm.Settings) Options {
	if o := llm.OptionsOf[*Options](s); o != nil {
		return *o
	}
	return Options{}
}

// Quirks describes how a service or model deviates from OpenAI's current
// protocol. The zero value means that it does not.
type Quirks struct {
	// SystemRole is the role for system messages. The default is "system".
	SystemRole string
	// OneSystemMessage merges all system messages into the first.
	OneSystemMessage bool
	// MaxTokensField is "max_tokens" for services that do not know
	// "max_completion_tokens".
	MaxTokensField string

	// ThinkingField is the field of messages that holds reasoning. If it is
	// empty, reasoning_content and reasoning are both understood.
	ThinkingField string
	// ReplayThinking says how earlier reasoning is sent back: "field", "tags",
	// or not at all if empty.
	ReplayThinking string
	// ReplayAlways sends the reasoning field with every tool call, even if it
	// is empty, as some services demand.
	ReplayAlways bool
	// ReasoningDetails is set if reasoning comes as the list reasoning_details,
	// an extension by OpenRouter, and has to be sent back like that.
	ReasoningDetails bool
	// ThinkingBody returns the fields that ask for an amount of thinking: one of
	// Efforts, or none if the model can be told not to think. The default sets
	// reasoning_effort and leaves out sampling parameters while the model
	// thinks, because OpenAI refuses them; a service with its own ThinkingBody
	// always gets them.
	ThinkingBody func(e llm.Effort) map[string]any
	// Efforts are the values the model accepts for reasoning_effort, in
	// ascending order. Others are replaced by the next higher one.
	Efforts []llm.Effort
	// ThinksUnasked is set if the model reasons unless told otherwise.
	ThinksUnasked bool

	// NoStrict is set if neither tools nor output may have the field strict.
	// Tools have it only if the profile says StrictTools, too.
	NoStrict bool
	// InlineRefs replaces $ref in schemas.
	InlineRefs bool
	// PlainSchema avoids schema keywords that Google's older interfaces do not
	// understand, and with them strict tools.
	PlainSchema bool
	// NoStreamOptions is set if stream_options is refused.
	NoStreamOptions bool
	// NoRequiredTool is set if a tool call cannot be forced.
	NoRequiredTool bool
	// ForcedToolStopsThinking is set if a call can only be forced while the
	// model does not think.
	ForcedToolStopsThinking bool
	// AudioURI sends audio as a data URI instead of plain base64.
	AudioURI bool
	// FileURLs is set if the service downloads files itself. Images are always
	// sent as URLs.
	FileURLs bool
	// TopK is set if the service knows the field top_k.
	TopK bool
	// Unsupported lists body fields that are left out.
	Unsupported []string
	// CallIDLength is set if tool call IDs must have exactly that many letters
	// and digits. Others, from another provider, are replaced.
	CallIDLength int
	// TrimStart drops the blank lines some models put before an answer.
	TrimStart bool
	// NeedsFinishReason treats a stream that ends without one as broken.
	NeedsFinishReason bool
	// ImageOutput is set if a chat model draws images when the field modalities
	// asks for them.
	ImageOutput bool

	// The following functions are for extensions of the Chat Completions API.
	// All are optional.

	// NativeTools adds the tools in p.NativeTools to the body of a request. It
	// is called for the kinds the profile lists. Without it there are none.
	NativeTools func(p *llm.Prompt, body map[string]any) error
	// File returns the part of a message that stands for a file, or nil for the
	// usual one. Files to be downloaded first already have their data.
	File func(f *llm.File) (part map[string]any, err error)
	// CachePoint marks a part of a message as the end of a prefix to cache.
	CachePoint func(part map[string]any, ttl time.Duration)
	// Replay may change the message that stands for an earlier response.
	Replay func(r *llm.Response, message map[string]any)
	// Prepare may change the body of a request as a last step.
	Prepare func(p *llm.Prompt, body map[string]any) error
	// Inspect sees a response, or a chunk of one, and the message or delta in
	// it before they are evaluated. It can add parts to a, and what it changes
	// or deletes in the maps is not seen by what follows.
	Inspect func(a *llm.Assembler, chunk, message map[string]any)
	// Classify refines an error reported by the service.
	Classify func(e *llm.APIError)
	// Recover reports whether it could turn an error into the end of the
	// response in a.
	Recover func(a *llm.Assembler, e *llm.APIError) bool

	// CacheBreakpoints is set if the model accepts explicit cache breakpoints.
	CacheBreakpoints bool
	// Phases is set if messages of the Responses API are labelled as
	// commentary or final answer.
	Phases bool
	// ReasoningMode and ReasoningContext are supported by the Responses API.
	ReasoningMode, ReasoningContext bool
	// InstructionsLast is set if the model reads the instructions of the
	// Responses API after the input, where they are not cached. Those that are
	// not dynamic are then sent as part of the input.
	InstructionsLast bool
}
