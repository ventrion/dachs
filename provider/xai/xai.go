// Package xai connects to the Grok models of xAI.
//
//	model := xai.New("grok-4.7")
//	images := xai.Client{}.Images("grok-imagine-image")
//
// The key is taken from XAI_API_KEY unless it is set. Importing the package
// makes the provider "xai" available to llm.Open and imagegen.Open.
//
// The models can search the web and posts on X, run code and use MCP servers
// themselves, with the tools WebSearch, XSearch, CodeExecution, FileSearch and
// MCP of package native.
package xai

import (
	"cmp"
	"net/http"
	"strings"

	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/openai"
)

const (
	provider    = "xai"
	keyVariable = "XAI_API_KEY"
)

func init() {
	llm.Register(provider, open(Client.Model))
	imagegen.Register(provider, open(Client.Images))
}

func open[M any](model func(Client, string) M) func(string) (M, error) {
	return func(name string) (m M, err error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			return m, err
		}
		return model(Client{}, name), nil
	}
}

// New returns a model by xAI.
func New(model string) llm.Model { return Client{}.Model(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable XAI_API_KEY.
	Key string
	// BaseURL defaults to https://api.grok.com/v1.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Options are settings only xAI has. Put them in llm.Settings.Extra.
type Options struct {
	// PreviousResponse continues a response that xAI has stored, by its ID,
	// instead of sending everything before it again. "auto" takes the last one
	// in the history. The instructions stay those given for that response.
	PreviousResponse string
	// Store can be set to false to have xAI not keep the response.
	Store *bool
	// CacheKey is the same for requests that begin alike, which makes it more
	// likely that the beginning is found in the cache.
	CacheKey string
	// MaxTurns limits how many times the model may use its own tools.
	MaxTurns int
	// Include asks for data that is not sent otherwise, such as
	// "web_search_call.action.sources" and "file_search_call.results". With
	// "no_inline_citations" searches do not put links into the text.
	Include []string
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

func (c Client) baseURL() string { return cmp.Or(c.BaseURL, "https://api.grok.com/v1") }

// Model returns the chat model with the given name.
func (c Client) Model(name string) llm.Model {
	return model{openai.Client{
		Provider: provider, BaseURL: c.baseURL(), HTTP: c.HTTP, Header: c.Header,
		Authorize: httpx.Bearer(c.Key, keyVariable), Describe: describe,
	}.Responses(name)}
}

var (
	lowToHigh  = []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh}
	lowToXHigh = append(lowToHigh[:3:3], llm.EffortXHigh)
)

// reasoning lists the models whose reasoning can be adjusted, as documented in
// December 2026. Longer prefixes come first. Retired names stand for grok-4.3.
var reasoning = []struct {
	prefix  string
	always  bool
	efforts []llm.Effort
}{
	{"grok-4.7", true, lowToXHigh},
	{"grok-4.6", true, lowToXHigh},
	{"grok-4.5", true, lowToHigh},
	{"grok-build-latest", true, lowToHigh},
	{"grok-4.3", false, lowToHigh},
	{"grok-latest", false, lowToHigh},
	{"grok-4-0709", false, lowToHigh},
	{"grok-4-1-fast", false, lowToHigh},
	{"grok-4-fast", false, lowToHigh},
	{"grok-3-mini", false, []llm.Effort{llm.EffortLow, llm.EffortHigh}},
	{"grok-3", false, lowToHigh},
}

func describe(name string) (llm.Profile, openai.Quirks) {
	p := llm.Profile{
		Tools: true, ParallelTool: true, JSONSchema: true, JSONObject: true, SchemaWithTools: true, RequiredToolChoice: true,
		Thinking: true, ThinkingAlwaysOn: true, InputTypes: []string{"image/", "application/pdf", "text/"},
	}
	q := openai.Quirks{
		NoStrict: true, ThinksUnasked: true, Classify: classify,
		Unsupported: []string{"background", "metadata", "moderation", "prompt_cache_retention", "truncation"},
	}
	if !strings.HasPrefix(name, "grok-3-mini") {
		p.NativeTools = []string{native.KindWebSearch, native.KindXSearch, native.KindCodeExecution, native.KindFileSearch, native.KindMCP}
	}
	for _, r := range reasoning {
		if strings.HasPrefix(name, r.prefix) {
			p.ThinkingAlwaysOn, q.Efforts = r.always, r.efforts
			return p, q
		}
	}
	if strings.Contains(name, "non-reasoning") {
		p.Thinking, p.ThinkingAlwaysOn, q.ThinksUnasked = false, false, false
	}
	return p, q
}

func classify(e *llm.APIError) {
	text := strings.ToLower(e.Message)
	switch {
	case strings.Contains(text, "maximum prompt length"):
		e.Kind = llm.ErrContextTooLong
	case strings.Contains(text, "incorrect api key"): // reported as a bad request
		e.Kind = llm.ErrAuth
	}
}
