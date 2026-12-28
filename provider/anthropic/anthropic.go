// Package anthropic connects to Claude, through the Messages API of Anthropic
// or one of the clouds that offer the same API.
//
//	model := anthropic.New("claude-opus-5-6")
//	model := anthropic.Client{Key: key}.Model("claude-haiku-5-5")
//	model := anthropic.Vertex("my-project", "eu").Model("claude-sonnet-5-6")
//	model := anthropic.Foundry("my-resource").Model("claude-opus-5-5")
//
// The key is taken from ANTHROPIC_API_KEY unless it is set. Importing the
// package makes the providers "anthropic", "anthropic-vertex" and
// "anthropic-foundry" available to llm.Open.
//
// The models implement llm.TokenCounter and llm.Compactor, and those served by
// Anthropic also llm.Batcher.
package anthropic

import (
	"cmp"
	"context"
	"net/http"
	"os"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

const (
	provider = "anthropic"
	apiURL   = "https://api.anthropic.com"
	// The version after this one refuses sampling parameters for all models.
	apiVersion        = "2023-06-01"
	noSamplingVersion = "2026-10-21"
)

func init() {
	llm.Register(provider, func(name string) (llm.Model, error) {
		if _, err := (Client{}).credentials(); err != nil {
			return nil, err
		}
		return New(name), nil
	})
	llm.Register(vertexProvider, func(name string) (llm.Model, error) { return Vertex("", "").Model(name), nil })
	llm.Register(foundryProvider, func(name string) (llm.Model, error) {
		c := Foundry("")
		if c.BaseURL == "" {
			return nil, errNoAddress
		}
		if _, err := c.credentials(); err != nil {
			return nil, err
		}
		return c.Model(name), nil
	})
}

// New returns a Claude model served by Anthropic.
func New(model string) llm.Model { return Client{}.Model(model) }

// Client holds the settings of a connection. The zero value connects to
// Anthropic with the key in the environment. [Vertex] and [Foundry] return
// clients for other clouds.
type Client struct {
	// Provider is the name used in errors, usage and message histories. The
	// default is "anthropic".
	Provider string
	// Key defaults to the environment variable ANTHROPIC_API_KEY. If there is
	// only ANTHROPIC_AUTH_TOKEN, that is sent as a bearer token.
	Key string
	// BaseURL defaults to ANTHROPIC_BASE_URL or Anthropic's own. It does not
	// include "/v1".
	BaseURL string
	// Version is the version of the API. The default is 2023-06-01.
	Version string
	HTTP    *http.Client
	Header  http.Header // added to every request

	// Authorize replaces authentication with Key.
	Authorize func(ctx context.Context, r *http.Request, body []byte) error
	// Models tells which Claude model is behind a name that does not say so,
	// such as the name of a deployment: {"assistant": "claude-opus-5-6"}. What a
	// request may contain depends on it.
	Models map[string]string

	platform platform
}

// platform is what sets a cloud apart from Anthropic's own API, which is the
// zero value.
type platform struct {
	key      string   // environment variable with the key
	lacks    []string // kinds of native tools that are not available
	basicWeb bool     // has only the first versions of the web tools
	noFiles  bool     // takes neither IDs of uploaded files nor URLs
	cloud    bool     // has no batches, fallbacks, fast mode or choice of region
	// route returns the address for a request to an endpoint such as
	// "/v1/messages" and adapts its body. Nil means BaseURL.
	route func(ctx context.Context, endpoint string, body map[string]any) (string, error)
}

// Model returns a Claude model.
func (c Client) Model(name string) llm.Model {
	f := familyOf(cmp.Or(c.Models[name], name))
	m := &model{
		client: c.http(), name: name, platform: c.platform, family: f, profile: f.profile(c.platform),
		noSampling: f.traits.has(noSampling) || c.Version >= noSamplingVersion,
	}
	if c.platform.cloud {
		return m
	}
	return &batcher{m}
}

func (c Client) http() *httpx.Client {
	x := &httpx.Client{Provider: cmp.Or(c.Provider, provider), HTTP: c.HTTP, Header: c.Header.Clone(), Authorize: c.Authorize, Classify: classify}
	x.BaseURL = strings.TrimSuffix(c.BaseURL, "/")
	if x.BaseURL == "" && !c.platform.cloud { // the keys of others are not for Anthropic
		x.BaseURL = strings.TrimSuffix(cmp.Or(os.Getenv("ANTHROPIC_BASE_URL"), apiURL), "/")
	}
	if x.Header == nil {
		x.Header = http.Header{}
	}
	if x.Header.Get("Anthropic-Version") == "" {
		x.Header.Set("Anthropic-Version", cmp.Or(c.Version, apiVersion))
	}
	if x.Authorize == nil {
		x.Authorize = func(_ context.Context, r *http.Request, _ []byte) error {
			h, err := c.credentials()
			for k := range h {
				r.Header.Set(k, h.Get(k))
			}
			return err
		}
	}
	return x
}

// credentials returns the header with the key or token.
func (c Client) credentials() (http.Header, error) {
	key, err := httpx.Key(c.Key, cmp.Or(c.platform.key, "ANTHROPIC_API_KEY"))
	if err == nil {
		return http.Header{"X-Api-Key": {key}}, nil
	}
	if token := os.Getenv("ANTHROPIC_AUTH_TOKEN"); token != "" && !c.platform.cloud {
		return http.Header{"Authorization": {"Bearer " + token}}, nil
	}
	return nil, err
}

// Options are settings only Claude has. Put them in llm.Settings.Extra. Like
// other settings they are ignored by models that have no use for them, unless
// that changes the meaning of a request.
type Options struct {
	// Betas are values for the header anthropic-beta. Those that other settings
	// and tools need are added without being listed here.
	Betas []string
	// UserID identifies the end user to Anthropic. It must not contain anything
	// that identifies the person, such as a name or an email address.
	UserID string

	// Effort is how much work goes into the whole answer, thinking and tool
	// calls included. llm.Settings.Thinking sets it too, but also turns
	// thinking on or off.
	Effort llm.Effort
	// ThinkingBudget is the number of tokens to think with, for the models up
	// to version 4.6 that accept one. The default follows llm.Settings.Thinking.
	ThinkingBudget int
	// ThinkingDisplay is what is shown of the thinking: summarized, omitted, or
	// updates for progress notes only. The default is summarized if
	// llm.Settings.Thinking asks for thinking, and up to the model otherwise.
	ThinkingDisplay string

	// Citations makes answers refer to the documents in the conversation. It
	// cannot be combined with output constrained by a schema.
	Citations bool
	// EagerToolInput streams arguments of tools without checking them first, so
	// that long ones arrive sooner.
	EagerToolInput bool

	// CompactAt lets Claude summarise the conversation when it reaches that
	// many input tokens, 50,000 at least. CompactInstructions replaces the
	// prompt for the summary, also for llm.Compactor.
	CompactAt           int
	CompactInstructions string
	// ContextEdits are further entries of context_management.edits, such as
	// {"type": "clear_tool_uses_20250919"}.
	ContextEdits []map[string]any

	// Fallbacks are models that take over when a safety classifier stops this
	// one: up to three names, or "default" to leave the choice to Anthropic.
	Fallbacks []string
	// Speed is "fast" for faster answers at a higher price.
	Speed string
	// InferenceGeo is where the model runs, such as "us".
	InferenceGeo string
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

func options(s llm.Settings) Options {
	if o := llm.OptionsOf[*Options](s); o != nil {
		return *o
	}
	return Options{}
}

// statuses are the HTTP status codes of the error types, for errors that arrive
// in a stream or in the results of a batch.
var statuses = map[string]int{
	"invalid_request_error": 400, "authentication_error": 401, "billing_error": 402, "permission_error": 403,
	"not_found_error": 404, "request_too_large": 413, "rate_limit_error": 429, "api_error": 500, "timeout_error": 504, "overloaded_error": 529,
}

// classify refines the kind of an error that httpx has read.
func classify(e *llm.APIError) {
	quota := e.Code == "billing_error" ||
		strings.Contains(string(e.Body), `"enforced_spend_limit_reached"`) ||
		strings.Contains(e.Message, "You have reached your specified") // … API usage limits
	switch {
	case quota:
		e.Kind = llm.ErrQuota
	case strings.Contains(e.Message, "exceed context limit"): // input and max_tokens together
		e.Kind = llm.ErrContextTooLong
	}
}
