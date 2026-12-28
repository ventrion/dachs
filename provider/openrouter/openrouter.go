// Package openrouter connects to the models offered by OpenRouter, which
// passes requests on to the companies that serve them.
//
//	model := openrouter.New("anthropic/claude-sonnet-5.6")
//
// Names consist of the maker and the model, as on https://openrouter.ai/models.
// The key is taken from OPENROUTER_API_KEY unless it is set. Importing the
// package makes the provider "openrouter" available to llm.Open,
// embedding.Open and imagegen.Open.
//
// Which company serves a request, and more, can be set with [Options]:
//
//	agent.Settings(llm.Settings{Extra: []llm.ProviderOptions{&openrouter.Options{
//		Routing: &openrouter.Routing{Sort: "price", DataCollection: "deny"},
//	}}})
package openrouter

import (
	"cmp"
	"net/http"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/openai"
)

const (
	provider    = "openrouter"
	keyVariable = "OPENROUTER_API_KEY"
)

func init() {
	llm.Register(provider, open(Client.Model))
	embedding.Register(provider, open(Client.Embeddings))
	imagegen.Register(provider, open(Client.Images))
}

func open[M any](model func(Client, string) M) func(name string) (M, error) {
	return func(name string) (M, error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			var none M
			return none, err
		}
		return model(Client{}, name), nil
	}
}

// New returns a model by its name at OpenRouter, such as "openai/gpt-6.2-sol".
func New(model string) llm.Model { return Client{}.Model(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable OPENROUTER_API_KEY.
	Key string
	// BaseURL defaults to https://openrouter.ai/api/v1.
	BaseURL string
	HTTP    *http.Client
	// Header is added to every request. OpenRouter shows the values of
	// HTTP-Referer and X-Title in its statistics as the address and the name of
	// the application.
	Header http.Header
}

func (c Client) openai() openai.Client {
	return openai.Client{
		Provider: provider, BaseURL: cmp.Or(c.BaseURL, "https://openrouter.ai/api/v1"), HTTP: c.HTTP, Header: c.Header,
		Authorize: httpx.Bearer(c.Key, keyVariable), Describe: describe,
	}
}

// Model returns the chat model with the given name.
func (c Client) Model(name string) llm.Model { return c.openai().Chat(name) }

// Embeddings returns a model that turns text into vectors, such as
// "openai/text-embedding-3-small".
func (c Client) Embeddings(name string) embedding.Model { return c.openai().Embeddings(name) }

// Options are settings only OpenRouter has. Put them in llm.Settings.Extra.
type Options struct {
	// Fallbacks are models to try in this order if the first is not available
	// or refuses the request.
	Fallbacks []string
	Routing   *Routing
	// Preset is the name of a configuration stored at OpenRouter, such as
	// "@preset/comedian".
	Preset string
	// Plugins to use, each with an "id" such as "file-parser" and its settings.
	Plugins []map[string]any
	// Session groups requests, and keeps them at the same company as long as
	// possible, so that they can be cached there.
	Session string
	// MaxThinkingTokens limits the reasoning of models that take a number
	// instead of an effort. It replaces Settings.Thinking.
	MaxThinkingTokens int
	// HideThinking has the model reason without showing it.
	HideThinking bool
	// Image holds settings for images made by chat models, such as
	// "aspect_ratio" and "image_size".
	Image map[string]any
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

// Routing selects the companies that may serve a request. They are named as
// in the addresses of OpenRouter's website, such as "google-vertex".
type Routing struct {
	// Order lists the companies to try first.
	Order []string `json:"order,omitempty"`
	// Only and Ignore restrict the choice.
	Only   []string `json:"only,omitempty"`
	Ignore []string `json:"ignore,omitempty"`
	// Fallbacks can be set to false to try no others than those in Order.
	Fallbacks *bool `json:"allow_fallbacks,omitempty"`
	// Sort is "price", "throughput" or "latency".
	Sort string `json:"sort,omitzero"`
	// MaxPrice is in dollars per million tokens for "prompt" and "completion",
	// and in dollars for each "image" and "request".
	MaxPrice map[string]float64 `json:"max_price,omitempty"`
	// Quantizations are the precisions to accept, such as "fp8" and "bf16".
	Quantizations []string `json:"quantizations,omitempty"`
	// RequireParameters excludes companies that would ignore a part of the
	// request.
	RequireParameters bool `json:"require_parameters,omitzero"`
	// DataCollection is "deny" to exclude companies that keep prompts, and
	// ZeroRetention excludes those that store them for any time at all.
	DataCollection string `json:"data_collection,omitzero"`
	ZeroRetention  bool   `json:"zdr,omitzero"`
}
