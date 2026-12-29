// Package compat connects to services that speak OpenAI's Chat Completions
// protocol, each in its own dialect.
//
// Importing it makes them available to llm.Open, with the key in the usual
// environment variable:
//
//	import _ "github.com/ventrion/dachs/provider/compat"
//
//	model, err := llm.Open("deepseek:deepseek-flash")
//
// To set the key or the address in code, use Service:
//
//	c, err := compat.Service{Name: "vllm", BaseURL: "http://gpu:8000/v1"}.Client()
//	model := c.Chat("Qwen/Qwen3.6-35B")
//
// The services are:
//
//	alibaba      Model Studio (Qwen)   ALIBABA_API_KEY or DASHSCOPE_API_KEY
//	azure        see type Azure        AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT
//	cerebras                           CEREBRAS_API_KEY
//	cloudflare   Workers AI            CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID
//	crusoe                             CRUSOE_API_KEY
//	deepseek                           DEEPSEEK_API_KEY
//	fireworks                          FIREWORKS_API_KEY
//	heroku                             HEROKU_INFERENCE_KEY
//	huggingface  Inference Providers   HF_TOKEN
//	litellm      a LiteLLM proxy       LITELLM_BASE_URL, and LITELLM_API_KEY if it needs one
//	llamacpp     a llama.cpp server    LLAMA_API_KEY if it needs one
//	lmstudio     LM Studio             LMSTUDIO_API_KEY if it needs one
//	meta         Muse                  META_API_KEY
//	minimax                            MINIMAX_API_KEY
//	moonshotai   Kimi                  MOONSHOTAI_API_KEY
//	nebius                             NEBIUS_API_KEY
//	ollama       local or its cloud    OLLAMA_API_KEY if it needs one
//	otari                              OTARI_API_KEY
//	ovhcloud                           OVHCLOUD_API_KEY
//	sambanova                          SAMBANOVA_API_KEY
//	snowflake    Cortex                SNOWFLAKE_TOKEN and SNOWFLAKE_ACCOUNT
//	stav                               STAV_API_KEY
//	together                           TOGETHER_API_KEY
//	vercel       AI Gateway            VERCEL_AI_GATEWAY_API_KEY or VERCEL_OIDC_TOKEN
//	vllm         a vLLM server         VLLM_BASE_URL, and VLLM_API_KEY if it needs one
//	zai          GLM                   ZAI_API_KEY
//
// They are registered for embeddings and transcription, too, though not every
// service has them. Cloudflare also makes images; see Service.Images.
//
// Any other service works with openai.Client and Describe.
package compat

import (
	"cmp"
	"context"
	"fmt"
	"net/http"
	"os"
	"regexp"
	"strings"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/transcribe"
)

func init() {
	for name, s := range services {
		check := func() error {
			_, err := httpx.Key("", s.keys...)
			if s.keyless {
				return nil
			}
			return err
		}
		register(name, Service{Name: name}.Client, check, openai.Client.Chat)
		if name == "cloudflare" {
			imagegen.Register(name, func(model string) (imagegen.Model, error) {
				m, err := Service{Name: name}.Images(model)
				return m, cmp.Or(err, check())
			})
		}
	}
	check := func() error {
		_, err := httpx.Key("", azureKey)
		return err
	}
	register("azure", Azure{}.Client, check, azureModel)
	llm.Register("azure-chat", open(Azure{}.Client, check, openai.Client.Chat))
}

// register makes the models of a service available. Each time one is opened,
// client reads the address from the environment and check looks for the key.
func register(name string, client func() (openai.Client, error), check func() error, model func(openai.Client, string) llm.Model) {
	llm.Register(name, open(client, check, model))
	embedding.Register(name, open(client, check, openai.Client.Embeddings))
	transcribe.Register(name, open(client, check, openai.Client.Transcription))
}

func open[M any](client func() (openai.Client, error), check func() error, model func(openai.Client, string) M) func(string) (M, error) {
	return func(name string) (m M, err error) {
		c, err := client()
		if err = cmp.Or(err, check()); err != nil {
			return m, err
		}
		return model(c, name), nil
	}
}

// Service is a connection to one of the services listed above.
type Service struct {
	Name string
	// Key defaults to the environment variable of the service.
	Key string
	// BaseURL defaults to the address of the service. For most services that
	// can run elsewhere, such as ollama, an environment variable like
	// OLLAMA_BASE_URL also sets it. It includes the version, as in
	// "http://localhost:11434/v1".
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Client returns a client that knows the peculiarities of the service. It
// fails if the service is not known or its address is incomplete. A missing
// key is reported by the first request.
func (s Service) Client() (openai.Client, error) {
	if s.Name == "azure" {
		return Azure{Endpoint: s.BaseURL, Key: s.Key, HTTP: s.HTTP, Header: s.Header}.Client()
	}
	known, ok := services[s.Name]
	if !ok {
		return openai.Client{}, fmt.Errorf("%w: package compat has no service %q", llm.ErrNotFound, s.Name)
	}
	url, err := known.address(s.BaseURL)
	if err != nil {
		return openai.Client{}, fmt.Errorf("%s: %w", s.Name, err)
	}
	c := openai.Client{Provider: s.Name, BaseURL: url, HTTP: s.HTTP, Header: s.Header}
	c.Authorize = httpx.Bearer(s.Key, known.keys...)
	if _, err := httpx.Key(s.Key, known.keys...); err != nil && known.keyless {
		c.Authorize = func(context.Context, *http.Request, []byte) error { return nil }
	}
	c.Describe = func(name string) (llm.Profile, openai.Quirks) {
		m := model{id: name, name: normalize(name), url: url}
		m.Profile, m.Quirks = Describe(name)
		m.TopK = known.topK
		if known.adapt != nil {
			known.adapt(&m)
		}
		return m.Profile, m.Quirks
	}
	return c, nil
}

var placeholder = regexp.MustCompile(`\{\w+\}`)

// address returns the base URL: the given one, that in the environment, or the
// default with its placeholders filled in.
func (s service) address(url string) (string, error) {
	if url == "" && s.urlEnv != "" {
		if url = strings.TrimSuffix(os.Getenv(s.urlEnv), "/"); url != "" && !strings.HasSuffix(url, s.version) {
			url += s.version
		}
	}
	if url = strings.TrimSuffix(cmp.Or(url, s.url), "/"); url == "" {
		return "", fmt.Errorf("no address; set BaseURL or %s", s.urlEnv)
	}
	var err error
	url = placeholder.ReplaceAllStringFunc(url, func(p string) string {
		name := strings.Trim(p, "{}")
		v := os.Getenv(name)
		switch {
		case v == "":
			err = fmt.Errorf("no address; set BaseURL or %s", name)
		case strings.ContainsAny(v, "/?#@:\\ "): // it must not change where the key is sent
			err = fmt.Errorf("%s contains characters that cannot be part of an address", name)
		}
		return v
	})
	return url, err
}
