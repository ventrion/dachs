package compat

import (
	"cmp"
	"context"
	"errors"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/openai"
)

const azureKey = "AZURE_OPENAI_API_KEY"

// Azure is a connection to models of OpenAI and others on Azure. The names of
// models are those of your deployments. What a model can do is guessed from
// that name, so a deployment should be called like its model.
//
//	c, err := compat.Azure{Endpoint: "https://my-resource.openai.azure.com"}.Client()
//	model := c.Responses("gpt-6.1-sol")
//
// Use Chat for models that are not by OpenAI. Those by OpenAI refuse tools
// there while they think, since GPT-5.6. For llm.Open, "azure" chooses between
// the two by the name, and "azure-chat" is always Chat.
type Azure struct {
	// Endpoint is the address of the resource, by default that in the
	// environment variable AZURE_OPENAI_ENDPOINT. The path /openai/v1 may be
	// left out.
	Endpoint string
	// Key defaults to the environment variable AZURE_OPENAI_API_KEY.
	Key string
	// Token returns a Microsoft Entra ID token for the scope
	// https://ai.azure.com/.default. It is called for every request and
	// replaces the key.
	Token func(ctx context.Context) (string, error)
	// APIVersion selects the older API, which needs a version such as
	// "2024-10-21" and has no Responses API here. By default it is that in the
	// environment variable OPENAI_API_VERSION, or else the v1 API is used.
	APIVersion string
	HTTP       *http.Client
	Header     http.Header // added to every request
}

// Client returns a client for the resource. It fails if there is no endpoint.
func (a Azure) Client() (openai.Client, error) {
	endpoint := strings.TrimSuffix(cmp.Or(a.Endpoint, os.Getenv("AZURE_OPENAI_ENDPOINT")), "/")
	if endpoint == "" {
		return openai.Client{}, errors.New("azure: no address; set Endpoint or AZURE_OPENAI_ENDPOINT")
	}
	u, err := url.Parse(endpoint)
	if err != nil {
		return openai.Client{}, err
	}
	c := openai.Client{Provider: "azure", BaseURL: endpoint, HTTP: a.HTTP, Header: a.Header, Describe: describeAzure}
	header, prefix := "api-key", ""
	version := cmp.Or(a.APIVersion, os.Getenv("OPENAI_API_VERSION"))
	switch {
	case strings.HasSuffix(u.Path, "/v1"):
		version = ""
	case strings.HasSuffix(u.Host, ".models.ai.azure.com"): // a single model on its own endpoint
		version, header, prefix = "", "Authorization", "Bearer "
		c.BaseURL += "/v1"
	case version == "":
		c.BaseURL += "/openai/v1"
	default:
		c.BaseURL += "/openai/deployments"
	}
	c.Authorize = func(ctx context.Context, r *http.Request, body []byte) error {
		if version != "" {
			if err := toDeployment(r, body, version); err != nil {
				return err
			}
		}
		if a.Token != nil {
			token, err := a.Token(ctx)
			if err != nil {
				return err
			}
			r.Header.Set("Authorization", "Bearer "+token)
			return nil
		}
		key, err := httpx.Key(a.Key, azureKey)
		if err != nil {
			return err
		}
		r.Header.Set(header, prefix+key)
		return nil
	}
	return c, nil
}

// azureModel uses the Responses API for the models of OpenAI, unless the
// address is one that does not have it.
func azureModel(c openai.Client, deployment string) llm.Model {
	if strings.HasSuffix(c.BaseURL, "/openai/v1") && byOpenAI(normalize(deployment)) {
		return c.Responses(deployment)
	}
	return c.Chat(deployment)
}

// azureFamilies are the prefixes of deployments that are not taken for a model
// of OpenAI.
var azureFamilies = []string{
	"llama", "meta-", "deepseek", "mistral", "ministral", "magistral", "command", "grok", "kimi", "gpt-oss", "qwen", "glm",
}

func byOpenAI(name string) bool {
	return !slices.ContainsFunc(azureFamilies, func(f string) bool { return strings.HasPrefix(name, f) })
}

func describeAzure(deployment string) (llm.Profile, openai.Quirks) {
	name := normalize(deployment)
	if byOpenAI(name) {
		if !isOpenAI(name) { // a name such as "prod-chat"
			name = "gpt-4o"
		}
		p, q := openai.Describe(name)
		p.InputTypes = []string{"image/", "text/", "audio/"}
		return p, q
	}
	p, q := Describe(deployment)
	if strings.HasPrefix(name, "grok") {
		q.InlineRefs = true
	}
	return p, q
}

// toDeployment changes the address of a request to that of the older API,
// which has the name of the deployment in the path.
func toDeployment(r *http.Request, body []byte, version string) error {
	var b struct {
		Model string `json:"model"`
	}
	if jsonx.Unmarshal(body, &b) != nil || b.Model == "" {
		return llm.Unsupportedf("this request with an APIVersion of Azure")
	}
	const base = "/openai/deployments"
	before, operation, _ := strings.Cut(r.URL.Path, base)
	r.URL.Path = before + base + "/" + b.Model + operation
	q := r.URL.Query()
	q.Set("api-version", version)
	r.URL.RawQuery = q.Encode()
	return nil
}
