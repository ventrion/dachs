// Package bedrock connects to the models on Amazon Bedrock through the
// Converse API.
//
//	model := bedrock.New("us.anthropic.claude-opus-5-5")
//	model := bedrock.Client{Region: "eu-central-1", Profile: "work"}.Model("eu.amazon.nova-lite-v1:0")
//	embedder := bedrock.Client{}.Embeddings("amazon.titan-embed-text-v2:0")
//
// A model is named by its ID, by the ID of an inference profile, or by the ARN
// of either. Credentials and the region are looked up like the AWS SDKs do it:
// in the environment, the shared configuration files, and the services that
// provide them to containers and instances. Importing the package makes the
// provider "bedrock" available to llm.Open and embedding.Open.
//
// # Other endpoints
//
// Bedrock also serves some models through the protocols of OpenAI and
// Anthropic. Use the packages for those, and let [Client.Authorizer] take care
// of authentication:
//
//	model := openai.Client{
//		Provider:  "bedrock-mantle",
//		BaseURL:   "https://bedrock-mantle.us-east-1.api.aws/openai/v1",
//		Authorize: bedrock.Client{}.Authorizer(),
//	}.Responses("openai.gpt-6-astra")
//
// Package anthropic works the same way with the path /anthropic. The host
// bedrock-runtime.us-east-1.amazonaws.com has both paths too, for other models.
package bedrock

import (
	"cmp"
	"context"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strings"
	"time"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/awsauth"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

const (
	provider = "bedrock"
	keyEnv   = "AWS_BEARER_TOKEN_BEDROCK"
)

func init() {
	llm.Register(provider, func(name string) (llm.Model, error) {
		if _, err := (Client{}).connect(); err != nil {
			return nil, err
		}
		return New(name), nil
	})
	embedding.Register(provider, func(name string) (embedding.Model, error) {
		if _, err := (Client{}).connect(); err != nil {
			return nil, err
		}
		return Client{}.Embeddings(name), nil
	})
}

// New returns a model in the region and with the credentials that the
// environment provides.
func New(model string) llm.Model { return Client{}.Model(model) }

// Client holds the settings of a connection. The zero value takes everything
// from the environment.
//
// Every model keeps the credentials it has found until they expire, so create
// a model once and share it.
type Client struct {
	// Key is a Bedrock API key. The default is AWS_BEARER_TOKEN_BEDROCK, unless
	// AccessKeyID or Profile is set.
	Key string
	// AccessKeyID, SecretAccessKey and SessionToken are credentials to use as
	// they are.
	AccessKeyID, SecretAccessKey, SessionToken string
	// Profile is the profile of the shared AWS configuration that has the
	// credentials and the region.
	Profile string
	// Region defaults to AWS_REGION, AWS_DEFAULT_REGION or that of the profile.
	Region string
	// BaseURL defaults to the endpoint of bedrock-runtime in the region.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

func (c Client) chain() *awsauth.Chain {
	return &awsauth.Chain{
		Static:  awsauth.Credentials{AccessKeyID: c.AccessKeyID, SecretAccessKey: c.SecretAccessKey, SessionToken: c.SessionToken},
		Profile: c.Profile, HTTP: c.HTTP,
	}
}

// connect fails if the region is not known. Credentials are searched only when
// they are needed, because that can take requests.
func (c Client) connect() (*httpx.Client, error) {
	x := &httpx.Client{Provider: provider, BaseURL: strings.TrimSuffix(c.BaseURL, "/"), HTTP: c.HTTP, Header: c.Header, Authorize: c.Authorizer(), Classify: classify}
	if x.BaseURL == "" {
		region := c.Region
		if region == "" {
			var err error
			if region, err = c.chain().Region(); err != nil {
				return x, fmt.Errorf("%s: %w", provider, err)
			}
		}
		x.BaseURL = awsauth.Endpoint("bedrock-runtime", region)
	}
	return x, nil
}

// host matches Amazon's names of the endpoints that take Bedrock's credentials.
var host = regexp.MustCompile(`(?:^|\.)(bedrock-runtime|bedrock-mantle)(?:-fips)?\.([a-z0-9-]+)\.`)

// Authorizer returns a function that authorizes requests to Bedrock, for
// clients of its other endpoints: with the API key if there is one, or else by
// signing them. The region and the service a signature is for are taken from
// the host of the request, or from the client if the host does not tell.
//
// Anthropic's protocol has a header of its own for API keys. To use one with
// that, set anthropic.Client.Key instead.
func (c Client) Authorizer() func(ctx context.Context, r *http.Request, body []byte) error {
	if c.Key != "" || c.AccessKeyID == "" && c.Profile == "" && os.Getenv(keyEnv) != "" {
		return httpx.Bearer(c.Key, keyEnv)
	}
	chain := c.chain()
	return func(ctx context.Context, r *http.Request, body []byte) error {
		service, region := "bedrock", c.Region
		if m := host.FindStringSubmatch(r.URL.Host); m != nil {
			region = m[2]
			if m[1] == "bedrock-mantle" {
				service = m[1]
			}
		}
		var err error
		if region == "" {
			if region, err = chain.Region(); err != nil {
				return err
			}
		}
		creds, err := chain.Credentials(ctx)
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		if err != nil {
			return fmt.Errorf("%w: %w", llm.ErrAuth, err)
		}
		awsauth.Sign(r, body, creds, region, service, time.Now())
		return nil
	}
}

// Options are settings only Bedrock has. Put them in llm.Settings.Extra.
type Options struct {
	// InferenceProfile is sent instead of the name of the model. The ARN of an
	// application inference profile does not tell which model it stands for, so
	// name that as the model and set the ARN here.
	InferenceProfile string
	Guardrail        *Guardrail
	// Latency is "standard" or "optimized".
	Latency string
	// Metadata is added to the log of invocations.
	Metadata map[string]string
	// Citations has Claude cite the PDF and text files in the conversation.
	Citations bool
	// ThinkingSummary says how thinking is shown: "summarized" or "omitted" by
	// Claude, whose default is the former if Settings.Thinking is set, or "auto",
	// "concise" or "detailed" by GPT models, which otherwise show none.
	ThinkingSummary string
	// ModelFields are passed on to the model as additionalModelRequestFields.
	// They replace what Settings yield for the same fields.
	ModelFields map[string]any
	// ResponseFields are JSON pointers to fields of the model's own response,
	// such as "/stop_sequence". They are in
	// Response.Details["additional_model_response_fields"].
	ResponseFields []string
}

// Guardrail selects a guardrail to check the conversation with. A response it
// has blocked ends with llm.FinishContentFilter.
type Guardrail struct {
	ID      string // or its ARN
	Version string // a number, or DRAFT
	// Trace is "enabled", "enabled_full" or "disabled". The trace is in
	// Response.Details["trace"].
	Trace string
	// Async streams text before it has been checked, instead of afterwards.
	Async bool
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

func options(s llm.Settings) Options {
	if o := llm.OptionsOf[*Options](s); o != nil {
		return *o
	}
	return Options{}
}

// path returns the path of an operation. Unlike in other URLs, the colons and
// slashes in a model ID have to be escaped.
func path(model, operation string) string {
	return "/model/" + strings.ReplaceAll(url.PathEscape(model), ":", "%3A") + "/" + operation
}

// kinds are the errors of Bedrock by their names in lower case, without the
// ending "exception".
var kinds = map[string]error{
	"accessdenied":         llm.ErrAuth,
	"internalserver":       llm.ErrOverloaded,
	"modelerror":           llm.ErrOverloaded,
	"modelnotready":        llm.ErrOverloaded,
	"modelstreamerror":     llm.ErrOverloaded,
	"modeltimeout":         llm.ErrTimeout,
	"resourcenotfound":     llm.ErrNotFound,
	"servicequotaexceeded": llm.ErrQuota,
	"serviceunavailable":   llm.ErrOverloaded,
	"throttling":           llm.ErrRateLimited,
	"validation":           llm.ErrInvalidRequest,
}

// classify refines an error that came with an HTTP status or in a stream.
func classify(e *llm.APIError) {
	var body struct {
		Message  string `json:"Message"` // gateways in front of the service write it like this
		Original int    `json:"originalStatusCode"`
	}
	_ = jsonx.Unmarshal(e.Body, &body)
	e.Message = cmp.Or(e.Message, body.Message)

	message := strings.ToLower(e.Message)
	switch {
	case e.Kind == llm.ErrContextTooLong:
		return
	case strings.Contains(message, "input tokens exceeded"):
		e.Kind = llm.ErrContextTooLong
		return
	case strings.Contains(message, "model identifier is invalid"):
		e.Kind = llm.ErrNotFound
		return
	}
	if kind := kinds[strings.TrimSuffix(strings.ToLower(e.Code), "exception")]; kind != nil {
		e.Kind = kind
	} else if e.Status == http.StatusFailedDependency { // the model failed
		e.Kind = llm.ErrOverloaded
	}
	if original := llm.KindOfStatus(body.Original); original != nil {
		e.Kind = original
	}
}
