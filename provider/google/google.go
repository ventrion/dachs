// Package google connects to Gemini, through the Gemini API or Google Cloud.
//
//	model := google.New("gemini-3.8-flash")                        // Gemini API
//	model := google.Client{Cloud: true}.Model("gemini-3.8-flash")  // Google Cloud
//	vectors := google.Client{}.Embeddings("gemini-embedding-2")
//	images := google.Client{}.Images("gemini-3.1-flash-image")
//
// The Gemini API needs a key in GOOGLE_API_KEY or GEMINI_API_KEY. Google Cloud
// uses the application default credentials of the machine. Importing the
// package makes the providers "google" and "google-cloud" available to llm.Open
// and to the packages embedding and imagegen; "google" is also available to
// package transcribe.
package google

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/gcpauth"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

const (
	apiProvider   = "google"
	cloudProvider = "google-cloud"
	apiURL        = "https://generativelanguage.googleapis.com/v1beta"
)

func init() {
	llm.Register(apiProvider, open(Client{}, Client.Model))
	llm.Register(cloudProvider, open(Client{Cloud: true}, Client.Model))
	embedding.Register(apiProvider, open(Client{}, Client.Embeddings))
	embedding.Register(cloudProvider, open(Client{Cloud: true}, Client.Embeddings))
	imagegen.Register(apiProvider, open(Client{}, Client.Images))
	imagegen.Register(cloudProvider, open(Client{Cloud: true}, Client.Images))
	transcribe.Register(apiProvider, open(Client{}, Client.Transcription))
}

// open returns the function with which a registry makes a model. A missing key
// is reported at once, missing cloud credentials with the first request.
func open[M any](c Client, model func(Client, string) M) func(string) (M, error) {
	return func(name string) (M, error) {
		if !c.Cloud {
			if _, err := httpx.Key("", keyVariables...); err != nil {
				var none M
				return none, err
			}
		}
		return model(c, name), nil
	}
}

var keyVariables = []string{"GOOGLE_API_KEY", "GEMINI_API_KEY"}

// New returns a model served by the Gemini API.
func New(model string) llm.Model { return Client{}.Model(model) }

// Client holds the settings of a connection. The zero value connects to the
// Gemini API with the key in the environment.
type Client struct {
	// Key is an API key. For the Gemini API it defaults to the environment
	// variables GOOGLE_API_KEY and GEMINI_API_KEY. Google Cloud uses a key only
	// if it is set here.
	Key string

	// Cloud connects to Google Cloud (Vertex AI) instead of the Gemini API. It
	// is implied by Project, Location, Credentials and Token.
	Cloud bool
	// Project defaults to GOOGLE_CLOUD_PROJECT, then to the project the
	// credentials belong to.
	Project string
	// Location is a region such as "europe-west4", a multi-region ("us" or
	// "eu") or "global". The default is GOOGLE_CLOUD_LOCATION, then "global",
	// which has all models.
	Location string
	// Credentials is the JSON key of a service account or the credentials of a
	// user. The default are the application default credentials.
	Credentials []byte
	// Token returns an access token for each request, in place of Credentials.
	Token func(context.Context) (string, error)

	// BaseURL replaces the address of the service, up to and including the
	// version of the API.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// service is a connection to one of the two APIs.
type service struct {
	*httpx.Client
	cloud bool
	// project returns the project for resource names, or "" if the key tells.
	project  func(context.Context) (string, error)
	location string
	fetch    safehttp.Fetcher
}

func (c Client) service() *service {
	s := &service{Client: &httpx.Client{HTTP: c.HTTP, Header: c.Header, Classify: classify}}
	s.cloud = c.Cloud || c.Project != "" || c.Location != "" || len(c.Credentials) > 0 || c.Token != nil
	if !s.cloud {
		s.Provider = apiProvider
		s.BaseURL = strings.TrimSuffix(cmp.Or(c.BaseURL, apiURL), "/")
		s.Authorize = withKey(c.Key, keyVariables...)
		return s
	}

	s.Provider = cloudProvider
	s.location = cmp.Or(c.Location, os.Getenv("GOOGLE_CLOUD_LOCATION"), "global")
	host := s.location + "-aiplatform.googleapis.com"
	switch s.location {
	case "global":
		host = "aiplatform.googleapis.com"
	case "us", "eu":
		host = "aiplatform." + s.location + ".rep.googleapis.com"
	}
	s.BaseURL = strings.TrimSuffix(cmp.Or(c.BaseURL, "https://"+host+"/v1beta1"), "/")

	credentials := &gcpauth.Credentials{JSON: c.Credentials, HTTP: c.HTTP}
	s.project = credentials.Project
	switch {
	case c.Token != nil:
		s.project = func(context.Context) (string, error) { return os.Getenv("GOOGLE_CLOUD_PROJECT"), nil }
		s.Authorize = func(ctx context.Context, r *http.Request, _ []byte) error {
			token, err := c.Token(ctx)
			if err != nil {
				return err
			}
			r.Header.Set("Authorization", "Bearer "+token)
			return nil
		}
	case c.Key != "": // it belongs to a project, so none is named
		s.project = nil
		s.Authorize = withKey(c.Key)
	default:
		s.Authorize = credentials.Authorize
	}
	if c.Project != "" {
		s.project = func(context.Context) (string, error) { return c.Project, nil }
	}
	return s
}

func withKey(key string, env ...string) func(context.Context, *http.Request, []byte) error {
	return func(_ context.Context, r *http.Request, _ []byte) error {
		key, err := httpx.Key(key, env...)
		if err != nil {
			return err
		}
		r.Header.Set("X-Goog-Api-Key", key)
		return nil
	}
}

// path returns the path of a method of a model. The model can be a plain name
// or the name of a resource, such as "tunedModels/my-model" or
// "projects/my-project/locations/global/endpoints/123".
func (s *service) path(ctx context.Context, model, method string) (string, error) {
	name := resource(model, s.cloud)
	if s.project != nil && !strings.HasPrefix(name, "projects/") {
		project, err := s.project(ctx)
		if err != nil {
			return "", fmt.Errorf("%s: %w", s.Provider, err)
		}
		if project == "" {
			return "", errors.New("google-cloud: no project: set Client.Project or GOOGLE_CLOUD_PROJECT")
		}
		name = "projects/" + project + "/locations/" + s.location + "/" + name
	}
	return "/" + name + ":" + method, nil
}

func resource(model string, cloud bool) string {
	publisher, name, qualified := strings.Cut(model, "/")
	switch {
	case !cloud && !qualified:
		return "models/" + model
	case !cloud || publisher == "publishers" || publisher == "projects":
		return model
	case !qualified || publisher == "models":
		return "publishers/google/models/" + cmp.Or(name, model)
	}
	return "publishers/" + publisher + "/models/" + name
}

// classify refines the category of an error with what Google says about it.
func classify(e *llm.APIError) {
	var body struct {
		Error struct {
			Details []struct {
				Reason     string `json:"reason"`
				RetryDelay string `json:"retryDelay"`
				Violations []struct {
					QuotaID string `json:"quotaId"`
				} `json:"violations"`
			} `json:"details"`
		} `json:"error"`
	}
	_ = jsonx.Unmarshal(e.Body, &body) // some errors come from a proxy and have no details

	message := strings.ToLower(e.Message)
	switch e.Code {
	case "UNAUTHENTICATED", "PERMISSION_DENIED":
		e.Kind = llm.ErrAuth
	case "NOT_FOUND":
		e.Kind = llm.ErrNotFound
	case "RESOURCE_EXHAUSTED":
		e.Kind = llm.ErrRateLimited
	case "UNAVAILABLE", "INTERNAL":
		e.Kind = llm.ErrOverloaded
	case "DEADLINE_EXCEEDED":
		e.Kind = llm.ErrTimeout
	case "FAILED_PRECONDITION":
		if strings.Contains(message, "billing") {
			e.Kind = llm.ErrQuota
		}
	case "INVALID_ARGUMENT":
		if strings.Contains(message, "input token count") || strings.Contains(message, "number of tokens allowed") {
			e.Kind = llm.ErrContextTooLong
		}
	}
	for _, d := range body.Error.Details {
		if d.Reason == "API_KEY_INVALID" {
			e.Kind = llm.ErrAuth
		}
		if delay, err := time.ParseDuration(d.RetryDelay); err == nil && e.RetryAfter == 0 {
			e.RetryAfter = delay
		}
		for _, v := range d.Violations {
			if strings.Contains(v.QuotaID, "PerDay") { // no use in trying again soon
				e.Kind = llm.ErrQuota
			}
		}
	}
}

// Options are settings only Gemini has. Put them in llm.Settings.Extra.
type Options struct {
	// Safety sets how readily content is blocked, by category of harm.
	Safety []SafetySetting
	// CachedContent is the name of a cache made beforehand, such as
	// "cachedContents/abc". Its instructions and tools apply; those of the
	// request are not sent.
	CachedContent string
	// ThinkingBudget is the number of tokens to think with, for Gemini 2.5. It
	// takes precedence over Settings.Thinking. -1 lets the model decide.
	ThinkingBudget *int
	// Thoughts says whether to return summaries of the thinking. The default
	// is to do so if Settings.Thinking or ThinkingBudget asks for thinking.
	Thoughts *bool
	// MediaResolution is the detail with which images and videos are read,
	// such as "MEDIA_RESOLUTION_LOW". A single file can override it with
	// "mediaResolution" in File.Extra.
	MediaResolution string
	// Logprobs asks Google Cloud for the probabilities of the tokens, and of
	// up to TopLogprobs alternatives for each. They are in
	// Response.Details["logprobs"]. Not available when streaming.
	Logprobs    bool
	TopLogprobs int
	// Labels appear in the bill of Google Cloud.
	Labels map[string]string
	// GenerationConfig is added to the generationConfig of the request, for
	// fields that have no equivalent here, such as "speechConfig".
	GenerationConfig map[string]any
}

// SafetySetting is the threshold at which content of a category is blocked.
type SafetySetting struct {
	Category  string `json:"category"`        // such as "HARM_CATEGORY_HARASSMENT"
	Threshold string `json:"threshold"`       // such as "BLOCK_ONLY_HIGH"
	Method    string `json:"method,omitzero"` // "SEVERITY" or "PROBABILITY"; only on Google Cloud
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

func options(s llm.Settings) Options {
	if o := llm.OptionsOf[*Options](s); o != nil {
		return *o
	}
	return Options{}
}
