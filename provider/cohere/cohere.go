// Package cohere connects to the models served by Cohere.
//
//	model := cohere.New("command-a-plus-05-2026")
//	vectors := cohere.Client{}.Embeddings("embed-v4.0")
//
// The key is taken from CO_API_KEY unless it is set. Importing the package
// makes the provider "cohere" available to llm.Open, embedding.Open and
// transcribe.Open.
//
// The models can answer from documents given with a request, and name the
// places they rely on:
//
//	settings := llm.Settings{Extra: []llm.ProviderOptions{&cohere.Options{
//		Documents: []cohere.Document{{ID: "7", Data: map[string]any{"title": "Badgers", "text": "Badgers dig setts."}}},
//	}}}
package cohere

import (
	"cmp"
	"context"
	"iter"
	"net/http"
	"os"
	"strings"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

const (
	provider    = "cohere"
	keyVariable = "CO_API_KEY"
)

func init() {
	llm.Register(provider, open(Client.Model))
	embedding.Register(provider, open(Client.Embeddings))
	transcribe.Register(provider, open(Client.Transcription))
}

func open[M any](model func(Client, string) M) func(string) (M, error) {
	return func(name string) (m M, err error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			return m, err
		}
		return model(Client{}, name), nil
	}
}

// New returns a model served by Cohere.
func New(model string) llm.Model { return Client{}.Model(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable CO_API_KEY.
	Key string
	// BaseURL defaults to CO_BASE_URL or https://api.cohere.com.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

func (c Client) http() *httpx.Client {
	return &httpx.Client{
		Provider: provider, BaseURL: strings.TrimSuffix(cmp.Or(c.BaseURL, os.Getenv("CO_BASE_URL"), "https://api.cohere.com"), "/"),
		HTTP: c.HTTP, Header: c.Header, Authorize: httpx.Bearer(c.Key, keyVariable), Classify: classify,
	}
}

func classify(e *llm.APIError) {
	if e.Status == http.StatusBadRequest && strings.Contains(e.Message, "too many tokens") {
		e.Kind = llm.ErrContextTooLong
	}
}

// Options are settings only Cohere has. Put them in llm.Settings.Extra.
type Options struct {
	// Documents are what the model shall answer from, and cite.
	Documents []Document
	// Citations is "FAST", "ACCURATE" or "OFF". The default depends on the
	// model.
	Citations string
	// SafetyMode is "CONTEXTUAL", "STRICT" or "OFF". It cannot be combined with
	// tools and documents.
	SafetyMode string
	// Transcript is "clean" to leave filler words and stutters out of a
	// transcription, or "verbatim" to keep them.
	Transcript string
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

// Document is a source to cite.
type Document struct {
	// ID is found in llm.Citation.Document. Cohere makes one up if it is empty.
	ID string `json:"id,omitzero"`
	// Data holds the content, by any names that tell what it is. Those with the
	// names "title" and "url" are found in citations.
	Data map[string]any `json:"data"`
}

// Model returns the chat model with the given name.
func (c Client) Model(name string) llm.Model {
	return &chat{client: c.http(), name: name, profile: describe(name)}
}

func describe(name string) llm.Profile {
	hasPart := func(parts ...string) bool {
		for _, p := range parts {
			if strings.Contains(name, p) {
				return true
			}
		}
		return false
	}
	p := llm.Profile{
		Tools: true, ParallelTool: true, StrictTools: true, JSONSchema: true, JSONObject: true, SystemInHistory: true,
		RequiredToolChoice: !hasPart("command-r-"), // older models know neither value of tool_choice
		Thinking:           hasPart("reasoning", "command-a-plus"),
		InputTypes:         []string{"text/"},
	}
	if hasPart("vision", "command-a-plus") {
		p.InputTypes = []string{"image/", "text/"}
	}
	return p
}

type chat struct {
	client  *httpx.Client
	name    string
	profile llm.Profile
	fetch   safehttp.Fetcher
}

func (m *chat) Info() llm.Info { return llm.Info{Provider: provider, Name: m.name, Profile: m.profile} }

func (m *chat) request(body map[string]any, s llm.Settings) httpx.Request {
	return httpx.Request{Path: "/v2/chat", Body: body, Settings: s, Model: m.name}
}

func (m *chat) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	body, err := m.body(ctx, p, false)
	if err != nil {
		return nil, err
	}
	var out response
	if _, err := m.client.JSON(ctx, m.request(body, p.Settings), &out); err != nil {
		return nil, err
	}
	r := m.reader(func(llm.StreamEvent, error) bool { return true })
	r.whole(&out)
	r.a.Finish()
	return r.a.Response, nil
}

func (m *chat) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		body, err := m.body(ctx, p, true)
		if err != nil {
			yield(nil, err)
			return
		}
		r := m.reader(yield)
		for ev, err := range m.client.Events(ctx, m.request(body, p.Settings)) {
			if err == nil {
				err = r.event(ev.Data)
			}
			if err != nil {
				r.a.Fail(err)
				return
			}
			if r.a.Stopped() {
				return
			}
		}
		if r.a.Response.FinishReason == "" {
			r.a.Fail(m.malformed("the stream ended without a finish reason", nil))
			return
		}
		r.a.Finish()
	}
}

func (m *chat) malformed(message string, body []byte) error {
	return &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrBadResponse, Message: message, Body: body}
}
