// Package mistral connects to the models served by Mistral AI.
//
//	model := mistral.New("mistral-large-latest")
//	vectors := mistral.Client{}.Embeddings("mistral-embed")
//	speech := mistral.Client{}.Transcription("voxtral-mini-latest")
//
// The key is taken from MISTRAL_API_KEY unless it is set. Importing the
// package makes the provider "mistral" available to llm.Open, embedding.Open
// and transcribe.Open.
package mistral

import (
	"cmp"
	"net/http"
	"slices"
	"strings"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/transcribe"
)

const (
	provider    = "mistral"
	keyVariable = "MISTRAL_API_KEY"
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

// New returns a model served by Mistral.
func New(model string) llm.Model { return Client{}.Model(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable MISTRAL_API_KEY.
	Key string
	// BaseURL defaults to https://api.mistral.ai/v1.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Options are settings only Mistral has. Put them in llm.Settings.Extra.
type Options struct {
	// CacheKey is the same for requests that begin alike, which makes it more
	// likely that the beginning is found in the cache.
	CacheKey string
	// SafePrompt puts Mistral's own safety instructions before the prompt.
	SafePrompt bool
	// Guardrails moderate the conversation, for example with
	// {"moderation_llm_v2": {…}}.
	Guardrails []map[string]any
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

func (c Client) openai() openai.Client {
	return openai.Client{
		Provider: provider, BaseURL: cmp.Or(c.BaseURL, "https://api.mistral.ai/v1"), HTTP: c.HTTP, Header: c.Header,
		Authorize: httpx.Bearer(c.Key, keyVariable), Describe: describe,
	}
}

// Model returns the chat model with the given name.
func (c Client) Model(name string) llm.Model { return c.openai().Chat(name) }

// reasoning lists the models that reason, as documented in December 2026.
var reasoning = []struct {
	names   []string
	always  bool
	efforts []llm.Effort // nil if there is nothing to choose
}{
	{[]string{
		"mistral-small-latest", "mistral-small-2603", "mistral-medium", "mistral-medium-latest", "mistral-medium-3", "mistral-medium-3-5",
		"mistral-medium-3.5", "mistral-medium-2604", "magistral-medium-latest", "magistral-small-latest",
	}, false, []llm.Effort{llm.EffortHigh}},
	{[]string{"mistral-large-latest", "mistral-large-4", "mistral-large-4-0"}, true, []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh}},
	{[]string{"zai-glm-latest", "zai-glm-5", "zai-glm-5-3", "zai-glm-5-3-flash", "glm-5-latest"}, true, []llm.Effort{llm.EffortLow, llm.EffortHigh, llm.EffortMax}},
	{[]string{"deepseek-v4-1-flash-1017"}, false, []llm.Effort{llm.EffortLow, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax}},
}

// textOnly lists prefixes of models that take neither images nor documents.
var textOnly = []string{"codestral", "mistral-code", "voxtral-small", "zai-glm", "glm-", "deepseek"}

func describe(name string) (llm.Profile, openai.Quirks) {
	hasPrefix := func(p string) bool { return strings.HasPrefix(name, p) }
	p, q := openai.Compatible()
	p.SystemInHistory = true
	p.ThinkingTags = [2]string{}
	p.InputTypes = []string{"image/", "application/pdf", "text/", "audio/"}
	if slices.ContainsFunc(textOnly, hasPrefix) {
		p.InputTypes = []string{"text/"}
	}
	p.Thinking = strings.HasPrefix(name, "magistral") // those with a date cannot be adjusted
	p.ThinkingAlwaysOn = p.Thinking
	q.ThinkingBody = func(llm.Effort) map[string]any { return nil }
	for _, r := range reasoning {
		if slices.Contains(r.names, name) {
			p.Thinking, p.ThinkingAlwaysOn, q.Efforts = true, r.always, r.efforts
			q.ThinkingBody = func(e llm.Effort) map[string]any { return map[string]any{"reasoning_effort": e} }
		}
	}
	q.ThinksUnasked = p.ThinkingAlwaysOn

	q.OneSystemMessage, q.NoStrict = false, false
	q.NoStreamOptions, q.TopK = true, true
	q.InlineRefs = strings.Contains(name, "glm-") // it writes arguments as text that are defined by reference
	q.CallIDLength = 9
	q.Unsupported = []string{"logit_bias", "prompt_cache_retention"}
	q.File, q.Prepare, q.Inspect, q.Replay, q.Classify = file, prepare, inspect, replayContent, classify
	return p, q
}

// file returns the parts that Mistral has in a form of its own.
func file(f *llm.File) (map[string]any, error) {
	switch {
	case f.ID != "":
		return map[string]any{"type": "file", "file_id": f.ID}, nil
	case f.IsAudio():
		audio := f.URL
		if len(f.Data) > 0 {
			audio = f.Base64()
		}
		return map[string]any{"type": "input_audio", "input_audio": audio}, nil
	case f.IsImage(), f.IsVideo(), f.IsText():
		return nil, nil
	}
	document := map[string]any{"type": "document_url", "document_url": f.URL}
	if len(f.Data) > 0 {
		document["document_url"] = f.DataURL()
	}
	if f.Name != "" {
		document["document_name"] = f.Name
	}
	return document, nil
}

func prepare(p *llm.Prompt, body map[string]any) error {
	if seed, ok := body["seed"]; ok {
		body["random_seed"] = seed
		delete(body, "seed")
	}
	if body["service_tier"] == "default" {
		body["service_tier"] = "standard_only"
	}
	if body["tool_choice"] == "none" { // which garbles the answer if there are tools
		delete(body, "tools")
		delete(body, "tool_choice")
		delete(body, "parallel_tool_calls")
	}
	// Tools are strict on request only. The schema may stay as it is.
	tools, _ := body["tools"].([]any)
	for _, t := range tools {
		f := t.(map[string]any)["function"].(map[string]any)
		if slices.ContainsFunc(p.Tools, func(t llm.ToolSpec) bool { return t.Name == f["name"] && t.Strict != nil && *t.Strict }) {
			f["strict"] = true
		}
	}
	if o := llm.OptionsOf[*Options](p.Settings); o != nil {
		if o.CacheKey != "" {
			body["prompt_cache_key"] = o.CacheKey
		}
		if o.SafePrompt {
			body["safe_prompt"] = true
		}
		if len(o.Guardrails) > 0 {
			body["guardrails"] = o.Guardrails
		}
	}
	return nil
}

// inspect keeps the signatures of reasoning. Package openai reads the rest.
func inspect(a *llm.Assembler, _, message map[string]any) {
	parts, _ := message["content"].([]any)
	for _, part := range parts {
		part, _ := part.(map[string]any)
		signature, _ := part["signature"].(string)
		if part["type"] != "thinking" || signature == "" {
			continue
		}
		a.Update("thinking", func() llm.ResponsePart { return &llm.ThinkingPart{} }, func(p llm.ResponsePart) {
			t := p.(*llm.ThinkingPart)
			t.Signature, t.Origin.Provider = signature, provider
		})
	}
}

// replayContent puts text and reasoning into a list. Reasoning by models of
// others is welcome, too.
func replayContent(r *llm.Response, message map[string]any) {
	var content, thoughts []any
	var signature string
	for _, p := range r.Parts {
		if t, ok := p.(*llm.ThinkingPart); ok && t.Text != "" {
			thoughts = append(thoughts, map[string]any{"type": "text", "text": t.Text})
			if t.Origin.IsFrom(provider) {
				signature = cmp.Or(t.Signature, signature)
			}
		}
	}
	if len(thoughts) > 0 {
		thinking := map[string]any{"type": "thinking", "thinking": thoughts}
		if signature != "" {
			thinking["signature"] = signature
		}
		content = append(content, thinking)
	}
	if text, ok := message["content"]; ok {
		content = append(content, map[string]any{"type": "text", "text": text})
	}
	if len(content) > 0 {
		message["content"] = content
	}
}

func classify(e *llm.APIError) {
	var body struct {
		Type string `json:"type"`
	}
	_ = jsonx.Unmarshal(e.Body, &body)
	switch body.Type {
	case "invalid_model":
		e.Kind = llm.ErrNotFound
	case "invalid_request_prompt_too_long":
		e.Kind = llm.ErrContextTooLong
	}
}
