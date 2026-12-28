// Package groq connects to the models served by Groq.
//
//	model := groq.New("openai/gpt-oss-120b")
//	speech := groq.Client{}.Transcription("whisper-large-v3-turbo")
//
// The key is taken from GROQ_API_KEY unless it is set. Importing the package
// makes the provider "groq" available to llm.Open and transcribe.Open.
//
// The models of gpt-oss can search the web and run code themselves, with
// native.WebSearch and native.CodeExecution.
package groq

import (
	"cmp"
	"net/http"
	"os"
	"slices"
	"strings"
	"uuid"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/compat"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/transcribe"
)

const (
	provider    = "groq"
	keyVariable = "GROQ_API_KEY"
)

func init() {
	llm.Register(provider, func(name string) (llm.Model, error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			return nil, err
		}
		return New(name), nil
	})
	transcribe.Register(provider, func(name string) (transcribe.Model, error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			return nil, err
		}
		return Client{}.Transcription(name), nil
	})
}

// New returns a model served by Groq.
func New(model string) llm.Model { return Client{}.Model(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable GROQ_API_KEY.
	Key string
	// BaseURL defaults to https://api.groq.com/openai/v1.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Options are settings only Groq has. Put them in llm.Settings.Extra.
type Options struct {
	// ReasoningFormat is "parsed" to get reasoning apart from the answer, "raw"
	// to get it inside, or "hidden". The default depends on the model and on
	// whether thinking was asked for.
	ReasoningFormat string
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

func (c Client) baseURL() string {
	base := os.Getenv("GROQ_BASE_URL")
	if base != "" { // which Groq's own libraries expect without the path
		base = strings.TrimSuffix(strings.TrimSuffix(base, "/"), "/openai/v1") + "/openai/v1"
	}
	return strings.TrimSuffix(cmp.Or(c.BaseURL, base, "https://api.groq.com/openai/v1"), "/")
}

// Model returns the chat model with the given name.
func (c Client) Model(name string) llm.Model {
	return openai.Client{
		Provider: provider, BaseURL: c.baseURL(), HTTP: c.HTTP, Header: c.Header,
		Authorize: httpx.Bearer(c.Key, keyVariable), Describe: describe,
	}.Chat(name)
}

// reasoning lists the models that reason, as documented in December 2026.
var reasoning = []struct {
	prefix  string
	always  bool
	efforts []llm.Effort // nil if there is nothing to choose
}{
	{"openai/gpt-oss", true, []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh}},
	{"meta-models/muse-spark-open", true, []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh}},
	{"minimaxai/minimax-m2.7", true, nil},
	{"qwen/qwen3", false, []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh}},
	{"qwen-qwq", true, nil},
	{"deepseek-r1", true, nil},
}

func hasPrefix(s string, prefixes ...string) bool {
	return slices.ContainsFunc(prefixes, func(p string) bool { return strings.HasPrefix(s, p) })
}

func describe(name string) (llm.Profile, openai.Quirks) {
	name = strings.ToLower(name)
	p, q := compat.Describe(name)
	gptOSS := strings.HasPrefix(name, "openai/gpt-oss")

	p.InputTypes = []string{"image/", "text/"}
	p.JSONSchema = gptOSS || hasPrefix(name, "qwen/qwen3.8-", "qwen/qwen3.6-", "meta-models/muse-spark-open")
	p.SchemaWithTools = false
	p.SystemInHistory = !gptOSS // it reads them out of place
	q.OneSystemMessage = false
	q.NoStrict = !gptOSS && !strings.HasPrefix(name, "qwen/qwen3.8-")
	q.NoRequiredTool = false
	q.MaxTokensField = ""
	q.ReplayThinking = "tags"

	p.Thinking, p.ThinkingAlwaysOn, q.ThinksUnasked = false, false, false
	for _, r := range reasoning {
		if strings.HasPrefix(name, r.prefix) {
			p.Thinking, p.ThinkingAlwaysOn, q.ThinksUnasked = true, r.always, true
			q.Efforts = r.efforts
			q.ThinkingBody = func(e llm.Effort) map[string]any {
				if r.efforts == nil {
					return nil
				}
				return map[string]any{"reasoning_effort": e}
			}
			break
		}
	}
	thinks := p.Thinking
	q.Prepare = func(p *llm.Prompt, body map[string]any) error {
		if body["service_tier"] == "default" {
			body["service_tier"] = "on_demand"
		}
		format := ""
		if o := llm.OptionsOf[*Options](p.Settings); o != nil {
			format = o.ReasoningFormat
		}
		if e := p.Settings.Thinking; format == "" && thinks {
			switch {
			case e == llm.EffortNone && gptOSS: // cannot be turned off
				format = "hidden"
			case e != llm.EffortNone && e != llm.EffortDefault:
				format = "parsed"
			}
		}
		if format != "" {
			body["reasoning_format"] = format
		}
		return nil
	}
	if gptOSS {
		p.NativeTools, q.NativeTools = []string{native.KindWebSearch, native.KindCodeExecution}, nativeTools
	}
	q.Inspect = inspect
	q.Recover = recoverCall
	q.Classify = func(e *llm.APIError) {
		if e.Status == 498 { // no capacity left for this service tier
			e.Kind = llm.ErrOverloaded
		}
	}
	return p, q
}

func nativeTools(p *llm.Prompt, body map[string]any) error {
	tools, _ := body["tools"].([]any)
	for _, t := range p.NativeTools {
		switch t := t.(type) {
		case *native.WebSearch:
			if len(t.AllowedDomains) > 0 || len(t.BlockedDomains) > 0 {
				return llm.Unsupportedf("limiting a web search to domains at Groq")
			}
			if p.Output != nil {
				return llm.Unsupportedf("web search with JSON output at Groq; use llm.OutputTool")
			}
			tools = append(tools, map[string]any{"type": "browser_search"})
		case *native.CodeExecution:
			if len(t.Files) > 0 || t.Container != "" {
				return llm.Unsupportedf("code execution with files or a given container at Groq")
			}
			tools = append(tools, map[string]any{"type": "code_interpreter"})
		}
	}
	body["tools"] = tools
	return nil
}

// inspect finds what Groq has added to the protocol: the usage of older
// streams and the calls of its own tools.
func inspect(a *llm.Assembler, chunk, message map[string]any) {
	if x, ok := chunk["x_groq"].(map[string]any); ok && chunk["usage"] == nil && x["usage"] != nil {
		chunk["usage"] = x["usage"]
	}
	executed, _ := message["executed_tools"].([]any)
	if len(executed) == 0 {
		return
	}
	if text, _ := message["reasoning"].(string); text != "" { // which came before the calls
		a.Update("thinking", func() llm.ResponsePart {
			return &llm.ThinkingPart{Origin: llm.Origin{ID: "reasoning", Provider: provider}}
		}, func(llm.ResponsePart) {})
		a.Thinking("thinking", text)
		delete(message, "reasoning")
	}
	for _, t := range executed {
		if t, ok := t.(map[string]any); ok {
			addExecuted(a, t)
		}
	}
}

// addExecuted adds a call of a tool Groq runs. In a stream it is sent when it
// starts, and again with the result.
func addExecuted(a *llm.Assembler, t map[string]any) {
	key := "executed " + string(jsonx.MustMarshal(t["index"]))
	name, _ := t["name"].(string)
	kind, _ := t["type"].(string)
	tool := native.KindWebSearch
	if strings.Contains(name, "python") || strings.Contains(kind, "code") || strings.Contains(kind, "python") {
		tool = native.KindCodeExecution
	}
	id := ""
	find := func(p llm.ResponsePart) { id = p.(*llm.NativeCallPart).CallID }
	if a.Update(key, nil, find); id == "" {
		id = "call_" + uuid.NewV7().String()
		args, _ := t["arguments"].(string)
		var object map[string]any
		if jsonx.Unmarshal([]byte(args), &object) != nil {
			args = string(jsonx.MustMarshal(map[string]any{"code": args}))
		}
		a.Part(key, &llm.NativeCallPart{Tool: tool, CallID: id, Args: args, Origin: llm.Origin{Provider: provider}})
	}
	result := map[string]any{}
	if s, _ := t["output"].(string); s != "" {
		result["output"] = s
	}
	if l, _ := t["code_results"].([]any); len(l) > 0 {
		result["code_results"] = l
	}
	if s, _ := t["search_results"].(map[string]any); s != nil {
		if l, _ := s["results"].([]any); len(l) > 0 {
			result["search_results"] = s
		}
	}
	if len(result) > 0 {
		a.Part(key+" result", &llm.NativeResultPart{Tool: tool, CallID: id, Result: result, Origin: llm.Origin{Provider: provider}})
	}
}

// recoverCall turns the error for a malformed tool call into that call, or
// into text if the model did not call a tool. The tool's own validation then
// tells the model what is wrong, which works better than starting again.
func recoverCall(a *llm.Assembler, e *llm.APIError) bool {
	if e.Code != "tool_use_failed" {
		return false
	}
	type failure struct {
		Generation string `json:"failed_generation"`
	}
	var body struct {
		failure
		Error failure `json:"error"`
	}
	_ = jsonx.Unmarshal(e.Body, &body)
	written := cmp.Or(body.Error.Generation, body.Generation)
	if written == "" {
		return false
	}
	var call struct {
		Name      string `json:"name"`
		Arguments any    `json:"arguments"`
	}
	if jsonx.Unmarshal([]byte(written), &call) == nil && call.Name != "" {
		args, ok := call.Arguments.(string)
		if !ok {
			args = string(jsonx.MustMarshal(call.Arguments))
		}
		a.ToolCall("failed", call.Name, "call_"+uuid.NewV7().String(), args)
	} else {
		a.Text("failed", written)
	}
	a.Response.FinishReason = llm.FinishError
	return true
}
