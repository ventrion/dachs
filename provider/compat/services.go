package compat

import (
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/openai"
)

// service is what is known about a service.
type service struct {
	url     string   // {NAME} stands for the value of an environment variable
	urlEnv  string   // environment variable that replaces url
	version string   // what an address in urlEnv must end with
	keys    []string // environment variables that may hold the key
	keyless bool     // may work without a key
	topK    bool     // knows the setting top_k
	adapt   func(m *model)
}

// model is a model of a service. It starts with what Describe knows, and the
// service adapts it.
type model struct {
	id   string // as given
	name string // normalized
	url  string // of the service
	llm.Profile
	openai.Quirks
}

var services = map[string]service{
	"alibaba": {
		url: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", urlEnv: "ALIBABA_BASE_URL",
		keys: []string{"ALIBABA_API_KEY", "DASHSCOPE_API_KEY"}, adapt: alibaba,
	},
	"cerebras": {url: "https://api.cerebras.ai/v1", keys: []string{"CEREBRAS_API_KEY"}, adapt: cerebras},
	"cloudflare": {
		url:  "https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1",
		keys: []string{"CLOUDFLARE_API_TOKEN"}, adapt: cloudflare,
	},
	"crusoe":    {url: "https://api.inference.crusoecloud.com/v1", keys: []string{"CRUSOE_API_KEY"}, adapt: strictSchemas},
	"deepseek":  {url: "https://api.deepseek.com", keys: []string{"DEEPSEEK_API_KEY"}, adapt: deepseek},
	"fireworks": {url: "https://api.fireworks.ai/inference/v1", keys: []string{"FIREWORKS_API_KEY"}, topK: true, adapt: strictSchemas},
	"heroku": {
		url: "https://us.inference.heroku.com/v1", urlEnv: "HEROKU_INFERENCE_URL", version: "/v1", // which Heroku sets without it
		keys: []string{"HEROKU_INFERENCE_KEY"},
	},
	"huggingface": {
		url: "https://router.huggingface.co/v1", keys: []string{"HF_TOKEN"}, adapt: huggingface,
	},
	"litellm":  {urlEnv: "LITELLM_BASE_URL", keys: []string{"LITELLM_API_KEY"}, keyless: true},
	"llamacpp": {url: "http://127.0.0.1:9931/v1", urlEnv: "LLAMACPP_BASE_URL", keys: []string{"LLAMA_API_KEY"}, keyless: true, topK: true},
	"lmstudio": {url: "http://localhost:1234/v1", urlEnv: "LMSTUDIO_BASE_URL", keys: []string{"LMSTUDIO_API_KEY"}, keyless: true, topK: true},
	"meta":     {url: "https://api.meta.ai/v1", keys: []string{"META_API_KEY"}, adapt: meta},
	"minimax":  {url: "https://api.minimax.io/v1", urlEnv: "MINIMAX_BASE_URL", keys: []string{"MINIMAX_API_KEY"}, adapt: minimax},
	"moonshotai": {
		url: "https://api.moonshot.ai/v1", urlEnv: "MOONSHOTAI_BASE_URL", keys: []string{"MOONSHOTAI_API_KEY"}, adapt: moonshot,
	},
	"nebius": {url: "https://api.studio.nebius.com/v1", keys: []string{"NEBIUS_API_KEY"}},
	"ollama": {
		url: "http://localhost:11434/v1", urlEnv: "OLLAMA_BASE_URL", keys: []string{"OLLAMA_API_KEY"}, keyless: true, adapt: ollama,
	},
	"otari":     {url: "https://api.otari.ai/api/v1", urlEnv: "OTARI_BASE_URL", keys: []string{"OTARI_API_KEY"}},
	"ovhcloud":  {url: "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1", keys: []string{"OVHCLOUD_API_KEY"}},
	"sambanova": {url: "https://api.sambanova.ai/v1", urlEnv: "SAMBANOVA_BASE_URL", keys: []string{"SAMBANOVA_API_KEY"}},
	"snowflake": {
		url:  "https://{SNOWFLAKE_ACCOUNT}.snowflakecomputing.com/api/v2/cortex/v1",
		keys: []string{"SNOWFLAKE_TOKEN"}, adapt: snowflake,
	},
	"stav":     {url: "https://api.stav.ai/v1", urlEnv: "STAV_BASE_URL", keys: []string{"STAV_API_KEY"}},
	"together": {url: "https://api.together.xyz/v1", keys: []string{"TOGETHER_API_KEY"}, topK: true, adapt: together},
	"vercel": {
		url: "https://ai-gateway.vercel.sh/v1", keys: []string{"VERCEL_AI_GATEWAY_API_KEY", "VERCEL_OIDC_TOKEN"}, adapt: vercel,
	},
	"vllm": {urlEnv: "VLLM_BASE_URL", keys: []string{"VLLM_API_KEY"}, keyless: true, topK: true, adapt: vllm},
	"zai":  {url: "https://api.z.ai/api/paas/v4", urlEnv: "ZAI_BASE_URL", keys: []string{"ZAI_API_KEY"}, adapt: zai},
}

// rule says how models whose name begins with prefix think at a service.
type rule struct {
	prefix   string
	thinking thinking
	efforts  []llm.Effort
}

// thinks applies the first rule that fits.
func (m *model) thinks(rules ...rule) {
	for _, r := range rules {
		if strings.HasPrefix(m.name, r.prefix) {
			think(&m.Profile, &m.Quirks, r.thinking, r.efforts)
			return
		}
	}
}

func (m *model) is(prefixes ...string) bool {
	return slices.ContainsFunc(prefixes, func(p string) bool { return strings.HasPrefix(m.name, p) })
}

// strictSchemas is for services that constrain the output of any model.
func strictSchemas(m *model) { m.NoStrict = false }

func alibaba(m *model) {
	m.MaxTokensField = "" // max_tokens is about to be removed
	m.AudioURI = strings.Contains(m.name, "omni")
	m.NoRequiredTool = m.NoRequiredTool || m.is("qwen")
	m.ForcedToolStopsThinking = true
	m.thinks(
		rule{"glm-5.4", always, noEfforts}, rule{"glm-5.3", always, noEfforts}, rule{"kimi-k2.7-code", always, noEfforts},
		rule{"minimax-m2.5", always, noEfforts}, rule{"deepseek-r1", always, noEfforts}, rule{"qwq", always, noEfforts},
		rule{"qwen3.8-2.4t", always, noEfforts}, rule{"qwen3.7-max-preview", always, noEfforts}, rule{"qwen3.7-max-2026-05-17", always, noEfforts},
		rule{"qwen4", unasked, nil}, rule{"qwen3.8", unasked, nil}, rule{"qwen3.7", unasked, nil}, rule{"qwen3.6", unasked, nil},
		rule{"qwen3.5", unasked, nil}, rule{"deepseek-v4", unasked, nil}, rule{"glm-5", unasked, nil}, rule{"kimi-k3", unasked, nil},
		rule{"qwen-plus", onDemand, nil}, rule{"qwen-flash", onDemand, nil}, rule{"kimi-k2", onDemand, nil},
		rule{"", never, noEfforts},
	)
	if m.Thinking && !m.ThinkingAlwaysOn {
		// The efforts differ from model to model, but all have this switch.
		m.ThinkingBody = func(e llm.Effort) map[string]any { return map[string]any{"enable_thinking": e != llm.EffortNone} }
	}
}

func cerebras(m *model) {
	m.NoStrict, m.StrictTools = false, true
	m.Unsupported = append(m.Unsupported, "logit_bias") // accepted, but without effect
	m.thinks(
		rule{"gpt-oss", always, nil}, rule{"kimi-k3", always, lowHighMax}, rule{"glm-5.3", always, lowHighMax},
		rule{"glm", unasked, nil}, rule{"qwen3.8", unasked, nil},
		rule{"", never, noEfforts},
	)
	if m.Thinking && !m.ThinkingAlwaysOn { // can only be told not to
		m.ThinkingBody = func(e llm.Effort) map[string]any {
			if e == llm.EffortNone {
				return reasoningEffort(e)
			}
			return nil
		}
	}
	if m.is("glm") {
		m.ReplayThinking = "tags"
		m.Prepare = func(_ *llm.Prompt, body map[string]any) error {
			body["clear_thinking"] = false // or reasoning of earlier turns is removed
			return nil
		}
	}
}

func cloudflare(m *model) {
	m.JSONObject = false
	// Workers AI does not say what its models can do. This one was tested.
	if m.id != "@cf/meta/llama-4-scout-17b-16e-instruct" {
		m.Tools, m.JSONSchema = false, false
		m.InputTypes = []string{"text/"}
		return
	}
	m.InputTypes = []string{"image/", "text/"}
}

func huggingface(m *model) {
	m.InputTypes = []string{"image/", "text/"}
	vendor, _, _ := strings.Cut(strings.ToLower(m.id), "/")
	if slices.Contains([]string{"deepseek-ai", "google", "qwen", "meta-llama", "mistralai", "moonshotai"}, vendor) {
		m.SystemInHistory, m.OneSystemMessage = true, false
	}
}

func meta(m *model) {
	m.NoRequiredTool = true
	m.Prepare = func(_ *llm.Prompt, body map[string]any) error {
		if body["tool_choice"] == "none" { // only auto is accepted
			delete(body, "tool_choice")
			delete(body, "tools")
		}
		return nil
	}
	if m.is("muse-") {
		m.NoStrict, m.StrictTools = false, true
		m.ContextWindow = 1_048_576
		m.Profile.NativeTools, m.Quirks.NativeTools = []string{native.KindWebSearch}, openai.WebSearch
		think(&m.Profile, &m.Quirks, always, []llm.Effort{
			llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax,
		})
	}
}

func minimax(m *model) {
	m.JSONSchema = false
	m.InputTypes = []string{"image/", "text/"}
	m.Unsupported = append(m.Unsupported, "presence_penalty", "frequency_penalty", "logit_bias")
	if !m.is("minimax-m4") {
		m.JSONObject, m.NoRequiredTool = false, true
		m.Unsupported = append(m.Unsupported, "parallel_tool_calls")
	}
	m.thinks(
		rule{"minimax-m4", always, []llm.Effort{llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax}},
		rule{"minimax-m3.1", always, noEfforts},
	)
	if m.is("minimax-m3") && !m.ThinkingAlwaysOn {
		m.ThinkingBody = thinkingType("adaptive")
	}
}

// thinkingType returns a function that sets thinking to on or to disabled.
func thinkingType(on string) func(llm.Effort) map[string]any {
	return func(e llm.Effort) map[string]any {
		if e == llm.EffortNone {
			return map[string]any{"thinking": map[string]any{"type": "disabled"}}
		}
		return map[string]any{"thinking": map[string]any{"type": on}}
	}
}

func moonshot(m *model) {
	m.JSONSchema = false
	m.NoRequiredTool = true
	m.thinks(
		rule{"kimi-k3", always, lowHighMax},
		rule{"kimi-k2.5", unasked, nil}, rule{"kimi-k2.6", unasked, nil},
		rule{"kimi-k2.7", always, noEfforts}, rule{"kimi-k2-thinking", always, noEfforts}, rule{"kimi-thinking", always, noEfforts},
	)
	switch {
	case m.is("kimi-k3"):
		m.NoSampling = true // both are fixed, and other values an error
	case m.is("kimi-k2.5", "kimi-k2.6"):
		m.ThinkingBody = thinkingType("enabled")
	}
}

func ollama(m *model) {
	m.ThinkingField = "reasoning"
	if strings.Contains(m.url, "://ollama.com") || strings.HasSuffix(m.id, "cloud") {
		m.JSONSchema = false // accepted, but without effect
	}
}

func snowflake(m *model) {
	switch {
	case m.is("claude"):
		m.JSONObject = false
		m.ReasoningDetails = true
		m.ThinkingBody = func(e llm.Effort) map[string]any {
			if e == llm.EffortNone {
				return nil // the default
			}
			return map[string]any{"reasoning": map[string]any{"effort": e}}
		}
		m.Prepare = func(_ *llm.Prompt, body map[string]any) error {
			if body["reasoning"] != nil && body["temperature"] == nil {
				body["temperature"] = 1 // the only value allowed, but not the default
			}
			return nil
		}
	case isOpenAI(m.name):
		m.StrictTools = false
	default: // tools are refused, and response_format is ignored
		m.Tools, m.JSONSchema, m.JSONObject = false, false, false
	}
}

func together(m *model) {
	// DeepSeek's models think unless told otherwise, and then refuse it.
	m.NoRequiredTool = m.NoRequiredTool || m.is("deepseek-v4")
}

func vercel(m *model) {
	m.thinks(
		rule{"hy3", unasked, []llm.Effort{llm.EffortLow, llm.EffortHigh}}, rule{"hy4", unasked, []llm.Effort{llm.EffortHigh}},
		rule{"mimo-v2.6", onDemand, []llm.Effort{llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh}},
		rule{"inkling", unasked, []llm.Effort{
			llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax,
		}},
	)
}

func vllm(m *model) {
	m.NoStrict, m.StrictTools = false, true
	m.NoRequiredTool = m.is("gpt-oss") // the choice is ignored
	// Templates of these models have a switch that vLLM sets by the effort. The
	// models of Qwen3.8 take other efforts, and Coder and Instruct do not think.
	switch {
	case m.is("qwen3-coder", "qwen3.8") || strings.Contains(m.name, "-instruct"):
	case m.is("qwen3") && strings.Contains(m.name, "-thinking"):
		think(&m.Profile, &m.Quirks, always, nil)
	case m.is("qwen3"):
		think(&m.Profile, &m.Quirks, onDemand, nil)
	}
	m.Prepare = func(p *llm.Prompt, body map[string]any) error {
		if p.Output == nil || p.Output.Mode != llm.OutputNative {
			return nil
		}
		// Constrained decoding only hides wrong tokens, so without this the
		// model would not know what it is expected to write.
		text := "Give your final answer as JSON that matches this schema:\n\n" + string(jsonx.MustMarshal(p.Output.Schema))
		messages, _ := body["messages"].([]any)
		if len(messages) > 0 {
			first, _ := messages[0].(map[string]any)
			if system, ok := first["content"].(string); ok && first["role"] == "system" {
				first["content"] = system + "\n\n" + text
				return nil
			}
		}
		body["messages"] = slices.Insert(messages, 0, any(map[string]any{"role": "system", "content": text}))
		return nil
	}
}

// zaiToolStream lists the models that stream the arguments of tool calls when asked to.
var zaiToolStream = []string{"glm-5.4", "glm-5.3", "glm-5.2", "glm-5.1", "glm-5", "glm-4.7", "glm-4.6"}

func zai(m *model) {
	m.JSONSchema = false
	m.thinks(
		rule{"glm-5.3", always, lowHighMax},
		rule{"glm-5", unasked, nil}, rule{"glm-4.7", unasked, nil}, rule{"glm-4.6", unasked, nil}, rule{"glm-4.5", unasked, nil},
	)
	m.ThinkingBody = func(e llm.Effort) map[string]any {
		fields := thinkingType("enabled")(e)
		if e != llm.EffortNone && m.is("glm-5.2", "glm-5.3") {
			fields["reasoning_effort"] = e
		}
		return fields
	}
	if m.is("glm-5.2") {
		m.Efforts = []llm.Effort{llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh, llm.EffortXHigh, llm.EffortMax}
	}
	thinking, toolStream := m.Thinking, slices.Contains(zaiToolStream, strings.ToLower(m.id))
	m.Prepare = func(_ *llm.Prompt, body map[string]any) error {
		if thinking { // or reasoning of earlier turns is removed
			t, _ := body["thinking"].(map[string]any)
			if t == nil {
				t = map[string]any{}
			}
			t["clear_thinking"] = false
			body["thinking"] = t
		}
		if toolStream && body["stream"] == true && body["tools"] != nil {
			body["tool_stream"] = true
		}
		return nil
	}
}
