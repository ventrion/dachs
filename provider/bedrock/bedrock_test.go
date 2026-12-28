package bedrock

import (
	"bytes"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/anthropic"
	"github.com/ventrion/dachs/provider/openai"
)

// isolate hides the configuration of the machine that the test runs on.
func isolate(t *testing.T) string {
	t.Helper()
	for _, e := range os.Environ() {
		if name, _, _ := strings.Cut(e, "="); strings.HasPrefix(name, "AWS_") {
			t.Setenv(name, "")
		}
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("AWS_EC2_METADATA_DISABLED", "true")
	return home
}

// server answers every request with the same response and keeps the last body.
type server struct {
	status int
	header http.Header
	body   []byte
	sent   []byte
}

func (s *server) RoundTrip(r *http.Request) (*http.Response, error) {
	s.sent, _ = io.ReadAll(r.Body)
	return &http.Response{StatusCode: s.status, Header: s.header, Body: io.NopCloser(bytes.NewReader(s.body)), Request: r}, nil
}

func (s *server) client() Client {
	return Client{Key: "test", Region: "us-east-1", HTTP: &http.Client{Transport: s}}
}

// request returns the body that the model builds for a prompt.
func request(t *testing.T, name string, p *llm.Prompt) (map[string]any, error) {
	t.Helper()
	m := Client{Key: "test", Region: "us-east-1"}.Model(name)
	if c, ok := m.(*counter); ok {
		m = c.model
	}
	b, _, err := m.(*model).body(t.Context(), p, false)
	if err != nil {
		return nil, err
	}
	var out map[string]any
	if err := jsonx.Unmarshal(jsonx.MustMarshal(b), &out); err != nil {
		t.Fatal(err)
	}
	return out, nil
}

// check compares a part of a request, given by its keys, with JSON.
func check(t *testing.T, body any, want string, keys ...string) {
	t.Helper()
	for _, k := range keys {
		m, _ := body.(map[string]any)
		body = m[k]
	}
	var wanted any
	if err := jsonx.Unmarshal([]byte(want), &wanted); err != nil {
		t.Fatal(want, err)
	}
	if got, want := string(jsonx.MustMarshal(body)), string(jsonx.MustMarshal(wanted)); got != want {
		t.Errorf("%s:\n got %s\nwant %s", strings.Join(keys, "."), got, want)
	}
}

const (
	claude45ID = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
	claude55ID = "us.anthropic.claude-opus-5-5"
)

func TestFamilies(t *testing.T) {
	for _, c := range []struct{ model, id, vendor, prefix string }{
		{claude45ID, "anthropic.claude-sonnet-4-5-20250929-v1:0", "anthropic", "claude-sonnet-4-5"},
		{"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-5-5", "anthropic.claude-opus-5-5", "anthropic", "claude-opus-5-5"},
		{"arn:aws-us-gov:bedrock:us-gov-west-1::foundation-model/amazon.nova-pro-v1:0", "amazon.nova-pro-v1:0", "amazon", "nova"},
		{"arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc.def", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc.def", "", ""},
		{"us-gov.anthropic.claude-opus-4-20250514-v1:0", "anthropic.claude-opus-4-20250514-v1:0", "anthropic", "claude-opus-4"},
		{"anthropic.claude-opus-5-9", "anthropic.claude-opus-5-9", "anthropic", ""},
		{"global.amazon.nova-2-lite-v1:0", "amazon.nova-2-lite-v1:0", "amazon", "nova-2"},
		{"openai.gpt-oss-120b-1:0", "openai.gpt-oss-120b-1:0", "openai", "gpt-oss"},
		{"somebody.new-model", "somebody.new-model", "somebody", ""},
	} {
		f := familyOf(c.model)
		if id := foundation(c.model); id != c.id || f.vendor != c.vendor || f.prefix != c.prefix {
			t.Errorf("%s: %s, %s %s", c.model, id, f.vendor, f.prefix)
		}
	}
	// A row that comes after one with a shorter prefix would never be used.
	for i, f := range families {
		for _, g := range families[:i] {
			if f.vendor == g.vendor && strings.HasPrefix(f.prefix, g.prefix) && (g.prefix == "" || !f.traits.has(claude) || !nextVersion.MatchString(strings.TrimPrefix(f.prefix, g.prefix))) {
				t.Errorf("%s %q is hidden by %q", f.vendor, f.prefix, g.prefix)
			}
		}
	}
	p := familyOf(claude55ID).profile()
	if !p.ThinkingAlwaysOn || p.RequiredToolChoice || !p.NoSampling || p.DefaultOutput != llm.OutputNative || p.ContextWindow != 1_000_000 {
		t.Errorf("%+v", p)
	}
}

func TestStreamErrors(t *testing.T) {
	start := string(encodeFrame(`{"role": "assistant"}`, ":message-type", "event", ":event-type", "messageStart"))
	delta := string(encodeFrame(`{"contentBlockIndex": 0, "delta": {"text": "Hel"}}`, ":message-type", "event", ":event-type", "contentBlockDelta"))
	exception := func(name, body string) string {
		return string(encodeFrame(body, ":message-type", "exception", ":exception-type", name))
	}
	broken := []byte(delta)
	broken[len(broken)-1] ^= 1
	for _, c := range []struct {
		name, body string
		kind       error
		message    string
	}{
		{"throttling", exception("throttlingException", `{"message": "Too many tokens, please wait."}`), llm.ErrRateLimited, "Too many tokens"},
		{"validation", exception("validationException", `{"message": "The model returned an error."}`), llm.ErrInvalidRequest, "returned an error"},
		{"too long", exception("validationException", `{"message": "Input is too long for requested model."}`), llm.ErrContextTooLong, "too long"},
		{"model", exception("modelStreamErrorException", `{"message": "failed", "originalStatusCode": 429, "originalMessage": "busy"}`), llm.ErrRateLimited, "failed"},
		{"server", exception("internalServerException", `{}`), llm.ErrOverloaded, ""},
		{"unmodeled", string(encodeFrame("", ":message-type", "error", ":error-code", "InternalFailure", ":error-message", "Something broke")), llm.ErrOverloaded, "Something broke"},
		{"cut in a frame", delta[:len(delta)-5], llm.ErrBadResponse, "broke off"},
		{"cut between frames", delta, llm.ErrBadResponse, "without a stop reason"},
		{"damaged", string(broken), llm.ErrBadResponse, ""},
		{"no JSON", string(encodeFrame("{", ":message-type", "event", ":event-type", "contentBlockDelta")), llm.ErrBadResponse, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := &server{status: 200, body: []byte(start + delta + c.body)}
			var text strings.Builder
			var got error
			for ev, err := range s.client().Model("amazon.nova-lite-v1:0").Stream(t.Context(), prompt(llm.UserText("Hi"))) {
				if err != nil {
					got = err
				} else if d, ok := ev.(*llm.PartDelta); ok {
					text.WriteString(d.Text)
				}
			}
			if !errors.Is(got, c.kind) || !strings.Contains(got.Error(), c.message) || !strings.HasPrefix(text.String(), "Hel") {
				t.Errorf("%q %v", text.String(), got)
			}
		})
	}
	t.Run("stopped early", func(t *testing.T) {
		s := &server{status: 200, body: []byte(start + delta + delta + exception("throttlingException", "{}"))}
		for _, err := range s.client().Model("amazon.nova-lite-v1:0").Stream(t.Context(), prompt(llm.UserText("Hi"))) {
			if err != nil {
				t.Error(err)
			}
			break
		}
	})
}

func TestErrors(t *testing.T) {
	for _, c := range []struct {
		status int
		body   string
		kind   error
	}{
		{429, `{"message": "Too many requests"}`, llm.ErrRateLimited},
		{403, `{"message": "You don't have access to the model"}`, llm.ErrAuth},
		{403, `{"Message": "User is not authorized"}`, llm.ErrAuth},
		{400, `{"message": "Malformed input request"}`, llm.ErrInvalidRequest},
		{400, `{"message": "input is too long for requested model"}`, llm.ErrContextTooLong},
		{400, `{"__type": "ServiceQuotaExceededException", "message": "no", "code": "ServiceQuotaExceededException"}`, llm.ErrQuota},
		{424, `{"message": "failed", "originalStatusCode": 500}`, llm.ErrOverloaded},
		{503, ``, llm.ErrOverloaded},
		{200, `{"message": "no output"}`, llm.ErrBadResponse},
	} {
		s := &server{status: c.status, body: []byte(c.body)}
		_, err := s.client().Model(claude45ID).Generate(t.Context(), prompt(llm.UserText("Hi")))
		if !errors.Is(err, c.kind) {
			t.Errorf("%d %s: %v", c.status, c.body, err)
		}
	}
}

func TestGuardrailStops(t *testing.T) {
	s := &server{status: 200, header: http.Header{"X-Amzn-Requestid": {"r-1"}}, body: []byte(`{"output": {"message": {"role": "assistant", "content": [{"text": "I cannot help with that."}]}}, "stopReason": "guardrail_intervened", "usage": {}}`)}
	r, err := s.client().Model(claude45ID).Generate(t.Context(), prompt(llm.UserText("Hi")))
	if err != nil || r.FinishReason != llm.FinishContentFilter || r.Details["finish_reason"] != "guardrail_intervened" || r.ID != "r-1" {
		t.Errorf("%+v %v", r, err)
	}
}

func TestAuthorizer(t *testing.T) {
	home := isolate(t)
	authorize := func(t *testing.T, c Client, url string) string {
		t.Helper()
		r, _ := http.NewRequestWithContext(t.Context(), "POST", url, nil)
		if err := c.Authorizer()(t.Context(), r, []byte("{}")); err != nil {
			t.Fatal(err)
		}
		return r.Header.Get("Authorization")
	}
	signed := Client{AccessKeyID: "AKID", SecretAccessKey: "secret", Region: "eu-west-1"}
	today := time.Now().UTC().Format("20060102")
	for url, scope := range map[string]string{
		"https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses":     "us-east-1/bedrock",
		"https://bedrock-runtime-fips.us-gov-west-1.amazonaws.com/model/x/invoke": "us-gov-west-1/bedrock",
		"https://bedrock-mantle.us-west-2.api.aws/openai/v1/responses":            "us-west-2/bedrock-mantle",
		"https://gateway.example.com/bedrock/model/x/converse":                    "eu-west-1/bedrock",
	} {
		if h := authorize(t, signed, url); !strings.HasPrefix(h, "AWS4-HMAC-SHA256 Credential=AKID/"+today+"/"+scope+"/aws4_request,") {
			t.Errorf("%s: %s", url, h)
		}
	}

	t.Setenv(keyEnv, "from-env")
	if h := authorize(t, Client{}, "https://example.com"); h != "Bearer from-env" {
		t.Error(h)
	}
	if h := authorize(t, Client{Key: "own"}, "https://example.com"); h != "Bearer own" {
		t.Error(h)
	}
	if h := authorize(t, signed, "https://example.com"); !strings.HasPrefix(h, "AWS4-HMAC-SHA256") {
		t.Error("credentials of the client come before the environment:", h)
	}
	if err := os.MkdirAll(filepath.Join(home, ".aws"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(home, ".aws", "config"), []byte("[profile work]\nregion = ap-south-1\naws_access_key_id = WORK\naws_secret_access_key = s\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if h := authorize(t, Client{Profile: "work"}, "https://example.com"); !strings.Contains(h, "Credential=WORK/"+today+"/ap-south-1/bedrock/") {
		t.Error(h)
	}

	t.Setenv(keyEnv, "")
	r, _ := http.NewRequestWithContext(t.Context(), "POST", "https://bedrock-runtime.us-east-1.amazonaws.com/", nil)
	if err := (Client{}).Authorizer()(t.Context(), r, nil); !errors.Is(err, llm.ErrAuth) {
		t.Error(err)
	}
}

func TestOtherEndpoints(t *testing.T) {
	isolate(t)
	client := Client{AccessKeyID: "AKID", SecretAccessKey: "secret", Region: "eu-west-1"}
	var got *http.Request
	transport := &http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		got = r
		return &http.Response{StatusCode: 403, Header: http.Header{}, Body: http.NoBody, Request: r}, nil
	})}
	client.HTTP = transport
	const mantle = "https://bedrock-mantle.us-east-1.api.aws"
	for _, c := range []struct {
		model      llm.Model
		url, scope string
	}{
		{openai.Client{BaseURL: mantle + "/openai/v1", HTTP: transport, Authorize: client.Authorizer()}.Responses("openai.gpt-6-astra"), mantle + "/openai/v1/responses", "us-east-1/bedrock-mantle"},
		{anthropic.Client{BaseURL: mantle + "/anthropic", HTTP: transport, Authorize: client.Authorizer()}.Model("anthropic.claude-opus-5-5"), mantle + "/anthropic/v1/messages", "us-east-1/bedrock-mantle"},
		// The path has to be escaped in the same way as in the signature.
		{client.Model("arn:aws:bedrock:eu-west-1:123456789012:inference-profile/eu.amazon.nova-lite-v1:0"),
			"https://bedrock-runtime.eu-west-1.amazonaws.com/model/arn%3Aaws%3Abedrock%3Aeu-west-1%3A123456789012%3Ainference-profile%2Feu.amazon.nova-lite-v1%3A0/converse", "eu-west-1/bedrock"},
	} {
		_, err := c.model.Generate(t.Context(), prompt(llm.UserText("Hi")))
		if !errors.Is(err, llm.ErrAuth) {
			t.Fatal(err)
		}
		if h := got.Header.Get("Authorization"); got.URL.String() != c.url || !strings.Contains(h, "/"+c.scope+"/aws4_request, ") || got.Header.Get("X-Api-Key") != "" {
			t.Error(got.URL, h)
		}
	}
}

func TestOpen(t *testing.T) {
	isolate(t)
	if m, err := llm.Open("bedrock:amazon.nova-lite-v1:0"); err == nil {
		t.Error("there is no region", m)
	}
	if m, err := embedding.Open("bedrock:amazon.titan-embed-text-v2:0"); err == nil {
		t.Error("there is no region", m)
	}
	if _, err := New("amazon.nova-lite-v1:0").Generate(t.Context(), prompt(llm.UserText("Hi"))); err == nil {
		t.Error("there is no region")
	}
	t.Setenv("AWS_REGION", "us-east-1")
	if m, err := llm.Open("bedrock:amazon.nova-lite-v1:0"); err != nil || m.Info().ID() != "bedrock:amazon.nova-lite-v1:0" {
		t.Error(m, err)
	}
	if m, err := embedding.Open("bedrock:amazon.titan-embed-text-v2:0"); err != nil || m.Info().Dimensions != 1024 {
		t.Error(m, err)
	}
}

func TestSettings(t *testing.T) {
	sampling := llm.Settings{Temperature: new(0.5), TopP: new(0.9), TopK: 10}
	with := func(s llm.Settings, e llm.Effort) llm.Settings { s.Thinking = e; return s }
	for _, c := range []struct {
		name, model       string
		settings          llm.Settings
		inference, fields string
	}{
		{"one of temperature and topP", claude45ID, sampling, `{"temperature": 0.5, "maxTokens": 64000}`, `{"top_k": 10}`},
		{"no sampling while Claude thinks", claude45ID, with(sampling, llm.EffortHigh), `{"maxTokens": 64000}`, `{"thinking": {"type": "enabled", "budget_tokens": 16384, "display": "summarized"}}`},
		{"no sampling", claude55ID, sampling, `{"maxTokens": 128000}`, `null`},
		{"budget within maxTokens", claude45ID, llm.Settings{Thinking: llm.EffortHigh, MaxTokens: 8000}, `{"maxTokens": 8000}`, `{"thinking": {"type": "enabled", "budget_tokens": 3904, "display": "summarized"}}`},
		{"room for a budget", "us.anthropic.claude-sonnet-4-20250514-v1:0", llm.Settings{Thinking: llm.EffortMedium}, `{"maxTokens": 14096}`, `{"thinking": {"type": "enabled", "budget_tokens": 10000, "display": "summarized"}}`},
		{"highest budget", "us.anthropic.claude-opus-4-1-20250805-v1:0", llm.Settings{Thinking: llm.EffortMax}, `{"maxTokens": 20480}`, `{"thinking": {"type": "enabled", "budget_tokens": 16384, "display": "summarized"}}`},
		{"limit", claude45ID, llm.Settings{MaxTokens: 1_000_000}, `{"maxTokens": 64000}`, `null`},
		{"adaptive", claude55ID, llm.Settings{Thinking: llm.EffortLow}, `{"maxTokens": 128000}`, `{"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}`},
		{"cannot stop thinking", claude55ID, llm.Settings{Thinking: llm.EffortNone}, `{"maxTokens": 128000}`, `{"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}`},
		{"next higher effort", "anthropic.claude-opus-4-6-v1", llm.Settings{Thinking: llm.EffortXHigh}, `{"maxTokens": 128000}`, `{"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "max"}}`},
		{"off", "anthropic.claude-opus-5", llm.Settings{Thinking: llm.EffortNone}, `{"maxTokens": 128000}`, `{"thinking": {"type": "disabled"}}`},
		{"off except between tools", "global.anthropic.claude-sonnet-5-5", llm.Settings{Thinking: llm.EffortNone}, `{"maxTokens": 128000}`, `{"thinking": {"type": "between_tools"}}`},
		{"off anyway", claude45ID, llm.Settings{Thinking: llm.EffortNone}, `{"maxTokens": 64000}`, `null`},
		{"Nova", "amazon.nova-2-lite-v1:0", with(sampling, llm.EffortLow), `{"temperature": 0.5, "topP": 0.9}`, `{"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "low"}, "inferenceConfig": {"topK": 10}}`},
		{"Nova at its best", "amazon.nova-2-lite-v1:0", with(sampling, llm.EffortMax), `{}`, `{"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "high"}}`},
		{"Nova without thinking", "amazon.nova-2-lite-v1:0", llm.Settings{Thinking: llm.EffortNone}, `{}`, `{"reasoningConfig": {"type": "disabled"}}`},
		{"GPT", "openai.gpt-6-sol", with(sampling, llm.EffortNone), `{}`, `{"reasoning": {"effort": "none"}}`},
		{"GPT at more", "us.openai.gpt-5.6-luna", llm.Settings{Thinking: llm.EffortXHigh}, `{}`, `{"reasoning": {"effort": "xhigh"}}`},
		{"GPT that always thinks", "openai.gpt-6-astra", llm.Settings{Thinking: llm.EffortNone}, `{}`, `{"reasoning": {"effort": "low"}}`},
		{"GPT OSS", "openai.gpt-oss-120b-1:0", llm.Settings{Thinking: llm.EffortXHigh}, `{}`, `{"reasoning_effort": "high"}`},
		{"Qwen", "qwen.qwen3-32b-v1:0", llm.Settings{Thinking: llm.EffortMedium}, `{}`, `{"reasoning_config": "high"}`},
		{"DeepSeek", "deepseek.v3.2", llm.Settings{Thinking: llm.EffortLow}, `{}`, `{"reasoning_effort": "high"}`},
		{"cannot think", "meta.llama3-3-70b-instruct-v1:0", llm.Settings{Thinking: llm.EffortHigh, Stop: []string{"END"}}, `{"stopSequences": ["END"]}`, `null`},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := prompt(llm.UserText("Hi"))
			p.Settings = c.settings
			b, err := request(t, c.model, p)
			if err != nil {
				t.Fatal(err)
			}
			check(t, b, c.inference, "inferenceConfig")
			check(t, b, c.fields, "additionalModelRequestFields")
		})
	}
	t.Run("options", func(t *testing.T) {
		p := prompt(llm.UserText("Hi"))
		p.Settings = llm.Settings{ServiceTier: "priority", Extra: []llm.ProviderOptions{&Options{
			Latency: "optimized", Metadata: map[string]string{"team": "a"}, ResponseFields: []string{"/stop_sequence"},
			ThinkingSummary: "detailed", ModelFields: map[string]any{"x": 1}, Guardrail: &Guardrail{ID: "g", Version: "1"},
		}}}
		b, err := request(t, "openai.gpt-6-sol", p)
		if err != nil {
			t.Fatal(err)
		}
		delete(b, "messages")
		delete(b, "system")
		check(t, b, `{"inferenceConfig": {}, "serviceTier": {"type": "priority"}, "performanceConfig": {"latency": "optimized"}, "requestMetadata": {"team": "a"},
			"additionalModelResponseFieldPaths": ["/stop_sequence"], "additionalModelRequestFields": {"reasoning": {"summary": "detailed"}, "x": 1},
			"guardrailConfig": {"guardrailIdentifier": "g", "guardrailVersion": "1"}}`)
	})
}

func TestToolChoice(t *testing.T) {
	const auto, forced, named = `{"auto": {}}`, `{"any": {}}`, `{"tool": {"name": "b"}}`
	think := llm.Settings{Thinking: llm.EffortHigh}
	required := llm.ToolChoice{Mode: llm.ChooseRequired}
	for _, c := range []struct {
		name, model string
		choice      llm.ToolChoice
		needsTool   bool
		settings    llm.Settings
		want        string // or empty if it is refused
		tools       int
	}{
		{"default", claude45ID, llm.ToolChoice{}, false, llm.Settings{}, auto, 2},
		{"needed", claude45ID, llm.ToolChoice{}, true, llm.Settings{}, forced, 2},
		{"needed while thinking", claude45ID, llm.ToolChoice{}, true, think, auto, 2},
		{"needed, but worse", "openai.gpt-6-luna", llm.ToolChoice{}, true, llm.Settings{}, auto, 2},
		{"needed, but impossible", claude55ID, llm.ToolChoice{}, true, llm.Settings{}, auto, 2},
		{"required", claude45ID, required, false, llm.Settings{}, forced, 2},
		{"required while thinking", claude45ID, required, false, think, "", 0},
		{"required while thinking adaptively", "anthropic.claude-opus-4-6-v1", required, false, think, forced, 2},
		{"required, but impossible", claude55ID, required, false, llm.Settings{}, "", 0},
		{"required, but unknown", "meta.llama3-3-70b-instruct-v1:0", required, false, llm.Settings{}, "", 0},
		{"required, but worse", "openai.gpt-6-luna", required, false, llm.Settings{}, forced, 2},
		{"named", claude45ID, llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"b"}}, false, llm.Settings{}, named, 2},
		{"some", claude45ID, llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"a", "b"}}, false, llm.Settings{}, forced, 2},
		{"only", claude45ID, llm.ToolChoice{Mode: llm.ChooseAuto, Names: []string{"b"}}, false, llm.Settings{}, auto, 1},
		{"none", claude45ID, llm.ToolChoice{Mode: llm.ChooseNone}, false, llm.Settings{}, `null`, 0},
		{"no choice", "meta.llama3-3-70b-instruct-v1:0", llm.ToolChoice{}, true, llm.Settings{}, `null`, 2},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := prompt(llm.UserText("Hi"))
			p.Tools = []llm.ToolSpec{{Name: "a"}, {Name: "b"}}
			p.ToolChoice, p.NeedsTool, p.Settings = c.choice, c.needsTool, c.settings
			b, err := request(t, c.model, p)
			if c.want == "" {
				if !errors.Is(err, llm.ErrUnsupported) {
					t.Error(b, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			check(t, b, c.want, "toolConfig", "toolChoice")
			config, _ := b["toolConfig"].(map[string]any)
			if tools, _ := config["tools"].([]any); len(tools) != c.tools {
				t.Error(tools)
			}
		})
	}
}

func TestRefusals(t *testing.T) {
	pdf := llm.Data([]byte("%PDF-1.4"), "application/pdf")
	object := jsonschema.MustParse(`{"type": "object", "properties": {"a": {"type": "string"}}}`)
	cite := llm.Settings{Extra: []llm.ProviderOptions{&Options{Citations: true}}}
	for name, c := range map[string]struct {
		model  string
		prompt llm.Prompt
	}{
		"image output":            {claude45ID, llm.Prompt{WantsImage: true}},
		"schema":                  {"amazon.nova-lite-v1:0", llm.Prompt{Output: &llm.OutputSpec{Mode: llm.OutputNative, Schema: object}}},
		"open schema":             {claude45ID, llm.Prompt{Output: &llm.OutputSpec{Mode: llm.OutputNative, Schema: jsonschema.MustParse(`{"type": "object", "additionalProperties": {"type": "string"}}`)}}},
		"stop sequences":          {"openai.gpt-6-sol", llm.Prompt{Settings: llm.Settings{Stop: []string{"END"}}}},
		"document":                {"openai.gpt-6-sol", llm.Prompt{Messages: llm.History{llm.User(pdf)}}},
		"uploaded file":           {claude45ID, llm.Prompt{Messages: llm.History{llm.User(llm.Upload("anthropic", "file_1"))}}},
		"unknown file":            {claude45ID, llm.Prompt{Messages: llm.History{llm.User(llm.Data([]byte{0}, "application/zip"))}}},
		"citations":               {"amazon.nova-lite-v1:0", llm.Prompt{Settings: cite}},
		"citations and schema":    {claude45ID, llm.Prompt{Settings: cite, Messages: llm.History{llm.User(pdf)}, Output: &llm.OutputSpec{Mode: llm.OutputNative, Schema: object}}},
		"native tool":             {claude45ID, llm.Prompt{NativeTools: []llm.NativeTool{&native.CodeExecution{}}}},
		"domains":                 {"amazon.nova-2-lite-v1:0", llm.Prompt{NativeTools: []llm.NativeTool{&native.WebSearch{AllowedDomains: []string{"go.dev"}}}}},
		"files for code":          {"amazon.nova-2-lite-v1:0", llm.Prompt{NativeTools: []llm.NativeTool{&native.CodeExecution{Files: []*llm.File{pdf}}}}},
		"model of other endpoint": {"openai.gpt-6.9-nova", llm.Prompt{}},
	} {
		if _, err := request(t, c.model, &c.prompt); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestEnforceable(t *testing.T) {
	for _, c := range []struct{ name, in, want string }{
		{"limits", `{"type": "object", "properties": {"n": {"type": "integer", "description": "A number.", "minimum": 1, "maximum": 5}, "l": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3, "uniqueItems": true}}}`,
			`{"type": "object", "properties": {"n": {"type": "integer", "description": "A number.\n(minimum=1, maximum=5)"}, "l": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "(minItems=2, maxItems=3, uniqueItems=true)"}}, "additionalProperties": false}`},
		{"patterns", `{"type": "object", "properties": {"a": {"type": "string", "pattern": "^\\d+$"}, "b": {"type": "string", "pattern": "^(?!x)"}, "c": {"type": "string", "pattern": "(a)\\1"}, "d": {"type": "string", "pattern": "\\\\1(?:b)"}}}`,
			`{"type": "object", "properties": {"a": {"type": "string", "pattern": "^\\d+$"}, "b": {"type": "string", "description": "(pattern=\"^(?!x)\")"}, "c": {"type": "string", "description": "(pattern=\"(a)\\\\1\")"}, "d": {"type": "string", "pattern": "\\\\1(?:b)"}}, "additionalProperties": false}`},
		{"open", `{"type": "object", "properties": {"m": {"type": "object"}}}`, ""},
		{"recursive", `{"$ref": "#/$defs/N", "$defs": {"N": {"type": "object", "properties": {"next": {"$ref": "#/$defs/N"}}}}}`, ""},
	} {
		s := jsonschema.MustParse(c.in)
		before := string(jsonx.MustMarshal(s))
		out, err := enforceable(s)
		if c.want == "" {
			if !errors.Is(err, llm.ErrUnsupported) {
				t.Errorf("%s: %v", c.name, err)
			}
			continue
		}
		var got any
		if err := jsonx.Unmarshal(jsonx.MustMarshal(out), &got); err != nil {
			t.Fatal(err)
		}
		check(t, got, c.want)
		if after := string(jsonx.MustMarshal(s)); after != before {
			t.Errorf("%s: the original has changed to %s", c.name, after)
		}
	}
}

func TestCachePoints(t *testing.T) {
	const short, long = `{"cachePoint": {"type": "default"}}`, `{"cachePoint": {"type": "default", "ttl": "1h"}}`
	instructions := []llm.Instruction{{Text: "Always."}, {Text: "Today.", Dynamic: true}}
	t.Run("all parts", func(t *testing.T) {
		p := prompt(llm.UserText("Hi"))
		p.Instructions, p.Tools, p.Settings.Cache = instructions, []llm.ToolSpec{{Name: "a", Parameters: noParameters}}, llm.CacheLong
		b, err := request(t, claude45ID, p)
		if err != nil {
			t.Fatal(err)
		}
		check(t, b, `[{"text": "Always."}, `+long+`, {"text": "Today."}]`, "system")
		check(t, b, `[{"toolSpec": {"name": "a", "inputSchema": {"json": {"type": "object", "properties": {}, "additionalProperties": false}}}}, `+long+`]`, "toolConfig", "tools")
		check(t, b, `[{"role": "user", "content": [{"text": "Hi"}, `+long+`]}]`, "messages")
	})
	t.Run("without tools", func(t *testing.T) { // Nova has no cache points for tools, and only short ones
		p := prompt(llm.UserText("Hi"))
		p.Instructions, p.Tools, p.Settings.Cache = instructions[:1], []llm.ToolSpec{{Name: "a", Parameters: noParameters}}, llm.CacheLong
		b, err := request(t, "amazon.nova-lite-v1:0", p)
		if err != nil {
			t.Fatal(err)
		}
		check(t, b, `[{"text": "Always."}, `+short+`]`, "system")
		check(t, b, `[{"toolSpec": {"name": "a", "inputSchema": {"json": {"type": "object", "properties": {}, "additionalProperties": false}}}}]`, "toolConfig", "tools")
	})
	t.Run("not supported", func(t *testing.T) { // which is no reason to fail
		p := prompt(llm.User(llm.Text("Hi"), llm.CachePoint{}))
		p.Settings.Cache = llm.CacheShort
		b, err := request(t, "meta.llama3-3-70b-instruct-v1:0", p)
		if err != nil {
			t.Fatal(err)
		}
		check(t, b, `[{"role": "user", "content": [{"text": "Hi"}]}]`, "messages")
	})
	t.Run("too many", func(t *testing.T) {
		var content []llm.Content
		for _, s := range []string{"1", "2", "3", "4"} {
			content = append(content, llm.Text(s), llm.CachePoint{})
		}
		content[7] = llm.CachePoint{TTL: time.Hour}
		p := prompt(llm.User(content...))
		p.Instructions, p.Settings.Cache = instructions[:1], llm.CacheShort
		b, err := request(t, claude45ID, p)
		if err != nil {
			t.Fatal(err)
		}
		// The oldest one is dropped, and the others last as long as the last.
		check(t, b, `[{"text": "Always."}, `+long+`]`, "system")
		check(t, b, `[{"role": "user", "content": [{"text": "1"}, {"text": "2"}, `+long+`, {"text": "3"}, `+long+`, {"text": "4"}, `+long+`]}]`, "messages")
	})
	t.Run("before a document", func(t *testing.T) {
		p := prompt(llm.User(llm.Text("Read this."), llm.Data([]byte("%PDF-1.4"), "application/pdf"), llm.CachePoint{}))
		for model, last := range map[string]string{"amazon.nova-lite-v1:0": "document", claude45ID: "cachePoint"} {
			b, err := request(t, model, p)
			if err != nil {
				t.Fatal(err)
			}
			content := b["messages"].([]any)[0].(map[string]any)["content"].([]any)
			if len(content) != 3 || content[2].(map[string]any)[last] == nil {
				t.Errorf("%s: %s", model, jsonx.MustMarshal(content))
			}
		}
	})
}

func TestFiles(t *testing.T) {
	png, notes := llm.Data([]byte("png"), "image/png"), llm.Data([]byte("Buy milk"), "text/plain")
	notes.Name = "notes.txt"
	video := &llm.File{URL: "s3://bucket/a%20b/clip.mp4?bucketOwner=123456789012", MediaType: "video/mp4"}
	call := &llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "look", CallID: "c1", Args: `{"at": 1}`}}}
	result := func(files ...*llm.File) *llm.Request {
		return &llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "look", CallID: "c1", Text: "Here.", Files: files}}}
	}
	for _, c := range []struct {
		name, model string
		messages    llm.History
		want        string // the last message
	}{
		{"in S3", "amazon.nova-lite-v1:0", llm.History{llm.User(llm.Text("Watch."), video)},
			`{"role": "user", "content": [{"text": "Watch."}, {"video": {"format": "mp4", "source": {"s3Location": {"uri": "s3://bucket/a b/clip.mp4", "bucketOwner": "123456789012"}}}}]}`},
		{"document without text", claude45ID, llm.History{llm.User(notes)},
			`{"role": "user", "content": [{"text": "See attached document(s)."}, {"document": {"name": "Document 1", "format": "txt", "source": {"bytes": "QnV5IG1pbGs="}}}]}`},
		{"text for a model without documents", "amazon.nova-micro-v1:0", llm.History{llm.User(notes)},
			`{"role": "user", "content": [{"text": "-----BEGIN FILE id=\"notes.txt\" type=\"text/plain\"-----\nBuy milk\n-----END FILE id=\"notes.txt\"-----"}]}`},
		{"image in a result", claude45ID, llm.History{llm.UserText("Look."), call, result(png)},
			`{"role": "user", "content": [{"toolResult": {"toolUseId": "c1", "status": "success", "content": [{"text": "Here."}, {"image": {"format": "png", "source": {"bytes": "cG5n"}}}]}}]}`},
		{"image next to a result", "qwen.qwen3-32b-v1:0", llm.History{llm.UserText("Look."), call, result(png)},
			`{"role": "user", "content": [{"toolResult": {"toolUseId": "c1", "status": "success", "content": [{"text": "Here."}]}}, {"text": "Files returned by look (call c1):"}, {"image": {"format": "png", "source": {"bytes": "cG5n"}}}]}`},
		{"image after a result", "mistral.pixtral-large-2502-v1:0", llm.History{llm.UserText("Look."), call, result(png)},
			`{"role": "user", "content": [{"text": "Files returned by look (call c1):"}, {"image": {"format": "png", "source": {"bytes": "cG5n"}}}]}`},
		{"data in a result", "mistral.pixtral-large-2502-v1:0", llm.History{llm.UserText("Look."), call, &llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "look", CallID: "c1", Text: "[1, 2]", Outcome: llm.Failed}}}},
			`{"role": "user", "content": [{"toolResult": {"toolUseId": "c1", "status": "error", "content": [{"json": {"return_value": [1, 2]}}]}}]}`},
	} {
		t.Run(c.name, func(t *testing.T) {
			b, err := request(t, c.model, &llm.Prompt{Messages: c.messages})
			if err != nil {
				t.Fatal(err)
			}
			messages := b["messages"].([]any)
			check(t, messages[len(messages)-1], c.want)
		})
	}
}

func TestHistory(t *testing.T) {
	origin := llm.Origin{Provider: provider}
	of := func(model string) *llm.Response {
		return &llm.Response{Provider: provider, Model: model, Parts: []llm.ResponsePart{
			&llm.ThinkingPart{Text: "Hm.", Signature: "sig", Origin: origin}, &llm.ThinkingPart{Text: "No signature.", Origin: origin},
			&llm.TextPart{Text: " \n"}, &llm.TextPart{Text: "Yes."},
			&llm.ToolCallPart{Tool: "my.tool", CallID: "functions.my.tool:0"},
		}}
	}
	for _, c := range []struct {
		name, model string
		messages    llm.History
		want        string
	}{
		{"own thinking", claude45ID, llm.History{of(claude55ID)}, `[{"role": "assistant", "content": [{"reasoningContent": {"reasoningText": {"text": "Hm.", "signature": "sig"}}}, {"text": "Yes."},
			{"toolUse": {"toolUseId": "call_88454076a194c1337de1b4f3", "name": "my_tool", "input": {}}}]}]`},
		{"thinking of others", claude45ID, llm.History{of("qwen.qwen3-32b-v1:0")}, `[{"role": "assistant", "content": [{"text": "Yes."}, {"toolUse": {"toolUseId": "call_88454076a194c1337de1b4f3", "name": "my_tool", "input": {}}}]}]`},
		{"assistant first", "amazon.nova-lite-v1:0", llm.History{of(claude45ID)}, `[{"role": "user", "content": [{"text": "."}]}, {"role": "assistant", "content": [{"text": "Yes."}, {"toolUse": {"toolUseId": "functions.my.tool:0", "name": "my_tool", "input": {}}}]}]`},
		{"nothing", claude45ID, nil, `[{"role": "user", "content": [{"text": "."}]}]`},
	} {
		t.Run(c.name, func(t *testing.T) {
			conv := &conversation{family: familyOf(c.model)}
			var turns []llm.Turn
			for _, m := range c.messages {
				turns = append(turns, llm.Turn{Response: m.(*llm.Response)})
			}
			if err := conv.build(t.Context(), turns); err != nil {
				t.Fatal(err)
			}
			var got any
			if err := jsonx.Unmarshal(jsonx.MustMarshal(conv.messages), &got); err != nil {
				t.Fatal(err)
			}
			check(t, got, c.want)
		})
	}
}

func TestEmbeddings(t *testing.T) {
	count := http.Header{"X-Amzn-Bedrock-Input-Token-Count": {"7"}, "X-Amzn-Requestid": {"r-1"}}
	embed := func(t *testing.T, s *server, model string, r *embedding.Request) (*embedding.Result, error) {
		s.status, s.header = 200, count
		return embedding.Embed(t.Context(), s.client().Embeddings(model), r)
	}
	t.Run("Cohere 3", func(t *testing.T) {
		s := &server{body: []byte(`{"id": "e-1", "embeddings": [[1, 2], [3, 4]]}`)}
		r, err := embed(t, s, "cohere.embed-english-v3", &embedding.Request{Texts: []string{"a", "b"}, Truncate: true})
		if err != nil || len(r.Vectors) != 2 || r.Vectors[1][1] != 4 || r.Usage.InputTokens != 7 || r.ID != "e-1" {
			t.Errorf("%+v %v", r, err)
		}
		check(t, map[string]any{"": string(s.sent)}, string(jsonx.MustMarshal(`{"input_type":"search_document","texts":["a","b"],"truncate":"END"}`)), "")
	})
	t.Run("one text at a time", func(t *testing.T) {
		s := &server{body: []byte(`{"embedding": [1, 2]}`)}
		var mu = make(chan struct{}, 1) // the server keeps no more than one request
		m := s.client()
		m.HTTP = &http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
			mu <- struct{}{}
			defer func() { <-mu }()
			return s.RoundTrip(r)
		})}
		s.status, s.header = 200, count
		r, err := embedding.Embed(t.Context(), m.Embeddings("amazon.titan-embed-text-v1"), &embedding.Request{Texts: []string{"a", "b", "c"}})
		if err != nil || len(r.Vectors) != 3 || r.Usage.InputTokens != 21 || r.Usage.Requests != 3 {
			t.Errorf("%+v %v", r, err)
		}
	})
	for name, c := range map[string]struct {
		model, body string
		request     embedding.Request
		kind        error
	}{
		"unknown model":    {"amazon.nova-lite-v1:0", ``, embedding.Request{}, llm.ErrUnsupported},
		"fixed dimensions": {"cohere.embed-multilingual-v3", ``, embedding.Request{Dimensions: 256}, llm.ErrUnsupported},
		"no truncation":    {"amazon.titan-embed-text-v2:0", ``, embedding.Request{Truncate: true}, llm.ErrUnsupported},
		"no vector":        {"amazon.titan-embed-text-v2:0", `{}`, embedding.Request{}, llm.ErrBadResponse},
		"too few vectors":  {"amazon.nova-2-multimodal-embeddings-v1:0", `{"embeddings": []}`, embedding.Request{}, llm.ErrBadResponse},
	} {
		c.request.Texts = []string{"a"}
		if _, err := embed(t, &server{body: []byte(c.body)}, c.model, &c.request); !errors.Is(err, c.kind) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestCiting(t *testing.T) {
	// What a search finds is cited with an address, in a whole response.
	s := &server{status: 200, body: []byte(`{"output": {"message": {"content": [{"toolUse": {"toolUseId": "s1", "name": "nova_grounding", "type": "server_tool_use", "input": {"q": "go"}}},
		{"toolResult": {"toolUseId": "s1", "type": "nova_grounding_result", "status": "success", "content": [{"json": {"hits": 1}}]}},
		{"citationsContent": {"content": [{"text": "Go is open source."}], "citations": [{"title": "Go", "location": {"web": {"url": "https://go.dev", "domain": "go.dev"}}, "sourceContent": [{"text": "open source"}]}]}}]}}, "stopReason": "end_turn"}`)}
	p := prompt(llm.UserText("Is Go open source?"))
	p.NativeTools = []llm.NativeTool{&native.WebSearch{}}
	r, err := s.client().Model("us.amazon.nova-2-lite-v1:0").Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	call, _ := r.Parts[0].(*llm.NativeCallPart)
	result, _ := r.Parts[1].(*llm.NativeResultPart)
	if call == nil || result == nil || call.Tool != native.KindWebSearch || result.Tool != native.KindWebSearch || call.Origin.Provider != provider {
		t.Errorf("%+v %+v", call, result)
	}
	want := []llm.Citation{{End: 18, URL: "https://go.dev", Title: "Go", Quote: "open source"}}
	if text, ok := r.Parts[2].(*llm.TextPart); !ok || !slices.Equal(text.Citations, want) {
		t.Errorf("%+v", r.Parts[2])
	}
}
