package google

import (
	"context"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/transcribe"
)

// web stands in for the network. It keeps the last request, with its body.
type web struct {
	status  int // default 200
	answer  string
	request *http.Request
	body    string
}

func (w *web) RoundTrip(r *http.Request) (*http.Response, error) {
	w.request, w.body = r, ""
	if r.Body != nil {
		data, err := io.ReadAll(r.Body)
		if err != nil {
			return nil, err
		}
		w.body = string(data)
	}
	resp := &http.Response{StatusCode: w.status, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(w.answer)), Request: r}
	if w.status == 0 {
		resp.StatusCode = 200
	}
	return resp, nil
}

func (w *web) client() *http.Client { return &http.Client{Transport: w} }

func testClient(w *web) Client { return Client{Key: "test", HTTP: w.client()} }

const okAnswer = `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`

// same reports whether two JSON texts have the same meaning.
func same(t *testing.T, got, want string) bool {
	t.Helper()
	var g, w any
	if err := errors.Join(jsonx.Unmarshal([]byte(got), &g), jsonx.Unmarshal([]byte(want), &w)); err != nil {
		t.Fatal(err, got, want)
	}
	return reflect.DeepEqual(g, w)
}

func text(v any) string { return string(jsonx.MustMarshal(v)) }

// testModel returns a model for looking at what would be sent.
func testModel(name string) *model {
	c := Client{Key: "test"}
	if strings.HasPrefix(name, "cloud:") {
		c = cloud(nil)
	}
	return c.model(strings.TrimPrefix(name, "cloud:"))
}

func TestAddresses(t *testing.T) {
	t.Setenv("GOOGLE_CLOUD_PROJECT", "from-environment")
	t.Setenv("GOOGLE_CLOUD_LOCATION", "")
	t.Setenv("GOOGLE_API_KEY", "")
	t.Setenv("GEMINI_API_KEY", "gemini-key")
	token := func(context.Context) (string, error) { return "token", nil }
	const global, api = "https://aiplatform.googleapis.com/v1beta1/", "https://generativelanguage.googleapis.com/v1beta/"
	for _, test := range []struct {
		client             Client
		model, url, header string
	}{
		{Client{}, "gemini-x", api + "models/gemini-x", "gemini-key"},
		{Client{Key: "own"}, "tunedModels/mine", api + "tunedModels/mine", "own"},
		{Client{Key: "own", BaseURL: "https://proxy.test/v1/"}, "gemini-x", "https://proxy.test/v1/models/gemini-x", "own"},
		{Client{Token: token}, "gemini-x", global + "projects/from-environment/locations/global/publishers/google/models/gemini-x", "Bearer token"},
		{Client{Token: token, Project: "p", Location: "europe-west4"}, "models/gemini-x",
			"https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/p/locations/europe-west4/publishers/google/models/gemini-x", "Bearer token"},
		{Client{Token: token, Project: "p", Location: "eu"}, "meta/llama",
			"https://aiplatform.eu.rep.googleapis.com/v1beta1/projects/p/locations/eu/publishers/meta/models/llama", "Bearer token"},
		{Client{Token: token, Project: "p"}, "projects/q/locations/us-east1/endpoints/7", global + "projects/q/locations/us-east1/endpoints/7", "Bearer token"},
		{Client{Cloud: true, Key: "express"}, "gemini-x", global + "publishers/google/models/gemini-x", "express"},
		{Client{Project: "p", Key: "express"}, "publishers/google/models/gemini-x", global + "projects/p/locations/global/publishers/google/models/gemini-x", "express"},
	} {
		w := &web{answer: okAnswer}
		test.client.HTTP = w.client()
		if _, err := test.client.Model(test.model).Generate(t.Context(), ask("", "hi")); err != nil {
			t.Error(test.url, err)
			continue
		}
		if got := w.request.URL.String(); got != test.url+":generateContent" {
			t.Errorf("%s, want %s", got, test.url)
		}
		if got := w.request.Header.Get("X-Goog-Api-Key") + w.request.Header.Get("Authorization"); got != test.header {
			t.Errorf("%s: authorized with %q, want %q", test.url, got, test.header)
		}
	}

	t.Setenv("GOOGLE_CLOUD_PROJECT", "")
	_, err := Client{Token: token}.Model("gemini-x").Generate(t.Context(), ask("", "hi"))
	if err == nil || !strings.Contains(err.Error(), "Client.Project") {
		t.Error(err)
	}
}

func TestOpen(t *testing.T) {
	t.Setenv("GOOGLE_API_KEY", "")
	t.Setenv("GEMINI_API_KEY", "")
	if _, err := llm.Open("google:gemini-3.8-flash"); err == nil {
		t.Error("opened without a key")
	}
	t.Setenv("GEMINI_API_KEY", "test")
	for id, batches := range map[string]bool{"google:gemini-3.8-flash": true, "google-cloud:gemini-3.8-flash": false} {
		m, err := llm.Open(id)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := m.(llm.Batcher); ok != batches || m.Info().ID() != id {
			t.Errorf("%s: %s, batches: %v", id, m.Info().ID(), ok)
		}
		if _, ok := m.(llm.TokenCounter); !ok {
			t.Errorf("%s does not count tokens", id)
		}
	}
}

// Most of these were recorded by the Pydantic AI project from the live APIs.
func TestThinkingConfig(t *testing.T) {
	const summaries = `"includeThoughts":true}`
	for _, test := range []struct {
		model  string
		effort llm.Effort
		o      Options
		want   string
	}{
		{"gemini-2.5-flash", llm.EffortDefault, Options{}, `{}`},
		{"gemini-2.5-flash", llm.EffortNone, Options{}, `{"thinkingBudget":128}`},
		{"cloud:gemini-2.5-flash", llm.EffortNone, Options{}, `{"thinkingBudget":0}`},
		{"gemini-2.5-pro", llm.EffortNone, Options{}, `{"thinkingBudget":128}`},
		{"gemini-2.5-pro", llm.EffortHigh, Options{}, `{"thinkingBudget":24576,` + summaries},
		{"gemini-2.5-flash-lite", llm.EffortMinimal, Options{}, `{"thinkingBudget":512,` + summaries},
		{"gemini-2.5-flash", llm.EffortHigh, Options{ThinkingBudget: new(1000)}, `{"thinkingBudget":1000,` + summaries},
		{"gemini-2.5-flash", llm.EffortDefault, Options{ThinkingBudget: new(0)}, `{"thinkingBudget":0}`},
		{"gemini-2.5-flash", llm.EffortLow, Options{Thoughts: new(false)}, `{"thinkingBudget":2048,"includeThoughts":false}`},
		{"gemini-2.0-flash", llm.EffortHigh, Options{}, `{}`},
		{"gemini-3.8-flash", llm.EffortNone, Options{}, `{"thinkingLevel":"LOW"}`},
		{"gemini-3.8-flash", llm.EffortMax, Options{}, `{"thinkingLevel":"HIGH",` + summaries},
		{"gemini-3.1-pro-preview", llm.EffortNone, Options{}, `{"thinkingLevel":"LOW"}`},
		{"cloud:gemini-3.1-pro-preview", llm.EffortNone, Options{}, `{"thinkingBudget":0}`},
		{"gemini-3.1-flash-image", llm.EffortMedium, Options{}, `{"thinkingLevel":"HIGH",` + summaries},
		{"gemini-4-neon", llm.EffortXHigh, Options{}, `{"thinkingLevel":"XHIGH",` + summaries},
		{"gemma-4-31b-it", llm.EffortLow, Options{}, `{"thinkingLevel":"MINIMAL",` + summaries},
		{"a-model-of-tomorrow", llm.EffortMinimal, Options{}, `{"thinkingLevel":"MINIMAL",` + summaries},
	} {
		got := text(testModel(test.model).thinkingConfig(test.effort, test.o))
		if !same(t, got, test.want) {
			t.Errorf("%s, %q: %s, want %s", test.model, test.effort, got, test.want)
		}
	}
}

func TestToolConfig(t *testing.T) {
	search := []llm.NativeTool{&native.WebSearch{}}
	loose := false
	for _, test := range []struct {
		model  string
		prompt llm.Prompt
		strict *bool
		want   string // the toolConfig
		names  string // the functions offered
	}{
		{"gemini-3.8-flash", llm.Prompt{}, nil, `{"functionCallingConfig":{"mode":"VALIDATED"}}`, "a b"},
		{"gemini-3.8-flash", llm.Prompt{}, &loose, `{"functionCallingConfig":{"mode":"AUTO"}}`, "a b"},
		{"gemini-2.0-flash", llm.Prompt{}, nil, `{"functionCallingConfig":{"mode":"AUTO"}}`, "a b"},
		{"gemini-3.8-flash", llm.Prompt{NeedsTool: true}, nil, `{"functionCallingConfig":{"mode":"ANY"}}`, "a b"},
		{"gemini-3.8-flash", llm.Prompt{NeedsTool: true, ToolChoice: llm.ToolChoice{Mode: llm.ChooseAuto}}, nil, `{"functionCallingConfig":{"mode":"VALIDATED"}}`, "a b"},
		{"gemini-3.8-flash", llm.Prompt{ToolChoice: llm.ToolChoice{Mode: llm.ChooseNone}}, nil, `{"functionCallingConfig":{"mode":"NONE"}}`, "a b"},
		{"gemini-3.8-flash", llm.Prompt{ToolChoice: llm.ToolChoice{Mode: llm.ChooseRequired}}, nil, `{"functionCallingConfig":{"mode":"ANY"}}`, "a b"},
		{"gemini-3.8-flash", llm.Prompt{ToolChoice: llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"b"}}}, nil,
			`{"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["b"]}}`, "a b"},
		{"gemini-3.8-flash", llm.Prompt{ToolChoice: llm.ToolChoice{Mode: llm.ChooseAuto, Names: []string{"b"}}}, nil,
			`{"functionCallingConfig":{"mode":"VALIDATED"}}`, "b"},
		{"gemini-3.8-flash", llm.Prompt{NativeTools: search}, nil,
			`{"functionCallingConfig":{"mode":"VALIDATED"},"includeServerSideToolInvocations":true}`, "a b"},
		{"cloud:gemini-3.8-flash", llm.Prompt{NativeTools: search}, nil, `{"functionCallingConfig":{"mode":"VALIDATED"}}`, "a b"},
	} {
		p := test.prompt
		p.Tools = []llm.ToolSpec{{Name: "a", Strict: test.strict}, {Name: "b"}}
		tools, config, err := testModel(test.model).tools(&p, map[string]any{})
		if err != nil {
			t.Error(err)
			continue
		}
		if got := text(config); !same(t, got, test.want) {
			t.Errorf("%s, %+v: %s, want %s", test.model, test.prompt.ToolChoice, got, test.want)
		}
		var names []string
		for _, f := range tools[len(tools)-1].(map[string]any)["functionDeclarations"].([]any) {
			names = append(names, f.(map[string]any)["name"].(string))
		}
		if got := strings.Join(names, " "); got != test.names {
			t.Errorf("%+v: offered %s", test.prompt.ToolChoice, got)
		}
	}
}

func TestTranslate(t *testing.T) {
	for _, test := range []struct{ in, want string }{
		{`{"type":"object","title":"T","properties":{"title":{"type":"string","title":"Title","examples":["x"]}},"$schema":"s"}`,
			`{"type":"object","properties":{"title":{"type":"string"}}}`},
		{`{"const":"a"}`, `{"type":"string","enum":["a"]}`},
		{`{"type":"string","format":"email","description":"Where to write"}`, `{"type":"string","description":"Where to write (format: email)"}`},
		{`{"type":"integer","exclusiveMinimum":3,"exclusiveMaximum":9}`, `{"type":"integer","description":"Greater than 3 (less than 9)"}`},
		{`{"type":"integer","minimum":3}`, `{"type":"integer","minimum":3}`},
		{`{"anyOf":[{"const":"a","description":"first"},{"const":"b"}],"description":"Which"}`,
			`{"type":"string","enum":["a","b"],"description":"Which\na: first"}`},
		{`{"anyOf":[{"const":"a"},{"type":"null"}]}`, `{"anyOf":[{"type":"string","enum":["a"]},{"type":"null"}]}`},
		{`{"$ref":"#/$defs/n","$defs":{"n":{"type":"object","properties":{"next":{"$ref":"#/$defs/n"}}}}}`,
			`{"$ref":"#/$defs/n","$defs":{"n":{"type":"object","properties":{"next":{"$ref":"#/$defs/n"}}}}}`},
	} {
		in := jsonschema.MustParse(test.in)
		before := in.String()
		if got := translate(in).String(); !same(t, got, test.want) {
			t.Errorf("%s became %s, want %s", test.in, got, test.want)
		}
		if in.String() != before {
			t.Errorf("%s was changed", test.in)
		}
	}
}

func TestFiles(t *testing.T) {
	w := &web{answer: "downloaded"}
	const youTube, own = "https://www.youtube.com/watch?v=x", "https://generativelanguage.googleapis.com/v1beta/files/abc"
	for _, test := range []struct {
		model string
		file  llm.File
		want  string
	}{
		{"gemini-x", llm.File{Data: []byte("abc"), MediaType: "image/png"}, `{"inlineData":{"data":"YWJj","mimeType":"image/png"}}`},
		{"gemini-x", llm.File{Data: []byte("abc")}, `{"inlineData":{"data":"YWJj","mimeType":"text/plain"}}`},
		{"gemini-x", llm.File{Data: []byte("{}"), MediaType: "application/json"}, `{"inlineData":{"data":"e30=","mimeType":"text/plain"}}`},
		{"gemini-x", llm.File{URL: youTube}, `{"fileData":{"fileUri":"` + youTube + `","mimeType":"video/mp4"}}`},
		{"gemini-x", llm.File{URL: own, MediaType: "video/mp4", Extra: map[string]any{
			"videoMetadata": map[string]any{"startOffset": "5s"}, "mediaResolution": map[string]any{"level": "MEDIA_RESOLUTION_LOW"}, "detail": "high"}},
			`{"fileData":{"fileUri":"` + own + `","mimeType":"video/mp4"},"videoMetadata":{"startOffset":"5s"},"mediaResolution":{"level":"MEDIA_RESOLUTION_LOW"}}`},
		{"gemini-x", llm.File{ID: own, Provider: "google", MediaType: "audio/mpeg"}, `{"fileData":{"fileUri":"` + own + `","mimeType":"audio/mpeg"}}`},
		{"gemini-x", llm.File{URL: "https://example.com/a.txt", MediaType: "text/csv"}, `{"inlineData":{"data":"ZG93bmxvYWRlZA==","mimeType":"text/csv"}}`},
		{"cloud:gemini-x", llm.File{URL: "https://example.com/a.txt", MediaType: "text/csv"}, `{"fileData":{"fileUri":"https://example.com/a.txt","mimeType":"text/csv"}}`},
		{"cloud:gemini-x", llm.File{URL: "https://example.com/a.txt", MediaType: "text/csv", Download: true}, `{"inlineData":{"data":"ZG93bmxvYWRlZA==","mimeType":"text/csv"}}`},
		{"cloud:gemini-x", llm.File{URL: "gs://bucket/a.pdf", MediaType: "application/pdf"}, `{"fileData":{"fileUri":"gs://bucket/a.pdf","mimeType":"application/pdf"}}`},
		{"gemini-x", llm.File{ID: "file-1", Provider: "openai"}, ``},
		{"gemini-x", llm.File{}, ``},
	} {
		m := testModel(test.model)
		m.service.fetch.Client = w.client()
		got, err := m.file(t.Context(), &test.file)
		if err != nil || test.want == "" {
			if err == nil || test.want != "" {
				t.Errorf("%+v: %v %v", test.file, got, err)
			}
			continue
		}
		if !same(t, text(got), test.want) {
			t.Errorf("%s: %s, want %s", test.model, text(got), test.want)
		}
	}
}

func TestToolResults(t *testing.T) {
	for _, test := range []struct{ in, want string }{
		{`{"a":1}`, `{"a":1}`},
		{`[1,2]`, `{"output":[1,2]}`},
		{`sunny`, `{"output":"sunny"}`},
		{``, `{"output":""}`},
		{`{"a":1} {"b":2}`, `{"output":"{\"a\":1} {\"b\":2}"}`},
		{`{"a":`, `{"output":"{\"a\":"}`},
		{`{"id":9007199254740993}`, `{"output":"{\"id\":9007199254740993}"}`},
		{`{"id":9007199254740992,"x":0.1}`, `{"id":9007199254740992,"x":0.1}`},
		{`{"$ref":"x"}`, `{"output":"{\"$ref\":\"x\"}"}`},
	} {
		if got := text(resultObject(&llm.ToolResultPart{Text: test.in})); !same(t, got, test.want) {
			t.Errorf("%s became %s, want %s", test.in, got, test.want)
		}
	}
	if got := text(resultObject(&llm.ToolResultPart{Text: `{"a":1}`, Outcome: llm.Failed})); got != `{"error":"{\"a\":1}"}` {
		t.Error(got)
	}

	// A file that has attributes, or a type that a result cannot hold, comes
	// after all results.
	m := testModel("gemini-3.8-flash")
	image := &llm.File{Data: []byte("abc"), MediaType: "image/png"}
	audio := &llm.File{Data: []byte("abc"), MediaType: "audio/wav"}
	contents, err := m.userContents(t.Context(), []llm.RequestPart{
		&llm.ToolResultPart{Tool: "a", CallID: "1", Files: []*llm.File{image, audio}},
		&llm.ToolResultPart{Tool: "b", CallID: "2"},
		&llm.UserPart{Content: []llm.Content{llm.Text("Next")}},
	})
	if err != nil {
		t.Fatal(err)
	}
	const want = `[{"role":"user","parts":[
			{"functionResponse":{"name":"a","id":"1","response":{"output":""},"parts":[{"inlineData":{"data":"YWJj","mimeType":"image/png"}}]}},
			{"functionResponse":{"name":"b","id":"2","response":{"output":""}}}]},
		{"role":"user","parts":[{"text":"Files returned by a (call 1):"},{"inlineData":{"data":"YWJj","mimeType":"audio/wav"}}]},
		{"role":"user","parts":[{"text":"Next"}]}]`
	if got := text(contents); !same(t, got, want) {
		t.Error(got)
	}
}

// A signature goes back to the API that made it, and to no other.
func TestSignatures(t *testing.T) {
	signed := func(s string) llm.Origin {
		return llm.Origin{Provider: "google", ID: "id", Details: map[string]any{signatureKey: s, toolTypeKey: "GOOGLE_SEARCH_WEB"}}
	}
	response := &llm.Response{Provider: "google", Parts: []llm.ResponsePart{
		&llm.ThinkingPart{Text: "Hm", Origin: llm.Origin{Provider: "google"}, Signature: "s1"},
		&llm.ThinkingPart{Origin: llm.Origin{Provider: "google"}, Signature: "s2"},
		&llm.NativeCallPart{Tool: native.KindWebSearch, CallID: "id", Args: `{"q":1}`, Origin: signed("s3")},
		&llm.NativeResultPart{Tool: native.KindWebSearch, CallID: "id", Origin: signed("s4")},
		&llm.NativeCallPart{Tool: native.KindWebSearch, CallID: "x", Origin: llm.Origin{Provider: "google"}}, // from metadata
		&llm.TextPart{Text: "Hi", Origin: signed("s5")},
		&llm.ToolCallPart{Tool: "a", CallID: "1", Args: `{}`, Origin: signed("s6")},
		&llm.ToolCallPart{Tool: "b", CallID: "2", Args: `{}`},
	}}
	for _, test := range []struct{ model, want string }{
		{"gemini-3.8-flash", `[
			{"text":"Hm","thought":true,"thoughtSignature":"s1"}, {"text":"","thoughtSignature":"s2"},
			{"toolCall":{"id":"id","toolType":"GOOGLE_SEARCH_WEB","args":{"q":1}},"thoughtSignature":"s3"},
			{"toolResponse":{"id":"id","toolType":"GOOGLE_SEARCH_WEB"},"thoughtSignature":"s4"},
			{"text":"Hi","thoughtSignature":"s5"},
			{"functionCall":{"name":"a","id":"1","args":{}},"thoughtSignature":"s6"},
			{"functionCall":{"name":"b","id":"2","args":{}}}]`},
		{"cloud:gemini-3.8-flash", `[{"text":"Hi"},
			{"functionCall":{"name":"a","id":"1","args":{}},"thoughtSignature":"` + noSignature + `"},
			{"functionCall":{"name":"b","id":"2","args":{}}}]`},
	} {
		if got := text(testModel(test.model).modelParts(response)); !same(t, got, test.want) {
			t.Errorf("%s: %s", test.model, got)
		}
	}
}

func TestSettings(t *testing.T) {
	half := 0.5
	sampling := llm.Settings{Temperature: &half, PresencePenalty: &half, MaxTokens: 9, Stop: []string{"x"}}
	options := func(o Options) llm.Settings { return llm.Settings{Extra: []llm.ProviderOptions{&o}} }
	schema := &llm.OutputSpec{Mode: llm.OutputNative, Name: "n", Schema: jsonschema.Object()}
	tools := []llm.ToolSpec{{Name: "a"}}
	search := []llm.NativeTool{&native.WebSearch{}}
	for _, test := range []struct {
		name, model string
		prompt      llm.Prompt
		want        string // the body without contents, or "" if it is refused
	}{
		{"sampling", "cloud:gemini-2.5-flash", llm.Prompt{Settings: sampling},
			`{"generationConfig":{"temperature":0.5,"presencePenalty":0.5,"maxOutputTokens":9,"stopSequences":["x"]}}`},
		{"no sampling", "gemini-3.8-flash", llm.Prompt{Settings: sampling}, `{"generationConfig":{"maxOutputTokens":9,"stopSequences":["x"]}}`},
		{"safety", "gemini-3.8-flash", llm.Prompt{Settings: options(Options{Safety: []SafetySetting{{Category: "C", Threshold: "T"}}})},
			`{"safetySettings":[{"category":"C","threshold":"T"}]}`},
		{"tier", "gemini-3.8-flash", llm.Prompt{Settings: llm.Settings{ServiceTier: "default"}}, `{"serviceTier":"standard"}`},
		{"tier of Google Cloud", "cloud:gemini-3.8-flash", llm.Prompt{Settings: llm.Settings{ServiceTier: "flex"}}, `{}`},
		{"unknown tier", "cloud:gemini-3.8-flash", llm.Prompt{Settings: llm.Settings{ServiceTier: "scale"}}, ``},
		{"labels", "cloud:gemini-3.8-flash", llm.Prompt{Settings: options(Options{Labels: map[string]string{"a": "b"}})}, `{"labels":{"a":"b"}}`},
		{"labels elsewhere", "gemini-3.8-flash", llm.Prompt{Settings: options(Options{Labels: map[string]string{"a": "b"}})}, ``},
		{"log probabilities", "cloud:gemini-3.8-flash", llm.Prompt{Settings: options(Options{Logprobs: true, TopLogprobs: 2})},
			`{"generationConfig":{"responseLogprobs":true,"logprobs":2}}`},
		{"log probabilities elsewhere", "gemini-3.8-flash", llm.Prompt{Settings: options(Options{Logprobs: true})}, ``},
		{"media and more", "gemini-3.8-flash", llm.Prompt{Settings: options(Options{MediaResolution: "MEDIA_RESOLUTION_LOW", GenerationConfig: map[string]any{"candidateCount": 1}})},
			`{"generationConfig":{"mediaResolution":"MEDIA_RESOLUTION_LOW","candidateCount":1}}`},
		{"a cache has its own tools", "gemini-3.8-flash", llm.Prompt{Tools: tools, Instructions: []llm.Instruction{{Text: "Be brief"}}, Settings: options(Options{CachedContent: "cachedContents/x"})},
			`{"cachedContent":"cachedContents/x"}`},
		{"schema", "gemini-2.5-flash", llm.Prompt{Output: schema},
			`{"generationConfig":{"responseMimeType":"application/json","responseJsonSchema":{"type":"object","title":"n","additionalProperties":false}}}`},
		{"schema with tools", "gemini-2.5-flash", llm.Prompt{Output: schema, Tools: tools}, ``},
		{"search with tools", "gemini-2.5-flash", llm.Prompt{NativeTools: search, Tools: tools}, ``},
		{"image from a text model", "gemini-3.8-flash", llm.Prompt{WantsImage: true}, ``},
		{"allowed domains", "gemini-3.8-flash", llm.Prompt{NativeTools: []llm.NativeTool{&native.WebSearch{AllowedDomains: []string{"a.com"}}}}, ``},
		{"file search on Google Cloud", "cloud:gemini-3.8-flash", llm.Prompt{NativeTools: []llm.NativeTool{&native.FileSearch{Stores: []string{"s"}}}}, ``},
		{"file search", "gemini-2.5-flash", llm.Prompt{NativeTools: []llm.NativeTool{&native.FileSearch{Stores: []string{"s"}, MaxResults: 3, Filter: `a = "b"`}}},
			`{"tools":[{"fileSearch":{"fileSearchStoreNames":["s"],"topK":3,"metadataFilter":"a = \"b\""}}]}`},
		{"image", "gemini-3.1-flash-image", llm.Prompt{NativeTools: []llm.NativeTool{&native.ImageGeneration{Size: "2048x2048"}}},
			`{"generationConfig":{"responseModalities":["TEXT","IMAGE"],"imageConfig":{"aspectRatio":"1:1","imageSize":"2K"}}}`},
		{"image of an odd size", "gemini-3.1-flash-image", llm.Prompt{NativeTools: []llm.NativeTool{&native.ImageGeneration{Size: "1536x1024"}}}, ``},
		{"image format", "cloud:gemini-3.1-flash-image", llm.Prompt{NativeTools: []llm.NativeTool{&native.ImageGeneration{Size: "2K", AspectRatio: "16:9", Compression: 80}}},
			`{"generationConfig":{"responseModalities":["TEXT","IMAGE"],"imageConfig":{"aspectRatio":"16:9","imageSize":"2K","imageOutputOptions":{"mimeType":"image/jpeg","compressionQuality":80}}}}`},
		{"image format elsewhere", "gemini-3.1-flash-image", llm.Prompt{NativeTools: []llm.NativeTool{&native.ImageGeneration{Format: "png"}}}, ``},
	} {
		req, err := testModel(test.model).request(t.Context(), &test.prompt, false)
		if test.want == "" || err != nil {
			if test.want != "" || !errors.Is(err, llm.ErrUnsupported) {
				t.Errorf("%s: %v", test.name, err)
			}
			continue
		}
		body := req.Body.(map[string]any)
		delete(body, "contents")
		if got := text(body); !same(t, got, test.want) {
			t.Errorf("%s: %s, want %s", test.name, got, test.want)
		}
		if tier := req.Header.Get("X-Vertex-AI-LLM-Shared-Request-Type"); (tier != "") != (test.name == "tier of Google Cloud") {
			t.Errorf("%s: header %q", test.name, tier)
		}
	}
}

func TestBrokenStreams(t *testing.T) {
	const begin = `data: {"candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}` + "\n\n"
	for _, test := range []struct {
		name, answer string
		want         error
	}{
		{"an error", begin + `data: {"error":{"code":503,"status":"UNAVAILABLE","message":"overloaded"}}` + "\n\n", llm.ErrOverloaded},
		{"no end", begin, llm.ErrBadResponse},
		{"not JSON", begin + "data: {\n\n", llm.ErrBadResponse},
	} {
		w := &web{answer: test.answer}
		m := testClient(w).Model("gemini-3.8-flash")
		_, err := llm.Collect(m.Stream(t.Context(), ask("", "hi")))
		e, ok := errors.AsType[*llm.APIError](err)
		if !ok || !errors.Is(err, test.want) || e.Status != 0 || e.Model != "gemini-3.8-flash" {
			t.Errorf("%s: %#v", test.name, err)
		}
	}

	// The consumer may stop at any event.
	w := &web{answer: begin + "data: " + okAnswer + "\n\n"}
	m := testClient(w).Model("gemini-3.8-flash")
	for stop := range 6 {
		n := 0
		for range m.Stream(t.Context(), ask("", "hi")) {
			if n++; n > stop {
				break
			}
		}
	}
}

func TestClassify(t *testing.T) {
	for _, test := range []struct {
		status int
		body   string
		want   error
		after  time.Duration
	}{
		{429, `{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"slow down","details":[{"retryDelay":"32s"}]}}`, llm.ErrRateLimited, 32 * time.Second},
		{429, `{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"violations":[{"quotaId":"GenerateRequestsPerDayPerProject"}]}]}}`, llm.ErrQuota, 0},
		{400, `{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"The input token count (2000000) exceeds the maximum"}}`, llm.ErrContextTooLong, 0},
		{400, `{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"bad field"}}`, llm.ErrInvalidRequest, 0},
		{400, `{"error":{"code":400,"status":"FAILED_PRECONDITION","message":"Enable billing"}}`, llm.ErrQuota, 0},
		{403, `{"error":{"code":403,"status":"PERMISSION_DENIED"}}`, llm.ErrAuth, 0},
		{404, `[{"error":{"code":404,"status":"NOT_FOUND"}}]`, llm.ErrNotFound, 0},
		{502, `<html>Bad gateway</html>`, llm.ErrOverloaded, 0},
	} {
		w := &web{status: test.status, answer: test.body}
		_, err := testClient(w).Model("gemini-3.8-flash").Generate(t.Context(), ask("", "hi"))
		e, ok := errors.AsType[*llm.APIError](err)
		if !ok || !errors.Is(err, test.want) || e.RetryAfter != test.after || e.Status != test.status {
			t.Errorf("%s: %#v", test.body, err)
		}
	}
}

func TestLocate(t *testing.T) {
	texts := []*llm.TextPart{{Text: "Grün ist gut. "}, {Text: "Blau ist gut."}}
	for _, test := range []struct {
		segment    segment
		part       int // -1 if there is none
		start, end int
	}{
		{segment{0, 14, "Grün ist gut."}, 0, 0, 14},
		{segment{15, 28, "Blau ist gut."}, 1, 0, 13},  // counted from the start of all text
		{segment{0, 13, "Blau ist gut."}, 1, 0, 13},   // counted from the start of the part
		{segment{99, 120, "Blau ist gut."}, 1, 0, 13}, // wrong, but found
		{segment{99, 120, "ist gut"}, -1, 0, 0},       // could be either
		{segment{0, 5, "Rot"}, -1, 0, 0},
		{segment{}, -1, 0, 0},
	} {
		part, start, end := locate(texts, test.segment)
		if test.part < 0 {
			if part != nil {
				t.Errorf("%+v is in %q", test.segment, part.Text)
			}
			continue
		}
		if part != texts[test.part] || start != test.start || end != test.end {
			t.Errorf("%+v: %v %d %d", test.segment, part, start, end)
		}
	}
	if part, start, end := locate(texts[:1], segment{0, 5, "Rot"}); part != texts[0] || start != 0 || end != 0 {
		t.Error("a source of the only text is lost")
	}
}

func TestImages(t *testing.T) {
	const picture, draft = `{"inlineData":{"mimeType":"image/png","data":"YWJj"}}`, `{"inlineData":{"mimeType":"image/png","data":"ZHJhZnQ="},"thought":true}`
	w := &web{answer: `{"candidates":[{"content":{"parts":[` + draft + `,` + picture + `]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":1290,"candidatesTokensDetails":[{"modality":"IMAGE","tokenCount":1290}]}}`}
	m := testClient(w).Images("gemini-3.1-flash-image")
	settings := llm.Settings{Extra: []llm.ProviderOptions{&Options{Safety: []SafetySetting{{Category: "C", Threshold: "T"}}}}}
	r, err := m.Images(t.Context(), &imagegen.Request{
		Prompt: "Add a hat", Input: []*llm.File{{Data: []byte("abc"), MediaType: "image/png"}}, Size: "2K", AspectRatio: "16:9", Settings: settings,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Images) != 1 || string(r.Images[0].File.Data) != "abc" || r.Usage.Details["output_image_tokens"] != 1290 {
		t.Errorf("%+v", r)
	}
	const want = `{"contents":[{"role":"user","parts":[{"text":"Add a hat"},{"inlineData":{"data":"YWJj","mimeType":"image/png"}}]}],
		"safetySettings":[{"category":"C","threshold":"T"}],
		"generationConfig":{"responseModalities":["IMAGE"],"imageConfig":{"aspectRatio":"16:9","imageSize":"2K"}}}`
	if !same(t, w.body, want) {
		t.Error(w.body)
	}
	if len(settings.Extra) != 1 {
		t.Error("the settings of the caller were changed")
	}

	for answer, want := range map[string]error{
		`{"candidates":[{"finishReason":"NO_IMAGE","finishMessage":"cannot draw that"}]}`: llm.ErrBadResponse,
		`{"candidates":[{"finishReason":"IMAGE_SAFETY"}]}`:                                llm.ErrContentFiltered,
		`{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}`:                         llm.ErrContentFiltered,
	} {
		w.answer = answer
		if _, err := m.Images(t.Context(), &imagegen.Request{Prompt: "x"}); !errors.Is(err, want) {
			t.Errorf("%s: %v", answer, err)
		}
	}
	for _, r := range []imagegen.Request{{Count: 2}, {Mask: &llm.File{}}, {Quality: "high"}, {Background: "transparent"}, {Size: "100x100"}} {
		if _, err := m.Images(t.Context(), &r); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%+v: %v", r, err)
		}
	}
	if _, err := testClient(w).Images("gemini-3.8-flash").Images(t.Context(), &imagegen.Request{}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}

func TestPredictedEmbeddings(t *testing.T) {
	w := &web{answer: `{"predictions":[{"embeddings":{"values":[0.5,1],"statistics":{"token_count":4}}},{"embeddings":{"values":[1,0],"statistics":{"token_count":3}}}]}`}
	c := cloud(w.client())
	m := c.Embeddings("text-embedding-005")
	r, err := m.Embed(t.Context(), &embedding.Request{Texts: []string{"a", "b"}, Purpose: embedding.ForDocument, Dimensions: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Vectors) != 2 || r.Vectors[0][0] != 0.5 || r.Usage.InputTokens != 7 {
		t.Errorf("%+v", r)
	}
	const want = `{"instances":[{"content":"a","task_type":"RETRIEVAL_DOCUMENT"},{"content":"b","task_type":"RETRIEVAL_DOCUMENT"}],
		"parameters":{"autoTruncate":false,"outputDimensionality":2}}`
	if !same(t, w.body, want) || !strings.HasSuffix(w.request.URL.Path, "/models/text-embedding-005:predict") {
		t.Error(w.request.URL, w.body)
	}
	for name, most := range map[string]int{"gemini-embedding-001": 1, "text-embedding-005": 5, "gemini-embedding-2": 100} {
		if got := c.Embeddings(name).Info().MaxInputs; got != most {
			t.Errorf("%s takes %d texts at once, want %d", name, got, most)
		}
	}
}

// The purpose of a text goes into the text for models that read it there.
func TestEmbeddingPurpose(t *testing.T) {
	w := &web{answer: `{"embeddings":[{"values":[1]}]}`}
	for model, want := range map[string]string{
		"gemini-embedding-2":   `{"requests":[{"model":"models/gemini-embedding-2","content":{"parts":[{"text":"task: search result | query: a"}]}}]}`,
		"gemini-embedding-001": `{"requests":[{"model":"models/gemini-embedding-001","taskType":"RETRIEVAL_QUERY","content":{"parts":[{"text":"a"}]}}]}`,
	} {
		_, err := testClient(w).Embeddings(model).Embed(t.Context(), &embedding.Request{Texts: []string{"a"}, Purpose: embedding.ForQuery})
		if err != nil || !same(t, w.body, want) {
			t.Error(err, w.body)
		}
	}
}

// The answers follow the documentation; there is no recording of them.
func TestTranscribe(t *testing.T) {
	w := &web{answer: `{"id":"i1","status":"completed","steps":[{"content":[{"type":"text","text":"Hello there.","annotations":[
		{"type":"word_info","text":"Hello","speaker":"A","language_code":"en","start_offset":"0.100s","end_offset":"0.5s"},
		{"type":"word_info","text":"there.","speaker":"B","language_code":"en","start_offset":"0.6s","end_offset":"1.2s"}]}]}],
		"usage":{"total_input_tokens":40,"total_output_tokens":5,"input_tokens_by_modality":[{"modality":"audio","tokens":38}]}}`}
	m := testClient(w).Transcription("gemini-transcribe-1")
	audio := &llm.File{Data: []byte("abc"), MediaType: "audio/wav"}
	r, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio, Language: "en", Keywords: []string{"Dachs"}, Timestamps: true, Diarize: true})
	if err != nil {
		t.Fatal(err)
	}
	if r.Text != "Hello there." || r.Language != "en" || len(r.Words) != 2 || r.Words[0].Start != 100*time.Millisecond || r.Words[1].Speaker != "B" || r.Usage.InputAudioTokens != 38 {
		t.Errorf("%+v", r)
	}
	const want = `{"model":"gemini-transcribe-1","store":false,"input":[{"type":"audio","mime_type":"audio/wav","data":"YWJj"}],
		"generation_config":{"transcription_config":{"language_codes":["en"],"custom_vocabulary":["Dachs"],
			"mode":{"type":"verbatim","timestamp_granularities":["word"],"diarization_mode":"speaker"}}}}`
	if !same(t, w.body, want) || w.request.URL.Path != "/v1beta/interactions" {
		t.Error(w.request.URL, w.body)
	}
	if r, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio, Diarize: true}); err != nil || len(r.Segments) != 2 || r.Words != nil {
		t.Errorf("%+v %v", r, err)
	}
	w.answer = `{"status":"failed"}`
	if _, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio}); !errors.Is(err, llm.ErrBadResponse) {
		t.Error(err)
	}
	for _, m := range []transcribe.Model{m, cloud(w.client()).Transcription("gemini-transcribe-1")} {
		if _, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio, Prompt: "Names"}); !errors.Is(err, llm.ErrUnsupported) {
			t.Error(err)
		}
	}
}

// Signatures that come without text, or after it, are not lost.
func TestLateSignatures(t *testing.T) {
	w := &web{}
	for _, chunk := range []string{
		`{"text":"Hm","thought":true}`, `{"text":"","thought":true,"thoughtSignature":"s1"}`,
		`{"text":"Hel"}`, `{"text":"lo"}`, `{"text":"","thoughtSignature":"s2"}`,
		`{"functionCall":{"name":"a","args":{"x":1}}}`,
		`{"text":"","thoughtSignature":"s3"}`,
	} {
		w.answer += `data: {"candidates":[{"content":{"parts":[` + chunk + `]}}]}` + "\n\n"
	}
	w.answer += `data: {"candidates":[{"finishReason":"STOP"}]}` + "\n\n"
	c := testClient(w)
	r := answer(t, c.Model("gemini-3.8-flash"), ask("", "hi"))
	if r.FinishReason != llm.FinishToolCalls || r.Text() != "Hello" || r.ToolCalls()[0].CallID == "" {
		t.Errorf("%+v", r)
	}
	r.ToolCalls()[0].CallID = "1"
	const want = `[{"text":"Hm","thought":true,"thoughtSignature":"s1"},{"text":"Hello","thoughtSignature":"s2"},
		{"functionCall":{"name":"a","id":"1","args":{"x":1}},"thoughtSignature":"` + noSignature + `"},{"text":"","thoughtSignature":"s3"}]`
	if got := text(c.model("gemini-3.8-flash").modelParts(r)); !same(t, got, want) {
		t.Error(got)
	}
}

func TestCountTokensAPI(t *testing.T) {
	w := &web{answer: `{"totalTokens":7}`}
	n, err := testClient(w).Model("gemini-3.8-flash").(llm.TokenCounter).CountTokens(t.Context(), ask("Be brief", "hi"))
	const want = `{"generateContentRequest":{"model":"models/gemini-3.8-flash","contents":[{"role":"user","parts":[{"text":"hi"}]}],
		"systemInstruction":{"role":"user","parts":[{"text":"Be brief"}]}}}`
	if err != nil || n != 7 || !same(t, w.body, want) || !strings.HasSuffix(w.request.URL.Path, "/models/gemini-3.8-flash:countTokens") {
		t.Error(n, err, w.request.URL, w.body)
	}
	n, err = testClient(w).Embeddings("gemini-embedding-2").(embedding.TokenCounter).CountTokens(t.Context(), "hi")
	if err != nil || n != 7 || !same(t, w.body, `{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`) {
		t.Error(n, err, w.body)
	}
}
