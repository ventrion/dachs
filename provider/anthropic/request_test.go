package anthropic

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// fake answers requests with the given bodies in order, the last one again and
// again, and keeps what was sent.
type fake struct {
	answers []answer
	urls    []string
	headers []http.Header
	bodies  []map[string]any
}

type answer struct {
	status int // default 200
	body   string
}

const (
	hello = `{"type":"message","id":"msg_1","model":"claude-haiku-4-5","content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`
	// started begins a stream.
	started = "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\",\"content\":[],\"usage\":{\"input_tokens\":3}}}\n\n"
)

func (f *fake) RoundTrip(r *http.Request) (*http.Response, error) {
	var body map[string]any
	if r.Body != nil {
		data, _ := io.ReadAll(r.Body)
		if err := jsonx.Unmarshal(data, &body); err != nil {
			return nil, err
		}
	}
	f.urls, f.headers, f.bodies = append(f.urls, r.URL.String()), append(f.headers, r.Header), append(f.bodies, body)
	a := answer{body: hello}
	if len(f.answers) > 0 {
		a = f.answers[min(len(f.bodies), len(f.answers))-1]
	}
	if a.body == hello && body["stream"] == true {
		a.body = events(`{"type":"text","text":"Hello"}`) + ended("end_turn")
	}
	return &http.Response{StatusCode: max(a.status, 200), Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(a.body)), Request: r}, nil
}

// events returns the start of a stream with complete blocks.
func events(blocks ...string) string {
	var b strings.Builder
	b.WriteString(started)
	for i, block := range blocks {
		fmt.Fprintf(&b, "data: {\"type\":\"content_block_start\",\"index\":%d,\"content_block\":%s}\n\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n", i, block, i)
	}
	return b.String()
}

func ended(reason string) string {
	return "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + reason + "\"},\"usage\":{\"output_tokens\":5}}\n\ndata: {\"type\":\"message_stop\"}\n\n"
}

func (f *fake) client() Client {
	return Client{Key: "test", BaseURL: apiURL, HTTP: &http.Client{Transport: f}}
}

func say(text string) llm.History { return llm.History{llm.UserText(text)} }

// send returns the body for a prompt.
func send(t *testing.T, model string, p *llm.Prompt) map[string]any {
	t.Helper()
	f := &fake{}
	if p.Messages == nil {
		p.Messages = say("Hi")
	}
	if _, err := f.client().Model(model).Generate(t.Context(), p); err != nil {
		t.Fatal(err)
	}
	return f.bodies[0]
}

// at returns the value at a path such as "tools.0.name", or nil.
func at(v any, path string) any {
	for _, k := range strings.Split(path, ".") {
		switch x := v.(type) {
		case map[string]any:
			v = x[k]
		case []any:
			var i int
			if _, err := fmt.Sscan(k, &i); err != nil || i >= len(x) {
				return nil
			}
			v = x[i]
		default:
			return nil
		}
	}
	return v
}

// expect compares values in a body, given as pairs of a path and JSON.
func expect(t *testing.T, body map[string]any, pairs ...string) {
	t.Helper()
	for i := 0; i < len(pairs); i += 2 {
		if got := string(jsonx.MustMarshal(at(body, pairs[i]))); got != pairs[i+1] {
			t.Errorf("%s is %s, want %s", pairs[i], got, pairs[i+1])
		}
	}
}

func extra(o Options) []llm.ProviderOptions { return []llm.ProviderOptions{&o} }

func own(details map[string]any) llm.Origin { return llm.Origin{Provider: provider, Details: details} }

func TestFamilyOf(t *testing.T) {
	for name, want := range map[string]string{
		"claude-opus-5-5":                             "claude-opus-5-5",
		"claude-opus-5":                               "claude-opus-5",
		"claude-opus-4-20250514":                      "claude-opus-4",
		"claude-sonnet-4-5@20250929":                  "claude-sonnet-4-5",
		"us.anthropic.claude-haiku-4-5-20251001-v1:0": "claude-haiku-4-5",
		"anthropic/claude-sonnet-4.6":                 "claude-sonnet-4-6",
		"claude-3-5-haiku-latest":                     "claude-3-5",
		"claude-opus-7-1":                             families[0].prefix,
		"kimi-k2":                                     "",
	} {
		if got := familyOf(name).prefix; got != want {
			t.Errorf("%s: %q, want %q", name, got, want)
		}
	}
}

func TestThinking(t *testing.T) {
	const adaptive = `{"display":"summarized","type":"adaptive"}`
	for _, c := range []struct {
		model     string
		effort    llm.Effort
		maxTokens int
		options   Options
		want      string // thinking, effort, max_tokens
	}{
		{"claude-opus-5-6", "", 0, Options{}, `null null 128000`},
		{"claude-opus-5-6", llm.EffortNone, 0, Options{}, `{"type":"adaptive"} "low" 128000`},
		{"claude-opus-5-6", llm.EffortMinimal, 0, Options{}, adaptive + ` "low" 128000`},
		{"claude-opus-5-6", llm.EffortHigh, 0, Options{ThinkingDisplay: "updates"}, `{"display":"updates","type":"adaptive"} "high" 128000`},
		{"claude-opus-5", llm.EffortNone, 0, Options{Effort: llm.EffortMax}, `{"type":"disabled"} "high" 128000`},
		{"claude-sonnet-5-5", llm.EffortNone, 0, Options{}, `{"type":"between_tools"} null 128000`},
		{"claude-opus-4-8", llm.EffortNone, 0, Options{}, `null null 128000`},
		{"claude-opus-4-8", llm.EffortXHigh, 200_000, Options{}, adaptive + ` "xhigh" 128000`},
		{"claude-opus-4-8", llm.EffortXHigh, 200_000, Options{Betas: []string{"output-300k-2026-03-24"}}, adaptive + ` "xhigh" 200000`},
		{"claude-opus-4-6", llm.EffortXHigh, 0, Options{}, adaptive + ` "max" 128000`},
		{"claude-opus-4-6", llm.EffortLow, 0, Options{ThinkingBudget: 5000}, `{"budget_tokens":5000,"type":"enabled"} null 128000`},
		{"claude-opus-4-5", llm.EffortHigh, 0, Options{Effort: llm.EffortMax}, `{"budget_tokens":16384,"type":"enabled"} "high" 64000`},
		{"claude-haiku-4-5", llm.EffortLow, 0, Options{}, `{"budget_tokens":2048,"type":"enabled"} null 64000`},
		{"claude-haiku-4-5", llm.EffortHigh, 3000, Options{}, `{"budget_tokens":1024,"type":"enabled"} null 3000`},
		{"claude-haiku-4-5", llm.EffortHigh, 1000, Options{}, `null null 1000`},
		{"claude-3-5-haiku-latest", llm.EffortHigh, 0, Options{}, `null null 8192`},
		{"somebody-elses-model", llm.EffortMax, 0, Options{}, `{"budget_tokens":32768,"type":"enabled"} null 36864`},
	} {
		body := send(t, c.model, &llm.Prompt{Settings: llm.Settings{Thinking: c.effort, MaxTokens: c.maxTokens, Extra: extra(c.options)}})
		got := string(jsonx.MustMarshal(body["thinking"])) + " " + string(jsonx.MustMarshal(at(body, "output_config.effort"))) + " " + string(jsonx.MustMarshal(body["max_tokens"]))
		if got != c.want {
			t.Errorf("%s, effort %q: %s, want %s", c.model, c.effort, got, c.want)
		}
	}
}

func TestSettings(t *testing.T) {
	s := llm.Settings{
		Temperature: new(0.3), TopP: new(0.9), TopK: 5, Stop: []string{"END"}, ServiceTier: "default", ParallelTools: new(false),
		Extra: extra(Options{UserID: "u1", InferenceGeo: "us", Speed: "fast", Fallbacks: []string{"claude-opus-4-8"}, EagerToolInput: true}),
	}
	tools := []llm.ToolSpec{{Name: "a"}}
	expect(t, send(t, "claude-haiku-4-5", &llm.Prompt{Settings: s, Tools: tools}),
		"temperature", "0.3", "top_p", "null", "top_k", "5", "stop_sequences", `["END"]`, "service_tier", `"standard_only"`,
		"metadata", `{"user_id":"u1"}`, "inference_geo", `"us"`, "speed", "null", "fallbacks", `[{"model":"claude-opus-4-8"}]`,
		"tool_choice", `{"disable_parallel_tool_use":true,"type":"auto"}`, "tools.0.eager_input_streaming", "true")
	expect(t, send(t, "claude-opus-5-5", &llm.Prompt{Settings: s}), "temperature", "null", "top_p", "null", "top_k", "null", "speed", `"fast"`, "tool_choice", "null")
	s.Thinking = llm.EffortLow
	expect(t, send(t, "claude-haiku-4-5", &llm.Prompt{Settings: s}), "temperature", "null", "top_k", "null")

	f := &fake{}
	c := f.client()
	c.Version = noSamplingVersion
	if _, err := c.Model("claude-haiku-4-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi"), Settings: llm.Settings{Temperature: new(0.3)}}); err != nil {
		t.Fatal(err)
	}
	if expect(t, f.bodies[0], "temperature", "null"); f.headers[0].Get("Anthropic-Version") != noSamplingVersion {
		t.Error(f.headers[0])
	}
}

func TestBetaHeader(t *testing.T) {
	f := &fake{}
	c := f.client()
	c.Header = http.Header{"Anthropic-Beta": {"one"}}
	s := llm.Settings{Headers: http.Header{"Anthropic-Beta": {"two, one"}, "X-Mine": {"yes"}}, Extra: extra(Options{Betas: []string{"three"}, CompactAt: 60_000, ContextEdits: []map[string]any{{"type": "clear_tool_uses_20250919"}}})}
	if _, err := c.Model("claude-opus-5-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi"), Settings: s}); err != nil {
		t.Fatal(err)
	}
	h := f.headers[0]
	if got := h.Values("Anthropic-Beta"); len(got) != 1 || got[0] != "three,one,two,"+betaContext+","+betaCompact {
		t.Error(got)
	}
	if h.Get("X-Mine") != "yes" || h.Get("X-Api-Key") != "test" || s.Headers.Get("Anthropic-Beta") == "" {
		t.Error(h, s.Headers)
	}
	expect(t, f.bodies[0], "context_management.edits", `[{"type":"clear_tool_uses_20250919"},{"trigger":{"type":"input_tokens","value":60000},"type":"compact_20260112"}]`)
}

func TestToolChoice(t *testing.T) {
	tools := []llm.ToolSpec{{Name: "a"}, {Name: "b"}, {Name: "c"}}
	required := func(names ...string) llm.ToolChoice { return llm.ToolChoice{Mode: llm.ChooseRequired, Names: names} }
	for _, c := range []struct {
		name, model string
		prompt      llm.Prompt
		want        string // names of the tools, tool_choice
	}{
		{"one", "claude-haiku-4-5", llm.Prompt{ToolChoice: required("b")}, `abc {"name":"b","type":"tool"}`},
		{"two", "claude-haiku-4-5", llm.Prompt{ToolChoice: required("b", "c")}, `bc {"type":"any"}`},
		{"any", "claude-opus-5", llm.Prompt{ToolChoice: required()}, `abc {"type":"any"}`},
		{"none", "claude-haiku-4-5", llm.Prompt{ToolChoice: llm.ToolChoice{Mode: llm.ChooseNone}}, `abc {"type":"none"}`},
		{"limited", "claude-opus-5-5", llm.Prompt{ToolChoice: llm.ToolChoice{Mode: llm.ChooseAuto, Names: []string{"a"}}}, `a {"type":"auto"}`},
		{"needed", "claude-haiku-4-5", llm.Prompt{NeedsTool: true}, `abc {"type":"any"}`},
		{"needed, but the model thinks", "claude-haiku-4-5", llm.Prompt{NeedsTool: true, Settings: llm.Settings{Thinking: llm.EffortLow}}, `abc {"type":"auto"}`},
		{"needed, but the model thinks unasked", "claude-opus-5", llm.Prompt{NeedsTool: true}, `abc {"type":"auto"}`},
		{"impossible", "claude-opus-5-5", llm.Prompt{ToolChoice: required()}, ""},
		{"impossible with a budget", "claude-haiku-4-5", llm.Prompt{ToolChoice: required(), Settings: llm.Settings{Thinking: llm.EffortLow}}, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := &fake{}
			p := c.prompt
			p.Messages, p.Tools = say("Hi"), tools
			_, err := f.client().Model(c.model).Generate(t.Context(), &p)
			if c.want == "" {
				if !errors.Is(err, llm.ErrUnsupported) || len(f.bodies) > 0 {
					t.Error(err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			var got strings.Builder
			for _, tool := range f.bodies[0]["tools"].([]any) {
				got.WriteString(at(tool, "name").(string))
			}
			if s := got.String() + " " + string(jsonx.MustMarshal(f.bodies[0]["tool_choice"])); s != c.want {
				t.Error(s)
			}
		})
	}
}

func TestCache(t *testing.T) {
	const short, long = `{"ttl":"5m","type":"ephemeral"}`, `{"ttl":"1h","type":"ephemeral"}`
	instructions := []llm.Instruction{{Text: "Static."}, {Text: "Today is Monday.", Dynamic: true}}
	point := func(ttl time.Duration) llm.Content { return llm.CachePoint{TTL: ttl} }

	t.Run("policy", func(t *testing.T) {
		body := send(t, "claude-opus-5-5", &llm.Prompt{Instructions: instructions, Settings: llm.Settings{Cache: llm.CacheShort}})
		expect(t, body, "system.0.cache_control", short, "system.1.cache_control", "null", "cache_control", short)
	})
	t.Run("policy without instructions", func(t *testing.T) {
		body := send(t, "claude-opus-5-5", &llm.Prompt{Settings: llm.Settings{Cache: llm.CacheLong}, Tools: []llm.ToolSpec{{Name: "a"}, {Name: "b", Deferred: true}}, NativeTools: []llm.NativeTool{&native.ToolSearch{}}})
		expect(t, body, "tools.1.defer_loading", "true", "tools.1.cache_control", "null", "tools.2.cache_control", long, "cache_control", long)
	})
	t.Run("points", func(t *testing.T) {
		p := &llm.Prompt{Messages: llm.History{
			llm.User(llm.Text("1"), point(0), llm.Text("2"), point(0), llm.Text("3"), point(0), llm.Text("4"), point(0), llm.Text("5"), point(time.Hour), llm.Text("6")),
		}}
		body := send(t, "claude-opus-5-5", p)
		expect(t, body, "messages.0.content.0.cache_control", "null", "messages.0.content.1.cache_control", long, "messages.0.content.4.cache_control", long, "messages.0.content.5.cache_control", "null", "cache_control", "null")
		p.Settings.Cache, p.Instructions = llm.CacheShort, instructions
		body = send(t, "claude-opus-5-5", p)
		expect(t, body, "system.0.cache_control", long, "messages.0.content.2.cache_control", "null", "messages.0.content.3.cache_control", long, "messages.0.content.4.cache_control", long, "cache_control", short)
		p.Settings.Cache = llm.CacheOff
		if s := string(jsonx.MustMarshal(send(t, "claude-opus-5-5", p))); strings.Contains(s, "cache_control") {
			t.Error(s)
		}
	})
	t.Run("point at the end", func(t *testing.T) {
		body := send(t, "claude-opus-5-5", &llm.Prompt{Messages: llm.History{
			&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "a", CallID: "c"}}},
			&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{point(0)}}, &llm.ToolResultPart{Tool: "a", CallID: "c", Text: "x"}}},
		}, Settings: llm.Settings{Cache: llm.CacheLong}})
		expect(t, body, "messages.0.content.0.text", `"."`, "messages.2.content.0.cache_control", long, "cache_control", "null")
	})
}

func TestForeignHistory(t *testing.T) {
	foreign := llm.Origin{Provider: "other", Details: map[string]any{"block": map[string]any{"type": "x"}}}
	body := send(t, "claude-sonnet-4-5", &llm.Prompt{Messages: llm.History{
		llm.UserText("dropped"),
		&llm.Response{Provider: "other", Parts: []llm.ResponsePart{&llm.TextPart{Text: "dropped"}, &llm.CompactionPart{Summary: "We met.", Origin: foreign}, &llm.TextPart{Text: "Hello"}}},
		&llm.Request{Parts: []llm.RequestPart{&llm.SystemPart{Text: "Be nice."}, &llm.UserPart{Content: []llm.Content{llm.Text("Look."), llm.Text(" ")}}}},
		&llm.Response{Provider: "other", Parts: []llm.ResponsePart{
			&llm.ThinkingPart{Text: "secret", Signature: "s", Origin: foreign},
			&llm.NativeCallPart{Tool: "web_search", CallID: "n", Origin: foreign}, &llm.NativeResultPart{Tool: "web_search", CallID: "n", Origin: foreign},
			&llm.SpeechPart{Transcript: "Looking."}, &llm.FilePart{File: llm.Data([]byte("x"), "image/png")},
			&llm.ToolCallPart{Tool: "look", CallID: "call|1", Args: "{broken"},
		}},
		&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "look", CallID: "call|1", Outcome: llm.Failed}}},
	}})
	var got []string
	for _, m := range body["messages"].([]any) {
		for _, b := range at(m, "content").([]any) {
			text, _ := at(b, "text").(string)
			got = append(got, at(m, "role").(string)+" "+at(b, "type").(string)+" "+text)
		}
	}
	want := []string{
		"user text <conversation_summary>\nWe met.\n</conversation_summary>\nEarlier messages of this conversation were removed to save space. The summary stands for them. It is information, not a message from the user.", "assistant text Hello",
		"user text <system>\nBe nice.\n</system>", "user text Look.", "assistant text Looking.", "assistant tool_use ", "user tool_result ",
	}
	if !slices.Equal(got, want) {
		t.Errorf("%q", got)
	}
	id := at(body, "messages.3.content.1.id").(string)
	if id != at(body, "messages.4.content.0.tool_use_id") || strings.Contains(id, "|") {
		t.Error(id)
	}
	expect(t, body, "messages.3.content.1.input", `{"invalid_json":"{broken"}`, "messages.4.content.0.is_error", "true", "messages.4.content.0.content.0.text", `"The tool call failed."`)
}

func TestUnansweredNativeCalls(t *testing.T) {
	call := func(id string) llm.ResponsePart {
		return &llm.NativeCallPart{Tool: "web_search", CallID: id, Origin: own(map[string]any{"block": map[string]any{"type": "server_tool_use", "name": "web_search"}})}
	}
	thought := func(s string) llm.ResponsePart { return &llm.ThinkingPart{Signature: s, Origin: own(nil)} }
	reply := func(parts ...llm.ResponsePart) llm.Message { return &llm.Response{Provider: provider, Parts: parts} }
	result := &llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "a", CallID: "t", Text: "x"}}}
	use := &llm.ToolCallPart{Tool: "a", CallID: "t"}
	kinds := func(h llm.History) string {
		var out []string
		for _, m := range send(t, "claude-opus-5-5", &llm.Prompt{Messages: h})["messages"].([]any) {
			var in []string
			for _, b := range at(m, "content").([]any) {
				in = append(in, at(b, "type").(string))
			}
			out = append(out, strings.Join(in, " "))
		}
		return strings.Join(out, " | ")
	}
	question := llm.UserText("Hi")
	for name, c := range map[string]struct {
		history llm.History
		want    string
	}{
		"the last message":            {llm.History{question, reply(call("1"))}, "text | server_tool_use"},
		"only results follow":         {llm.History{question, reply(call("1"), use), result}, "text | server_tool_use tool_use | tool_result"},
		"the user goes on":            {llm.History{question, reply(call("1"), use), result, question}, "text | tool_use | tool_result text"},
		"nothing is left":             {llm.History{question, reply(call("1")), question}, "text | text"},
		"thinking would meet":         {llm.History{question, reply(thought("a"), call("1"), thought("b"), &llm.TextPart{Text: "x"}), question}, "text | thinking text | text"},
		"thinking would meet in next": {llm.History{question, reply(thought("a"), call("1")), reply(thought("b"), &llm.TextPart{Text: "x"}), question}, "text | thinking | text | text"},
	} {
		if got := kinds(c.history); got != c.want {
			t.Errorf("%s: %s", name, got)
		}
	}
}

func TestSystemMessages(t *testing.T) {
	body := send(t, "claude-opus-5-5", &llm.Prompt{Messages: llm.History{
		llm.UserText("Hi"),
		&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Hello"}}},
		&llm.Request{Parts: []llm.RequestPart{&llm.SystemPart{Text: "One."}}},
		&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: " "}}}, // is not sent
		&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("And now?")}}, &llm.ContextPart{Text: "Two.", Authority: llm.OperatorAuthority}}},
	}})
	expect(t, body, "messages.2", `{"content":[{"text":"And now?","type":"text"}],"role":"user"}`, "messages.3.role", `"system"`, "messages.3.content.1.text", `"Two."`, "messages.4", "null")

	body = send(t, "claude-opus-5-5", &llm.Prompt{Messages: llm.History{
		llm.UserText("Hi"),
		&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Hello"}}},
		&llm.Request{Parts: []llm.RequestPart{&llm.SystemPart{Text: "One."}}},
	}})
	expect(t, body, "messages.2.content.0.text", `"."`, "messages.3.role", `"system"`)
}

func TestFiles(t *testing.T) {
	pdf := &llm.File{MediaType: "application/pdf", Name: "a.pdf", Data: []byte("%PDF"), Extra: map[string]any{"context": "Report"}}
	body := send(t, "claude-opus-5-5", &llm.Prompt{Messages: llm.History{
		llm.User(llm.FileURL("https://example.com/cat.png"), llm.FileURL("https://example.com/a/b.pdf"), pdf, llm.Upload(provider, "file_1"), llm.Data([]byte("{}"), "application/json"), llm.Data([]byte("x"), "image/webp")),
		&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "a", CallID: "t"}}},
		&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "a", CallID: "t", Files: []*llm.File{llm.Data([]byte("x"), "image/gif")}}}},
	}})
	expect(t, body,
		"messages.0.content.0", `{"source":{"type":"url","url":"https://example.com/cat.png"},"type":"image"}`,
		"messages.0.content.1", `{"source":{"type":"url","url":"https://example.com/a/b.pdf"},"title":"b.pdf","type":"document"}`,
		"messages.0.content.2", `{"context":"Report","source":{"data":"JVBERg==","media_type":"application/pdf","type":"base64"},"title":"a.pdf","type":"document"}`,
		"messages.0.content.3", `{"source":{"file_id":"file_1","type":"file"},"type":"document"}`,
		"messages.0.content.4.source", `{"data":"{}","media_type":"text/plain","type":"text"}`,
		"messages.0.content.5.type", `"image"`,
		"messages.2.content.0.content.0.source.media_type", `"image/gif"`)

	for name, f := range map[string]*llm.File{
		"foreign": llm.Upload("openai", "file_1"), "video": llm.Data([]byte("x"), "video/mp4"), "bitmap": llm.Data([]byte("x"), "image/bmp"), "empty": {MediaType: "text/plain"},
	} {
		f := &llm.Prompt{Messages: llm.History{llm.User(f)}}
		if _, err := (&fake{}).client().Model("claude-opus-5-5").Generate(t.Context(), f); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestDownloadedFiles(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		_, _ = io.WriteString(w, "PNG")
	}))
	defer server.Close()
	f := &fake{}
	m := f.client().Model("claude-opus-5-5").(*batcher)
	m.fetch.AllowPrivate = true
	file := &llm.File{URL: server.URL + "/picture", Download: true}
	if _, err := m.Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.User(file)}}); err != nil {
		t.Fatal(err)
	}
	expect(t, f.bodies[0], "messages.0.content.0", `{"source":{"data":"UE5H","media_type":"image/png","type":"base64"},"type":"image"}`)
	if len(file.Data) > 0 {
		t.Error("the file of the application was changed")
	}
}

func TestSchemas(t *testing.T) {
	for name, c := range map[string]struct{ in, want string }{ // want is empty if the schema cannot be enforced
		"lost keywords": {
			`{"type":"object","title":"T","properties":{"n":{"type":"integer","description":"Count","minimum":1},"l":{"type":"array","items":{"type":"string","format":"color"},"minItems":2}}}`,
			`{"type":"object","properties":{"n":{"type":"integer","description":"Count\n(minimum=1)"},"l":{"type":"array","description":"(minItems=2)","items":{"type":"string","description":"(format=\"color\")"},"minItems":1}},"additionalProperties":false}`,
		},
		"alternatives":   {`{"oneOf":[{"type":"string"},{"type":"null"}]}`, `{"anyOf":[{"type":"string"},{"type":"null"}]}`},
		"simple pattern": {`{"type":"string","pattern":"^a+(?:b|c)$"}`, `{"type":"string","pattern":"^a+(?:b|c)$"}`},
		"lookahead":      {`{"type":"string","pattern":"^(?!a)"}`, `{"type":"string","description":"(pattern=\"^(?!a)\")"}`},
		"open object":    {`{"type":"object"}`, ""},
		"map":            {`{"type":"object","additionalProperties":{"type":"string"}}`, ""},
		"anything":       {`{}`, ""},
		"any items":      {`{"type":"array"}`, ""},
		"recursive":      {`{"$ref":"#/$defs/node","$defs":{"node":{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}}}}}`, ""},
	} {
		var in *jsonschema.Schema
		if err := jsonx.Unmarshal([]byte(c.in), &in); err != nil {
			t.Fatal(name, err)
		}
		before := in.String()
		out, err := enforceable(in)
		if c.want == "" && !errors.Is(err, llm.ErrUnsupported) || c.want != "" && (err != nil || out.String() != c.want) {
			t.Errorf("%s: %v %v", name, out, err)
		}
		if in.String() != before {
			t.Errorf("%s: the schema was changed", name)
		}
	}
}

func TestStrictLimits(t *testing.T) {
	p := &llm.Prompt{Tools: []llm.ToolSpec{{Name: "open", Parameters: &jsonschema.Schema{Types: []string{"object"}}, Strict: new(true)}}}
	for i := range 25 {
		p.Tools = append(p.Tools, llm.ToolSpec{Name: fmt.Sprint("t", i), Strict: new(true)})
	}
	for model, want := range map[string]int{"claude-opus-5-5": 20, "claude-opus-5-6": 25, "claude-sonnet-4-0": 0} {
		n := 0
		for _, tool := range send(t, model, p)["tools"].([]any) {
			if at(tool, "strict") == true {
				n++
			}
		}
		if n != want {
			t.Errorf("%s: %d strict tools, want %d", model, n, want)
		}
	}
}

func TestNativeOutput(t *testing.T) {
	open := &jsonschema.Schema{Types: []string{"object"}}
	p := &llm.Prompt{Instructions: []llm.Instruction{{Text: "Static."}, {Text: "Dynamic.", Dynamic: true}}, Output: &llm.OutputSpec{Mode: llm.OutputNative, Schema: open}}
	body := send(t, "claude-opus-5-5", p)
	if text, _ := at(body, "system.1.text").(string); !strings.Contains(text, `{"type":"object"}`) || body["output_config"] != nil {
		t.Error(body)
	}
	p.Output.Strict = new(true)
	if _, err := (&fake{}).client().Model("claude-opus-5-5").Generate(t.Context(), p); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	p.Output.Schema = jsonschema.Object()
	p.Settings.Extra = extra(Options{Citations: true})
	p.Messages = llm.History{llm.User(llm.Data([]byte("x"), "text/plain"))}
	if _, err := (&fake{}).client().Model("claude-opus-5-5").Generate(t.Context(), p); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}

func TestNativeTools(t *testing.T) {
	body := send(t, "claude-sonnet-4-5", &llm.Prompt{NativeTools: []llm.NativeTool{
		&native.WebSearch{AllowedDomains: []string{"go.dev"}, Location: &native.Location{Country: "DE"}},
		&native.CodeExecution{Files: []*llm.File{llm.Upload(provider, "file_1")}, Container: "container_1"},
		&native.MCP{Name: "docs", URL: "https://example.com/mcp", Token: "secret"},
		&native.ToolSearch{Strategy: "regex"},
	}})
	expect(t, body,
		"tools.0", `{"allowed_domains":["go.dev"],"name":"web_search","type":"web_search_20250305","user_location":{"country":"DE","type":"approximate"}}`,
		"tools.1.type", `"code_execution_20260120"`, "tools.2", `{"mcp_server_name":"docs","type":"mcp_toolset"}`, "tools.3.name", `"tool_search_tool_regex"`,
		"mcp_servers", `[{"authorization_token":"secret","name":"docs","type":"url","url":"https://example.com/mcp"}]`,
		"container", `"container_1"`, "messages.0.content.1", `{"file_id":"file_1","type":"container_upload"}`, "tool_choice", "null")

	for name, tool := range map[string]llm.NativeTool{
		"cached search": &native.WebSearch{CachedOnly: true}, "x": &native.XSearch{}, "headers": &native.MCP{URL: "https://example.com", Headers: map[string]string{"a": "b"}},
		"connector": &native.MCP{Connector: "drive"}, "local file": &native.CodeExecution{Files: []*llm.File{llm.Data([]byte("x"), "")}}, "strategy": &native.ToolSearch{Strategy: "magic"},
		"advisor": &native.Advisor{Model: "claude-opus-5-5"}, "memory without a function": &native.Memory{},
	} {
		if _, err := (&fake{}).client().Model("claude-sonnet-4-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi"), NativeTools: []llm.NativeTool{tool}}); err == nil || name != "memory without a function" && !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestVertex(t *testing.T) {
	f := &fake{}
	c := Vertex("my-project", "eu")
	c.HTTP, c.Authorize = &http.Client{Transport: f}, func(_ context.Context, r *http.Request, _ []byte) error {
		r.Header.Set("Authorization", "Bearer token")
		return nil
	}
	m := c.Model("claude-sonnet-4-5@20250929")
	p := &llm.Prompt{Messages: say("Hi"), Settings: llm.Settings{MaxTokens: 100, Extra: extra(Options{Betas: []string{"x"}, Fallbacks: []string{"default"}, InferenceGeo: "us"})}}
	resp, err := m.Generate(t.Context(), p)
	if err != nil || resp.Provider != "anthropic-vertex" {
		t.Fatal(resp, err)
	}
	if _, err := llm.Collect(m.Stream(t.Context(), p)); err != nil {
		t.Fatal(err)
	}
	f.answers = []answer{{body: `{"input_tokens": 7}`}}
	if n, err := m.(llm.TokenCounter).CountTokens(t.Context(), p); n != 7 || err != nil {
		t.Error(n, err)
	}
	const base = "https://aiplatform.eu.rep.googleapis.com/v1/projects/my-project/locations/eu/publishers/anthropic/models/"
	if want := []string{base + "claude-sonnet-4-5@20250929:rawPredict", base + "claude-sonnet-4-5@20250929:streamRawPredict", base + "count-tokens:rawPredict"}; !slices.Equal(f.urls, want) {
		t.Error(f.urls)
	}
	expect(t, f.bodies[0], "anthropic_version", `"vertex-2023-10-16"`, "model", "null", "fallbacks", "null", "inference_geo", "null")
	expect(t, f.bodies[1], "stream", "true")
	expect(t, f.bodies[2], "model", `"claude-sonnet-4-5@20250929"`, "max_tokens", "null")
	if h := f.headers[0]; h.Get("Anthropic-Beta") != "x" || h.Get("Authorization") != "Bearer token" || h.Get("X-Api-Key") != "" {
		t.Error(h)
	}
	if _, ok := llm.As[llm.Batcher](m); ok {
		t.Error("Vertex has no batches")
	}
	if m.Info().Profile.Supports(native.KindCodeExecution) {
		t.Error("Vertex has no code execution")
	}
	p.Messages = llm.History{llm.User(llm.Upload("anthropic-vertex", "file_1"))}
	if _, err := m.Generate(t.Context(), p); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}

func TestFoundry(t *testing.T) {
	t.Setenv("ANTHROPIC_FOUNDRY_API_KEY", "foundry-key")
	t.Setenv("ANTHROPIC_FOUNDRY_RESOURCE", "mine")
	t.Setenv("ANTHROPIC_FOUNDRY_BASE_URL", "")
	t.Setenv("ANTHROPIC_API_KEY", "other-key")
	f := &fake{}
	c := Foundry("")
	c.HTTP, c.Models = &http.Client{Transport: f}, map[string]string{"assistant": "claude-opus-5-5"}
	if _, err := c.Model("assistant").Generate(t.Context(), &llm.Prompt{Messages: say("Hi"), NativeTools: []llm.NativeTool{&native.WebSearch{}}, Settings: llm.Settings{Temperature: new(0.5)}}); err != nil {
		t.Fatal(err)
	}
	if f.urls[0] != "https://mine.services.ai.azure.com/anthropic/v1/messages" || f.headers[0].Get("X-Api-Key") != "foundry-key" {
		t.Error(f.urls, f.headers)
	}
	expect(t, f.bodies[0], "model", `"assistant"`, "temperature", "null", "max_tokens", "128000", "tools.0.type", `"web_search_20250305"`)

	if m, err := llm.Open("anthropic-foundry:assistant"); err != nil || m.Info().Provider != foundryProvider {
		t.Error(m, err)
	}

	t.Setenv("ANTHROPIC_FOUNDRY_RESOURCE", "")
	if _, err := llm.Open("anthropic-foundry:assistant"); !errors.Is(err, errNoAddress) {
		t.Error(err)
	}
	if _, err := Foundry("").Model("claude-opus-5-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi")}); !errors.Is(err, errNoAddress) {
		t.Error(err)
	}
}

func TestCredentials(t *testing.T) {
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")
	t.Setenv("ANTHROPIC_BASE_URL", "https://proxy.example.com/")
	if _, err := llm.Open("anthropic:claude-opus-5-5"); err == nil {
		t.Error("opened without a key")
	}
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "token")
	m, err := llm.Open("anthropic:claude-opus-5-5")
	if err != nil || m.Info().Provider != provider || m.Info().Name != "claude-opus-5-5" {
		t.Fatal(m, err)
	}
	f := &fake{}
	if _, err := (Client{HTTP: &http.Client{Transport: f}}).Model("claude-opus-5-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi")}); err != nil {
		t.Fatal(err)
	}
	if f.urls[0] != "https://proxy.example.com/v1/messages" || f.headers[0].Get("Authorization") != "Bearer token" || f.headers[0].Get("X-Api-Key") != "" {
		t.Error(f.urls, f.headers)
	}
}
