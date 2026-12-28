package xai

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// There are no recordings of xAI's REST API, so these tests follow its
// documentation (December 2026).

// server answers every request the same way and keeps the last one.
type server struct {
	answer string
	status int // 0 means 200
	path   string
	body   map[string]any
}

func (s *server) client() Client { return Client{Key: "test", HTTP: &http.Client{Transport: s}} }

func (s *server) RoundTrip(r *http.Request) (*http.Response, error) {
	data, _ := io.ReadAll(r.Body)
	s.path, s.body = r.URL.String(), nil
	_ = jsonx.Unmarshal(data, &s.body)
	return &http.Response{StatusCode: max(s.status, 200), Header: http.Header{}, Request: r, Body: io.NopCloser(strings.NewReader(s.answer))}, nil
}

const (
	reasoningItem = `{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"I should search."}],"encrypted_content":"secret","status":"completed"}`
	searchItem    = `{"type":"custom_tool_call","id":"ctc_1","call_id":"xs_1","name":"x_keyword_search","input":"{\"query\":\"golang\",\"limit\":3}","status":"completed"}`
	codeItem      = `{"type":"code_interpreter_call","id":"ci_1","code":"print(1)","outputs":[{"type":"logs","logs":"1\n"}],"status":"completed"}`
	messageItem   = `{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Go is fun.[[1]](https://x.com/i/1)","annotations":[{"type":"url_citation","url":"https://x.com/i/1","start_index":10,"end_index":34,"title":"1"}]}]}`

	usage  = `"usage":{"input_tokens":100,"input_tokens_details":{"cached_tokens":64},"output_tokens":20,"output_tokens_details":{"reasoning_tokens":7},"total_tokens":120,"num_sources_used":1,"num_server_side_tools_used":2,"cost_in_usd_ticks":28896000}`
	answer = `{"id":"resp_1","object":"response","created_at":1781829888,"model":"grok-4.7","status":"completed","store":true,"output":[` +
		reasoningItem + "," + searchItem + "," + codeItem + "," + messageItem + `],` + usage + `}`
)

func check(t *testing.T, r *llm.Response) {
	t.Helper()
	if len(r.Parts) != 5 {
		t.Fatalf("%+v", r.Parts)
	}
	thought, search, code, text := r.Parts[0].(*llm.ThinkingPart), r.Parts[1].(*llm.NativeCallPart), r.Parts[2].(*llm.NativeCallPart), r.Parts[4].(*llm.TextPart)
	if thought.Signature != "secret" || thought.Text != "I should search." {
		t.Errorf("%+v", thought)
	}
	if search.Tool != native.KindXSearch || search.CallID != "xs_1" || search.Args != `{"arguments":{"limit":3,"query":"golang"},"tool":"x_keyword_search"}` {
		t.Errorf("%+v", search)
	}
	if code.Tool != native.KindCodeExecution || code.Args != `{"code":"print(1)"}` {
		t.Errorf("%+v", code)
	}
	if len(text.Citations) != 1 || text.Text[text.Citations[0].Start:text.Citations[0].End] != "[[1]](https://x.com/i/1)" {
		t.Errorf("%+v", text)
	}
	if r.Usage.Cost != 0.0028896 || r.Usage.CacheReadTokens != 64 || r.Usage.ThinkingTokens != 7 || r.FinishReason != llm.FinishStop || r.Provider != "xai" {
		t.Errorf("%+v", r)
	}
}

func TestGenerate(t *testing.T) {
	web := &server{answer: answer}
	m := web.client().Model("grok-4.7")
	question := llm.UserText("What do people say about Go?")
	r, err := m.Generate(t.Context(), &llm.Prompt{Messages: llm.History{question}, NativeTools: []llm.NativeTool{&native.XSearch{}, &native.CodeExecution{}}})
	if err != nil {
		t.Fatal(err)
	}
	check(t, r)
	if web.path != "https://api.grok.com/v1/responses" {
		t.Error(web.path)
	}

	// Everything goes back as it came, for the reasoning to make sense.
	if _, err := m.Generate(t.Context(), &llm.Prompt{Messages: llm.History{question, r, llm.UserText("Why?")}}); err != nil {
		t.Fatal(err)
	}
	var want []any
	if err := jsonx.Unmarshal([]byte("["+strings.ReplaceAll(reasoningItem, `,"status":"completed"`, "")+","+searchItem+","+codeItem+","+messageItem+"]"), &want); err != nil {
		t.Fatal(err)
	}
	sent := web.body["input"].([]any)
	if got, want := string(jsonx.MustMarshal(sent[1:len(sent)-1])), string(jsonx.MustMarshal(want)); got != want {
		t.Errorf("sent\n%s, want\n%s", got, want)
	}
}

func TestStream(t *testing.T) {
	var events strings.Builder
	add := func(kind, rest string) {
		events.WriteString("event: " + kind + "\ndata: {\"type\":\"" + kind + "\"," + rest + "}\n\n")
	}
	add("response.created", `"response":{"id":"resp_1","model":"grok-4.7","status":"in_progress","output":[]}`)
	add("response.output_item.added", `"item":{"type":"reasoning","id":"rs_1","summary":[]}`)
	add("response.reasoning_summary_text.delta", `"item_id":"rs_1","summary_index":0,"delta":"I should "`)
	add("response.reasoning_summary_text.delta", `"item_id":"rs_1","summary_index":0,"delta":"search."`)
	add("response.output_item.done", `"item":`+reasoningItem)
	add("response.output_item.added", `"item":`+strings.Replace(searchItem, "completed", "in_progress", 1))
	add("response.output_item.done", `"item":`+searchItem)
	add("response.output_item.added", `"item":{"type":"code_interpreter_call","id":"ci_1","code":"","outputs":[],"status":"in_progress"}`)
	add("response.output_item.done", `"item":`+codeItem)
	add("response.output_item.added", `"item":{"type":"message","id":"msg_1","role":"assistant","content":[]}`)
	add("response.output_text.delta", `"item_id":"msg_1","content_index":0,"delta":"Go is fun."`)
	add("response.output_text.delta", `"item_id":"msg_1","content_index":0,"delta":"[[1]](https://x.com/i/1)"`)
	add("response.output_item.done", `"item":`+messageItem)
	add("response.completed", `"response":`+answer)

	web := &server{answer: events.String()}
	var partial llm.Partial
	var last *llm.Response
	for ev, err := range web.client().Model("grok-4.7").Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}}) {
		if err != nil {
			t.Fatal(err)
		}
		switch ev := ev.(type) {
		case *llm.PartStart:
			if c, ok := ev.Part.(*llm.NativeCallPart); ok && (c.Tool == customTool || c.Args != "") {
				t.Errorf("%+v", c)
			}
		case *llm.PartEnd:
			// What was announced is what comes out in the end.
			if got, ok := partial.Response().Parts[ev.Index].(*llm.NativeCallPart); ok && got.Args != ev.Part.(*llm.NativeCallPart).Args {
				t.Errorf("%+v, not %+v", got, ev.Part)
			}
		case *llm.Finished:
			last = ev.Response
		}
		partial.Add(ev)
	}
	if last == nil {
		t.Fatal("the stream did not finish")
	}
	check(t, last)
}

func TestRequest(t *testing.T) {
	web := &server{answer: answer}
	hello := llm.History{llm.UserText("hi")}
	function := []llm.ToolSpec{{Name: "f", Description: "F."}, {Name: "g"}}
	const input = `"input":[{"content":"hi","role":"user"}]`
	const include = `"include":["reasoning.encrypted_content"]`
	const parameters = `"parameters":{"additionalProperties":false,"type":"object"}`
	for _, x := range []struct {
		name, model string
		prompt      llm.Prompt
		want        string // or empty if it is refused
	}{
		{"settings", "grok-4.7", llm.Prompt{Messages: hello, Settings: llm.Settings{Thinking: llm.EffortNone, Temperature: new(0.0), TopK: 4, MaxTokens: 10, ServiceTier: "priority"}},
			`{` + include + `,` + input + `,"max_output_tokens":10,"model":"grok-4.7","reasoning":{"effort":"low"},"service_tier":"priority","temperature":0,"top_k":4}`},
		{"no thinking", "grok-4.3", llm.Prompt{Messages: hello, Settings: llm.Settings{Thinking: llm.EffortNone}},
			`{` + include + `,` + input + `,"model":"grok-4.3","reasoning":{"effort":"none"}}`},
		{"no choice", "grok-code-fast-1", llm.Prompt{Messages: hello, Settings: llm.Settings{Thinking: llm.EffortHigh}},
			`{` + include + `,` + input + `,"model":"grok-code-fast-1"}`},
		{"options", "grok-4.3", llm.Prompt{Messages: hello, Settings: llm.Settings{Extra: []llm.ProviderOptions{&Options{Store: new(false), CacheKey: "k", MaxTurns: 3, Include: []string{"no_inline_citations"}}}, Body: map[string]any{"user": "u"}}},
			`{"include":["reasoning.encrypted_content","no_inline_citations"],` + input + `,"max_turns":3,"model":"grok-4.3","prompt_cache_key":"k","store":false,"user":"u"}`},
		{"continue", "grok-4.3", llm.Prompt{
			Instructions: []llm.Instruction{{Text: "Be kind."}},
			Messages:     llm.History{llm.UserText("ho"), &llm.Response{ID: "resp_0", Provider: "xai", Parts: []llm.ResponsePart{&llm.TextPart{Text: "?"}}}, llm.UserText("hi")},
			Settings:     llm.Settings{Extra: []llm.ProviderOptions{&Options{PreviousResponse: "auto"}}},
		}, `{` + include + `,` + input + `,"model":"grok-4.3","previous_response_id":"resp_0"}`},
		{"tools", "grok-4.3", llm.Prompt{Messages: hello, Tools: function, NativeTools: []llm.NativeTool{
			&native.WebSearch{BlockedDomains: []string{"a.com"}, ContextSize: "high", Location: &native.Location{Country: "GB"}},
			&native.XSearch{AllowedHandles: []string{"golang"}, From: "2026-01-01", Images: true}, &native.CodeExecution{}, &native.FileSearch{Stores: []string{"c1"}, MaxResults: 3},
			&native.MCP{Name: "docs", URL: "https://example.com/mcp", Token: "t", AllowedTools: []string{"read"}},
		}}, `{"include":["reasoning.encrypted_content","code_interpreter_call.outputs"],` + input + `,"model":"grok-4.3","tool_choice":"auto","tools":[{"filters":{"excluded_domains":["a.com"]},"type":"web_search"},` +
			`{"allowed_x_handles":["golang"],"enable_image_understanding":true,"from_date":"2026-01-01","type":"x_search"},{"type":"code_interpreter"},` +
			`{"max_num_results":3,"type":"file_search","vector_store_ids":["c1"]},{"allowed_tools":["read"],"authorization":"t","server_label":"docs","server_url":"https://example.com/mcp","type":"mcp"},` +
			`{"description":"F.","name":"f",` + parameters + `,"type":"function"},{"description":"","name":"g",` + parameters + `,"type":"function"}]}`},
		{"some tools", "grok-4.3", llm.Prompt{Messages: hello, Tools: function, ToolChoice: llm.ToolChoice{Mode: llm.ChooseAuto, Names: []string{"g"}}},
			`{` + include + `,` + input + `,"model":"grok-4.3","tool_choice":"auto","tools":[{"description":"","name":"g",` + parameters + `,"type":"function"}]}`},
		{"all domains", "grok-4.3", llm.Prompt{Messages: hello, NativeTools: []llm.NativeTool{&native.WebSearch{AllowedDomains: []string{"a.com"}, BlockedDomains: []string{"b.com"}}}}, ""},
		{"container", "grok-4.3", llm.Prompt{Messages: hello, NativeTools: []llm.NativeTool{&native.CodeExecution{Container: "c"}}}, ""},
		{"connector", "grok-4.3", llm.Prompt{Messages: hello, NativeTools: []llm.NativeTool{&native.MCP{Name: "x", Connector: "c"}}}, ""},
		{"no search", "grok-3-mini", llm.Prompt{Messages: hello, NativeTools: []llm.NativeTool{&native.XSearch{}}}, ""},
	} {
		t.Run(x.name, func(t *testing.T) {
			_, err := web.client().Model(x.model).Generate(t.Context(), &x.prompt)
			if x.want == "" {
				if !errors.Is(err, llm.ErrUnsupported) {
					t.Error(err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := string(jsonx.MustMarshal(web.body)); got != x.want {
				t.Errorf("sent\n%s, want\n%s", got, x.want)
			}
			if x.prompt.Settings.Body["tools"] != nil || len(x.prompt.Tools) == 1 {
				t.Error("the prompt was changed")
			}
		})
	}
}

func TestErrors(t *testing.T) {
	for _, x := range []struct {
		status int
		answer string
		kind   error
	}{
		{400, `{"code":"Client specified an invalid argument","error":"Incorrect API key provided: x. You can obtain an API key from https://console.x.ai."}`, llm.ErrAuth},
		{400, `{"code":"Client specified an invalid argument","error":"This model's maximum prompt length is 131072 but the request contains 200000 tokens."}`, llm.ErrContextTooLong},
		{404, `{"code":"Some requested entity was not found","error":"The model x does not exist."}`, llm.ErrNotFound},
	} {
		web := &server{answer: x.answer, status: x.status}
		if _, err := web.client().Model("grok-4.7").Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("hi")}}); !errors.Is(err, x.kind) {
			t.Errorf("%s: %v", x.answer, err)
		}
	}
}

func TestImages(t *testing.T) {
	web := &server{answer: `{"data":[{"b64_json":"iVBORw0KGgo=","mime_type":"image/png"},{}],"usage":{"cost_in_usd_ticks":400000000}}`}
	m := web.client().Images("grok-imagine-image")
	r, err := m.Images(t.Context(), &imagegen.Request{Prompt: "a badger", Count: 2, Size: "2k", AspectRatio: "16:9"})
	if err != nil || len(r.Images) != 1 || r.Images[0].MediaType != "image/png" || r.Usage.Cost != 0.04 {
		t.Fatal(r, err)
	}
	if got, want := string(jsonx.MustMarshal(web.body)), `{"aspect_ratio":"16:9","model":"grok-imagine-image","n":2,"prompt":"a badger","resolution":"2k","response_format":"b64_json"}`; got != want || web.path != "https://api.grok.com/v1/images/generations" {
		t.Error(web.path, got)
	}
	picture := llm.Data([]byte("x"), "image/png")
	if _, err := m.Images(t.Context(), &imagegen.Request{Prompt: "at night", Input: []*llm.File{picture}}); err != nil {
		t.Fatal(err)
	}
	if got, want := string(jsonx.MustMarshal(web.body)), `{"image":{"url":"data:image/png;base64,eA=="},"model":"grok-imagine-image","prompt":"at night","response_format":"b64_json"}`; got != want || web.path != "https://api.grok.com/v1/images/edits" {
		t.Error(web.path, got)
	}
	if _, err := m.Images(t.Context(), &imagegen.Request{Prompt: "x", Mask: picture}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	web.answer = `{"data":[{}]}`
	if _, err := m.Images(t.Context(), &imagegen.Request{Prompt: "x"}); !errors.Is(err, llm.ErrContentFiltered) {
		t.Error(err)
	}
}
