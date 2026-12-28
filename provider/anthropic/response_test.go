package anthropic

import (
	"errors"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

func TestErrors(t *testing.T) {
	problem := func(kind, message string) string {
		return `{"type":"error","error":{"type":"` + kind + `","message":"` + message + `"}}`
	}
	for _, c := range []struct {
		status int
		body   string
		want   error
	}{
		{401, problem("authentication_error", "invalid x-api-key"), llm.ErrAuth},
		{404, problem("not_found_error", "model: claude-x"), llm.ErrNotFound},
		{429, problem("rate_limit_error", "Slow down"), llm.ErrRateLimited},
		{529, problem("overloaded_error", "Overloaded"), llm.ErrOverloaded},
		{400, problem("invalid_request_error", "prompt is too long: 200001 tokens > 200000 maximum"), llm.ErrContextTooLong},
		{400, problem("invalid_request_error", "input length and `max_tokens` exceed context limit: 1 + 2 > 2"), llm.ErrContextTooLong},
		{400, problem("invalid_request_error", "Your credit balance is too low to access the Anthropic API."), llm.ErrQuota},
		{400, problem("invalid_request_error", "You have reached your specified API usage limits."), llm.ErrQuota},
		{402, problem("billing_error", "Pay"), llm.ErrQuota},
		{400, problem("invalid_request_error", "Schema is too complex."), llm.ErrInvalidRequest},
	} {
		f := &fake{answers: []answer{{c.status, c.body}}}
		_, err := f.client().Model("claude-haiku-4-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi"), Settings: llm.Settings{MaxTokens: 10}})
		if e, ok := errors.AsType[*llm.APIError](err); !ok || !errors.Is(err, c.want) || e.Status != c.status || len(f.bodies) != 1 {
			t.Errorf("%d %s: %v", c.status, c.body, err)
		}
	}
}

func TestBrokenStreams(t *testing.T) {
	text := `{"type":"text","text":"Hello"}`
	for name, c := range map[string]struct {
		stream string
		want   error
	}{
		"cut off":        {events(text), llm.ErrBadResponse},
		"late error":     {events(text) + "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n", llm.ErrOverloaded},
		"not JSON":       {events(text) + "data: {\n\n", llm.ErrBadResponse},
		"schema ignored": {events(text) + ended("schema_enforcement_failed"), llm.ErrBadResponse},
	} {
		f := &fake{answers: []answer{{body: c.stream}}}
		var got strings.Builder
		var failure error
		for ev, err := range f.client().Model("claude-opus-5-5").Stream(t.Context(), &llm.Prompt{Messages: say("Hi")}) {
			if err != nil {
				failure = err
			} else if d, ok := ev.(*llm.PartDelta); ok {
				got.WriteString(d.Text)
			}
		}
		if got.String() != "Hello" || !errors.Is(failure, c.want) || !llm.IsTransient(failure) {
			t.Errorf("%s: %q %v", name, got.String(), failure)
		}
	}

	f := &fake{}
	for range f.client().Model("claude-opus-5-5").Stream(t.Context(), &llm.Prompt{Messages: say("Hi")}) {
		break // must not go on
	}
}

func TestStopReasons(t *testing.T) {
	generate := func(stream string) *llm.Response {
		f := &fake{answers: []answer{{body: stream}}}
		resp, err := f.client().Model("claude-opus-5-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi")})
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}
	const text, call = `{"type":"text","text":"Hello"}`, `{"type":"tool_use","id":"t","name":"a","input":{}}`
	for reason, want := range map[string]llm.FinishReason{
		"end_turn": llm.FinishStop, "max_tokens": llm.FinishLength, "model_context_window_exceeded": llm.FinishLength, "something_new": llm.FinishStop,
	} {
		if resp := generate(events(text) + ended(reason)); resp.FinishReason != want || resp.State != llm.Complete || resp.Usage.InputTokens != 3 || resp.Usage.OutputTokens != 5 {
			t.Errorf("%s: %+v", reason, resp)
		}
	}
	if resp := generate(events(call) + ended("tool_use")); resp.FinishReason != llm.FinishToolCalls || resp.ToolCalls()[0].Args != "{}" {
		t.Errorf("%+v", resp)
	}
	if resp := generate(events(text) + ended("pause_turn")); resp.State != llm.Suspended {
		t.Errorf("%+v", resp)
	}
	resp := generate(events(`{"type":"thinking","thinking":"","signature":"s"}`, text, call) +
		`data: {"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber"}}}` + "\n\ndata: {\"type\":\"message_stop\"}\n\n")
	if len(resp.Parts) != 1 || resp.Text() != "Hello" || resp.FinishReason != llm.FinishContentFilter || resp.Details["stop_details"].(map[string]any)["category"] != "cyber" {
		t.Errorf("%+v", resp)
	}
}

func TestPausedTurn(t *testing.T) {
	const search = `{"type":"server_tool_use","id":"s","name":"web_search","input":{"query":"go"}}`
	f := &fake{answers: []answer{{body: events(search) + ended("pause_turn")}, {body: hello}}}
	m := f.client().Model("claude-opus-5-5")
	p := &llm.Prompt{Messages: say("Hi"), NativeTools: []llm.NativeTool{&native.WebSearch{}}}
	resp, err := m.Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	p.Messages = append(p.Messages, resp)
	if _, err := m.Generate(t.Context(), p); err != nil {
		t.Fatal(err)
	}
	expect(t, f.bodies[1], "messages.1", `{"content":[{"id":"s","input":{"query":"go"},"name":"web_search","type":"server_tool_use"}],"role":"assistant"}`, "messages.2", "null")
}

func TestFallback(t *testing.T) {
	const fallback = `{"type":"fallback","from":{"model":"claude-opus-5-5"},"to":{"model":"claude-opus-4-8"}}`
	stream := events(`{"type":"thinking","thinking":"","signature":"s"}`, `{"type":"text","text":"So"}`, `{"type":"tool_use","id":"t1","name":"a","input":{}}`, fallback, `{"type":"tool_use","id":"t2","name":"a","input":{}}`) + ended("tool_use")
	f := &fake{answers: []answer{{body: stream}, {body: hello}}}
	m := f.client().Model("claude-opus-5-5")
	p := &llm.Prompt{Messages: say("Hi"), Settings: llm.Settings{Extra: extra(Options{Fallbacks: []string{"default"}})}}
	resp, err := m.Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if calls := resp.ToolCalls(); len(calls) != 1 || calls[0].CallID != "t2" || resp.Model != "claude-opus-4-8" {
		t.Errorf("%+v", resp)
	}
	expect(t, f.bodies[0], "fallbacks", `"default"`)
	next := &llm.Prompt{Messages: llm.History{p.Messages[0], resp, &llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "a", CallID: "t2", Text: "x"}}}}}
	if _, err := m.Generate(t.Context(), next); err != nil {
		t.Fatal(err)
	}
	expect(t, f.bodies[1], "messages.1.content.0.text", `"So"`, "messages.1.content.1", `{"from":{"model":"claude-opus-5-5"},"to":{"model":"claude-opus-4-8"},"type":"fallback"}`, "messages.1.content.2.id", `"t2"`)
	if f.headers[1].Get("Anthropic-Beta") != betaFallback {
		t.Error(f.headers[1])
	}
}

func TestMCPCallsAreSentBack(t *testing.T) {
	const call = `{"type":"mcp_tool_use","id":"m","name":"ask","server_name":"docs","input":{"n":12345678901234567890}}`
	const result = `{"type":"mcp_tool_result","tool_use_id":"m","is_error":false,"content":[{"type":"text","text":"Yes"}]}`
	f := &fake{answers: []answer{{body: events(call, result, `{"type":"text","text":"Yes"}`) + ended("end_turn")}, {body: hello}}}
	m := f.client().Model("claude-opus-5-5")
	server := []llm.NativeTool{&native.MCP{Name: "docs", URL: "https://example.com/mcp"}}
	resp, err := m.Generate(t.Context(), &llm.Prompt{Messages: say("Hi"), NativeTools: server})
	if err != nil {
		t.Fatal(err)
	}
	if args := resp.Parts[0].(*llm.NativeCallPart).Args; args != `{"server":"docs","tool":"ask","arguments":{"n":12345678901234567890}}` {
		t.Error(args)
	}
	// The history needs the beta feature even without the server.
	if _, err := m.Generate(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("Hi"), resp, llm.UserText("Sure?")}}); err != nil {
		t.Fatal(err)
	}
	expect(t, f.bodies[1], "messages.1.content.0.name", `"ask"`, "messages.1.content.0.server_name", `"docs"`, "messages.1.content.0.id", `"m"`, "messages.1.content.1.tool_use_id", `"m"`, "messages.1.content.1.content.0.text", `"Yes"`)
	if f.headers[1].Get("Anthropic-Beta") != betaMCP {
		t.Error(f.headers[1])
	}
}

func TestAutomaticCompaction(t *testing.T) {
	block := func(deltas string) string {
		return started + `data: {"type":"content_block_start","index":0,"content_block":{"type":"compaction","content":null}}` + "\n\n" + deltas + "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
	}
	text := "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"Hello\"}}\n\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n"
	usage := `data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":10,"output_tokens":2,"iterations":[{"type":"compaction","input_tokens":100,"cache_read_input_tokens":50,"output_tokens":20},{"type":"message","input_tokens":10,"output_tokens":2}]}}` + "\n\ndata: {\"type\":\"message_stop\"}\n\n"
	f := &fake{answers: []answer{
		{body: block(`data: {"type":"content_block_delta","index":0,"delta":{"type":"compaction_delta","content":"We met.","encrypted_content":"e"}}`+"\n\n") + text + usage},
		{body: block("") + text + ended("end_turn")},
	}}
	m := f.client().Model("claude-opus-5-5")
	p := &llm.Prompt{Messages: say("Hi"), Settings: llm.Settings{Extra: extra(Options{CompactAt: 50_000})}}
	resp, err := m.Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if c, ok := resp.Parts[0].(*llm.CompactionPart); !ok || c.Summary != "We met." {
		t.Errorf("%+v", resp.Parts[0])
	}
	if u := resp.Usage; u.InputTokens != 160 || u.CacheReadTokens != 50 || u.OutputTokens != 22 || u.Details["compaction_input_tokens"] != 150 {
		t.Error(u)
	}

	p.Messages = append(p.Messages, resp, llm.UserText("Go on"))
	resp, err = m.Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Parts) != 1 { // there was no summary this time
		t.Errorf("%+v", resp)
	}
	expect(t, f.bodies[1], "messages.0.content.0", `{"content":"We met.","encrypted_content":"e","type":"compaction"}`, "messages.0.content.1.text", `"Hello"`, "messages.1.role", `"user"`, "context_management.edits.0.type", `"compact_20260112"`)
}

func TestToolInput(t *testing.T) {
	input := `{"id":12345678901234567890,"text":"a"}`
	fragments := events() + `data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"a","input":{}}}` + "\n\n"
	for _, part := range []string{`{\"id\":123456789012`, `34567890,\"text\":\"a\"}`} {
		fragments += `data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"` + part + "\"}}\n\n"
	}
	fragments += "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n" + ended("tool_use")
	whole := `{"content":[{"type":"tool_use","id":"t","name":"a","input":` + input + `}],"stop_reason":"tool_use"}`
	for name, c := range map[string]struct {
		body      string
		maxTokens int
	}{"streamed": {fragments, 0}, "in one piece": {whole, 100}} {
		f := &fake{answers: []answer{{body: c.body}}}
		resp, err := f.client().Model("claude-opus-5-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi"), Settings: llm.Settings{MaxTokens: c.maxTokens}})
		if err != nil || resp.ToolCalls()[0].Args != input {
			t.Errorf("%s: %+v %v", name, resp, err)
		}
	}
}

func TestFilesFromCode(t *testing.T) {
	const result = `{"type":"bash_code_execution_tool_result","tool_use_id":"s","content":{"type":"bash_code_execution_result","content":[{"type":"bash_code_execution_output","file_id":"file_1"}]}}`
	const failed = `{"type":"bash_code_execution_tool_result","tool_use_id":"s2","content":{"type":"bash_code_execution_tool_result_error","error_code":"unavailable"}}`
	f := &fake{answers: []answer{{body: events(result, failed) + ended("end_turn")}}}
	resp, err := f.client().Model("claude-opus-5-5").Generate(t.Context(), &llm.Prompt{Messages: say("Hi")})
	if err != nil {
		t.Fatal(err)
	}
	if files := resp.Files(); len(files) != 1 || files[0].ID != "file_1" || files[0].Provider != provider {
		t.Error(files)
	}
	if p, ok := resp.Parts[2].(*llm.NativeResultPart); !ok || p.Outcome != llm.Failed || p.Tool != native.KindCodeExecution {
		t.Errorf("%+v", resp.Parts[2])
	}
}

func TestExpiredContainer(t *testing.T) {
	gone := answer{http.StatusNotFound, `{"type":"error","error":{"type":"not_found_error","message":"Container not found: c1"}}`}
	old := &llm.Response{Provider: provider, Parts: []llm.ResponsePart{&llm.TextPart{Text: "Hello"}}, Details: map[string]any{"container": "c1"}}
	p := &llm.Prompt{Messages: llm.History{llm.UserText("Hi"), old, llm.UserText("Go on")}, NativeTools: []llm.NativeTool{&native.CodeExecution{}}}

	f := &fake{answers: []answer{gone, {body: hello}}}
	if _, err := f.client().Model("claude-opus-5-5").Generate(t.Context(), p); err != nil {
		t.Fatal(err)
	}
	expect(t, f.bodies[0], "container", `"c1"`)
	expect(t, f.bodies[1], "container", "null")

	f = &fake{answers: []answer{gone}}
	p.NativeTools = []llm.NativeTool{&native.CodeExecution{Container: "c2"}}
	if _, err := f.client().Model("claude-opus-5-5").Generate(t.Context(), p); !errors.Is(err, llm.ErrNotFound) || len(f.bodies) != 1 {
		t.Error("a container that the application chose was replaced", err)
	}
	expect(t, f.bodies[0], "container", `"c2"`)
}

func TestStaleThinking(t *testing.T) {
	stale := answer{http.StatusBadRequest, `{"type":"error","error":{"type":"invalid_request_error","message":"messages.1.content.0: The block is bound to a different conversation"}}`}
	for _, maxTokens := range []int{100, 0} { // in one piece and streamed
		f := &fake{answers: []answer{stale, {body: hello}}}
		p := &llm.Prompt{Messages: say("Hi"), Settings: llm.Settings{MaxTokens: maxTokens, Thinking: llm.EffortHigh}}
		if _, err := f.client().Model("claude-opus-5-5").Generate(t.Context(), p); err != nil {
			t.Fatal(err)
		}
		expect(t, f.bodies[1], "thinking", `{"block_binding":{"prefix_mismatch_behavior":"drop_block"},"display":"summarized","type":"adaptive"}`)
		if f.headers[1].Get("Anthropic-Beta") != betaBinding {
			t.Error(f.headers[1])
		}

		f = &fake{answers: []answer{stale}}
		if _, err := f.client().Model("claude-opus-5-5").Generate(t.Context(), p); !errors.Is(err, llm.ErrInvalidRequest) || len(f.bodies) != 2 {
			t.Error(len(f.bodies), err)
		}
	}
}

func TestCompact(t *testing.T) {
	f := &fake{answers: []answer{{body: `{"content":[],"stop_reason":"max_tokens"}`}}}
	m := f.client().Model("claude-opus-5-5").(llm.Compactor)
	automatic := &llm.Response{Provider: provider, Parts: []llm.ResponsePart{&llm.CompactionPart{Summary: "We met.", Origin: own(nil)}}}
	_, err := m.Compact(t.Context(), &llm.Prompt{
		Messages: llm.History{automatic, llm.UserText("Look"), &llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "a", CallID: "t"}}}},
		Tools:    []llm.ToolSpec{{Name: "a"}},
		Settings: llm.Settings{MaxTokens: 100, Extra: extra(Options{CompactAt: 90_000, CompactInstructions: "Be brief."})},
	})
	if err == nil || llm.IsTransient(err) || !strings.Contains(err.Error(), string(llm.FinishLength)) {
		t.Error(err)
	}
	expect(t, f.bodies[0], "compaction", `{"instructions":"Be brief.","type":"summarize"}`, "context_management", "null", "messages.0.role", `"user"`, "messages.3.content.0.type", `"tool_result"`)

	if _, err := (Client{Key: "x"}).Model("claude-haiku-4-5").(llm.Compactor).Compact(t.Context(), &llm.Prompt{Messages: say("Hi")}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}

func TestBatchFailures(t *testing.T) {
	lines := `{"custom_id":"1","result":{"type":"errored","error":{"type":"error","error":{"type":"invalid_request_error","message":"Bad"}}}}
{"custom_id":"0","result":{"type":"expired"}}
{"custom_id":"2","result":{"type":"canceled"}}
`
	f := &fake{answers: []answer{{body: lines}}}
	b := f.client().Model("claude-opus-5-5").(llm.Batcher)
	want := []error{llm.ErrInvalidRequest, llm.ErrTimeout, nil}
	var indexes []int
	for r, err := range b.BatchResults(t.Context(), &llm.Batch{ID: "b1"}) {
		if err != nil || r.Err == nil || want[len(indexes)] != nil && !errors.Is(r.Err, want[len(indexes)]) {
			t.Error(r, err)
		}
		indexes = append(indexes, r.Index)
	}
	if !slices.Equal(indexes, []int{1, 0, 2}) {
		t.Error(indexes)
	}
	if err := b.CancelBatch(t.Context(), "b1"); err != nil || f.urls[1] != apiURL+"/v1/messages/batches/b1/cancel" {
		t.Error(f.urls, err)
	}
}
