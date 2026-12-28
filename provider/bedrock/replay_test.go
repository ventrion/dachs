package bedrock

import (
	"context"
	"encoding/base64"
	"errors"
	"maps"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

func play(t *testing.T, tape, name string) (*replay.Tape, llm.Model) {
	x := replay.Load(t, tape)
	m := Client{Key: "test", Region: "us-east-1", HTTP: x.Client()}.Model(name)
	switch m := m.(type) { // files are downloaded from the tape as well
	case *model:
		m.fetch.Client = x.Client()
	case *counter:
		m.fetch.Client = x.Client()
	}
	return x, m
}

// ask returns a tool that answers with a text that depends on its argument.
func ask[In any](name, description string, answer func(In) string) tool.Tool {
	return tool.New(name, description, func(_ context.Context, in In) (string, error) { return answer(in), nil })
}

func always(answer string) func(struct{}) string { return func(struct{}) string { return answer } }

// answer returns the result of the only call in r.
func answer(r *llm.Response, text string, files ...*llm.File) *llm.Request {
	call := r.ToolCalls()[0]
	return &llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: call.Tool, CallID: call.CallID, Text: text, Files: files}}}
}

var noParameters = jsonschema.MustParse(`{"type": "object", "properties": {}, "additionalProperties": false}`)

func prompt(messages ...llm.Message) *llm.Prompt { return &llm.Prompt{Messages: messages} }

// recorded returns the values that a recorded request has under a key, which can
// be anywhere, in order.
func recorded(t *testing.T, tape *replay.Tape, exchange int, key string) (values []string) {
	t.Helper()
	var body any
	if err := jsonx.Unmarshal(tape.Exchanges[exchange].Request, &body); err != nil {
		t.Fatal(err)
	}
	var walk func(v any)
	walk = func(v any) {
		switch v := v.(type) {
		case []any:
			for _, e := range v {
				walk(e)
			}
		case map[string]any:
			if s, ok := v[key].(string); ok {
				values = append(values, s)
			}
			for _, k := range slices.Sorted(maps.Keys(v)) {
				walk(v[k])
			}
		}
	}
	walk(body)
	return values
}

func recordedBytes(t *testing.T, tape *replay.Tape, exchange int) []byte {
	t.Helper()
	data, err := base64.StdEncoding.DecodeString(recorded(t, tape, exchange, "bytes")[0])
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// checkSchema compares the schema of the output, which is a string whose keys
// have no particular order.
func checkSchema(t *testing.T, tape *replay.Tape) {
	t.Helper()
	parse := func(request []byte) (schema any) {
		var body struct {
			Config struct {
				Format struct {
					Structure struct {
						JSON struct {
							Schema string `json:"schema"`
						} `json:"jsonSchema"`
					} `json:"structure"`
				} `json:"textFormat"`
			} `json:"outputConfig"`
		}
		if err := jsonx.Unmarshal(request, &body); err != nil {
			t.Fatal(err)
		}
		if err := jsonx.Unmarshal([]byte(body.Config.Format.Structure.JSON.Schema), &schema); err != nil {
			t.Fatal(err)
		}
		return schema
	}
	if sent, want := parse(tape.Sent(0)), parse(tape.Exchanges[0].Request); !reflect.DeepEqual(sent, want) {
		t.Errorf("sent %s, recorded %s", jsonx.MustMarshal(sent), jsonx.MustMarshal(want))
	}
}

// outputTool are the differences in the tool for the output.
var outputTool = []string{"toolConfig.tools.*.toolSpec.description", "toolConfig.tools.*.toolSpec.inputSchema.json.title"}

const outputSchema = "outputConfig.textFormat.structure.jsonSchema.schema"

func TestReplay(t *testing.T) {
	ctx := t.Context()
	generate := func(t *testing.T, m llm.Model, p *llm.Prompt) *llm.Response {
		t.Helper()
		r, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	stream := func(t *testing.T, m llm.Model, p *llm.Prompt) *llm.Response {
		t.Helper()
		r, err := llm.Collect(m.Stream(ctx, p))
		if err != nil {
			t.Fatal(err)
		}
		return r
	}

	t.Run("text", func(t *testing.T) {
		tape, m := play(t, "chat", "us.amazon.nova-micro-v1:0")
		p := prompt(llm.UserText("Hello!"))
		p.Instructions = []llm.Instruction{{Text: "You are a chatbot."}}
		r := generate(t, m, p)
		if !strings.HasPrefix(r.Text(), "Hello! How can I assist you today?") || r.FinishReason != llm.FinishStop ||
			!reflect.DeepEqual(r.Usage, llm.Usage{Requests: 1, InputTokens: 7, OutputTokens: 30}) {
			t.Error(r.Text(), r.FinishReason, r.Usage)
		}
		tape.Compare()
	})
	t.Run("guardrail", func(t *testing.T) {
		tape, m := play(t, "guardrail", "us.amazon.nova-micro-v1:0")
		p := prompt(llm.UserText("What is the capital of France?"))
		p.Instructions = []llm.Instruction{{Text: "You are a helpful chatbot."}}
		p.Settings.Extra = []llm.ProviderOptions{&Options{Guardrail: &Guardrail{ID: "xbgw7g293v7o", Version: "DRAFT", Trace: "enabled", Async: true}}}
		r := generate(t, m, p)
		trace, _ := r.Details["trace"].(map[string]any)
		if trace["guardrail"] == nil {
			t.Error(r.Details)
		}
		tape.Compare()
	})
	t.Run("service tier", func(t *testing.T) {
		tape, m := play(t, "tier", "us.amazon.nova-micro-v1:0")
		p := prompt(llm.UserText("What is the capital of France?"))
		p.Instructions = []llm.Instruction{{Text: "You are a helpful chatbot."}}
		p.Settings.ServiceTier = "default"
		r := generate(t, m, p)
		if r.Details["service_tier"] != "flex" || r.FinishReason != llm.FinishLength {
			t.Error(r.Details, r.FinishReason)
		}
		tape.Compare("inferenceConfig") // sent empty, as in all other recordings
	})
	t.Run("inference profile", func(t *testing.T) {
		tape, m := play(t, "profile", "amazon.nova-micro-v1:0")
		p := prompt(llm.UserText(`Say "hello" and nothing else.`))
		p.Settings.Extra = []llm.ProviderOptions{&Options{InferenceProfile: "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/mi1dadi0g15f"}}
		if r := generate(t, m, p); r.Text() != "Hello" || r.Model != "amazon.nova-micro-v1:0" {
			t.Error(r.Text(), r.Model)
		}
		tape.Compare()
	})
	t.Run("count tokens", func(t *testing.T) {
		tape, m := play(t, "count", "us.anthropic.claude-sonnet-4-6")
		p := prompt(llm.UserText("What is the weather in Paris?"))
		p.Tools = []llm.ToolSpec{{Name: "get_weather", Description: "Get the weather for a location", Parameters: jsonschema.MustParse(`{"type": "object", "properties": {"location": {"type": "string"}}}`)}}
		c, ok := llm.As[llm.TokenCounter](m)
		if !ok {
			t.Fatal("Claude's tokens can be counted")
		}
		if n, err := c.CountTokens(ctx, p); n != 576 || err != nil {
			t.Error(n, err)
		}
		tape.Compare()
	})
	t.Run("unknown model", func(t *testing.T) {
		_, m := play(t, "unknown_model", "us.does-not-exist-model-v1:0")
		_, err := m.Generate(ctx, prompt(llm.UserText("hello")))
		if e, ok := errors.AsType[*llm.APIError](err); !ok || e.Status != 400 || !errors.Is(err, llm.ErrNotFound) {
			t.Error(err)
		}
	})

	t.Run("tool output", func(t *testing.T) {
		type in struct {
			City string `json:"city" description:"The city name."`
			Date string `json:"date" description:"The date." format:"date"`
		}
		type out struct {
			Temperature string `json:"temperature"`
			Date        string `json:"date" format:"date"`
			City        string `json:"city"`
		}
		tape, m := play(t, "nova_tools", "us.amazon.nova-micro-v1:0")
		a := agent.Must(agent.New[out](m, agent.Instructions("You are a helpful chatbot."), agent.Tools(ask("temperature", recorded(t, tape, 0, "description")[0], func(in) string { return "30°C" }))))
		r, err := a.Run(ctx, "What was the temperature in London 1st January 2022?")
		if err != nil {
			t.Fatal(err)
		}
		if r.Output != (out{"30°C", "2022-01-01", "London"}) || r.Usage.Requests != 3 {
			t.Error(r.Output, r.Usage)
		}
		// The second response has <thinking> in its text, which is not sent back,
		// and the request to try again has other words.
		tape.Compare(append(outputTool, "messages.3.content.0.text", "messages.4.content.0.text")...)
	})
	t.Run("strict and other tools", func(t *testing.T) {
		type in struct {
			Country string `json:"country"`
		}
		tape, m := play(t, "strict_mixed", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
		a := agent.Must(agent.New[string](m, agent.Instructions("Always call `country_source` first, then call `capital_lookup` with that result before replying."),
			agent.Tools(ask("country_source", "", always("Japan")).With(tool.Strict(true)), ask("capital_lookup", "", func(in) string { return "Tokyo" }))))
		r, err := a.Stream(ctx, "Use the registered tools and respond exactly as `Capital: <city>`.").Result()
		if err != nil || r.Output != "Capital: Tokyo" {
			t.Fatal(r, err)
		}
		tape.Compare()
	})
	t.Run("reasoning and tools", func(t *testing.T) {
		type in struct {
			City string `json:"city"`
		}
		tape, m := play(t, "kimi_tools", "moonshot.kimi-k2-thinking")
		a := agent.Must(agent.New[string](m, agent.Instructions("You are a helpful chatbot. Use tools when helpful."),
			agent.Tools(ask("get_temperature", "Get the current temperature in a city.", func(in) string { return "30°C" }))))
		r, err := a.Run(ctx, "What is the temperature in London? Use the tool.")
		if err != nil || !strings.Contains(r.Output, "The temperature in London is 30°C.") {
			t.Fatal(r, err)
		}
		// Pydantic AI sends the reasoning back as text in <think> tags, ahead of
		// the call.
		tape.Compare("messages.1.content")
	})
	t.Run("forced call with adaptive thinking", func(t *testing.T) {
		tape, m := play(t, "forced_adaptive", "us.anthropic.claude-sonnet-4-6")
		p := prompt(llm.UserText("What is the weather in Paris?"))
		p.Tools = []llm.ToolSpec{
			{Name: "get_weather", Parameters: jsonschema.MustParse(`{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}`)},
			{Name: "get_time", Parameters: jsonschema.MustParse(`{"type": "object"}`)},
		}
		p.ToolChoice = llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"get_weather"}}
		p.Settings.Extra = []llm.ProviderOptions{&Options{ModelFields: map[string]any{"thinking": map[string]any{"type": "adaptive"}}}}
		r := stream(t, m, p)
		if c := r.ToolCalls(); len(c) != 1 || c[0].Tool != "get_weather" || r.FinishReason != llm.FinishToolCalls {
			t.Error(c, r.FinishReason)
		}
		tape.Compare()
	})
	for _, c := range []struct {
		tape, model, prompt, result string
		run                         func(*testing.T, llm.Model, *llm.Prompt) *llm.Response
		expected                    []string
	}{
		{"none_claude", "us.anthropic.claude-haiku-4-5-20251001-v1:0", `Use lookup with q="x" and follow its instructions, then answer.`, `partial; call lookup again with q="y" to get the answer`, stream, nil},
		// Nova has no way to forbid calls, so a stub takes the place of the tool.
		// Its <thinking> is not sent back.
		{"none_nova", "us.amazon.nova-pro-v1:0", `Use lookup with q="x", then tell me the answer.`, "the answer is 42", generate, []string{"toolConfig.tools.0.toolSpec", "messages.1.content"}},
	} {
		t.Run("no more calls/"+c.tape, func(t *testing.T) {
			tape, m := play(t, c.tape, c.model)
			p := prompt(llm.UserText(c.prompt))
			description := "Look something up."
			if c.tape == "none_claude" {
				description = "Look something up. Must be called twice."
			}
			p.Tools = []llm.ToolSpec{{Name: "lookup", Description: description, Parameters: jsonschema.MustParse(`{"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"], "additionalProperties": false}`)}}
			first := c.run(t, m, p)
			if len(first.ToolCalls()) != 1 {
				t.Fatal(first)
			}
			p.Messages = append(p.Messages, first, answer(first, c.result))
			p.ToolChoice.Mode = llm.ChooseNone
			if r := c.run(t, m, p); len(r.ToolCalls()) != 0 || r.Text() == "" {
				t.Error(r)
			}
			if d := tape.Diff(0); len(d) > 0 {
				t.Error(d)
			}
			if d := tape.Diff(1, c.expected...); len(d) > 0 {
				t.Error(d)
			}
		})
	}

	t.Run("native output", func(t *testing.T) {
		tape, m := play(t, "native_nested", "us.anthropic.claude-sonnet-4-6")
		p := prompt(llm.UserText("Look up John who lives at 123 Main St, Springfield"))
		p.Output = &llm.OutputSpec{
			Mode: llm.OutputNative, Name: "PersonQuery", Description: "A person query with a nested Address object (no extra='forbid').",
			Schema: jsonschema.MustParse(`{"type": "object", "properties": {"name": {"type": "string"}, "address": {"$ref": "#/$defs/Address"}}, "required": ["name", "address"],
				"$defs": {"Address": {"type": "object", "description": "A street address (no extra='forbid' -- additionalProperties: false not in native schema).", "properties": {"street": {"type": "string"}, "city": {"type": "string"}}, "required": ["street", "city"]}}}`),
		}
		if r := stream(t, m, p); !strings.Contains(r.Text(), `"street":"123 Main St"`) {
			t.Error(r.Text())
		}
		tape.Compare(outputSchema)
		checkSchema(t, tape)
	})
	t.Run("native output with limits", func(t *testing.T) {
		tape, m := play(t, "ergo_native", "global.amazon.ergo-1.0")
		p := prompt(llm.UserText("Return code ERGO-842, count 4, and a list of codes containing only ERGO."))
		p.Output = &llm.OutputSpec{Mode: llm.OutputNative, Name: "Answer", Schema: jsonschema.MustParse(`{"type": "object", "title": "Answer", "required": ["code", "count", "codes"],
			"properties": {"code": {"type": "string"}, "count": {"type": "integer", "minimum": 0, "maximum": 8, "multipleOf": 2}, "codes": {"type": "array", "items": {"type": "string"}, "maxItems": 2}}}`)}
		if r := generate(t, m, p); r.Text() != `{"code":"ERGO-842","count":4,"codes":["ERGO"]}` {
			t.Error(r.Text())
		}
		tape.Compare(outputSchema)
		checkSchema(t, tape)
	})

	t.Run("thinking is sent back", func(t *testing.T) {
		tape, m := play(t, "thinking", "us.anthropic.claude-sonnet-4-20250514-v1:0")
		p := prompt(llm.UserText("How do I cross the street?"))
		p.Settings.Extra = []llm.ProviderOptions{&Options{ModelFields: map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 1024}}}}
		r := generate(t, m, p)
		if !strings.HasPrefix(r.Thinking(), "This is a straightforward question") {
			t.Error(r.Thinking())
		}
		p.Messages = append(p.Messages, r, llm.UserText("Considering the way to cross the street, analogously, how do I cross the river?"))
		generate(t, m, p)
		tape.Compare()
	})
	t.Run("redacted thinking", func(t *testing.T) {
		tape, m := play(t, "redacted_stream", "us.anthropic.claude-3-7-sonnet-20250219-v1:0")
		p := prompt(llm.UserText("ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB"))
		p.Settings.Extra = []llm.ProviderOptions{&Options{ModelFields: map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 1024}}}}
		r := stream(t, m, p)
		secret, ok := r.Parts[0].(*llm.ThinkingPart)
		if !ok || secret.Text != "" || secret.Signature == "" || secret.Origin.ID != redacted || r.Text() == "" {
			t.Fatalf("%+v", r.Parts[0])
		}
		c := &conversation{family: familyOf(r.Model)}
		if b := c.assistant(r); b[0]["reasoningContent"].(block)["redactedContent"] != secret.Signature {
			t.Error(b[0])
		}
		tape.Compare()
	})
	t.Run("reasoning of other models", func(t *testing.T) {
		tape, m := play(t, "qwen_thinking", "qwen.qwen3-32b-v1:0")
		p := prompt(llm.UserText("Reply with the single word: ok"))
		p.Settings.Thinking = llm.EffortHigh
		// The recorded response has only reasoning, which leaves nothing to send
		// back, so the messages before and after it become one.
		r := generate(t, m, p)
		if r.Text() != "" || r.Thinking() == "" {
			t.Error(r)
		}
		p.Messages = append(p.Messages, r, llm.UserText("Validation feedback:\nPlease return text.\n\nFix the errors and try again."))
		if r = generate(t, m, p); strings.TrimSpace(r.Text()) != "ok" {
			t.Error(r.Text())
		}
		if d := tape.Diff(0); len(d) > 0 {
			t.Error(d)
		}
		if d := tape.Diff(1, "messages"); len(d) > 0 {
			t.Error(d)
		}
	})

	t.Run("code interpreter", func(t *testing.T) {
		type out struct {
			Result float64 `json:"result"`
		}
		tape, m := play(t, "code_stream", "us.amazon.nova-2-lite-v1:0")
		a := agent.Must(agent.New[out](m, agent.Instructions("You are a helpful chatbot."), agent.Native(&native.CodeExecution{})))
		r, err := a.Stream(ctx, "What is 1234 * 5678?").Result()
		if err != nil || r.Output.Result != 7006652 {
			t.Fatal(r, err)
		}
		parts := r.Response().Parts
		call, _ := parts[0].(*llm.NativeCallPart)
		result, _ := parts[1].(*llm.NativeResultPart)
		if call == nil || result == nil || call.Tool != native.KindCodeExecution || !strings.Contains(call.Args, "snippet") ||
			result.Tool != native.KindCodeExecution || result.CallID != call.CallID || result.Result == nil {
			t.Errorf("%+v %+v", call, result)
		}
		tape.Compare(outputTool...)
	})
	t.Run("code interpreter fails", func(t *testing.T) {
		tape, m := play(t, "code_timeout", "us.amazon.nova-2-lite-v1:0")
		p := prompt(llm.UserText(recorded(t, tape, 0, "text")[0]))
		p.NativeTools = []llm.NativeTool{&native.CodeExecution{}}
		p.Settings.Temperature = new(0.0)
		r := generate(t, m, p)
		if result, ok := r.Parts[1].(*llm.NativeResultPart); !ok || result.Outcome != llm.Failed {
			t.Errorf("%+v", r.Parts[1])
		}
		p.Messages = append(p.Messages, r, llm.UserText("In one sentence: what did the code interpreter return?"))
		p.Settings.Temperature = nil
		generate(t, m, p)
		tape.Compare("toolConfig.toolChoice") // the default is not sent if there are no functions
	})

	t.Run("caching", func(t *testing.T) {
		tape, m := play(t, "cache_wide", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
		texts := recorded(t, tape, 0, "text")
		p := prompt(llm.UserText(texts[0]))
		for _, s := range texts[1:] { // Pydantic AI has an explanation of its own among them
			p.Instructions = append(p.Instructions, llm.Instruction{Text: s})
		}
		p.Tools = []llm.ToolSpec{{Name: "get_weather", Parameters: jsonschema.MustParse(`{"type": "object"}`)}}
		p.Settings.Cache = llm.CacheShort
		first := stream(t, m, p)
		if u := first.Usage; u.InputTokens != 7895 || u.CacheWriteTokens != 7892 || u.Details["cache_write_5m_tokens"] != 7892 {
			t.Error(u)
		}
		calls, results := &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Checking the weather."}}}, &llm.Request{}
		for i := range 12 {
			id := "call_" + string(jsonx.MustMarshal(i))
			calls.Parts = append(calls.Parts, &llm.ToolCallPart{Tool: "get_weather", CallID: id})
			results.Parts = append(results.Parts, &llm.ToolResultPart{Tool: "get_weather", CallID: id, Text: "Sunny"})
		}
		p.Messages = append(p.Messages, calls, results)
		if u := stream(t, m, p).Usage; u.InputTokens != 8483 || u.CacheReadTokens != 7892 || u.CacheWriteTokens != 584 {
			t.Error(u)
		}
		tape.Compare()
	})
	t.Run("caching a document", func(t *testing.T) {
		tape, m := play(t, "cache_document", "us.anthropic.claude-opus-5-5")
		p := prompt(llm.User(llm.Text(recorded(t, tape, 0, "text")[0]), llm.Text("Summarize this:"), llm.Data([]byte("The quarterly report shows revenue grew by 12 percent."), "text/plain")))
		p.Settings.Cache, p.Settings.MaxTokens = llm.CacheShort, 4000
		r := generate(t, m, p)
		p.Messages = append(p.Messages, r, llm.UserText("How much did revenue grow?"))
		if u := generate(t, m, p).Usage; u.CacheReadTokens != 8493 {
			t.Error(u)
		}
		tape.Compare()
	})

	t.Run("image at a URL", func(t *testing.T) {
		tape, m := play(t, "image_url", "us.amazon.nova-pro-v1:0")
		p := prompt(llm.User(llm.Text("What is this vegetable?"), llm.FileURL(tape.Exchanges[0].URL)))
		p.Instructions = []llm.Instruction{{Text: "You are a helpful chatbot."}}
		if r := generate(t, m, p); !strings.Contains(strings.ToLower(r.Text()), "potato") {
			t.Error(r.Text())
		}
		if d := tape.Diff(1); len(d) > 0 {
			t.Error(d)
		}
	})
	expenses := func(text string, file ...*llm.File) *llm.Prompt {
		content := []llm.Content{llm.Text(text)}
		for _, f := range file {
			content = append(content, f)
		}
		p := prompt(llm.UserText("show me my expenses"),
			&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "get_expenses", CallID: "t1"}}},
			&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "get_expenses", CallID: "t1", Text: "ok"}, &llm.UserPart{Content: content}}})
		p.Tools = []llm.ToolSpec{{Name: "get_expenses", Parameters: noParameters}}
		return p
	}
	t.Run("document next to a result", func(t *testing.T) {
		tape, m := play(t, "nova_document", "us.amazon.nova-pro-v1:0")
		r := generate(t, m, expenses("What is in this document?", llm.Data([]byte("Dummy TXT file\n"), "text/plain")))
		if r.Thinking() == "" || strings.Contains(r.Text(), "<thinking>") {
			t.Error(r)
		}
		tape.Compare()
	})
	t.Run("nothing next to a result", func(t *testing.T) {
		tape, m := play(t, "llama_result", "us.meta.llama4-maverick-17b-instruct-v1:0")
		if r := generate(t, m, expenses("Thanks. Now just say the word DONE.")); r.Text() != "DONE" {
			t.Error(r)
		}
		tape.Compare()
	})
	t.Run("document in a result", func(t *testing.T) {
		tape, m := play(t, "mistral_document", "us.mistral.pixtral-large-2502-v1:0")
		p := prompt(llm.UserText("Call the `get_file` tool, then briefly describe what you received."))
		p.Tools = []llm.ToolSpec{{Name: "get_file", Parameters: noParameters}}
		first := generate(t, m, p)
		p.Messages = append(p.Messages, first, answer(first, "", llm.Data(recordedBytes(t, tape, 1), "application/pdf")))
		if r := generate(t, m, p); !strings.Contains(r.Text(), "Dummy PDF file") {
			t.Error(r.Text())
		}
		tape.Compare()
	})

	t.Run("citations", func(t *testing.T) {
		tape, m := play(t, "cite_pdf", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
		pdf := llm.Data(recordedBytes(t, tape, 0), "application/pdf")
		pdf.Name = "report.pdf"
		p := prompt(llm.User(llm.Text("What text appears in this PDF? Answer in one sentence and cite the document."), pdf))
		p.Settings.Extra = []llm.ProviderOptions{&Options{Citations: true}}
		r := stream(t, m, p)
		var cited []llm.Citation
		for _, part := range r.Parts {
			if text, ok := part.(*llm.TextPart); ok {
				for _, c := range text.Citations {
					if c.Start != 0 || c.End != len(text.Text) {
						t.Error(c)
					}
				}
				cited = append(cited, text.Citations...)
			}
		}
		if len(cited) == 0 || cited[0].Document != pdf.Label() || !strings.Contains(cited[0].Quote, "Dummy PDF file") {
			t.Errorf("%+v", cited)
		}
		tape.Compare()
	})
	t.Run("citations of results", func(t *testing.T) {
		tape, m := play(t, "cite_result", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
		returns, shipping := llm.Data([]byte("The return window is thirty days from purchase."), "text/plain"), llm.Data([]byte("Orders ship within two business days."), "text/plain")
		returns.Name, shipping.Name = "returns.txt", "shipping.txt"
		p := prompt(llm.User(llm.Text("What are the return window and the shipping time? Read the shipping policy first. Answer in two sentences and cite the documents."), returns))
		p.Tools = []llm.ToolSpec{{Name: "read_shipping_policy", Description: "Read the shipping policy document.", Parameters: noParameters}}
		p.Settings.Extra = []llm.ProviderOptions{&Options{Citations: true}}
		first := stream(t, m, p)
		p.Messages = append(p.Messages, first, answer(first, "", shipping))
		var cited []string
		for _, part := range stream(t, m, p).Parts {
			if text, ok := part.(*llm.TextPart); ok {
				for _, c := range text.Citations {
					cited = append(cited, c.Document)
				}
			}
		}
		if !slices.Equal(cited, []string{returns.Label(), shipping.Label()}) {
			t.Error(cited)
		}
		tape.Compare()
	})
}

func TestEmbeddingsReplay(t *testing.T) {
	for _, c := range []struct {
		tape, model, text string
		dimensions        int
		tokens            int
		settings          llm.Settings
	}{
		{"embed_titan", "amazon.titan-embed-text-v2:0", "Test embedding dimensions", 256, 4, llm.Settings{Body: map[string]any{"normalize": true}}},
		{"embed_cohere", "cohere.embed-v4:0", "Test dimensions setting", 512, 3, llm.Settings{}},
		{"embed_nova", "amazon.nova-2-multimodal-embeddings-v1:0", "Test Nova dimensions", 256, 18, llm.Settings{}},
	} {
		t.Run(c.tape, func(t *testing.T) {
			tape := replay.Load(t, c.tape)
			m := Client{Key: "test", Region: "us-east-1", HTTP: tape.Client()}.Embeddings(c.model)
			r, err := embedding.Embed(t.Context(), m, &embedding.Request{Texts: []string{c.text}, Purpose: embedding.ForQuery, Dimensions: c.dimensions, Settings: c.settings})
			if err != nil {
				t.Fatal(err)
			}
			if len(r.Vectors) != 1 || len(r.Vectors[0]) != c.dimensions || r.Usage.InputTokens != c.tokens || r.Model != c.model {
				t.Error(len(r.Vectors), r.Usage, r.Model)
			}
			tape.Compare()
		})
	}
}
