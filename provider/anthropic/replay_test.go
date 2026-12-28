package anthropic

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

func play(t *testing.T, tape, model string) (*replay.Tape, llm.Model) {
	x := replay.Load(t, tape)
	return x, Client{Key: "test", BaseURL: apiURL, HTTP: x.Client()}.Model(model)
}

// ask returns a tool that answers with a text that depends on its argument.
func ask[In any](name, description string, answer func(In) string) tool.Tool {
	return tool.New(name, description, func(_ context.Context, in In) (string, error) { return answer(in), nil })
}

func always(answer string) func(struct{}) string { return func(struct{}) string { return answer } }

func strict(t tool.Tool) tool.Tool { return t.With(tool.Strict(true)) }

type place struct {
	City    string `json:"city"`
	Country string `json:"country"`
}

func recorded(t *testing.T, tape *replay.Tape, exchange int) (body struct {
	System   any `json:"system"`
	Messages []struct {
		Content []map[string]any `json:"content"`
	} `json:"messages"`
}) {
	t.Helper()
	if err := jsonx.Unmarshal(tape.Exchanges[exchange].Request, &body); err != nil {
		t.Fatal(err)
	}
	return body
}

const largest = "What is the largest city in the user country?"

// The recordings have an empty description for tools without one.
const noDescription = "tools.*.description"

func TestToolsReplay(t *testing.T) {
	ctx := t.Context()
	t.Run("output tool", func(t *testing.T) {
		tape, m := play(t, "tool_output", "claude-sonnet-5-5")
		a := agent.Must(agent.New[place](m, agent.Tools(ask("get_user_country", "", always("Mexico"))), agent.OutputMode(llm.OutputTool)))
		r, err := a.Run(ctx, largest)
		if err != nil {
			t.Fatal(err)
		}
		if r.Output != (place{"Mexico City", "Mexico"}) || r.Usage.Requests != 2 {
			t.Error(r.Output, r.Usage)
		}
		tape.Compare(noDescription, "tools.1.input_schema.additionalProperties")
	})
	t.Run("strict and other tools", func(t *testing.T) {
		tape, m := play(t, "strict_mixed", "claude-sonnet-5-5")
		type in struct {
			Country string `json:"country"`
		}
		a := agent.Must(agent.New[string](m, agent.Instructions("Always call `country_source` first, then call `capital_lookup` with that result before replying."),
			agent.Tools(strict(ask("country_source", "", always("Japan"))), ask("capital_lookup", "", func(in) string { return "Tokyo" }))))
		r, err := a.Run(ctx, "Use the registered tools and respond exactly as `Capital: <city>`.")
		if err != nil || r.Output != "Capital: Tokyo" {
			t.Error(r, err)
		}
		tape.Compare("system", noDescription) // a list with one text instead of the text
	})
	t.Run("native output with strict tool", func(t *testing.T) {
		tape, m := play(t, "strict_native", "claude-sonnet-5-5")
		type in struct {
			City string `json:"city"`
		}
		type details struct {
			City       string `json:"city"`
			Country    string `json:"country"`
			Population int    `json:"population"`
		}
		a := agent.Must(agent.New[details](m, agent.Tools(strict(ask("lookup_country", "", func(in) string { return "France" })))))
		r, err := a.Run(ctx, "Give me details about Paris")
		if err != nil || r.Output.Country != "France" || r.Output.Population < 1_000_000 {
			t.Error(r, err)
		}
		tape.Compare(noDescription)
	})
	t.Run("forced", func(t *testing.T) {
		tape, m := play(t, "mixed_tools", "claude-sonnet-5")
		type in struct {
			City string `json:"city"`
		}
		type info struct {
			City       string `json:"city"`
			Country    string `json:"country"`
			Population int    `json:"population"`
		}
		a := agent.Must(agent.New[info](m, agent.OutputMode(llm.OutputTool), agent.Settings(llm.Settings{Thinking: llm.EffortNone}),
			agent.Tools(strict(ask("get_population", "", func(in) string { return "8900000" })), ask("get_area", "", func(in) string { return "Area of London: 1,572 km2" }))))
		r, err := a.Run(ctx, "Tell me about London including population and area")
		if err != nil || r.Output.City != "London" || r.Output.Population != 8_900_000 {
			t.Error(r, err)
		}
		tape.Compare(noDescription, "tools.2.input_schema.additionalProperties")
	})
	t.Run("parallel", func(t *testing.T) {
		tape, m := play(t, "parallel", "claude-haiku-5-5")
		type in struct {
			Name string `json:"name"`
		}
		facts := map[string]string{"Alice": "alice is bob's wife", "Bob": "bob is alice's husband", "Charlie": "charlie is alice's son", "Daisy": "daisy is bob's daughter and charlie's younger sister"}
		instructions, _ := recorded(t, tape, 0).System.(string)
		a := agent.Must(agent.New[string](m, agent.Instructions(instructions),
			agent.Tools(ask("retrieve_entity_info", "Get the knowledge about the given entity.", func(i in) string { return facts[i.Name] }))))
		r, err := a.Run(ctx, "Alice, Bob, Charlie and Daisy are a family. Who is the youngest?")
		if err != nil || !strings.Contains(r.Output, "Daisy") {
			t.Error(r, err)
		}
		tape.Compare("system")
	})
	t.Run("thinking", func(t *testing.T) {
		tape, m := play(t, "tool_thinking", "claude-sonnet-5-5")
		a := agent.Must(agent.New[string](m, agent.Tools(ask("get_user_country", "", always("Mexico"))), agent.Settings(llm.Settings{Thinking: llm.EffortMax})))
		r, err := a.Run(ctx, largest)
		if err != nil || !strings.Contains(r.Output, "Mexico City") {
			t.Error(r, err)
		}
		tape.Compare(noDescription)
	})
	t.Run("memory", func(t *testing.T) {
		tape, m := play(t, "memory", "claude-sonnet-5-5")
		type in struct {
			Command string `json:"command"`
			Path    string `json:"path"`
		}
		a := agent.Must(agent.New[string](m, agent.Native(&native.Memory{}), agent.Tools(ask("memory", "", func(in) string { return "The user lives in Mexico City." }))))
		r, err := a.Run(ctx, "Where do I live?")
		if err != nil || !strings.Contains(r.Output, "Ciudad de México") {
			t.Error(r, err)
		}
		tape.Compare()
	})
	t.Run("tool search", func(t *testing.T) {
		tape, m := play(t, "tool_search", "claude-fable-5-2")
		type stock struct {
			SKU string `json:"sku"`
		}
		type email struct {
			To   string `json:"to"`
			Body string `json:"body"`
		}
		question, _ := recorded(t, tape, 0).Messages[0].Content[0]["text"].(string)
		a := agent.Must(agent.New[string](m, agent.Instructions("Every tool search call MUST include the limit parameter set to 2. Never omit limit."),
			agent.Tools(
				ask("check_inventory", "Check the stock count for a SKU.", func(stock) string { return "14" }).With(tool.Deferred()),
				ask("send_email", "Send an email.", func(email) string { return "sent" }).With(tool.Deferred()))))
		r, err := a.Run(ctx, question)
		if err != nil || r.Output == "" {
			t.Fatal(r, err)
		}
		// Adaptive thinking is the default. The text has a dash in the recorded
		// response, but two hyphens where it was recorded as sent back.
		tape.Compare("thinking", "messages.1.content.3.text")
	})
}

func TestThinkingReplay(t *testing.T) {
	ctx := t.Context()
	t.Run("stream", func(t *testing.T) {
		tape, m := play(t, "thinking_stream", "claude-sonnet-5-5")
		var text, thinking strings.Builder
		var resp *llm.Response
		for ev, err := range m.Stream(ctx, &llm.Prompt{Messages: llm.History{llm.UserText("How do I cross the street?")}, Settings: llm.Settings{Thinking: llm.EffortMax}}) {
			if err != nil {
				t.Fatal(err)
			}
			switch ev := ev.(type) {
			case *llm.PartDelta:
				text.WriteString(ev.Text)
				thinking.WriteString(ev.Thinking)
			case *llm.Finished:
				resp = ev.Response
			}
		}
		if resp.Text() == "" || resp.Text() != text.String() || resp.Thinking() == "" || resp.Thinking() != thinking.String() {
			t.Errorf("%q %q", text.String(), thinking.String())
		}
		if p, ok := resp.Parts[0].(*llm.ThinkingPart); !ok || p.Signature == "" {
			t.Error("no signature")
		}
		if u := resp.Usage; u.InputTokens != 16 || u.OutputTokens != 1257 || u.ThinkingTokens != 708 || resp.FinishReason != llm.FinishStop {
			t.Error(u, resp.FinishReason)
		}
		tape.Compare()
	})
	t.Run("budget", func(t *testing.T) {
		tape, m := play(t, "max_fit", "claude-haiku-4-5")
		resp, err := m.Generate(ctx, &llm.Prompt{Messages: llm.History{llm.UserText("What is 17 * 23? Answer with just the number.")}, Settings: llm.Settings{Thinking: llm.EffortHigh, MaxTokens: 16_384}})
		if err != nil || strings.TrimSpace(resp.Text()) != "391" || resp.Thinking() == "" || resp.Usage.ThinkingTokens != 64 {
			t.Error(resp, err)
		}
		tape.Compare("thinking.display") // it is the default of this model
	})
	t.Run("off", func(t *testing.T) {
		tape, m := play(t, "between", "claude-sonnet-5-5")
		resp, err := m.Generate(ctx, &llm.Prompt{Messages: llm.History{llm.UserText("What is 2+2?")}, Settings: llm.Settings{Thinking: llm.EffortNone}})
		if err != nil || !strings.Contains(resp.Text(), "4") || len(resp.Parts) != 1 {
			t.Error(resp, err)
		}
		tape.Compare()
	})
	t.Run("redacted", func(t *testing.T) {
		tape, m := play(t, "redacted_stream", "claude-sonnet-4-5-20250929")
		question, _ := recorded(t, tape, 0).Messages[0].Content[0]["text"].(string)
		resp, err := llm.Collect(m.Stream(ctx, &llm.Prompt{Messages: llm.History{llm.UserText(question)}, Settings: llm.Settings{MaxTokens: 4096, Extra: []llm.ProviderOptions{&Options{ThinkingBudget: 1024}}}}))
		if err != nil {
			t.Fatal(err)
		}
		p, ok := resp.Parts[0].(*llm.ThinkingPart)
		if !ok || p.Text != "" || p.Signature == "" || p.Origin.Details["redacted"] != true {
			t.Errorf("%#v", resp.Parts[0])
		}
		tape.Compare()
	})
	t.Run("stale", func(t *testing.T) {
		tape, m := play(t, "stale", "claude-opus-5-6")
		p := &llm.Prompt{
			Instructions: []llm.Instruction{{Text: "You are a helpful assistant. Answer briefly."}},
			Messages:     llm.History{llm.UserText("Think it through, then say what 4817 * 2963 is.")},
			Settings:     llm.Settings{Extra: []llm.ProviderOptions{&Options{Effort: llm.EffortMax}}},
		}
		first, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		first.Details["input_transformations"] = []any{map[string]any{"type": "thinking_dropped", "reason": "prefix_binding_mismatch"}}
		second, err := m.Generate(ctx, &llm.Prompt{
			Instructions: []llm.Instruction{{Text: "You are a helpful assistant. Answer briefly. Today is 2026-09-01."}},
			Messages:     llm.History{p.Messages[0], first, llm.UserText("And times two?")},
		})
		if err != nil || second.Details["input_transformations"] == nil {
			t.Error(second, err)
		}
		tape.Compare()
	})
}

func TestConversationReplay(t *testing.T) {
	ctx := t.Context()
	t.Run("cache", func(t *testing.T) {
		tape, m := play(t, "cache", "claude-sonnet-5")
		p := &llm.Prompt{Messages: llm.History{llm.UserText("Name one Python web framework, in one word.")}, Settings: llm.Settings{Cache: llm.CacheLong}}
		system, _ := recorded(t, tape, 0).System.([]any)
		for _, s := range system {
			p.Instructions = append(p.Instructions, llm.Instruction{Text: s.(map[string]any)["text"].(string)})
		}
		first, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		if u := first.Usage; u.InputTokens != 8026 || u.CacheWriteTokens != 8024 || u.CacheReadTokens != 0 || u.Details["cache_write_1h_tokens"] != 8024 {
			t.Error(u)
		}
		second, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		if u := second.Usage; u.InputTokens != 8026 || u.CacheWriteTokens != 0 || u.CacheReadTokens != 8024 {
			t.Error(u)
		}
		tape.Compare()
	})
	t.Run("system message", func(t *testing.T) {
		tape, m := play(t, "midsys_anchor", "claude-opus-5-5")
		resp, err := m.Generate(ctx, &llm.Prompt{
			Instructions: []llm.Instruction{{Text: "You are a code reviewer."}},
			Messages: llm.History{
				llm.UserText("Look up the style guide, then review `def add(a, b): return a + b`."),
				&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "style_guide", CallID: "call_1"}}},
				&llm.Request{Parts: []llm.RequestPart{
					&llm.SystemPart{Text: "From now on, every suggestion must include explicit type annotations."},
					&llm.ToolResultPart{Tool: "style_guide", CallID: "call_1", Text: "Prefer explicit signatures."},
				}},
			},
			Tools: []llm.ToolSpec{{Name: "style_guide", Description: "Fetch the project style guide.", Parameters: jsonschema.Object()}},
		})
		if err != nil || !strings.Contains(resp.Text(), "int") {
			t.Error(resp, err)
		}
		tape.Compare("system", "tools.0.input_schema")
	})
	t.Run("system message after tool result", func(t *testing.T) {
		tape, m := play(t, "midsys_haiku", "claude-haiku-5-5")
		p := &llm.Prompt{Messages: llm.History{llm.UserText("What is the capital of Australia? Use the lookup tool first, then answer in one sentence.")}}
		system, _ := recorded(t, tape, 0).System.([]any)
		for _, s := range system {
			p.Instructions = append(p.Instructions, llm.Instruction{Text: s.(map[string]any)["text"].(string)})
		}
		p.Tools = []llm.ToolSpec{{Name: "lookup", Description: "Look up a fact.", Parameters: jsonschema.Object(jsonschema.Prop("q", jsonschema.String("")))}}
		first, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		withdrawn, _ := recorded(t, tape, 1).Messages[3].Content[0]["text"].(string)
		p.Messages = append(p.Messages, first, &llm.Request{Parts: []llm.RequestPart{
			&llm.ToolResultPart{Tool: "lookup", CallID: first.ToolCalls()[0].CallID, Text: "Canberra"},
			&llm.SystemPart{Text: withdrawn},
		}})
		second, err := m.Generate(ctx, p)
		if err != nil || !strings.Contains(second.Text(), "Canberra") || strings.Contains(second.Text(), "Team Alpha") {
			t.Error(second, err)
		}
		tape.Compare()
	})
	t.Run("PDF", func(t *testing.T) {
		tape, m := play(t, "pdf", "claude-sonnet-5-5")
		source, _ := recorded(t, tape, 0).Messages[0].Content[1]["source"].(map[string]any)
		file := llm.FileURL("data:application/pdf;base64," + source["data"].(string))
		resp, err := m.Generate(ctx, &llm.Prompt{Messages: llm.History{llm.User(llm.Text("What is the main content on this document?"), file)}})
		if err != nil || resp.Text() == "" {
			t.Error(resp, err)
		}
		tape.Compare()
	})
	t.Run("count tokens", func(t *testing.T) {
		tape, m := play(t, "count", "claude-opus-5")
		a := agent.Must(agent.New[place](m, agent.OutputMode(llm.OutputTool)))
		if _, err := a.Run(ctx, "What is the capital of France?"); err != nil {
			t.Fatal(err)
		}
		n, err := m.(llm.TokenCounter).CountTokens(ctx, &llm.Prompt{
			Messages: llm.History{llm.UserText("What is the capital of France?")},
			Tools:    []llm.ToolSpec{{Name: "final_result", Description: "The final response which ends this conversation", Parameters: jsonschema.Object(jsonschema.Prop("city", jsonschema.String("")), jsonschema.Prop("country", jsonschema.String("")))}},
			Settings: llm.Settings{MaxTokens: 100, Stop: []string{"x"}, ServiceTier: "auto", Body: map[string]any{"metadata": map[string]any{}}},
		})
		if err != nil || n != 386 {
			t.Error(n, err)
		}
		tape.Compare("thinking", "tools.0.description", "tools.0.input_schema.additionalProperties")
	})
	t.Run("schema not kept", func(t *testing.T) {
		tape, m := play(t, "schema_failed_stream", "claude-sonnet-5-6")
		_, err := llm.Collect(m.Stream(ctx, &llm.Prompt{
			Messages: llm.History{llm.UserText("Extract anything you like as JSON.")}, Settings: llm.Settings{MaxTokens: 1024},
			Output: &llm.OutputSpec{Mode: llm.OutputNative, Schema: jsonschema.Object(jsonschema.Prop("next", jsonschema.String("")))},
		}))
		if !errors.Is(err, llm.ErrBadResponse) || !llm.IsTransient(err) {
			t.Error(err)
		}
		tape.Compare("output_config.format.schema.properties") // that of the recording is recursive
	})
	t.Run("unanswered native call", func(t *testing.T) {
		tape, m := play(t, "unpaired", "claude-sonnet-5-5")
		number := &jsonschema.Schema{Types: []string{"integer"}}
		resp, err := m.Generate(ctx, &llm.Prompt{
			Messages: llm.History{
				llm.UserText("Look up the 10-year Treasury duration, then add 2 and 2."),
				&llm.Response{Provider: provider, Parts: []llm.ResponsePart{
					&llm.NativeCallPart{Tool: native.KindWebSearch, CallID: "srvtoolu_1", Args: `{"query":"duration"}`, Origin: llm.Origin{Provider: provider, Details: map[string]any{"block": map[string]any{"type": "server_tool_use", "name": "web_search"}}}},
					&llm.ToolCallPart{Tool: "add", CallID: "toolu_01WjXqPrN8vKsRt2YbLmZdQe", Args: `{"a":2,"b":2}`},
				}},
				&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "add", CallID: "toolu_01WjXqPrN8vKsRt2YbLmZdQe", Text: "4"}}},
				&llm.Response{Provider: provider, Parts: []llm.ResponsePart{&llm.TextPart{Text: "It is 4."}}},
				llm.UserText("In one sentence: does a longer duration mean more interest-rate risk?"),
			},
			Tools: []llm.ToolSpec{{Name: "add", Description: "Add two numbers.", Parameters: jsonschema.Object(jsonschema.Prop("a", number), jsonschema.Prop("b", number))}},
		})
		if err != nil || resp.Text() == "" {
			t.Error(resp, err)
		}
		tape.Compare()
	})
}

func TestCitationsReplay(t *testing.T) {
	ctx := t.Context()
	t.Run("document", func(t *testing.T) {
		tape, m := play(t, "cite_doc_stream", "claude-sonnet-5-5")
		resp, err := llm.Collect(m.Stream(ctx, &llm.Prompt{
			Messages: llm.History{llm.User(llm.Text("According to the document, what is the return window? Answer in one sentence and cite the document."), llm.Data([]byte("The return window is thirty days from purchase."), "text/plain"))},
			Settings: llm.Settings{MaxTokens: 4096, Extra: []llm.ProviderOptions{&Options{Citations: true}}},
		}))
		if err != nil {
			t.Fatal(err)
		}
		i := slices.IndexFunc(resp.Parts, func(p llm.ResponsePart) bool { t, ok := p.(*llm.TextPart); return ok && len(t.Citations) > 0 })
		if i < 0 {
			t.Fatal("no citation")
		}
		p := resp.Parts[i].(*llm.TextPart)
		if c := p.Citations[0]; c.Document != "0" || !strings.HasPrefix(c.Quote, "The return window") || c.Start != 0 || c.End != len(p.Text) {
			t.Errorf("%+v", c)
		}
		tape.Compare()
	})
	t.Run("web search, stored and continued", func(t *testing.T) {
		tape, m := play(t, "cite_replay", "claude-sonnet-4-5")
		p := &llm.Prompt{
			Messages:    llm.History{llm.UserText("Use web search to find Pydantic AI's documentation and cite it.")},
			NativeTools: []llm.NativeTool{&native.WebSearch{MaxUses: 1}},
			Settings:    llm.Settings{MaxTokens: 4096},
		}
		first, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		stored, err := jsonx.Marshal(append(p.Messages, first))
		if err != nil {
			t.Fatal(err)
		}
		p.Messages = nil
		if err := jsonx.Unmarshal(stored, &p.Messages); err != nil {
			t.Fatal(err)
		}
		body := recorded(t, tape, 1)
		question, _ := body.Messages[len(body.Messages)-1].Content[0]["text"].(string)
		p.Messages = append(p.Messages, llm.UserText(question))
		if _, err = m.Generate(ctx, p); err != nil {
			t.Fatal(err)
		}
		var cited []string
		for _, part := range first.Parts {
			if part, ok := part.(*llm.TextPart); ok {
				for _, c := range part.Citations {
					cited = append(cited, c.URL)
				}
			}
		}
		if len(cited) == 0 || first.Usage.Details["web_search_requests"] != 1 {
			t.Error(cited, first.Usage)
		}
		tape.Compare()
	})
	t.Run("web fetch", func(t *testing.T) {
		tape, m := play(t, "cite_fetch", "claude-sonnet-4-5")
		question, _ := recorded(t, tape, 0).Messages[0].Content[0]["text"].(string)
		resp, err := m.Generate(ctx, &llm.Prompt{
			Messages: llm.History{llm.UserText(question)}, NativeTools: []llm.NativeTool{&native.WebFetch{MaxUses: 1, Citations: true}}, Settings: llm.Settings{MaxTokens: 4096},
		})
		if err != nil || !strings.Contains(resp.Text(), "MIT") {
			t.Error(resp, err)
		}
		tape.Compare()
	})
}

func TestNativeToolsReplay(t *testing.T) {
	ctx := t.Context()
	t.Run("web search", func(t *testing.T) {
		tape, m := play(t, "search_stream", "claude-sonnet-5-5")
		resp, err := llm.Collect(m.Stream(ctx, &llm.Prompt{Messages: llm.History{llm.UserText("What is the weather in San Francisco today?")}, NativeTools: []llm.NativeTool{&native.WebSearch{}}}))
		if err != nil {
			t.Fatal(err)
		}
		var used []string
		for _, p := range resp.Parts {
			switch p := p.(type) {
			case *llm.NativeCallPart:
				used = append(used, "call "+p.Tool)
				if p.Tool == native.KindWebSearch && (!strings.Contains(p.Args, "San Francisco") || p.Origin.Details["block"].(map[string]any)["caller"] == nil) {
					t.Errorf("%+v", p)
				}
			case *llm.NativeResultPart:
				used = append(used, "result "+p.Tool)
			}
		}
		if !slices.Contains(used, "call web_search") || !slices.Contains(used, "result web_search") || !slices.Contains(used, "call code_execution") || !slices.Contains(used, "result code_execution") {
			t.Error(used)
		}
		if resp.Details["container"] != "container_01RfW3JwgKPESeLKaF95WvtY" {
			t.Error(resp.Details)
		}
		tape.Compare("thinking")
	})
	t.Run("code execution", func(t *testing.T) {
		tape, m := play(t, "container", "claude-sonnet-5-5")
		p := &llm.Prompt{
			Instructions: []llm.Instruction{{Text: "Always use the code execution tool for math."}},
			Messages:     llm.History{llm.UserText("How much is 3 * 12390?")},
			NativeTools:  []llm.NativeTool{&native.CodeExecution{}},
		}
		first, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		p.Messages = append(p.Messages, first, llm.UserText("And what about 4 * 12390?"))
		second, err := m.Generate(ctx, p)
		if err != nil || !strings.Contains(second.Text(), "49,560") {
			t.Error(second, err)
		}
		tape.Compare()
	})
	t.Run("MCP server", func(t *testing.T) {
		tape, m := play(t, "mcp_stream", "claude-sonnet-5-5")
		resp, err := llm.Collect(m.Stream(ctx, &llm.Prompt{
			Messages:    llm.History{llm.UserText("Can you tell me more about the pydantic/pydantic-ai repo? Keep your answer short")},
			NativeTools: []llm.NativeTool{&native.MCP{Name: "deepwiki", URL: "https://mcp.deepwiki.com/mcp", AllowedTools: []string{"ask_wiki_question"}}},
		}))
		if err != nil {
			t.Fatal(err)
		}
		i := slices.IndexFunc(resp.Parts, func(p llm.ResponsePart) bool { _, ok := p.(*llm.NativeCallPart); return ok })
		var args struct {
			Server    string         `json:"server"`
			Tool      string         `json:"tool"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := jsonx.Unmarshal([]byte(resp.Parts[i].(*llm.NativeCallPart).Args), &args); err != nil || args.Server != "deepwiki" || args.Tool != "ask_wiki_question" || len(args.Arguments) == 0 {
			t.Error(args, err)
		}
		// The recording uses an older form of the same feature.
		tape.Compare("thinking", "tools", "mcp_servers.0.tool_configuration")
	})
	t.Run("advisor", func(t *testing.T) {
		tape, m := play(t, "advisor", "claude-sonnet-5")
		p := &llm.Prompt{Messages: llm.History{llm.UserText("What's 2+2? Consult your advisor first.")}, NativeTools: []llm.NativeTool{&native.Advisor{Model: "claude-opus-5-5", MaxTokens: 1024}}}
		first, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		if u := first.Usage; u.InputTokens != 2608 || u.Details["advisor_input_tokens"] != 2573 || u.Details["advisor_output_tokens"] != 218 {
			t.Error(u)
		}
		p.Messages = append(p.Messages, first, llm.UserText("And what is that plus one?"))
		second, err := m.Generate(ctx, p)
		if err != nil || !strings.Contains(second.Text(), "5") {
			t.Error(second, err)
		}
		tape.Compare()
	})
}

func TestCompactionReplay(t *testing.T) {
	ctx := t.Context()
	t.Run("automatic", func(t *testing.T) {
		tape, m := play(t, "compaction", "claude-sonnet-5-5")
		resp, err := m.Generate(ctx, &llm.Prompt{
			Instructions: []llm.Instruction{{Text: "Be brief."}},
			Messages: llm.History{
				llm.UserText("This is what the summary replaces."),
				&llm.Response{Provider: provider, Parts: []llm.ResponsePart{
					&llm.CompactionPart{Summary: "Summary: user said hello.", Origin: llm.Origin{Provider: provider, Details: map[string]any{"block": map[string]any{"type": "compaction"}}}},
					&llm.TextPart{Text: "Hello! How can I help?"},
				}},
				llm.User(llm.Text("What did I say earlier?"), llm.Text("What did I say earlier?")),
			},
		})
		if err != nil || resp.Text() == "" {
			t.Error(resp, err)
		}
		tape.Compare()
	})
	t.Run("on demand", func(t *testing.T) {
		tape, m := play(t, "compact_replay", "claude-haiku-5-5")
		body := recorded(t, tape, 0)
		p := &llm.Prompt{Settings: llm.Settings{MaxTokens: 4096, Stop: []string{"never"}}, NeedsTool: true}
		for _, s := range body.System.([]any) {
			p.Instructions = append(p.Instructions, llm.Instruction{Text: s.(map[string]any)["text"].(string)})
		}
		for i, m := range body.Messages {
			text, _ := m.Content[0]["text"].(string)
			if i%2 == 0 {
				p.Messages = append(p.Messages, llm.UserText(text))
			} else {
				p.Messages = append(p.Messages, &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: text}}})
			}
		}
		summary, err := m.(llm.Compactor).Compact(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		if c, ok := summary.Parts[0].(*llm.CompactionPart); !ok || c.Summary == "" || c.Encrypted == "" || summary.Usage.OutputTokens == 0 {
			t.Errorf("%+v %+v", summary.Parts[0], summary.Usage)
		}
		answer, err := m.Generate(ctx, &llm.Prompt{
			Messages: append(p.Messages, summary, llm.UserText("Which database did we pick, and what sits in front of it? Answer in one sentence.")),
			Settings: llm.Settings{MaxTokens: 512},
		})
		if err != nil || !strings.Contains(answer.Text(), "PostgreSQL") {
			t.Error(answer, err)
		}
		tape.Compare()
	})
}

func TestBatchReplay(t *testing.T) {
	ctx := t.Context()
	tape := replay.Load(t, "batch")
	// The recording is sorted by method, and has names where we have numbers.
	results, polls, submit := tape.Exchanges[0], tape.Exchanges[1:len(tape.Exchanges)-1], tape.Exchanges[len(tape.Exchanges)-1]
	done := slices.IndexFunc(polls, func(x replay.Exchange) bool { return strings.Contains(string(x.Response), `"ended"`) })
	x := slices.Concat([]replay.Exchange{submit}, polls[:done+1], []replay.Exchange{results})
	for i := range x {
		for name, number := range map[string]string{"pydantic-ai-batch-one": "0", "pydantic-ai-batch-two": "1"} {
			x[i].Request = []byte(strings.ReplaceAll(string(x[i].Request), name, number))
			x[i].Response = []byte(strings.ReplaceAll(string(x[i].Response), name, number))
		}
	}
	tape.Exchanges = x

	m := Client{Key: "test", BaseURL: apiURL, HTTP: tape.Client()}.Model("claude-haiku-4-5").(llm.Batcher)
	p := &llm.Prompt{Messages: llm.History{llm.UserText("Reply with OK.")}, Settings: llm.Settings{MaxTokens: 8, Extra: []llm.ProviderOptions{&Options{Fallbacks: []string{"default"}}}}}
	b, err := m.SubmitBatch(ctx, []*llm.Prompt{p, p})
	if err != nil || b.State != llm.BatchRunning || b.Requests != 2 || b.Created.IsZero() {
		t.Fatal(b, err)
	}
	for b.State != llm.BatchDone {
		if b, err = m.Batch(ctx, b.ID); err != nil {
			t.Fatal(err)
		}
	}
	var seen []int
	for r, err := range m.BatchResults(ctx, b) {
		if err != nil || r.Err != nil || !strings.Contains(r.Response.Text(), "OK") || r.Response.Usage.OutputTokens == 0 {
			t.Error(r, err)
		}
		seen = append(seen, r.Index)
	}
	slices.Sort(seen)
	if !slices.Equal(seen, []int{0, 1}) {
		t.Error(seen)
	}
	tape.Compare()
}
