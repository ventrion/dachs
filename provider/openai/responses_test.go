package openai

import (
	"context"
	"encoding/json/jsontext"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

// responsesModel plays a recording. Of its exchanges it keeps those with the
// given numbers in that order, or all if there are none: some recordings are
// not in the order of time, or contain what was done to set up the test.
func responsesModel(t *testing.T, tape, model string, exchanges ...int) (*replay.Tape, llm.Model) {
	x := replay.Load(t, "responses_"+tape)
	if len(exchanges) > 0 {
		var kept []replay.Exchange
		for _, i := range exchanges {
			kept = append(kept, x.Exchanges[i])
		}
		x.Exchanges = kept
	}
	return x, Client{Key: "test", HTTP: x.Client()}.Responses(model)
}

func with(o Options) agent.Option {
	o.PollEvery = time.Millisecond
	return agent.Settings(llm.Settings{Extra: []llm.ProviderOptions{&o}})
}

// answer returns a tool with a single string parameter that always gives the
// same answer.
func answer[In any](name, description, text string) tool.Tool {
	return tool.New(name, description, func(context.Context, In) (string, error) { return text, nil })
}

type countryInput struct {
	Country string `json:"country"`
}

// ask asks one question after another in the same conversation and returns the
// last result.
func ask(t *testing.T, a *agent.Agent[string], questions ...string) *agent.Result[string] {
	t.Helper()
	var last *agent.Result[string]
	for _, q := range questions {
		var opts []agent.Option
		if last != nil {
			opts = append(opts, agent.Continue(last.Conversation))
		}
		r, err := a.Run(t.Context(), q, opts...)
		if err != nil {
			t.Fatalf("%s: %v", q, err)
		}
		last = r
	}
	return last
}

// asked returns the long texts of a recorded request.
func asked(t *testing.T, x replay.Exchange) (question, instructions string) {
	var body struct {
		Input []struct {
			Content any `json:"content"`
		} `json:"input"`
		Instructions string `json:"instructions"`
	}
	if err := jsonx.Unmarshal(x.Request, &body); err != nil {
		t.Fatal(err)
	}
	return body.Input[len(body.Input)-1].Content.(string), body.Instructions
}

// marked returns the text at the start of a recorded request that a cache
// breakpoint follows.
func marked(t *testing.T, x replay.Exchange) string {
	var body struct {
		Input []struct {
			Content jsontext.Value `json:"content"`
		} `json:"input"`
	}
	var content []struct {
		Text string `json:"text"`
	}
	err := jsonx.Unmarshal(x.Request, &body)
	if err == nil {
		err = jsonx.Unmarshal(body.Input[0].Content, &content)
	}
	if err != nil {
		t.Fatal(err)
	}
	return content[0].Text
}

// skipEmpty removes the empty assistant messages that the recorded client has
// put before some tool calls.
func skipEmpty(t *testing.T, tape *replay.Tape) {
	for i, x := range tape.Exchanges {
		var body map[string]any
		if err := jsonx.Unmarshal(x.Request, &body); err != nil {
			t.Fatal(err)
		}
		body["input"] = slices.DeleteFunc(body["input"].([]any), func(item any) bool { return item.(map[string]any)["content"] == "" })
		tape.Exchanges[i].Request = jsonx.MustMarshal(body)
	}
}

// parts returns the parts of a type from all responses in a conversation.
func parts[P llm.ResponsePart](c agent.Conversation) []P {
	var list []P
	for _, m := range c.Messages {
		if r, ok := m.(*llm.Response); ok {
			for _, p := range r.Parts {
				if p, ok := p.(P); ok {
					list = append(list, p)
				}
			}
		}
	}
	return list
}

// compareCompaction compares the requests of a tape of which one follows a
// compaction. OpenAI returns the messages of the user next to the compaction,
// and its documentation demands to send them back. The recorded client did not.
func compareCompaction(t *testing.T, tape *replay.Tape, after int) {
	t.Helper()
	for i := range tape.Exchanges {
		var expected []string
		if i == after {
			expected = []string{"input"}
			var body struct {
				Input []struct {
					Type string `json:"type"`
					Role string `json:"role"`
				} `json:"input"`
			}
			if err := jsonx.Unmarshal(tape.Sent(i), &body); err != nil {
				t.Fatal(err)
			}
			n := len(body.Input)
			if n < 3 || body.Input[0].Role != "user" || body.Input[n-2].Type != "compaction" || body.Input[n-1].Role != "user" {
				t.Errorf("%+v", body.Input)
			}
		}
		if d := tape.Diff(i, expected...); len(d) > 0 {
			t.Error(d)
		}
	}
}

func TestResponsesReplay(t *testing.T) {
	ctx := t.Context()
	capital := answer[countryInput]("get_capital", "", "Potato City")

	t.Run("tool call", func(t *testing.T) {
		tape, m := responsesModel(t, "tool_call", "gpt-4o")
		r := ask(t, agent.Must(agent.New[string](m, agent.Tools(capital))), "What is the capital of PotatoLand?")
		if r.Output != "The capital of PotatoLand is Potato City." || r.Usage.InputTokens != 107 || r.Usage.OutputTokens != 29 || r.Usage.Requests != 2 {
			t.Error(r.Output, r.Usage)
		}
		tape.Compare("tools.*.description")
	})
	t.Run("tool output", func(t *testing.T) {
		tape, m := responsesModel(t, "tool_output", "gpt-4o")
		skipEmpty(t, tape)
		r, err := agent.Must(agent.New[city](m, agent.Tools(country("get_user_country")))).Run(ctx, largest)
		if err != nil || r.Output != (city{"Mexico City", "Mexico"}) {
			t.Error(r, err)
		}
		tape.Compare("tools.*.strict", "tools.*.description")
	})
	t.Run("native output", func(t *testing.T) {
		tape, m := responsesModel(t, "native_output", "gpt-4o")
		skipEmpty(t, tape)
		r, err := agent.Must(agent.New[city](m, agent.Tools(country("get_user_country")), agent.OutputMode(llm.OutputNative))).Run(ctx, largest)
		if err != nil || r.Output != (city{"Mexico City", "Mexico"}) {
			t.Error(r, err)
		}
		tape.Compare("tools.*.strict", "text.format.name")
	})
	t.Run("prompted output", func(t *testing.T) {
		tape, m := responsesModel(t, "prompted", "gpt-4o")
		skipEmpty(t, tape)
		r, err := agent.Must(agent.New[city](m, agent.Tools(country("get_user_country")), agent.OutputMode(llm.OutputPrompted))).Run(ctx, largest)
		if err != nil || r.Output != (city{"Mexico City", "Mexico"}) {
			t.Error(r, err)
		}
		tape.Compare("tools.*.strict", "input.0.content")
	})
	t.Run("stream", func(t *testing.T) {
		tape, m := responsesModel(t, "stream", "gpt-4o")
		s := agent.Must(agent.New[string](m, agent.Tools(answer[countryInput]("get_capital", "", "Paris")))).Stream(ctx, "What is the capital of France?")
		var text strings.Builder
		for d := range s.Text() {
			text.WriteString(d)
		}
		r, err := s.Result()
		if err != nil || r.Output != "The capital of France is Paris." || text.String() != r.Output {
			t.Errorf("%q %v %v", text.String(), r, err)
		}
		tape.Compare("tools.*.description")
	})
	t.Run("thinking and tools", func(t *testing.T) {
		tape, m := responsesModel(t, "thinking_tools", "gpt-5")
		plan := answer[struct {
			Plan string `json:"plan"`
		}]("update_plan", "", "plan updated")
		question, instructions := asked(t, tape.Exchanges[0])
		a := agent.Must(agent.New[string](m, agent.Tools(plan), agent.Instructions(instructions), agent.Thinking(llm.EffortLow), with(Options{ReasoningSummary: "detailed"})))
		r := ask(t, a, question)
		if thoughts := parts[*llm.ThinkingPart](r.Conversation); len(thoughts) < 3 || thoughts[0].Signature == "" || thoughts[1].Signature != "" {
			t.Errorf("%+v", thoughts)
		}
		if r.Usage.ThinkingTokens != 1792 || r.Usage.CacheReadTokens != 2048 {
			t.Error(r.Usage)
		}
		tape.Compare("tools.*.description")
	})
	t.Run("commentary", func(t *testing.T) {
		tape, m := responsesModel(t, "phase_stream", "gpt-5.5")
		a := agent.Must(agent.New[string](m, agent.Tools(capital), agent.Instructions("Briefly narrate what you are about to do before calling each tool."),
			with(Options{ReasoningContext: "auto"})))
		s := a.Stream(ctx, "What is the capital of PotatoLand?")
		r, err := s.Result()
		if err != nil {
			t.Fatal(err)
		}
		texts := parts[*llm.TextPart](r.Conversation)
		if len(texts) != 2 || texts[0].Origin.Details["phase"] != "commentary" || texts[1].Origin.Details["phase"] != "final_answer" || r.Output != texts[1].Text {
			t.Errorf("%q %+v", r.Output, texts)
		}
		// The recorded client replaced typographic quotes, and left the context to OpenAI.
		tape.Compare("tools.*.description", "input.2.content.0.text", "reasoning")
	})

	t.Run("web search", func(t *testing.T) {
		tape, m := responsesModel(t, "websearch", "gpt-5")
		a := agent.Must(agent.New[string](m, agent.Instructions("You are a helpful assistant."), agent.Native(&native.WebSearch{})))
		r := ask(t, a, "What is the weather in San Francisco today?", "how about Mexico City?")
		calls := parts[*llm.NativeCallPart](r.Conversation)
		if len(calls) != 2 || calls[0].Tool != native.KindWebSearch || !strings.Contains(calls[1].Args, "Mexico City") {
			t.Errorf("%+v", calls)
		}
		tape.Compare("tools.0.search_context_size")
	})
	t.Run("streamed web search", func(t *testing.T) {
		tape, m := responsesModel(t, "websearch_stream", "gpt-5")
		a := agent.Must(agent.New[string](m, agent.Instructions("You are a helpful assistant."), agent.Native(&native.WebSearch{}),
			with(Options{Include: []string{"web_search_call.action.sources"}})))
		s := a.Stream(ctx, "What is the weather in San Francisco today?")
		r, err := s.Result()
		if err != nil {
			t.Fatal(err)
		}
		if r, err = a.Run(ctx, "how about Mexico City?", agent.Continue(r.Conversation)); err != nil {
			t.Fatal(err)
		}
		results := parts[*llm.NativeResultPart](r.Conversation)
		if len(results) != 2 || results[0].Result == nil || results[1].Result == nil {
			t.Errorf("%+v", results)
		}
		tape.Compare("tools.0.search_context_size")
	})
	t.Run("citations from stored messages", func(t *testing.T) {
		tape, m := responsesModel(t, "citation_replay", "gpt-5.4-mini")
		a := agent.Must(agent.New[string](m, agent.Native(&native.WebSearch{})))
		r := ask(t, a, "Use web search to find Pydantic AI's GitHub repository and cite it.")
		text := parts[*llm.TextPart](r.Conversation)[0]
		if len(text.Citations) != 1 {
			t.Fatalf("%+v", text)
		}
		c := text.Citations[0]
		if c.URL != "https://github.com/pydantic/pydantic-ai?utm_source=openai" || !strings.Contains(text.Text[c.Start:c.End], "github.com") {
			t.Errorf("%+v", c)
		}
		var stored agent.Conversation
		if err := jsonx.Unmarshal(jsonx.MustMarshal(r.Conversation), &stored); err != nil {
			t.Fatal(err)
		}
		if _, err := a.Run(ctx, "Continue.", agent.Continue(stored)); err != nil {
			t.Fatal(err)
		}
		tape.Compare("tools.0.search_context_size")
	})
	t.Run("code", func(t *testing.T) {
		tape, m := responsesModel(t, "code", "gpt-5")
		a := agent.Must(agent.New[string](m, agent.Native(&native.CodeExecution{}), agent.Thinking(llm.EffortLow), with(Options{ReasoningSummary: "detailed"})))
		r := ask(t, a, "what is 65465-6544 * 65464-6+1.02255", "how about 2 to the power of 8?")
		calls, results := parts[*llm.NativeCallPart](r.Conversation), parts[*llm.NativeResultPart](r.Conversation)
		if len(calls) != 1 || !strings.Contains(calls[0].Args, `"code":"# compute`) || len(results) != 1 || results[0].CallID != calls[0].CallID || r.Output != "256" {
			t.Errorf("%q %+v %+v", r.Output, calls, results)
		}
		tape.Compare("input.2.outputs") // which the recorded client dropped
	})
	t.Run("file citation", func(t *testing.T) {
		tape, m := responsesModel(t, "file_citation", "gpt-4o", 3, 4)
		question, _ := asked(t, tape.Exchanges[0])
		r := ask(t, agent.Must(agent.New[string](m, agent.Native(&native.FileSearch{Stores: []string{"vs_6a8fd0164200819181a62bc431536e80"}}))), question)
		if c := parts[*llm.TextPart](r.Conversation)[0].Citations; len(c) != 1 || c[0].Document != "file-Jv1tq3ibScfNHqvHfzpkX4" || c[0].Title != "citation-source.txt" {
			t.Errorf("%+v", c)
		}
		question, _ = asked(t, tape.Exchanges[1])
		if _, err := agent.Must(agent.New[string](m)).Run(ctx, question, agent.Continue(r.Conversation)); err != nil {
			t.Fatal(err)
		}
		tape.Compare()
	})
	t.Run("file search results", func(t *testing.T) {
		tape, m := responsesModel(t, "file_search_results", "gpt-4o", 3)
		a := agent.Must(agent.New[string](m, agent.Instructions("You are a helpful assistant."),
			agent.Native(&native.FileSearch{Stores: []string{"vs_6939ad669c648191821c3a46f90cf33d"}}), with(Options{Include: []string{"file_search_call.results"}})))
		r := ask(t, a, "What is the capital of France?")
		if results := parts[*llm.NativeResultPart](r.Conversation); len(results) != 1 || len(results[0].Result.([]any)) != 1 {
			t.Errorf("%+v", results)
		}
		tape.Compare()
	})
	t.Run("MCP", func(t *testing.T) {
		tape, m := responsesModel(t, "mcp", "o4-mini")
		a := agent.Must(agent.New[string](m, agent.Instructions("You are a helpful assistant."), agent.Native(&native.MCP{
			Name: "deepwiki", URL: "https://mcp.deepwiki.com/mcp", Description: "DeepWiki MCP server", AllowedTools: []string{"ask_question"},
			Headers: map[string]string{"custom-header-key": "custom-header-value"},
		})))
		r := ask(t, a, "Can you tell me more about the pydantic/pydantic-ai repo? Keep your answer short", "What packages does the repo contain?")
		calls, results := parts[*llm.NativeCallPart](r.Conversation), parts[*llm.NativeResultPart](r.Conversation)
		if len(calls) != 2 || len(results) != 2 || calls[0].Args != `{"server":"deepwiki","action":"list_tools"}` ||
			!strings.HasPrefix(calls[1].Args, `{"server":"deepwiki","tool":"ask_question","arguments":{"repoName":`) || !strings.HasPrefix(results[1].Result.(string), "Pydantic AI") {
			t.Errorf("%+v %+v", calls, results)
		}
		// The recorded client did not send the results back.
		tape.Compare("input.1.tools", "input.3.output", "input.3.status")
	})
	t.Run("streamed MCP", func(t *testing.T) {
		tape, m := responsesModel(t, "mcp_backfill", "gpt-4.1")
		question, instructions := asked(t, tape.Exchanges[0])
		a := agent.Must(agent.New[string](m, agent.Instructions(instructions), agent.Native(&native.MCP{Name: "deepwiki", URL: "https://mcp.deepwiki.com/mcp"},
			&native.MCP{Name: "microsoft_learn", URL: "https://learn.microsoft.com/api/mcp"}, &native.MCP{Name: "gitmcp", URL: "https://gitmcp.io/pydantic/pydantic-ai"})))
		s := a.Stream(ctx, question)
		r, err := s.Result()
		if err != nil {
			t.Fatal(err)
		}
		results := parts[*llm.NativeResultPart](r.Conversation)
		if len(results) != 3 {
			t.Errorf("%d results", len(results))
		}
		for _, p := range results {
			if tools, _ := p.Result.([]any); len(tools) == 0 {
				t.Errorf("%+v", p)
			}
		}
		if !strings.Contains(r.Output, "microsoft_docs_search") {
			t.Error(r.Output)
		}
		tape.Compare()
	})
	t.Run("image generation", func(t *testing.T) {
		tape, m := responsesModel(t, "image_26", "gpt-5.5")
		a := agent.Must(agent.New[*llm.File](m, agent.Output(agent.Image()), agent.Native(&native.ImageGeneration{
			Model: "gpt-image-2.6-flare", AspectRatio: "1:1", Quality: "xhigh", Format: "jpeg", Compression: 10,
		})))
		r, err := a.Run(ctx, "Generate an image of a red circle on a white background.")
		if err != nil {
			t.Fatal(err)
		}
		if r.Output.MediaType != "image/jpeg" || len(r.Output.Data) < 30000 {
			t.Error(r.Output.MediaType, len(r.Output.Data))
		}
		if result := parts[*llm.NativeResultPart](r.Conversation)[0].Result.(map[string]any); result["size"] != "1024x1024" || result["revised_prompt"] == "" {
			t.Errorf("%+v", result)
		}
		tape.Compare("tools.0.action", "tools.0.background", "tools.0.moderation", "tools.0.partial_images") // defaults
	})
	t.Run("tool search", func(t *testing.T) {
		tape, m := responsesModel(t, "search_stateless", "gpt-5.4")
		rate := answer[struct {
			Pair string `json:"pair"`
		}]("get_exchange_rate", "Look up an exchange rate.", "USD/EUR: 0.92")
		a := agent.Must(agent.New[string](m, agent.Tools(tool.Defer(rate)), with(Options{ReasoningContext: "auto"})))
		first, _ := asked(t, tape.Exchanges[0])
		second, _ := asked(t, tape.Exchanges[1])
		r := ask(t, a, first, second)
		calls, results := parts[*llm.NativeCallPart](r.Conversation), parts[*llm.NativeResultPart](r.Conversation)
		if len(calls) != 1 || len(results) != 1 || calls[0].Tool != native.KindToolSearch || results[0].CallID != calls[0].CallID || r.Output != "USD/EUR: 0.92" {
			t.Errorf("%+v %+v %s", calls, results, r.Output)
		}
		// The recorded client rewrote the arguments of the search, and left the context to OpenAI.
		tape.Compare("input.1.arguments", "reasoning")
	})

	t.Run("image from a tool", func(t *testing.T) {
		tape, m := responsesModel(t, "tool_image", "gpt-5-mini")
		image := tool.New("get_file", "", func(context.Context, struct{}) (*llm.File, error) {
			f := llm.Upload("openai", "file-BVTjj4CLd1Z7cgppk5sL45")
			f.MediaType, f.Extra = "image/png", map[string]any{"detail": "auto"}
			return f, nil
		})
		r := ask(t, agent.Must(agent.New[string](m, agent.Tools(image))), "Use the get_file tool now to retrieve a image file, then describe what you received.")
		if !strings.Contains(r.Output, "kiwi") {
			t.Error(r.Output)
		}
		tape.Compare("tools.*.description", "tools.*.strict", "input.3.output")
		if !strings.Contains(string(tape.Sent(1)), `{"detail":"auto","file_id":"file-BVTjj4CLd1Z7cgppk5sL45","type":"input_image"}`) {
			t.Errorf("%s", tape.Sent(1))
		}
	})
	t.Run("previous response", func(t *testing.T) {
		tape, m := responsesModel(t, "previous", "gpt-4.1")
		weather := tool.New("get_weather", "", func(_ context.Context, in struct {
			City string `json:"city"`
		}) (string, error) {
			if in.City != "NYC" {
				return "", llm.Retryf(`Location not recognized. The tool only supports the airport code "NYC". Call again with city="NYC".`)
			}
			return "Sunny, 72F", nil
		})
		r := ask(t, agent.Must(agent.New[string](m, agent.Tools(weather))), "Say hi in one word, no punctuation.")
		a := agent.Must(agent.New[string](m, agent.Tools(weather), with(Options{PreviousResponse: r.Response().ID, Store: new(true)})))
		if _, err := a.Run(ctx, "What's the weather in New York?"); err != nil {
			t.Fatal(err)
		}
		tape.Compare("tools.*.description", "input.0.output")
	})

	t.Run("conversation", func(t *testing.T) {
		tape, m := responsesModel(t, "conversation", "gpt-4.1", 1, 2)
		question, instructions := asked(t, tape.Exchanges[0])
		a := agent.Must(agent.New[string](m, agent.Tools(answer[struct{}]("get_conversation_code", "", "TOOL-PAI-5222")), agent.Instructions(instructions),
			with(Options{Conversation: "conv_010000000000000000000000000000000000000000000000"})))
		if r := ask(t, a, question); r.Output != "TOOL-PAI-5222" {
			t.Error(r.Output)
		}
		tape.Compare("tools.*.description", "tools.*.strict")
	})

	t.Run("background", func(t *testing.T) {
		tape, m := responsesModel(t, "background_tool", "gpt-4o")
		weather := answer[struct {
			City string `json:"city"`
		}]("get_weather", "Get current weather for a city.", "Sunny and 72F in Paris")
		r := ask(t, agent.Must(agent.New[string](m, agent.Tools(weather), with(Options{Background: true}))), "What is the weather in Paris? Use the get_weather tool.")
		if !strings.Contains(r.Output, "72°F") || r.Usage.Requests != 2 {
			t.Error(r.Output, r.Usage)
		}
		tape.Compare()
	})
	t.Run("background with reasoning by ID", func(t *testing.T) {
		tape, m := responsesModel(t, "background_empty", "gpt-6.2-sol", 5, 0, 1, 2, 6, 3, 4)
		question, _ := asked(t, tape.Exchanges[0])
		weather := tool.New("get_weather", "", func(_ context.Context, in struct {
			City string `json:"city"`
		}) (string, error) {
			return "sunny in " + in.City, nil
		})
		a := agent.Must(agent.New[string](m, agent.Tools(weather), agent.Instructions("Be brief."), agent.Thinking(llm.EffortHigh), with(Options{Background: true})))
		ask(t, a, question)
		// The recorded client asks for a diagnosis of the cache.
		tape.Compare("tools.*.description", "prompt_cache_options")
	})
	t.Run("resumed stream", func(t *testing.T) {
		tape, m := responsesModel(t, "background_after", "gpt-4o")
		var events string
		if err := jsonx.Unmarshal(tape.Exchanges[0].Response, &events); err != nil {
			t.Fatal(err)
		}
		first, _, _ := strings.Cut(events, "\n\n")
		tape.Exchanges[0].Response = jsonx.MustMarshal(first + "\n\n")
		r, err := agent.Must(agent.New[string](m, with(Options{Background: true}))).Stream(ctx, "What is 2 + 2?").Result()
		if err != nil || r.Output != "2 + 2 equals 4." {
			t.Error(r, err)
		}
		tape.Compare()
	})
	t.Run("counting tokens", func(t *testing.T) {
		tape, m := responsesModel(t, "count_tools", "gpt-4.1-mini")
		n, err := m.(llm.TokenCounter).CountTokens(ctx, &llm.Prompt{
			Messages: llm.History{llm.UserText("What is the weather in Paris?")}, ToolChoice: llm.ToolChoice{Mode: llm.ChooseRequired},
			Tools: []llm.ToolSpec{{Name: "get_weather", Description: "Get the weather for a location"}},
		})
		if err != nil || n == 0 {
			t.Error(n, err)
		}
		tape.Compare("tools.0.parameters", "tools.0.strict")
	})

	t.Run("compaction", func(t *testing.T) {
		tape, m := responsesModel(t, "native_compaction", "gpt-5.4-nano", 0, 2, 1)
		p := &llm.Prompt{Instructions: []llm.Instruction{{Text: "Answer in one short sentence."}}, Messages: llm.History{llm.UserText("My name is Bob and my favorite color is teal.")}}
		first, err := m.Generate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		p.Messages = append(p.Messages, first)
		short, err := m.(llm.Compactor).Compact(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		p.Messages = append(p.Messages, short, llm.UserText("What is my favorite color?"))
		r, err := m.Generate(ctx, p)
		if err != nil || r.Text() != "Your favorite color is teal." || short.Usage.InputTokens != 140 {
			t.Errorf("%+v %v %v", r, short.Usage, err)
		}
		compareCompaction(t, tape, 2)
	})
	t.Run("compaction of stored responses", func(t *testing.T) {
		tape, m := responsesModel(t, "compact_chain", "gpt-4.1", 0, 1, 2, 3)
		p := &llm.Prompt{Settings: llm.Settings{Extra: []llm.ProviderOptions{&Options{PreviousResponse: "auto"}}}}
		for i, q := range []string{"What is 2+2?", "And 3+3?", "", "And 4+4?"} {
			var r *llm.Response
			var err error
			if q == "" {
				r, err = m.(llm.Compactor).Compact(ctx, p)
			} else {
				p.Messages = append(p.Messages, llm.UserText(q))
				r, err = m.Generate(ctx, p)
			}
			if err != nil {
				t.Fatal(i, err)
			}
			p.Messages = append(p.Messages, r)
		}
		compareCompaction(t, tape, 3)
	})
	t.Run("cache", func(t *testing.T) {
		tape, m := responsesModel(t, "uni12", "gpt-6-sol")
		a := agent.Must(agent.New[string](m, agent.Instructions(marked(t, tape.Exchanges[0])), agent.Caching(llm.CacheLong)))
		first := ask(t, a, "Reply with exactly: OK")
		second := ask(t, a, "Reply with exactly: OK")
		if first.Usage.CacheWriteTokens != 4021 || second.Usage.CacheReadTokens != 4021 {
			t.Error(first.Usage, second.Usage)
		}
		tape.Compare()
	})
	t.Run("cache breakpoint", func(t *testing.T) {
		tape, m := responsesModel(t, "cache", "gpt-5.6-sol")
		p := &llm.Prompt{
			Messages: llm.History{&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{
				llm.Text(marked(t, tape.Exchanges[0])), llm.CachePoint{}, llm.Text("Reply with exactly: OK"),
			}}}}},
			Settings: llm.Settings{
				Body:  map[string]any{"prompt_cache_options": map[string]any{"mode": "explicit", "ttl": "30m"}},
				Extra: []llm.ProviderOptions{&Options{PromptCacheKey: "pydantic-ai-prompt-cache-e2e-responses"}},
			},
		}
		for range tape.Exchanges {
			if _, err := m.Generate(ctx, p); err != nil {
				t.Fatal(err)
			}
		}
		tape.Compare("reasoning")
	})
}
