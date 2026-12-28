package openai

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

type city struct {
	City    string `json:"city"`
	Country string `json:"country"`
}

type language struct {
	Country  string `json:"country"`
	Language string `json:"language"`
}

func country(name string) tool.Tool {
	return tool.New(name, "", func(context.Context, struct{}) (string, error) { return "Mexico", nil })
}

const largest = "What is the largest city in the user country?"

func chatModel(t *testing.T, tape, model string) (*replay.Tape, llm.Model) {
	x := replay.Load(t, tape)
	c := Client{Key: "test", HTTP: x.Client()}
	if strings.HasPrefix(model, "gemini") {
		c.BaseURL = "https://generativelanguage.googleapis.com/v1beta/openai/"
	}
	return x, c.Chat(model)
}

func TestChatReplay(t *testing.T) {
	ctx := t.Context()
	t.Run("tool output", func(t *testing.T) {
		tape, m := chatModel(t, "chat_tool_output", "gpt-4o")
		a := agent.Must(agent.New[city](m, agent.Tools(country("get_user_country"))))
		r, err := a.Run(ctx, largest)
		if err != nil {
			t.Fatal(err)
		}
		if r.Output != (city{"Mexico City", "Mexico"}) {
			t.Error(r.Output)
		}
		tape.Compare("n", "tools.*.function.strict", "tools.1.function.description", "tools.1.function.parameters.additionalProperties")
	})
	t.Run("native output", func(t *testing.T) {
		tape, m := chatModel(t, "chat_native", "gpt-4o")
		a := agent.Must(agent.New[city](m, agent.Tools(country("get_user_country")), agent.OutputMode(llm.OutputNative)))
		r, err := a.Run(ctx, largest)
		if err != nil {
			t.Fatal(err)
		}
		if r.Output != (city{"Mexico City", "Mexico"}) {
			t.Error(r.Output)
		}
		tape.Compare("n", "tools.*.function.strict", "response_format.json_schema.name", "response_format.json_schema.strict", "response_format.json_schema.schema.additionalProperties")
	})
	t.Run("instructions", func(t *testing.T) {
		tape, m := chatModel(t, "chat_instructions", "gpt-4.1-mini")
		temperature := tool.New("get_temperature", "", func(_ context.Context, in struct {
			City string `json:"city"`
		}) (float64, error) {
			return 20, nil
		})
		a := agent.Must(agent.New[string](m, agent.Tools(temperature), agent.Instructions("You are a helpful assistant.")))
		r, err := a.Run(ctx, "What is the temperature in Tokyo?")
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(r.Output, "20") || r.Usage.InputTokens == 0 {
			t.Error(r.Output, r.Usage)
		}
		tape.Compare("n", "messages.3.content")
	})
	t.Run("web search", func(t *testing.T) {
		tape, m := chatModel(t, "chat_websearch", "gpt-4o-search-preview")
		a := agent.Must(agent.New[string](m, agent.Instructions("You are a helpful assistant."),
			agent.Native(&native.WebSearch{Location: &native.Location{City: "Utrecht", Country: "NL"}})))
		r, err := a.Run(ctx, "What is the current temperature?")
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(r.Output, "Utrecht") {
			t.Error(r.Output)
		}
		tape.Compare("web_search_options.search_context_size")
	})
	t.Run("calls without IDs", func(t *testing.T) {
		tape, m := chatModel(t, "chat_no_ids", "gemini-2.5-pro-preview-05-06")
		now := tool.New("get_current_time", "Get the current time.", func(context.Context, struct{}) (string, error) { return "Noon", nil })
		a := agent.Must(agent.New[string](m, agent.Tools(now)))
		r, err := a.Run(ctx, "What is the current time?")
		if err != nil {
			t.Fatal(err)
		}
		if r.Output != "The current time is Noon." {
			t.Error(r.Output)
		}
		tape.Compare()
	})
	t.Run("invalid tool name", func(t *testing.T) {
		_, m := chatModel(t, "chat_bad_name", "gpt-4.1-mini")
		_, err := m.Generate(ctx, &llm.Prompt{Messages: llm.History{llm.UserText("Call the tool.")}})
		var e *llm.APIError
		if !errors.As(err, &e) || e.Status != 400 || !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("%v", err)
		}
	})
	t.Run("stream", func(t *testing.T) {
		tape, m := chatModel(t, "chat_stream", "gpt-5")
		a := agent.Must(agent.New[string](m, agent.Settings(llm.Settings{Extra: []llm.ProviderOptions{&Options{Moderation: map[string]any{"model": "omni-moderation-latest"}}}})))
		s := a.Stream(ctx, "What is the capital of France?")
		var text strings.Builder
		for d := range s.Text() {
			text.WriteString(d)
		}
		r, err := s.Result()
		if err != nil || r.Output != text.String() || r.Output == "" || r.Usage.OutputTokens == 0 {
			t.Errorf("%q %q %v %v", text.String(), r.Output, r.Usage, err)
		}
		tape.Compare()
	})
}
