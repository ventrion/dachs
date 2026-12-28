package mcp

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
)

func TestServerUsesModel(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		srv := newServer(nil)
		add(srv, "joke", func(ctx context.Context, r *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
			q := &sdk.CreateMessageWithToolsParams{
				MaxTokens: 50, Temperature: 0.5, SystemPrompt: "Be funny.", StopSequences: []string{"!"},
				Messages: []*sdk.SamplingMessageV2{{Role: "user", Content: []sdk.Content{&sdk.TextContent{Text: "A joke, please"}}}},
			}
			var a *sdk.CreateMessageWithToolsResult
			if version == legacy {
				var err error
				if a, err = r.Session.CreateMessageWithTools(ctx, q); err != nil {
					return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: err.Error()}}}, nil
				}
			} else if a, _ = r.Params.InputResponses["q"].(*sdk.CreateMessageWithToolsResult); a == nil {
				return &sdk.CallToolResult{InputRequests: sdk.InputRequestMap{"q": q}}, nil
			}
			return text(a.Model + "/" + a.StopReason + ": " + a.Content[0].(*sdk.TextContent).Text), nil
		})
		s, _ := connected(t, srv, version)
		funny := agenttest.Script(
			agenttest.Respond(&llm.Response{FinishReason: llm.FinishStop, Usage: llm.Usage{InputTokens: 7}, Parts: []llm.ResponsePart{&llm.ThinkingPart{Text: "hm"}, &llm.TextPart{Text: "Knock knock"}}}),
			agenttest.Text("Another"),
		)
		s.Sampling = funny
		m := agenttest.Script(agenttest.Call("joke", `{}`), agenttest.Text("done"))
		res, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go")
		if err != nil {
			t.Fatal(err)
		}
		if r := lastResult(m); r.Text != "script/endTurn: Knock knock" {
			t.Errorf("%+v", r)
		}
		if u := res.Usage; u.Requests != 3 || u.InputTokens < 7 {
			t.Errorf("usage = %+v", u)
		}
		p := funny.Prompts()[0]
		if p.Settings.MaxTokens != 50 || *p.Settings.Temperature != 0.5 || p.Settings.Stop[0] != "!" || p.Instructions[0].Text != "Be funny." || len(p.Messages) != 1 {
			t.Errorf("prompt = %+v", p)
		}

		// The request of the server counts towards the limits of the run.
		m = agenttest.Script(agenttest.Call("joke", `{}`), agenttest.Text("done"))
		_, err = newAgent(t, m, agent.Tools(s), agent.Limit(agent.Limits{Requests: 1})).Run(t.Context(), "go")
		if err == nil || len(funny.Prompts()) != 1 {
			t.Errorf("err = %v, %d requests", err, len(funny.Prompts()))
		}
	})
}

func TestSamplingPrompt(t *testing.T) {
	req := &sdk.CreateMessageWithToolsParams{
		Tools:      []*sdk.Tool{{Name: "add", Description: "Adds.", InputSchema: map[string]any{"type": "object"}}},
		ToolChoice: &sdk.ToolChoice{Mode: "required"},
		Messages: []*sdk.SamplingMessageV2{
			{Role: "user", Content: []sdk.Content{&sdk.ImageContent{Data: png, MIMEType: "image/png"}, &sdk.AudioContent{Data: []byte("RIFF"), MIMEType: "audio/wav"}}},
			{Role: "assistant", Content: []sdk.Content{
				&sdk.TextContent{Text: "Let me see"}, &sdk.ToolUseContent{ID: "1", Name: "add", Input: map[string]any{"a": 1}},
				&sdk.ImageContent{Data: png, MIMEType: "image/png"}, &sdk.AudioContent{Data: []byte("RIFF"), MIMEType: "audio/wav"},
			}},
			{Role: "user", Content: []sdk.Content{
				&sdk.TextContent{Text: "Well?"}, &sdk.ToolResultContent{ToolUseID: "1", IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: "overflow"}}},
			}},
		},
	}
	p, err := samplingPrompt(req)
	if err != nil {
		t.Fatal(err)
	}
	image, sound := llm.Data(png, "image/png"), llm.Data([]byte("RIFF"), "audio/wav")
	want := llm.History{
		llm.User(image, sound),
		&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Let me see"}, &llm.ToolCallPart{Tool: "add", CallID: "1", Args: `{"a":1}`}, &llm.FilePart{File: image}, &llm.FilePart{File: sound}}},
		&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "add", CallID: "1", Outcome: llm.Failed, Text: "overflow"}, &llm.UserPart{Content: []llm.Content{llm.Text("Well?")}}}},
	}
	if !reflect.DeepEqual(p.Messages, want) {
		t.Errorf("messages = %+v", p.Messages)
	}
	if p.ToolChoice.Mode != llm.ChooseRequired || p.Tools[0].Name != "add" || !p.Tools[0].Parameters.Is("object") {
		t.Errorf("%+v %+v", p.ToolChoice, p.Tools)
	}

	for name, messages := range map[string][]*sdk.SamplingMessageV2{
		"result without a call":   {{Role: "user", Content: []sdk.Content{&sdk.ToolResultContent{ToolUseID: "1"}}}},
		"call by the user":        {{Role: "user", Content: []sdk.Content{&sdk.ToolUseContent{ID: "1"}}}},
		"result by the assistant": {{Role: "assistant", Content: []sdk.Content{&sdk.ToolResultContent{ToolUseID: "1"}}}},
	} {
		if _, err := samplingPrompt(&sdk.CreateMessageWithToolsParams{Messages: messages}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}

	m := agenttest.Script()
	m.ModelInfo.Profile.Tools = false
	if _, err := sample(t.Context(), m, req); !errors.Is(err, llm.ErrUnsupported) {
		t.Errorf("err = %v", err)
	}
	if _, err := sample(t.Context(), agenttest.Script(agenttest.Fail(errors.New("down"))), &sdk.CreateMessageWithToolsParams{}); err == nil {
		t.Error("the error of the model was dropped")
	}
}

// An agent offered as a tool uses the model of whoever calls it, which here is
// another agent.
func TestClientModel(t *testing.T) {
	noLeaks(t)
	add := agenttestTool("add", "3")
	helper := newAgent(t, ClientModel{Preferences: &sdk.ModelPreferences{Hints: []*sdk.ModelHint{{Name: "small"}}}}, agent.Instructions("Help."), agent.Tools(add))
	s := serve(t, &Service{Tools: helper.Tool("helper", "Helps."), AskClient: true})
	model := agenttest.Script(
		agenttest.Parts(&llm.TextPart{Text: "Adding"}, &llm.ToolCallPart{Tool: "add", CallID: "7", Args: `{}`}),
		agenttest.Text("It is 3."),
	)
	s.Sampling = model
	m := agenttest.Script(agenttest.Call("helper", `{"prompt":"1+2?"}`), agenttest.Text("done"))
	res, err := newAgent(t, m, agent.Tools(s)).Run(t.Context(), "go")
	if err != nil {
		t.Fatal(err)
	}
	if r := lastResult(m); r.Text != "It is 3." {
		t.Errorf("%+v", r)
	}
	if res.Usage.Requests != 4 {
		t.Errorf("%d requests", res.Usage.Requests)
	}
	last := model.Prompts()[1]
	if last.Instructions[0].Text != "Help." || last.Settings.MaxTokens != 16384 || len(last.Messages) != 3 || len(last.Tools) != 1 {
		t.Errorf("prompt = %+v", last)
	}
	if r := last.Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); r.CallID != "7" || r.Text != "3" || r.Tool != "add" {
		t.Errorf("result = %+v", r)
	}
}

func TestClientModelRefuses(t *testing.T) {
	if _, err := (ClientModel{}).Generate(t.Context(), &llm.Prompt{}); !errors.Is(err, llm.ErrUnsupported) {
		t.Errorf("outside of a service: %v", err)
	}
	add := agenttestTool("add", "3")
	poet := newAgent(t, ClientModel{})
	noTools := agenttest.Script(agenttest.Text("Roses"))
	noTools.ModelInfo.Profile.Tools = false
	for _, c := range []struct {
		name  string
		agent *agent.Agent[string]
		ask   bool
		model llm.Model
		want  string
	}{
		{"works", poet, true, noTools, ""},
		{"not enabled", poet, false, noTools, "unless AskClient"},
		{"client without a model", poet, true, nil, "does not let servers use its model"},
		{"client without tools", newAgent(t, ClientModel{}, agent.Tools(add)), true, noTools, "tools with the model of this MCP client"},
	} {
		var got error
		s := serve(t, &Service{Tools: c.agent.Tool("it", ""), AskClient: c.ask, OnError: func(_ context.Context, _ string, err error) { got = err }})
		s.Sampling = c.model
		_, text, err := call(t, s, "it", `{"prompt":"x"}`)
		switch {
		case c.want == "" && (err != nil || text != "Roses"):
			t.Errorf("%s: %q, %v", c.name, text, err)
		case c.want != "" && (got == nil || !errors.Is(got, llm.ErrUnsupported) || !strings.Contains(got.Error(), c.want)):
			t.Errorf("%s: %v", c.name, got)
		}
	}
}

func TestClientModelParams(t *testing.T) {
	image := llm.Data(png, "image/png")
	p := &llm.Prompt{
		Settings: llm.Settings{Temperature: new(0.0), MaxTokens: 9, Stop: []string{"."}},
		Tools:    []llm.ToolSpec{{Name: "a"}, {Name: "b"}}, ToolChoice: llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"b"}},
		Messages: llm.History{
			llm.User(llm.Text("look"), image),
			&llm.Response{Parts: []llm.ResponsePart{&llm.ThinkingPart{Text: "secret"}, &llm.ToolCallPart{Tool: "b", CallID: "1", Args: `{"x":1}`}, &llm.TextPart{}, &llm.FilePart{File: image}}},
			&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("and?")}}, &llm.ToolResultPart{Tool: "b", CallID: "1", Text: "no", Outcome: llm.Failed, Files: []*llm.File{image}}}},
		},
	}
	got, err := ClientModel{MaxTokens: 5}.params(p)
	if err != nil {
		t.Fatal(err)
	}
	if got.MaxTokens != 9 || len(got.Tools) != 1 || got.Tools[0].Name != "b" || got.ToolChoice.Mode != "required" || len(got.Messages) != 4 {
		t.Fatalf("%+v", got)
	}
	if c := got.Messages[1].Content; len(c) != 2 || !reflect.DeepEqual(c[0], &sdk.ToolUseContent{ID: "1", Name: "b", Input: map[string]any{"x": 1.0}}) {
		t.Errorf("assistant: %+v", c)
	}
	if c := got.Messages[2].Content; len(c) != 1 || !c[0].(*sdk.ToolResultContent).IsError || len(c[0].(*sdk.ToolResultContent).Content) != 2 {
		t.Errorf("result: %+v", c)
	}
	for name, m := range map[string]llm.Message{
		"file by address":       llm.User(&llm.File{URL: "https://a.example/b.png", MediaType: "image/png"}),
		"document":              llm.User(llm.Data([]byte("%PDF"), "application/pdf")),
		"document in result":    &llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Files: []*llm.File{llm.Data([]byte("%PDF"), "application/pdf")}}}},
		"document by the model": &llm.Response{Parts: []llm.ResponsePart{&llm.FilePart{File: llm.Data([]byte("%PDF"), "application/pdf")}}},
	} {
		if _, err := (ClientModel{}).params(&llm.Prompt{Messages: llm.History{m}}); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestSamplingResponse(t *testing.T) {
	r, err := samplingResponse(&sdk.CreateMessageWithToolsResult{Model: "m", StopReason: "toolUse", Content: []sdk.Content{
		&sdk.TextContent{Text: "a"}, &sdk.ImageContent{Data: png, MIMEType: "image/png"}, &sdk.AudioContent{Data: []byte("RIFF"), MIMEType: "audio/wav"},
		&sdk.ToolUseContent{ID: "1", Name: "t"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if r.FinishReason != llm.FinishToolCalls || r.Model != "m" || len(r.Parts) != 4 || r.Parts[3].(*llm.ToolCallPart).Args != "{}" {
		t.Errorf("%+v", r)
	}
	for in, want := range map[string]llm.FinishReason{"": llm.FinishStop, "stopSequence": llm.FinishStop, "maxTokens": llm.FinishLength, "moon": "moon"} {
		if r, _ := samplingResponse(&sdk.CreateMessageWithToolsResult{StopReason: in}); r.FinishReason != want {
			t.Errorf("%q: %q", in, r.FinishReason)
		}
	}
	if _, err := samplingResponse(&sdk.CreateMessageWithToolsResult{Content: []sdk.Content{&sdk.ResourceLink{}}}); !errors.Is(err, llm.ErrBadResponse) {
		t.Errorf("err = %v", err)
	}
}

func TestClientModelStreams(t *testing.T) {
	n := 0
	for _, err := range (ClientModel{}).Stream(t.Context(), &llm.Prompt{}) {
		n++
		if !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("err = %v", err)
		}
	}
	if n != 1 {
		t.Errorf("%d events", n)
	}
}
