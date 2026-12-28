package mcp

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"fmt"
	"iter"
	"slices"
	"strings"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// sample lets a server use a model of the application.
func sample(ctx context.Context, m llm.Model, req *sdk.CreateMessageWithToolsParams) (*sdk.CreateMessageWithToolsResult, error) {
	p, err := samplingPrompt(req)
	if err != nil {
		return nil, err
	}
	if len(p.Tools) > 0 && !m.Info().Profile.Tools {
		return nil, llm.Unsupportedf("tools with %s", m.Info().ID())
	}
	run := agent.RunFrom(ctx)
	if run != nil {
		// The server decides how often it asks, so look at the limits first.
		if err := run.Allow(llm.Usage{Requests: 1}); err != nil {
			return nil, err
		}
	}
	resp, err := m.Generate(ctx, p)
	if err != nil {
		return nil, err
	}
	if run != nil {
		usage := resp.Usage
		usage.Requests = max(usage.Requests, 1)
		if err := run.Spend(usage); err != nil {
			return nil, err
		}
	}

	out := &sdk.CreateMessageWithToolsResult{
		Role: "assistant", Model: cmp.Or(resp.Model, m.Info().Name), Content: []sdk.Content{},
		StopReason: cmp.Or(stopReasons[resp.FinishReason], string(resp.FinishReason)),
	}
	for _, part := range resp.Parts {
		c, err := responseContent(part)
		if err != nil {
			return nil, err
		}
		if c != nil {
			out.Content = append(out.Content, c)
		}
	}
	return out, nil
}

var stopReasons = map[llm.FinishReason]string{
	llm.FinishStop: "endTurn", llm.FinishLength: "maxTokens", llm.FinishToolCalls: "toolUse",
}

func samplingPrompt(req *sdk.CreateMessageWithToolsParams) (*llm.Prompt, error) {
	p := &llm.Prompt{Settings: llm.Settings{MaxTokens: int(req.MaxTokens), Stop: req.StopSequences}}
	if req.Temperature != 0 {
		p.Settings.Temperature = &req.Temperature
	}
	if req.SystemPrompt != "" {
		p.Instructions = []llm.Instruction{{Text: req.SystemPrompt}}
	}
	for _, t := range req.Tools {
		parameters, err := schemaOf(t.InputSchema)
		if err != nil {
			return nil, fmt.Errorf("tool %s: %w", t.Name, err)
		}
		p.Tools = append(p.Tools, llm.ToolSpec{Name: t.Name, Description: t.Description, Parameters: parameters})
	}
	if req.ToolChoice != nil {
		p.ToolChoice.Mode = llm.ToolChoiceMode(req.ToolChoice.Mode) // the modes have the same names
	}

	tools := map[string]string{} // by call ID
	for _, m := range req.Messages {
		if m.Role == "assistant" {
			r := &llm.Response{}
			for _, c := range m.Content {
				switch c := c.(type) {
				case *sdk.TextContent:
					r.Parts = append(r.Parts, &llm.TextPart{Text: c.Text})
				case *sdk.ToolUseContent:
					args, err := encode(c.Input)
					if err != nil {
						return nil, err
					}
					tools[c.ID] = c.Name
					r.Parts = append(r.Parts, &llm.ToolCallPart{Tool: c.Name, CallID: c.ID, Args: string(args)})
				case *sdk.ImageContent:
					r.Parts = append(r.Parts, &llm.FilePart{File: llm.Data(c.Data, c.MIMEType)})
				case *sdk.AudioContent:
					r.Parts = append(r.Parts, &llm.FilePart{File: llm.Data(c.Data, c.MIMEType)})
				default:
					return nil, fmt.Errorf("a message of the assistant cannot contain %T", c)
				}
			}
			p.Messages = append(p.Messages, r)
			continue
		}
		r := &llm.Request{}
		var said []llm.Content
		for _, c := range m.Content {
			switch c := c.(type) {
			case *sdk.TextContent:
				said = append(said, llm.Text(c.Text))
			case *sdk.ImageContent:
				said = append(said, llm.Data(c.Data, c.MIMEType))
			case *sdk.AudioContent:
				said = append(said, llm.Data(c.Data, c.MIMEType))
			case *sdk.ToolResultContent:
				part, err := toolResultPart(c, tools)
				if err != nil {
					return nil, err
				}
				r.Parts = append(r.Parts, part)
			default:
				return nil, fmt.Errorf("a message of the user cannot contain %T", c)
			}
		}
		if len(said) > 0 {
			r.Parts = append(r.Parts, &llm.UserPart{Content: said})
		}
		p.Messages = append(p.Messages, r)
	}
	return p, nil
}

func toolResultPart(c *sdk.ToolResultContent, tools map[string]string) (*llm.ToolResultPart, error) {
	name, ok := tools[c.ToolUseID]
	if !ok {
		return nil, fmt.Errorf("there is no tool call %q before its result", c.ToolUseID)
	}
	part := &llm.ToolResultPart{Tool: name, CallID: c.ToolUseID}
	value, err := new(Server{ErrorsAsResults: true}).result(context.Background(), &sdk.CallToolResult{
		Content: c.Content, StructuredContent: c.StructuredContent, IsError: c.IsError,
	})
	if err != nil {
		return nil, err
	}
	r, text, err := tool.Render(value)
	if err != nil {
		return nil, err
	}
	part.Text, part.Files = text, r.Files
	if r.Failed {
		part.Outcome = llm.Failed
	}
	return part, nil
}

// responseContent translates a part of a response, or returns nil if it is only
// of interest to the model that made it.
func responseContent(part llm.ResponsePart) (sdk.Content, error) {
	switch part := part.(type) {
	case *llm.TextPart:
		if part.Text == "" {
			return nil, nil
		}
		return &sdk.TextContent{Text: part.Text}, nil
	case *llm.ThinkingPart, *llm.NativeCallPart, *llm.NativeResultPart:
		return nil, nil
	case *llm.FilePart:
		return mediaContent(part.File)
	case *llm.ToolCallPart:
		input := map[string]any{}
		if err := jsonx.Unmarshal(part.Object(), &input); err != nil {
			return nil, err
		}
		return &sdk.ToolUseContent{ID: part.CallID, Name: part.Tool, Input: input}, nil
	}
	return nil, llm.Unsupportedf("%T in messages of the protocol", part)
}

func mediaContent(f *llm.File) (sdk.Content, error) {
	switch {
	case len(f.Data) == 0:
	case f.IsImage():
		return &sdk.ImageContent{Data: f.Data, MIMEType: f.MediaType}, nil
	case f.IsAudio():
		return &sdk.AudioContent{Data: f.Data, MIMEType: f.MediaType}, nil
	}
	return nil, llm.Unsupportedf("files other than images and audio with their data (%s)", cmp.Or(f.MediaType, "unknown type"))
}

// ClientModel is the model of the client that has called a tool of a [Service].
// An agent with this model works at the expense of whoever calls it:
//
//	poet := agent.Must(agent.New[string](mcp.ClientModel{}))
//	service := &mcp.Service{Tools: poet.Tool("poet", "Writes poems."), AskClient: true}
//
// It works only in tools of a service with AskClient, and if the client lets
// servers use its model ("sampling"). A client that does not support tools in
// such requests can only answer with text.
type ClientModel struct {
	// MaxTokens is used when the settings of the agent do not limit the length
	// of an answer, which the protocol demands. The default is 16384.
	MaxTokens int
	// Preferences help the client to choose a model.
	Preferences *sdk.ModelPreferences
}

// Info implements llm.Model.
func (ClientModel) Info() llm.Info {
	return llm.Info{Provider: "mcp", Name: "client", Profile: llm.Profile{
		Tools: true, ParallelTool: true, RequiredToolChoice: true, InputTypes: []string{"image/", "audio/"},
	}}
}

// Stream implements llm.Model. The answer arrives in one piece.
func (m ClientModel) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		resp, err := m.Generate(ctx, p)
		if err != nil {
			yield(nil, err)
			return
		}
		llm.Replay(resp)(yield)
	}
}

// Generate implements llm.Model.
func (m ClientModel) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	req := RequestFrom(ctx)
	if req == nil {
		return nil, llm.Unsupportedf("mcp.ClientModel outside of a tool that an MCP client has called")
	}
	client := req.Session.InitializeParams()
	if client == nil || client.ProtocolVersion >= modernVersion {
		return nil, llm.Unsupportedf("asking the client for its model, unless AskClient of the mcp.Service is set")
	}
	var can *sdk.SamplingCapabilities
	if client.Capabilities != nil {
		can = client.Capabilities.Sampling
	}
	switch {
	case can == nil:
		return nil, llm.Unsupportedf("the MCP client: it does not let servers use its model")
	case len(p.Tools) > 0 && can.Tools == nil:
		return nil, llm.Unsupportedf("tools with the model of this MCP client")
	case len(p.NativeTools) > 0:
		return nil, llm.Unsupportedf("native tools with the model of an MCP client")
	case p.WantsImage:
		return nil, llm.Unsupportedf("images from the model of an MCP client")
	}
	params, err := m.params(p)
	if err != nil {
		return nil, err
	}
	res, err := req.Session.CreateMessageWithTools(ctx, params)
	if err != nil {
		return nil, fmt.Errorf("asking the MCP client: %w", err)
	}
	return samplingResponse(res)
}

func (m ClientModel) params(p *llm.Prompt) (*sdk.CreateMessageWithToolsParams, error) {
	system, turns := p.Turns(llm.TurnOptions{Provider: "mcp"})
	params := &sdk.CreateMessageWithToolsParams{
		MaxTokens:        int64(cmp.Or(p.Settings.MaxTokens, m.MaxTokens, 16384)),
		StopSequences:    p.Settings.Stop,
		ModelPreferences: m.Preferences,
	}
	if t := p.Settings.Temperature; t != nil {
		params.Temperature = *t
	}
	var texts []string
	for _, i := range system {
		texts = append(texts, i.Text)
	}
	params.SystemPrompt = strings.Join(texts, "\n\n")

	for _, t := range p.Tools {
		if p.ToolChoice.Mode == llm.ChooseNone || len(p.ToolChoice.Names) > 0 && !slices.Contains(p.ToolChoice.Names, t.Name) {
			continue
		}
		params.Tools = append(params.Tools, &sdk.Tool{Name: t.Name, Description: t.Description, InputSchema: t.Parameters})
	}
	if len(params.Tools) > 0 && (p.ToolChoice.Mode == llm.ChooseRequired || p.ToolChoice.Mode == llm.ChooseDefault && p.NeedsTool) {
		params.ToolChoice = &sdk.ToolChoice{Mode: "required"}
	}

	add := func(role sdk.Role, content []sdk.Content) {
		if len(content) > 0 {
			params.Messages = append(params.Messages, &sdk.SamplingMessageV2{Role: role, Content: content})
		}
	}
	for _, turn := range turns {
		var said, results []sdk.Content
		if turn.Response != nil {
			for _, part := range turn.Response.Parts {
				c, err := responseContent(part)
				if err != nil {
					return nil, err
				}
				if c != nil {
					said = append(said, c)
				}
			}
			add("assistant", said)
			continue
		}
		for _, part := range turn.Parts {
			switch part := part.(type) {
			case *llm.UserPart:
				for _, c := range part.Content {
					switch c := c.(type) {
					case llm.Text:
						said = append(said, &sdk.TextContent{Text: string(c)})
					case *llm.File:
						media, err := mediaContent(c)
						if err != nil {
							return nil, err
						}
						said = append(said, media)
					}
				}
			case *llm.ToolResultPart:
				r := &sdk.ToolResultContent{ToolUseID: part.CallID, IsError: part.Outcome != llm.Succeeded}
				r.Content = append(r.Content, &sdk.TextContent{Text: part.Text})
				for _, f := range part.Files {
					media, err := mediaContent(f)
					if err != nil {
						return nil, err
					}
					r.Content = append(r.Content, media)
				}
				results = append(results, r)
			}
		}
		// A message with results of tools must not contain anything else.
		add("user", results)
		add("user", said)
	}
	return params, nil
}

func samplingResponse(res *sdk.CreateMessageWithToolsResult) (*llm.Response, error) {
	resp := &llm.Response{Provider: "mcp", Model: res.Model, FinishReason: llm.FinishReason(res.StopReason)}
	for reason, name := range stopReasons {
		if name == res.StopReason {
			resp.FinishReason = reason
		}
	}
	if res.StopReason == "stopSequence" || res.StopReason == "" {
		resp.FinishReason = llm.FinishStop
	}
	for _, c := range res.Content {
		switch c := c.(type) {
		case *sdk.TextContent:
			resp.Parts = append(resp.Parts, &llm.TextPart{Text: c.Text})
		case *sdk.ImageContent:
			resp.Parts = append(resp.Parts, &llm.FilePart{File: llm.Data(c.Data, c.MIMEType)})
		case *sdk.AudioContent:
			resp.Parts = append(resp.Parts, &llm.FilePart{File: llm.Data(c.Data, c.MIMEType)})
		case *sdk.ToolUseContent:
			args, err := encode(c.Input)
			if err != nil {
				return nil, err
			}
			if !args.IsValid() || args.Kind() != '{' {
				args = jsontext.Value("{}")
			}
			resp.Parts = append(resp.Parts, &llm.ToolCallPart{Tool: c.Name, CallID: c.ID, Args: string(args)})
		default:
			return nil, fmt.Errorf("%w: %T from the MCP client", llm.ErrBadResponse, c)
		}
	}
	return resp, nil
}
