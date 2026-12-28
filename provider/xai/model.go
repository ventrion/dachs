package xai

import (
	"context"
	"iter"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/openai"
)

// model is one of OpenAI's Responses API, which xAI's resembles, with other
// tools. It is not possible to unwrap it, since what else that API offers, such
// as batches, does not exist here.
type model struct{ responses llm.Model }

func (m model) Info() llm.Info { return m.responses.Info() }

func (m model) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	p, err := m.prepare(p)
	if err != nil {
		return nil, err
	}
	r, err := m.responses.Generate(ctx, p)
	if err != nil {
		return nil, err
	}
	for _, part := range r.Parts {
		nameSearch(part)
	}
	return r, nil
}

func (m model) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		p, err := m.prepare(p)
		if err != nil {
			yield(nil, err)
			return
		}
		var held *llm.PartStart // of a search on X, until it can be named
		for ev, err := range m.responses.Stream(ctx, p) {
			switch e := ev.(type) {
			case *llm.PartStart:
				if c, ok := e.Part.(*llm.NativeCallPart); ok && c.Tool == customTool {
					held = e
					continue
				}
			case *llm.PartDelta:
				if held != nil && e.Index == held.Index {
					continue
				}
			case *llm.PartEnd:
				if held != nil && e.Index == held.Index {
					nameSearch(e.Part)
					call := *e.Part.(*llm.NativeCallPart)
					args := call.Args
					call.Args = ""
					held = nil
					if !yield(&llm.PartStart{Index: e.Index, Part: &call}, nil) || !yield(&llm.PartDelta{Index: e.Index, Args: args}, nil) {
						return
					}
				}
			}
			if !yield(ev, err) {
				return
			}
		}
	}
}

// customTool is what package openai makes of items with the type
// custom_tool_call. At xAI, these are mostly searches on X.
const customTool = "custom_tool"

func nameSearch(part llm.ResponsePart) {
	c, ok := part.(*llm.NativeCallPart)
	if !ok || c.Tool != customTool {
		return
	}
	if !strings.HasPrefix(c.CallID, "xs_") { // but a search in attached files
		return
	}
	item, _ := c.Origin.Details["item"].(map[string]any)
	args := map[string]any{"tool": item["name"]} // such as x_keyword_search
	if input, ok := item["input"].(string); ok {
		var fields map[string]any
		if args["arguments"] = input; jsonx.Unmarshal([]byte(input), &fields) == nil {
			args["arguments"] = fields
		}
	}
	c.Tool, c.Args = native.KindXSearch, string(jsonx.MustMarshal(args))
}

// prepare returns a prompt for OpenAI's Responses API. What is different at xAI
// is in the fields to be added to the request.
func (m model) prepare(p *llm.Prompt) (*llm.Prompt, error) {
	info := m.responses.Info()
	_, quirks := describe(info.Name)
	c := *p
	s := &c.Settings
	body := map[string]any{}

	if quirks.Efforts == nil {
		s.Thinking = llm.EffortDefault // cannot be adjusted
	}
	if s.ServiceTier == "default" {
		s.ServiceTier = "auto"
	}
	// Unlike OpenAI's, the models take these while they reason.
	if s.Temperature != nil {
		body["temperature"] = *s.Temperature
	}
	if s.TopP != nil {
		body["top_p"] = *s.TopP
	}
	if s.TopK > 0 {
		body["top_k"] = s.TopK
	}
	if names := c.ToolChoice.Names; len(names) > 1 || len(names) > 0 && c.ToolChoice.Mode == llm.ChooseAuto {
		// Several names cannot be expressed, so offer only those tools.
		c.Tools = slices.DeleteFunc(slices.Clone(c.Tools), func(t llm.ToolSpec) bool { return !slices.Contains(names, t.Name) })
		c.ToolChoice.Names = nil
	}
	var add openai.Options
	if o := llm.OptionsOf[*openai.Options](*s); o != nil {
		add = *o
	}
	add.Include = slices.Clone(add.Include)
	if slices.ContainsFunc(c.NativeTools, func(t llm.NativeTool) bool { return t.NativeKind() == native.KindCodeExecution }) {
		add.Include = append(add.Include, "code_interpreter_call.outputs")
	}
	if err := nativeTools(&c, info, body); err != nil {
		return nil, err
	}
	if o := llm.OptionsOf[*Options](*s); o != nil {
		add.Store, add.PromptCacheKey, add.Include = o.Store, o.CacheKey, append(add.Include, o.Include...)
		add.PreviousResponse = o.PreviousResponse
		if o.PreviousResponse == "auto" {
			add.PreviousResponse = lastStored(c.Messages)
		}
		if add.PreviousResponse != "" {
			c.Instructions = nil // which are refused
		}
		if o.MaxTurns > 0 {
			body["max_turns"] = o.MaxTurns
		}
	}
	s.Extra = append(slices.Clone(s.Extra), &add)
	maps.Copy(body, s.Body)
	s.Body = body
	return &c, nil
}

// lastStored returns the ID of the last response that xAI has kept, or nothing.
func lastStored(h llm.History) string {
	for _, message := range slices.Backward(h[h.InView(provider):]) {
		if r, ok := message.(*llm.Response); ok && r.Provider == provider && r.State == llm.Complete && r.Details["store"] != false {
			return r.ID
		}
	}
	return ""
}

// nativeTools moves the native tools from the prompt to the body, along with
// the others.
func nativeTools(p *llm.Prompt, info llm.Info, body map[string]any) error {
	var list []any
	for _, t := range p.NativeTools {
		if !info.Profile.Supports(t.NativeKind()) {
			return llm.Unsupportedf("the native tool %s with %s", t.NativeKind(), info.ID())
		}
		tool, err := nativeTool(t)
		if err != nil {
			return err
		}
		list = append(list, tool)
	}
	p.NativeTools = nil
	if len(list) == 0 || p.ToolChoice.Mode == llm.ChooseNone {
		return nil
	}
	for _, t := range p.Tools {
		description, parameters := t.Description, t.Parameters
		if t.Returns != nil {
			description = strings.TrimSpace(description + "\n\nReturns JSON with this schema: " + t.Returns.String())
		}
		if parameters == nil {
			parameters = jsonschema.Object()
		}
		list = append(list, map[string]any{"type": "function", "name": t.Name, "description": description, "parameters": parameters})
	}
	body["tools"] = list
	if len(p.Tools) == 0 && p.ToolChoice.Mode == llm.ChooseRequired {
		body["tool_choice"] = "required"
	}
	return nil
}

// nativeTool returns the definition of a tool. Requests with fields that only
// OpenAI knows, such as the location for a web search, are refused by xAI.
func nativeTool(t llm.NativeTool) (map[string]any, error) {
	tool := map[string]any{}
	put := func(k string, v any, set bool) {
		if set {
			tool[k] = v
		}
	}
	switch t := t.(type) {
	case *native.WebSearch:
		if len(t.AllowedDomains) > 0 && len(t.BlockedDomains) > 0 {
			return nil, llm.Unsupportedf("both allowed and blocked domains for a web search by xAI")
		}
		tool["type"] = "web_search"
		put("filters", map[string]any{"allowed_domains": t.AllowedDomains}, len(t.AllowedDomains) > 0)
		put("filters", map[string]any{"excluded_domains": t.BlockedDomains}, len(t.BlockedDomains) > 0)
	case *native.XSearch:
		if len(t.AllowedHandles) > 0 && len(t.BlockedHandles) > 0 {
			return nil, llm.Unsupportedf("both allowed and blocked handles for a search on X")
		}
		tool["type"] = "x_search"
		put("allowed_x_handles", t.AllowedHandles, len(t.AllowedHandles) > 0)
		put("excluded_x_handles", t.BlockedHandles, len(t.BlockedHandles) > 0)
		put("from_date", t.From, t.From != "")
		put("to_date", t.To, t.To != "")
		put("enable_image_understanding", true, t.Images)
		put("enable_video_understanding", true, t.Videos)
	case *native.CodeExecution:
		if len(t.Files) > 0 || t.Container != "" {
			return nil, llm.Unsupportedf("files and containers for code run by xAI")
		}
		tool["type"] = "code_interpreter"
	case *native.FileSearch:
		if t.Filter != nil {
			return nil, llm.Unsupportedf("filters for a file search by xAI")
		}
		tool["type"], tool["vector_store_ids"] = "file_search", t.Stores
		put("max_num_results", t.MaxResults, t.MaxResults > 0)
	case *native.MCP:
		if t.URL == "" {
			return nil, llm.Unsupportedf("MCP connectors with xAI; use the URL of a server")
		}
		tool["type"], tool["server_label"], tool["server_url"] = "mcp", t.Name, t.URL
		put("server_description", t.Description, t.Description != "")
		put("authorization", t.Token, t.Token != "")
		put("allowed_tools", t.AllowedTools, len(t.AllowedTools) > 0)
		put("headers", t.Headers, len(t.Headers) > 0)
	default:
		return nil, llm.Unsupportedf("the native tool %s with xAI", t.NativeKind())
	}
	return tool, nil
}
