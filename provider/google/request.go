package google

import (
	"context"
	"maps"
	"net/http"
	"net/url"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// request builds the HTTP request for a method that generates content.
func (m *model) request(ctx context.Context, p *llm.Prompt, stream bool) (httpx.Request, error) {
	req := httpx.Request{Settings: p.Settings, Model: m.name}
	if stream && options(p.Settings).Logprobs {
		return req, llm.Unsupportedf("streaming with log probabilities by %s", m.Info().ID())
	}
	body, err := m.body(ctx, p)
	if err != nil {
		return req, err
	}
	method := "generateContent"
	if stream {
		method, req.Query = "streamGenerateContent", url.Values{"alt": {"sse"}}
	}
	if req.Path, err = m.service.path(ctx, m.name, method); err != nil {
		return req, err
	}
	switch tier := p.Settings.ServiceTier; {
	case tier == "" || tier == "auto":
	case !m.service.cloud:
		if tier == "default" {
			tier = "standard"
		}
		body["serviceTier"] = tier
	case tier == "flex" || tier == "priority":
		req.Header = http.Header{"X-Vertex-Ai-Llm-Shared-Request-Type": {tier}}
	case tier != "default" && tier != "standard":
		return req, llm.Unsupportedf("the service tier %s with %s", tier, m.Info().ID())
	}
	req.Body = body
	return req, nil
}

// body builds the content of a request.
func (m *model) body(ctx context.Context, p *llm.Prompt) (map[string]any, error) {
	o := options(p.Settings)
	system, contents, err := m.contents(ctx, p)
	if err != nil {
		return nil, err
	}
	b := map[string]any{"contents": contents}
	config, err := m.generationConfig(p, o)
	if err != nil {
		return nil, err
	}
	tools, toolConfig, err := m.tools(p, config)
	if err != nil {
		return nil, err
	}
	if o.CachedContent != "" {
		b["cachedContent"] = o.CachedContent
	} else {
		if system != nil {
			b["systemInstruction"] = system
		}
		if len(tools) > 0 {
			b["tools"] = tools
		}
		if len(toolConfig) > 0 {
			b["toolConfig"] = toolConfig
		}
	}
	maps.Copy(config, o.GenerationConfig)
	if len(config) > 0 {
		b["generationConfig"] = config
	}
	if len(o.Safety) > 0 {
		b["safetySettings"] = o.Safety
	}
	if len(o.Labels) > 0 {
		if !m.service.cloud {
			return nil, llm.Unsupportedf("labels outside of Google Cloud")
		}
		b["labels"] = o.Labels
	}
	return b, nil
}

func (m *model) generationConfig(p *llm.Prompt, o Options) (map[string]any, error) {
	s, c := p.Settings, map[string]any{}
	put := func(k string, v any, set bool) {
		if set {
			c[k] = v
		}
	}
	put("maxOutputTokens", s.MaxTokens, s.MaxTokens > 0)
	put("stopSequences", s.Stop, len(s.Stop) > 0)
	put("seed", s.Seed, s.Seed != nil)
	if !m.profile.NoSampling {
		put("temperature", s.Temperature, s.Temperature != nil)
		put("topP", s.TopP, s.TopP != nil)
		put("topK", s.TopK, s.TopK > 0)
	}
	if !m.traits.noPenalties {
		put("presencePenalty", s.PresencePenalty, s.PresencePenalty != nil)
		put("frequencyPenalty", s.FrequencyPenalty, s.FrequencyPenalty != nil)
	}
	put("mediaResolution", o.MediaResolution, o.MediaResolution != "")
	if o.Logprobs {
		if !m.service.cloud {
			return nil, llm.Unsupportedf("log probabilities outside of Google Cloud")
		}
		c["responseLogprobs"] = true
		put("logprobs", o.TopLogprobs, o.TopLogprobs > 0)
	}
	if t := m.thinkingConfig(s.Thinking, o); t != nil {
		c["thinkingConfig"] = t
	}

	switch {
	case m.profile.ImageOutput:
		c["responseModalities"] = []string{"TEXT", "IMAGE"}
	case p.WantsImage:
		return nil, llm.Unsupportedf("image output of %s; use a model with \"image\" in its name", m.Info().ID())
	}
	if p.Output == nil {
		return c, nil
	}
	tools := len(p.Tools) > 0 || len(p.NativeTools) > 0
	switch p.Output.Mode {
	case llm.OutputPrompted:
		put("responseMimeType", "application/json", m.profile.JSONObject && !tools)
	default:
		switch {
		case !m.profile.JSONSchema:
			return nil, llm.Unsupportedf("output constrained by a schema with %s", m.Info().ID())
		case tools && !m.traits.modern:
			return nil, llm.Unsupportedf("output constrained by a schema together with tools with %s", m.Info().ID())
		}
		schema := translate(p.Output.Schema)
		schema.Title = p.Output.Name
		if p.Output.Description != "" {
			schema.Description = p.Output.Description
		}
		c["responseMimeType"], c["responseJsonSchema"] = "application/json", schema
	}
	return c, nil
}

// tools returns the tools and how they may be used. The settings for the
// generation of images, which other providers have as a tool, go to config.
func (m *model) tools(p *llm.Prompt, config map[string]any) (tools []any, toolConfig map[string]any, err error) {
	toolConfig = map[string]any{}
	for _, t := range p.NativeTools {
		if image, ok := t.(*native.ImageGeneration); ok && m.profile.ImageOutput {
			c, err := m.imageConfig(image)
			if err != nil {
				return nil, nil, err
			}
			config["imageConfig"] = c
			continue
		}
		tool, err := m.nativeTool(t)
		if err != nil {
			return nil, nil, err
		}
		tools = append(tools, tool)
	}
	if len(tools) > 0 && m.traits.modern && !m.service.cloud {
		toolConfig["includeServerSideToolInvocations"] = true
	}

	functions, choice := p.Tools, p.ToolChoice
	if choice.Mode == llm.ChooseAuto && len(choice.Names) > 0 {
		functions = slices.DeleteFunc(slices.Clone(functions), func(t llm.ToolSpec) bool { return !slices.Contains(choice.Names, t.Name) })
	}
	if len(functions) == 0 {
		return tools, toolConfig, nil
	}
	if !m.profile.Tools {
		return nil, nil, llm.Unsupportedf("tools with %s", m.Info().ID())
	}
	if len(tools) > 0 && !m.traits.modern {
		return nil, nil, llm.Unsupportedf("a combination of native tools with other tools, or with output through a tool, by %s; for structured output use llm.OutputPrompted", m.Info().ID())
	}
	validated := m.traits.validated
	declarations := make([]any, len(functions))
	for i, t := range functions {
		f := map[string]any{"name": t.Name, "description": t.Description, "parametersJsonSchema": translate(t.Parameters)}
		if t.Returns != nil {
			f["responseJsonSchema"] = translate(t.Returns)
		}
		declarations[i] = f
		validated = validated && (t.Strict == nil || *t.Strict)
	}
	tools = append(tools, map[string]any{"functionDeclarations": declarations})

	calling := map[string]any{"mode": "AUTO"}
	switch {
	case choice.Mode == llm.ChooseNone:
		calling["mode"] = "NONE"
	case choice.Mode == llm.ChooseRequired:
		calling["mode"] = "ANY"
		if len(choice.Names) > 0 {
			calling["allowedFunctionNames"] = choice.Names
		}
	case choice.Mode == llm.ChooseDefault && p.NeedsTool:
		calling["mode"] = "ANY"
	case validated: // like AUTO, but arguments match the schema
		calling["mode"] = "VALIDATED"
	}
	toolConfig["functionCallingConfig"] = calling
	return tools, toolConfig, nil
}

func (m *model) nativeTool(t llm.NativeTool) (any, error) {
	if !m.profile.Supports(t.NativeKind()) {
		return nil, llm.Unsupportedf("the native tool %s with %s", t.NativeKind(), m.Info().ID())
	}
	switch t := t.(type) {
	case *native.WebSearch:
		search := map[string]any{}
		if len(t.AllowedDomains) > 0 {
			return nil, llm.Unsupportedf("limiting Google Search to domains")
		}
		if len(t.BlockedDomains) > 0 {
			if !m.service.cloud {
				return nil, llm.Unsupportedf("excluding domains from Google Search outside of Google Cloud")
			}
			search["excludeDomains"] = t.BlockedDomains
		}
		return map[string]any{"googleSearch": search}, nil
	case *native.WebFetch:
		if len(t.AllowedDomains) > 0 || len(t.BlockedDomains) > 0 {
			return nil, llm.Unsupportedf("limiting the domains Gemini fetches from")
		}
		return map[string]any{"urlContext": map[string]any{}}, nil
	case *native.CodeExecution:
		if len(t.Files) > 0 || t.Container != "" {
			return nil, llm.Unsupportedf("files or a given container for Gemini's code execution; attach files to a message instead")
		}
		return map[string]any{"codeExecution": map[string]any{}}, nil
	case *native.FileSearch:
		search := map[string]any{"fileSearchStoreNames": t.Stores}
		if t.MaxResults > 0 {
			search["topK"] = t.MaxResults
		}
		if t.Filter != nil {
			filter, ok := t.Filter.(string)
			if !ok {
				return nil, llm.Unsupportedf("a file search filter that is not a string, such as `author = \"Jane\"`")
			}
			search["metadataFilter"] = filter
		}
		return map[string]any{"fileSearch": search}, nil
	}
	return nil, llm.Unsupportedf("a native tool of type %T", t)
}

// imageSizes are the names Gemini has for the sizes of square images.
var imageSizes = map[string]string{"512x512": "512", "1024x1024": "1K", "2048x2048": "2K", "4096x4096": "4K", "8192x8192": "8K"}

func (m *model) imageConfig(t *native.ImageGeneration) (map[string]any, error) {
	c := map[string]any{}
	if t.AspectRatio != "" {
		c["aspectRatio"] = t.AspectRatio
	}
	if size := t.Size; size != "" && size != "auto" {
		if strings.Contains(size, "x") {
			if size = imageSizes[size]; size == "" || t.AspectRatio != "" && t.AspectRatio != "1:1" {
				return nil, llm.Unsupportedf("the image size %s by %s; use a size such as \"2K\" and an aspect ratio", t.Size, m.Info().ID())
			}
			c["aspectRatio"] = "1:1"
		}
		if m.traits.modern || size != "1K" { // Gemini 2.5 has only this size and no name for it
			c["imageSize"] = size
		}
	}
	if t.Background == "transparent" {
		return nil, llm.Unsupportedf("transparent images by %s", m.Info().ID())
	}
	if t.Format == "" && t.Compression == 0 {
		return c, nil
	}
	if !m.service.cloud {
		return nil, llm.Unsupportedf("choosing the format of images outside of Google Cloud")
	}
	format := t.Format
	if format == "" {
		format = "jpeg"
	}
	output := map[string]any{"mimeType": "image/" + format}
	if t.Compression > 0 {
		if format != "jpeg" {
			return nil, llm.Unsupportedf("compressing %s images by %s", format, m.Info().ID())
		}
		output["compressionQuality"] = t.Compression
	}
	c["imageOutputOptions"] = output
	return c, nil
}
