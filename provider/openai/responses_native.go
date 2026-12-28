package openai

import (
	"cmp"
	"fmt"
	"maps"
	"slices"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// tools adds the function tools, the native tools and the tool choice to a request.
func (m *responses) tools(p *llm.Prompt, b map[string]any, put func(string, any, bool)) error {
	var list []any
	draws := false
	for _, t := range p.NativeTools {
		if !m.profile.Supports(t.NativeKind()) {
			return llm.Unsupportedf("the native tool %s with %s", t.NativeKind(), m.Info().ID())
		}
		tool, err := m.native(t)
		if err != nil {
			return err
		}
		draws = draws || t.NativeKind() == native.KindImageGeneration
		list = append(list, tool)
	}
	if p.WantsImage && !draws {
		if !m.profile.ImageOutput {
			return llm.Unsupportedf("image output with %s", m.Info().ID())
		}
		list = append(list, map[string]any{"type": "image_generation"})
	}
	q := m.quirks
	q.NoStrict = q.NoStrict || !m.profile.StrictTools // which may be possible for output only
	for _, t := range p.Tools {
		schema, strict := Parameters(t.Parameters, toolStrict(t), q)
		f := map[string]any{"type": "function", "name": t.Name, "description": describeTool(t), "parameters": schema}
		if !m.quirks.NoStrict { // the default is true, unlike with Chat Completions
			f["strict"] = strict
		}
		if t.Deferred && m.profile.DeferredToolLoading {
			f["defer_loading"] = true
		}
		list = append(list, f)
	}
	if len(list) == 0 {
		return nil
	}
	b["tools"] = list
	put("parallel_tool_calls", p.Settings.ParallelTools, p.Settings.ParallelTools != nil)

	mode, err := toolMode(p, m.Info(), m.quirks)
	if err != nil {
		return err
	}
	var names []any
	for _, n := range p.ToolChoice.Names {
		names = append(names, map[string]any{"type": "function", "name": n})
	}
	switch {
	case mode == "none" || len(names) == 0:
		b["tool_choice"] = mode
	case mode == "required" && len(names) == 1:
		b["tool_choice"] = names[0]
	default:
		b["tool_choice"] = map[string]any{"type": "allowed_tools", "mode": mode, "tools": names}
	}
	return nil
}

// toolMode returns auto, none or required. A call that is wanted but not
// demanded is left to the model if it cannot be forced.
func toolMode(p *llm.Prompt, m llm.Info, q Quirks) (string, error) {
	mode := p.ToolChoice.Mode
	if mode == llm.ChooseDefault {
		mode = llm.ChooseAuto
		if p.NeedsTool {
			mode = llm.ChooseRequired
		}
	}
	if mode == llm.ChooseRequired && (!m.Profile.RequiredToolChoice || q.NoRequiredTool || q.ForcedToolStopsThinking && thinks(p.Settings.Thinking, m.Profile, q)) {
		if p.ToolChoice.Mode == llm.ChooseRequired {
			return "", llm.Unsupportedf("forcing a tool call with %s and these settings", m.ID())
		}
		mode = llm.ChooseAuto
	}
	return string(mode), nil
}

// native returns the definition of a native tool.
func (m *responses) native(t llm.NativeTool) (map[string]any, error) {
	tool := map[string]any{}
	put := func(k string, v any, set bool) {
		if set {
			tool[k] = v
		}
	}
	switch t := t.(type) {
	case *native.WebSearch:
		tool["type"] = "web_search"
		put("search_context_size", t.ContextSize, t.ContextSize != "")
		if l := t.Location; l != nil {
			at := map[string]any{"type": "approximate"}
			for k, v := range map[string]string{"city": l.City, "region": l.Region, "country": l.Country, "timezone": l.Timezone} {
				if v != "" {
					at[k] = v
				}
			}
			tool["user_location"] = at
		}
		filters := map[string]any{}
		if len(t.AllowedDomains) > 0 {
			filters["allowed_domains"] = t.AllowedDomains
		}
		if len(t.BlockedDomains) > 0 {
			filters["blocked_domains"] = t.BlockedDomains
		}
		put("filters", filters, len(filters) > 0)
		put("external_web_access", false, t.CachedOnly)
	case *native.CodeExecution:
		tool["type"] = "code_interpreter"
		container, err := m.container(t)
		if err != nil {
			return nil, err
		}
		tool["container"] = container
	case *native.FileSearch:
		tool["type"], tool["vector_store_ids"] = "file_search", t.Stores
		put("max_num_results", t.MaxResults, t.MaxResults > 0)
		put("filters", t.Filter, t.Filter != nil)
	case *native.ImageGeneration:
		tool["type"] = "image_generation"
		size := t.Size
		if size == "" && t.AspectRatio != "" {
			var err error
			if size, err = imageSize(t.Model, t.AspectRatio); err != nil {
				return nil, err
			}
		}
		for k, v := range map[string]string{
			"model": t.Model, "size": size, "quality": t.Quality, "background": t.Background, "output_format": t.Format,
			"input_fidelity": t.Fidelity, "moderation": t.Moderation, "action": t.Action,
		} {
			put(k, v, v != "")
		}
		put("output_compression", t.Compression, t.Compression > 0)
		put("partial_images", t.Partial, t.Partial > 0)
	case *native.MCP:
		// Nobody could answer a request for approval.
		tool["type"], tool["server_label"], tool["require_approval"] = "mcp", t.Name, "never"
		for k, v := range map[string]string{"server_url": t.URL, "connector_id": t.Connector, "authorization": t.Token, "server_description": t.Description} {
			put(k, v, v != "")
		}
		put("allowed_tools", t.AllowedTools, len(t.AllowedTools) > 0)
		put("headers", t.Headers, len(t.Headers) > 0)
	case *native.ToolSearch:
		if t.Strategy != "" {
			return nil, llm.Unsupportedf("the tool search strategy %q with %s", t.Strategy, m.client.Provider)
		}
		tool["type"] = "tool_search"
	case *native.Shell:
		tool["type"] = "shell"
		switch {
		case t.Container != "" && len(t.AllowedDomains) > 0:
			return nil, llm.Unsupportedf("changing the domains an existing container can reach")
		case t.Container != "":
			tool["environment"] = map[string]any{"type": "container_reference", "container_id": t.Container}
		case len(t.AllowedDomains) > 0:
			tool["environment"] = map[string]any{"type": "container_auto", "network_policy": map[string]any{"type": "allowlist", "allowed_domains": t.AllowedDomains}}
		default:
			tool["environment"] = map[string]any{"type": "container_auto", "network_policy": map[string]any{"type": "disabled"}}
		}
	default:
		return nil, llm.Unsupportedf("the native tool %s with %s", t.NativeKind(), m.Info().ID())
	}
	return tool, nil
}

func (m *responses) container(t *native.CodeExecution) (any, error) {
	if t.Container != "" {
		if len(t.Files) > 0 {
			return nil, llm.Unsupportedf("adding files to an existing container")
		}
		return t.Container, nil
	}
	c := map[string]any{"type": "auto"}
	var ids []string
	for _, f := range t.Files {
		if f.ID == "" || f.Provider != m.client.Provider {
			return nil, fmt.Errorf("file %s must be uploaded to %s before code can read it", f.Label(), m.client.Provider)
		}
		ids = append(ids, f.ID)
	}
	if len(ids) > 0 {
		c["file_ids"] = ids
	}
	if t.Memory != "" {
		c["memory_limit"] = t.Memory
	}
	return c, nil
}

// nativeItems describes the output items of native tools: the field that has
// the arguments of the call and the one that has its result. Items not listed
// here are kept without being understood.
var nativeItems = map[string]struct{ kind, args, result string }{
	"web_search_call":       {native.KindWebSearch, "action", "results"},
	"file_search_call":      {native.KindFileSearch, "queries", "results"},
	"code_interpreter_call": {native.KindCodeExecution, "code", "outputs"},
	"image_generation_call": {native.KindImageGeneration, "", "result"},
	"mcp_list_tools":        {native.KindMCP, "", "tools"},
	"mcp_call":              {native.KindMCP, "arguments", "output"},
	"tool_search_call":      {native.KindToolSearch, "arguments", ""},
	"tool_search_output":    {native.KindToolSearch, "", "tools"},
	"shell_call":            {native.KindShell, "action", ""},
	"shell_call_output":     {native.KindShell, "", "output"},
}

// nativeArgs returns the arguments of a call as a JSON object. For calls that
// stream them, it begins with [argsPrefix].
func nativeArgs(item map[string]any) string {
	kind, _ := item["type"].(string)
	d := nativeItems[kind]
	switch v := item[d.args].(type) {
	case nil:
		if kind == "mcp_list_tools" {
			return argsPrefix(item) + "}"
		}
		return "{}"
	case map[string]any:
		return string(jsonx.MustMarshal(v))
	case string:
		if kind == "mcp_call" {
			return argsPrefix(item) + cmp.Or(v, "{}") + "}"
		}
		return argsPrefix(item) + quoted(v) + `"}`
	default:
		return string(jsonx.MustMarshal(map[string]any{d.args: v}))
	}
}

// argsPrefix returns what comes before the part of the arguments that is streamed.
func argsPrefix(item map[string]any) string {
	switch item["type"] {
	case "mcp_call":
		return fmt.Sprintf(`{"server":%s,"tool":%s,"arguments":`, jsonx.MustMarshal(item["server_label"]), jsonx.MustMarshal(item["name"]))
	case "mcp_list_tools":
		return fmt.Sprintf(`{"server":%s,"action":"list_tools"`, jsonx.MustMarshal(item["server_label"]))
	}
	return `{"code":"`
}

// quoted returns s as it is written inside a JSON string.
func quoted(s string) string {
	b := jsonx.MustMarshal(s)
	return string(b[1 : len(b)-1])
}

// nativeItem returns a copy of the item a part was made from, without its
// result, or nil if there is none or it is from another provider.
func nativeItem(o llm.Origin, provider string) map[string]any {
	item, _ := o.Details["item"].(map[string]any)
	if !o.IsFrom(provider) {
		return nil
	}
	return maps.Clone(item)
}

// splitItem divides an item into what has to be sent back, and the result,
// which is kept only once. The images made by code become files.
func splitItem(item map[string]any) (rest map[string]any, result any, images []*llm.File) {
	kind, _ := item["type"].(string)
	field := nativeItems[kind].result
	rest, result = maps.Clone(item), item[field]
	delete(rest, field)
	switch kind {
	case "image_generation_call":
		rest = map[string]any{"type": kind, "id": item["id"]} // OpenAI looks up the image
		if data, _ := result.(string); data != "" {
			images = append(images, llm.FileURL("data:;base64,"+data))
		}
		about := maps.Clone(item)
		for _, k := range []string{"type", "id", "result"} {
			delete(about, k)
		}
		result = about
	case "code_interpreter_call":
		outputs, _ := result.([]any)
		for _, o := range outputs {
			o, _ := o.(map[string]any)
			url, _ := o["url"].(string)
			if o["type"] == "image" && url != "" {
				images = append(images, llm.FileURL(url))
			}
		}
		outputs = slices.DeleteFunc(slices.Clone(outputs), func(o any) bool { m, _ := o.(map[string]any); return m["type"] == "image" })
		if result = nil; len(outputs) > 0 {
			result = outputs
		}
	case "web_search_call":
		if action, ok := rest["action"].(map[string]any); ok && action["sources"] != nil {
			if result == nil {
				result = action["sources"]
			}
			action = maps.Clone(action)
			delete(action, "sources")
			rest["action"] = action
		}
	}
	return rest, result, images
}

// setResult puts the result back that [splitItem] has taken out of an item.
func setResult(item map[string]any, result any) {
	kind, _ := item["type"].(string)
	switch kind {
	case "image_generation_call", "web_search_call": // OpenAI has the images, and ignores results of a search
		return
	case "mcp_call":
		if item["error"] != nil {
			return // this is the result
		}
	case "mcp_list_tools", "tool_search_output", "shell_call_output":
		if result == nil {
			result = []any{}
		}
	}
	if field := nativeItems[kind].result; field != "" {
		item[field] = result
	}
}
