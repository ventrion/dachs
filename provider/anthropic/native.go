package anthropic

import (
	"cmp"
	"encoding/json/jsontext"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

const memoryName = "memory"

// addNativeTools adds the tools that Anthropic runs.
func (d *draft) addNativeTools() error {
	for _, t := range d.p.NativeTools {
		if !slices.Contains(d.m.profile.NativeTools, t.NativeKind()) {
			return llm.Unsupportedf("the native tool %s with %s", t.NativeKind(), d.m.Info().ID())
		}
		b, err := d.nativeTool(t)
		if err != nil {
			return err
		}
		if b != nil {
			d.tools = append(d.tools, b)
		}
	}
	return nil
}

// nativeTool returns the entry in the list of tools, if there is one.
func (d *draft) nativeTool(t llm.NativeTool) (block, error) {
	// These versions run code in a sandbox that picks what is relevant.
	filters := d.m.family.traits.has(filtersWeb) && !d.m.platform.basicWeb
	switch t := t.(type) {
	case *native.WebSearch:
		if t.CachedOnly {
			return nil, llm.Unsupportedf("web search without access to live pages")
		}
		b := webTool("web_search_20250305", "web_search", t.MaxUses, t.AllowedDomains, t.BlockedDomains)
		if filters {
			b["type"], d.sandbox = "web_search_20260209", true
		}
		if t.Location != nil && *t.Location != (native.Location{}) {
			l := block{"type": "approximate"}
			for k, v := range map[string]string{"city": t.Location.City, "region": t.Location.Region, "country": t.Location.Country, "timezone": t.Location.Timezone} {
				if v != "" {
					l[k] = v
				}
			}
			b["user_location"] = l
		}
		return b, nil
	case *native.WebFetch:
		b := webTool("web_fetch_20250910", "web_fetch", t.MaxUses, t.AllowedDomains, t.BlockedDomains)
		if filters {
			b["type"], d.sandbox = "web_fetch_20260209", true
		}
		if t.MaxTokens > 0 {
			b["max_content_tokens"] = t.MaxTokens
		}
		if t.Citations || d.options.Citations {
			b["citations"], d.cites = block{"enabled": true}, true
		}
		return b, nil
	case *native.CodeExecution:
		for _, f := range t.Files {
			if f.ID == "" || f.Provider != "" && f.Provider != d.m.client.Provider {
				return nil, llm.Unsupportedf("files for code execution that are not uploaded to %s", d.m.client.Provider)
			}
			d.uploads = append(d.uploads, f.ID)
		}
		if t.Container != "" {
			d.body["container"] = t.Container
		}
		d.sandbox = true
		if d.m.family.traits.has(newSandbox) {
			return block{"type": "code_execution_20260120", "name": "code_execution"}, nil
		}
		return block{"type": "code_execution_20250825", "name": "code_execution"}, nil
	case *native.Memory:
		if !slices.ContainsFunc(d.p.Tools, func(t llm.ToolSpec) bool { return t.Name == memoryName }) {
			return nil, fmt.Errorf("the native memory tool needs a function tool named %q that stores the notes", memoryName)
		}
		d.need(betaContext)
		d.memory = block{"type": "memory_20250818", "name": memoryName}
		return nil, nil
	case *native.MCP:
		return d.mcpServer(t)
	case *native.ToolSearch:
		d.searches = true
		switch t.Strategy {
		case "", "bm25":
			return block{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}, nil
		case "regex":
			return block{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}, nil
		}
		return nil, llm.Unsupportedf("tool search with the strategy %q", t.Strategy)
	case *native.Advisor:
		d.advised = true
		d.need(betaAdvisor)
		b := block{"type": "advisor_20260301", "name": "advisor", "model": t.Model}
		if t.MaxUses > 0 {
			b["max_uses"] = t.MaxUses
		}
		if t.MaxTokens > 0 {
			b["max_tokens"] = t.MaxTokens
		}
		if t.Cache != llm.CacheDefault && t.Cache != llm.CacheOff {
			b["caching"] = cacheControl(t.Cache)
		}
		return b, nil
	}
	return nil, llm.Unsupportedf("native tools of type %T", t)
}

func webTool(version, name string, maxUses int, allowed, blocked []string) block {
	b := block{"type": version, "name": name}
	if maxUses > 0 {
		b["max_uses"] = maxUses
	}
	if len(allowed) > 0 {
		b["allowed_domains"] = allowed
	}
	if len(blocked) > 0 {
		b["blocked_domains"] = blocked
	}
	return b
}

func (d *draft) mcpServer(t *native.MCP) (block, error) {
	if t.URL == "" || len(t.Headers) > 0 {
		return nil, llm.Unsupportedf("MCP servers without a URL or with extra headers")
	}
	d.need(betaMCP)
	server := block{"type": "url", "name": t.Name, "url": t.URL}
	if t.Token != "" {
		server["authorization_token"] = t.Token
	}
	servers, _ := d.body["mcp_servers"].([]block)
	d.body["mcp_servers"] = append(servers, server)

	b := block{"type": "mcp_toolset", "mcp_server_name": t.Name}
	if len(t.AllowedTools) > 0 {
		b["default_config"] = block{"enabled": false}
		allowed := block{}
		for _, name := range t.AllowedTools {
			allowed[name] = block{"enabled": true}
		}
		b["configs"] = allowed
	}
	return b, nil
}

// nativeKinds are the kinds of the tools in blocks of type server_tool_use.
var nativeKinds = map[string]string{
	"web_search":                 native.KindWebSearch,
	"web_fetch":                  native.KindWebFetch,
	"code_execution":             native.KindCodeExecution,
	"bash_code_execution":        native.KindCodeExecution,
	"text_editor_code_execution": native.KindCodeExecution,
	"tool_search_tool_bm25":      native.KindToolSearch,
	"tool_search_tool_regex":     native.KindToolSearch,
	"tool_search_tool":           native.KindToolSearch, // in the type of results
	"mcp":                        native.KindMCP,        // in the type of results
	"advisor":                    native.KindAdvisor,
}

func nativeKind(name string) string { return cmp.Or(nativeKinds[name], name) }

// withoutFields returns a copy of a block without the fields that are kept
// elsewhere, and without what is the default.
func withoutFields(b block, names ...string) block {
	b = maps.Clone(b)
	for _, n := range names {
		delete(b, n)
	}
	if caller, _ := b["caller"].(map[string]any); caller["type"] == "direct" {
		delete(b, "caller")
	}
	return b
}

// mcpArgs returns the arguments shown for a call to an MCP server, up to the
// place where those for the tool itself belong. A closing brace completes them.
func mcpArgs(b block) string {
	return fmt.Sprintf(`{"server":%s,"tool":%s,"arguments":`, jsonx.MustMarshal(b["server_name"]), jsonx.MustMarshal(b["name"]))
}

func (d *draft) addNativeCall(p *llm.NativeCallPart) {
	b := originalBlock(p.Origin)
	args := p.Args
	switch b["type"] {
	case nil:
		return
	case "mcp_tool_use":
		var shown struct {
			Arguments jsontext.Value `json:"arguments"`
		}
		if jsonx.Unmarshal([]byte(args), &shown) == nil {
			args = string(shown.Arguments)
		}
		d.need(betaMCP)
	}
	if p.Tool == native.KindAdvisor && !d.advised {
		return // refused if the tool is gone
	}
	b["id"], b["input"] = p.CallID, (&llm.ToolCallPart{Args: args}).Object()
	d.put(b)
}

func (d *draft) addNativeResult(p *llm.NativeResultPart) {
	b := originalBlock(p.Origin)
	switch {
	case b["type"] == nil: // a block without a meaning to us was kept as it is
		if raw, ok := p.Result.(map[string]any); ok {
			if raw["type"] == "fallback" {
				d.need(betaFallback)
			}
			d.put(maps.Clone(raw))
		}
		return
	case p.Tool == native.KindAdvisor && !d.advised:
		return
	case b["type"] == "mcp_tool_result":
		d.need(betaMCP)
	}
	b["tool_use_id"], b["content"] = p.CallID, p.Result
	if p.Tool == native.KindToolSearch {
		b["content"] = d.knownReferences(p.Result)
	}
	d.put(b)
}

// knownReferences removes tools that no longer exist from the result of a
// tool search.
func (d *draft) knownReferences(result any) any {
	found, _ := result.(map[string]any)
	references, ok := found["tool_references"].([]any)
	if !ok {
		return result
	}
	found = maps.Clone(found)
	found["tool_references"] = slices.DeleteFunc(slices.Clone(references), func(r any) bool {
		ref, _ := r.(map[string]any)
		return !slices.ContainsFunc(d.tools, func(t block) bool { return t["name"] == ref["tool_name"] })
	})
	return found
}

// createdFiles returns the IDs of the files that code has written.
func createdFiles(result any) []string {
	content, _ := result.(map[string]any)
	outputs, _ := content["content"].([]any)
	var ids []string
	for _, o := range outputs {
		output, _ := o.(map[string]any)
		if kind, _ := output["type"].(string); strings.HasSuffix(kind, "_output") {
			if id, _ := output["file_id"].(string); id != "" {
				ids = append(ids, id)
			}
		}
	}
	return ids
}
