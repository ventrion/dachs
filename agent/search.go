package agent

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"slices"

	"github.com/ventrion/dachs/internal/textsearch"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

// SearchConfig configures how the model finds deferred tools.
type SearchConfig struct {
	// Name and Description of the search tool. Both have defaults.
	Name, Description string
	// Max is the number of tools one search can reveal. The default is 5.
	Max int
	// Find replaces the search by keywords, for example with one that compares
	// embeddings. It returns the names of matching tools, best first.
	Find func(ctx context.Context, queries []string, tools []tool.Tool) ([]string, error)
	// Local uses the agent's search even if the provider has its own.
	Local bool
	// Fixed keeps the list of tools in the prompt as it is: the model calls
	// what it has found by way of another tool, call_tool. A list that grows
	// makes the provider's prompt cache useless each time, unless the provider
	// has a search of its own, which is not used then. The price is that the
	// provider does not check the arguments. Together with
	// agent.MapTools(tool.Defer) even the smallest prompt has all tools.
	Fixed bool
}

// ToolSearch configures the search for tools marked with tool.Deferred. The
// search is there without this option as soon as a tool is deferred. It keeps
// prompts short for agents with many tools: the model sees what a tool does
// only after it has looked for it.
func ToolSearch(c SearchConfig) Option {
	return func(s *Setup) error { s.search = &c; return nil }
}

const (
	searchToolName = "search_tools"
	callToolName   = "call_tool"
	metaDiscovered = "dachs.discovered"
)

// arrangeDeferred decides how the model gets to know deferred tools.
func (e *engine) arrangeDeferred(profile llm.Profile, tools []tool.Tool, p *llm.Prompt) ([]tool.Tool, error) {
	var c SearchConfig
	if e.search != nil {
		c = *e.search
	}
	var known map[string]bool
	if !c.Fixed {
		known = discovered(p.Messages, metaDiscovered)
	}
	var hidden []tool.Tool
	for i := range tools {
		if _, ok := known[tools[i].Name]; ok {
			tools[i].Deferred = false
		}
		if tools[i].Deferred {
			hidden = append(hidden, tools[i])
		}
	}
	if len(hidden) == 0 {
		return tools, nil
	}
	if profile.DeferredToolLoading && !c.Local && !c.Fixed && c.Find == nil {
		if !slices.ContainsFunc(p.NativeTools, func(t llm.NativeTool) bool { return t.NativeKind() == native.KindToolSearch }) {
			p.NativeTools = append(p.NativeTools, &native.ToolSearch{})
		}
		return tools, nil
	}
	visible := slices.DeleteFunc(slices.Clone(tools), func(t tool.Tool) bool { return t.Deferred })
	own := []tool.Tool{c.tool(hidden)}
	if c.Fixed {
		own = append(own, e.caller(hidden))
	}
	e.run.setTools(append(e.run.Tools(), own...))
	return append(visible, own...), nil
}

type callArgs struct {
	Name string `json:"name" description:"Name of a tool you have found"`
	Args string `json:"args" description:"Its arguments, as a JSON object that matches its parameters"`
}

// caller returns the tool that calls hidden ones.
func (e *engine) caller(hidden []tool.Tool) tool.Tool {
	exclusive := slices.ContainsFunc(hidden, func(t tool.Tool) bool { return t.Exclusive })
	// Its kind is harmless because the call it makes passes all checks itself.
	return tool.New(callToolName, "Calls a tool that you have found with the search for tools.", func(ctx context.Context, in callArgs) (any, error) {
		if !slices.ContainsFunc(hidden, func(t tool.Tool) bool { return t.Name == in.Name }) {
			return nil, llm.Retryf("There is no tool %q to be called this way. Search for tools first.", in.Name)
		}
		// Whoever has approved this call has seen which one it stands for.
		call := tool.CallFrom(ctx)
		return e.callFromTool(ctx, &ToolCall{Args: jsontext.Value(cmp.Or(in.Args, "{}")), Approved: call.Approved, Meta: call.Meta, Attempt: call.Attempt}, in.Name)
	}, tool.OfKind(tool.Thinks), func(t *tool.Tool) { t.Exclusive = exclusive })
}

type searchArgs struct {
	Queries []string `json:"queries" description:"Short descriptions of what you need to do, or names of tools" minItems:"1"`
}

type foundTool struct {
	Name        string             `json:"name"`
	Description string             `json:"description"`
	Parameters  *jsonschema.Schema `json:"parameters,omitzero"`
}

func (c SearchConfig) tool(hidden []tool.Tool) tool.Tool {
	c.Name = cmp.Or(c.Name, searchToolName)
	how := "Tools it returns can be called afterwards."
	if c.Fixed {
		how = "Call the tools it returns with " + callToolName + "."
	}
	c.Description = cmp.Or(c.Description, "Finds additional tools that are not listed. "+how+" Search before you conclude that something cannot be done.")
	c.Max = cmp.Or(c.Max, 5)
	if c.Find == nil {
		c.Find = func(_ context.Context, queries []string, tools []tool.Tool) ([]string, error) {
			return keywordSearch(queries, tools), nil
		}
	}
	return tool.New(c.Name, c.Description, func(ctx context.Context, in searchArgs) (tool.Result, error) {
		names, err := c.Find(ctx, in.Queries, hidden)
		if err != nil {
			return tool.Result{}, err
		}
		var found []foundTool
		var revealed []string
		for _, n := range names {
			if i := slices.IndexFunc(hidden, func(t tool.Tool) bool { return t.Name == n }); i >= 0 && len(found) < c.Max {
				f := foundTool{Name: n, Description: hidden[i].Description}
				if c.Fixed {
					f.Parameters = hidden[i].Parameters
				}
				found = append(found, f)
				revealed = append(revealed, n)
			}
		}
		if len(found) == 0 {
			return tool.Result{Value: "No matching tools."}, nil
		}
		return tool.Result{Value: found, Meta: map[string]any{metaDiscovered: revealed}}, nil
	}, tool.OfKind(tool.Searches))
}

// discovered collects the names that tool results in h have recorded under key,
// and whether the model still sees the result.
func discovered(h llm.History, key string) map[string]bool {
	names := map[string]bool{}
	for _, m := range h {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range r.Parts {
			res, ok := p.(*llm.ToolResultPart)
			if !ok {
				continue
			}
			switch list := res.Meta[key].(type) {
			case []string:
				for _, n := range list {
					names[n] = res.Stub == ""
				}
			case []any: // after a round trip through JSON
				for _, n := range list {
					if s, ok := n.(string); ok {
						names[s] = res.Stub == ""
					}
				}
			}
		}
	}
	return names
}

// keywordSearch ranks tools by the words they share with the queries.
func keywordSearch(queries []string, tools []tool.Tool) []string {
	docs := make([]textsearch.Doc, len(tools))
	for i, t := range tools {
		docs[i] = textsearch.Doc{Name: t.Name, Text: t.Description}
		if t.Parameters == nil {
			continue
		}
		for _, p := range t.Parameters.Properties {
			docs[i].Text += " " + p.Name
			if p.Schema != nil {
				docs[i].Text += " " + p.Schema.Description
			}
		}
	}
	var names []string
	for _, h := range textsearch.Rank(docs, queries...) {
		names = append(names, tools[h.Index].Name)
	}
	return names
}
