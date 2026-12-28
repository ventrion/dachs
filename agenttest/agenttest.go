// Package agenttest has models for testing agents without a provider.
//
// [Script] gives prepared responses, [Func] computes them, and [Auto] calls
// every tool once and answers with something valid, which is a quick check
// that an agent is wired up correctly:
//
//	m := agenttest.Script(
//		agenttest.Call("weather", `{"city":"Oslo"}`),
//		agenttest.Text("Rainy."),
//	)
//	a, _ := weatherAgent.With(agent.Model(m))
//	res, err := a.Run(ctx, "Weather in Oslo?")
//	...
//	m.Prompts() // what the model was given
package agenttest

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// Model is a model for tests. It records the prompts it gets.
type Model struct {
	// ModelInfo is what Info returns. Change it to test how an agent behaves
	// with models that lack an ability.
	ModelInfo llm.Info
	// Chunk is the number of bytes per fragment when streaming. The default is 8.
	Chunk int

	respond func(ctx context.Context, p *llm.Prompt) (*llm.Response, error)

	mu      sync.Mutex
	prompts []*llm.Prompt
}

// Profile is the profile of models in this package. They can do everything.
func Profile() llm.Profile {
	return llm.Profile{
		Tools: true, ParallelTool: true, StrictTools: true, JSONSchema: true, JSONObject: true, SchemaWithTools: true,
		ImageOutput: true, RequiredToolChoice: true, SystemInHistory: true, Thinking: true,
		ContextWindow: 100_000, MaxOutput: 10_000,
	}
}

// Func returns a model whose responses are computed by fn.
func Func(fn func(ctx context.Context, p *llm.Prompt) (*llm.Response, error)) *Model {
	return &Model{ModelInfo: llm.Info{Provider: "test", Name: "func", Profile: Profile()}, respond: fn}
}

// Step is one entry of a [Script].
type Step func(ctx context.Context, p *llm.Prompt) (*llm.Response, error)

// Script returns a model that gives the responses in order and fails when
// there are none left.
func Script(steps ...Step) *Model {
	var mu sync.Mutex
	next := 0
	m := Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		mu.Lock()
		if next == len(steps) {
			mu.Unlock()
			return nil, fmt.Errorf("agenttest: the script has only %d responses", len(steps))
		}
		s := steps[next]
		next++
		mu.Unlock()
		return s(ctx, p)
	})
	m.ModelInfo.Name = "script"
	return m
}

// Respond is a step with the given response.
func Respond(r *llm.Response) Step {
	return func(context.Context, *llm.Prompt) (*llm.Response, error) {
		c := *r
		c.Parts = slices.Clone(r.Parts)
		return &c, nil
	}
}

// Parts is a step with a response made of the given parts.
func Parts(parts ...llm.ResponsePart) Step {
	r := &llm.Response{Parts: parts, FinishReason: llm.FinishStop, Usage: llm.Usage{Requests: 1, InputTokens: 10, OutputTokens: 5}}
	if len(r.ToolCalls()) > 0 {
		r.FinishReason = llm.FinishToolCalls
	}
	return Respond(r)
}

// Text is a step that answers with text.
func Text(text string) Step { return Parts(&llm.TextPart{Text: text}) }

// Call is a step that calls a tool. args is JSON. Its call ID is "call_" and
// the name of the tool.
func Call(tool, args string) Step { return Parts(ToolCall(tool, args)) }

// ToolCall returns a part for [Parts].
func ToolCall(tool, args string) *llm.ToolCallPart {
	return &llm.ToolCallPart{Tool: tool, CallID: "call_" + tool, Args: args}
}

// Fail is a step that returns an error.
func Fail(err error) Step {
	return func(context.Context, *llm.Prompt) (*llm.Response, error) { return nil, err }
}

// Info implements llm.Model.
func (m *Model) Info() llm.Info { return m.ModelInfo }

// Prompts returns the prompts the model was given, oldest first.
func (m *Model) Prompts() []*llm.Prompt {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.prompts)
}

// Generate implements llm.Model.
func (m *Model) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	c := *p
	c.Messages = slices.Clone(p.Messages)
	m.mu.Lock()
	m.prompts = append(m.prompts, &c)
	m.mu.Unlock()
	r, err := m.respond(ctx, p)
	if err != nil {
		return nil, err
	}
	if r == nil {
		return nil, errors.New("agenttest: no response")
	}
	if r.Provider == "" {
		r.Provider, r.Model = m.ModelInfo.Provider, m.ModelInfo.Name
	}
	return r, nil
}

// Stream implements llm.Model. It delivers text, thinking and arguments in
// fragments.
func (m *Model) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		r, err := m.Generate(ctx, p)
		if err != nil {
			yield(nil, err)
			return
		}
		a := llm.NewAssembler(yield)
		*a.Response = *r
		a.Response.Parts = nil
		for i, part := range r.Parts {
			key := fmt.Sprint(i)
			switch part := part.(type) {
			case *llm.TextPart:
				a.Update(key, func() llm.ResponsePart { return &llm.TextPart{Citations: part.Citations, Origin: part.Origin} }, func(llm.ResponsePart) {})
				for _, s := range m.chunks(part.Text) {
					if ctx.Err() != nil {
						a.Fail(ctx.Err())
						return
					}
					a.Text(key, s)
				}
			case *llm.ThinkingPart:
				a.Update(key, func() llm.ResponsePart {
					return &llm.ThinkingPart{Signature: part.Signature, Origin: part.Origin}
				}, func(llm.ResponsePart) {})
				for _, s := range m.chunks(part.Text) {
					if ctx.Err() != nil {
						a.Fail(ctx.Err())
						return
					}
					a.Thinking(key, s)
				}
			case *llm.ToolCallPart:
				a.ToolCall(key, part.Tool, part.CallID, "")
				for _, s := range m.chunks(part.Args) {
					if ctx.Err() != nil {
						a.Fail(ctx.Err())
						return
					}
					a.ToolCall(key, "", "", s)
				}
			default:
				a.Part(key, part)
			}
			a.End(key)
			if a.Stopped() {
				return
			}
		}
		a.Finish()
	}
}

func (m *Model) chunks(s string) []string {
	n := m.Chunk
	if n <= 0 {
		n = 8
	}
	var out []string
	for len(s) > n {
		cut := n
		for cut > 1 && s[cut]&0xc0 == 0x80 { // not inside a character
			cut--
		}
		out = append(out, s[:cut])
		s = s[cut:]
	}
	if s != "" {
		out = append(out, s)
	}
	return out
}

// Auto returns a model that calls every function tool once, with arguments
// made up from its schema, and then answers with output of the required form.
// Text answers list what the tools returned.
func Auto() *Model {
	m := Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		called := map[string]bool{}
		var results []string
		retry := map[string]bool{}
		for _, msg := range p.Messages {
			switch msg := msg.(type) {
			case *llm.Response:
				for _, c := range msg.ToolCalls() {
					called[c.Tool] = true
				}
			case *llm.Request:
				for _, part := range msg.Parts {
					if r, ok := part.(*llm.ToolResultPart); ok {
						if r.Outcome == llm.Retried {
							retry[r.Tool] = true
						} else {
							delete(retry, r.Tool)
							results = append(results, r.Tool+": "+r.Text)
						}
					}
				}
			}
		}
		var parts []llm.ResponsePart
		n := len(p.Messages)
		call := func(t llm.ToolSpec) {
			parts = append(parts, &llm.ToolCallPart{Tool: t.Name, CallID: fmt.Sprintf("call_%d_%s", n, t.Name), Args: string(jsonx.MustMarshal(Example(t.Parameters)))})
		}
		for _, t := range p.Tools {
			if !t.Output && !t.Deferred && (!called[t.Name] || retry[t.Name]) {
				call(t)
			}
		}
		if len(parts) == 0 {
			switch i := slices.IndexFunc(p.Tools, func(t llm.ToolSpec) bool { return t.Output }); {
			case p.Output != nil:
				parts = append(parts, &llm.TextPart{Text: string(jsonx.MustMarshal(Example(p.Output.Schema)))})
			case i >= 0:
				call(p.Tools[i])
			case p.WantsImage:
				parts = append(parts, &llm.FilePart{File: llm.Data([]byte("\x89PNG\r\n\x1a\n"), "image/png")})
			case len(results) > 0:
				parts = append(parts, &llm.TextPart{Text: strings.Join(results, "\n")})
			default:
				parts = append(parts, &llm.TextPart{Text: "success (no tool calls)"})
			}
		}
		return Parts(parts...)(nil, nil)
	})
	m.ModelInfo.Name = "auto"
	return m
}

// Example returns a value that is valid according to the schema.
func Example(s *jsonschema.Schema) any { return example(s, s, 0) }

func example(root, s *jsonschema.Schema, depth int) any {
	switch {
	case s == nil || s.Bool != nil:
		return "a"
	case s.Const != nil:
		return s.Const
	case s.Default != nil:
		return s.Default
	case len(s.Examples) > 0:
		return s.Examples[0]
	case len(s.Enum) > 0:
		return s.Enum[0]
	case s.Ref != "":
		name := s.Ref[strings.LastIndexByte(s.Ref, '/')+1:]
		if d, ok := root.Defs[name]; ok {
			return example(root, d, depth+1)
		}
		return example(root, root, depth+1)
	case len(s.AnyOf) > 0:
		return example(root, simplest(s.AnyOf), depth+1)
	case len(s.OneOf) > 0:
		return example(root, simplest(s.OneOf), depth+1)
	case len(s.AllOf) > 0:
		return example(root, s.AllOf[0], depth+1)
	}
	switch {
	case s.Is("object") || len(s.Properties) > 0:
		o := map[string]any{}
		for _, p := range s.Properties {
			if slices.Contains(s.Required, p.Name) {
				o[p.Name] = example(root, p.Schema, depth+1)
			}
		}
		return o
	case s.Is("array"):
		list := []any{}
		n := 1
		if s.MinItems != nil {
			n = max(n, *s.MinItems)
		}
		if depth > 6 && s.MinItems == nil {
			n = 0
		}
		for i := range n {
			item := s.Items
			if i < len(s.PrefixItems) {
				item = s.PrefixItems[i]
			}
			list = append(list, example(root, item, depth+1))
		}
		return list
	case s.Is("integer"), s.Is("number"):
		switch {
		case s.Minimum != nil:
			return *s.Minimum
		case s.ExclusiveMinimum != nil:
			return *s.ExclusiveMinimum + 1
		case s.Maximum != nil:
			return min(0, *s.Maximum)
		}
		return 0
	case s.Is("boolean"):
		return false
	case s.Is("null"):
		return nil
	}
	switch s.Format {
	case "date-time":
		return "2024-01-01T00:00:00Z"
	case "date":
		return "2024-01-01"
	case "time":
		return "00:00:00Z"
	case "duration":
		return "1s"
	case "uuid":
		return "00000000-0000-4000-8000-000000000000"
	case "email":
		return "user@example.com"
	case "uri":
		return "https://example.com"
	}
	n := 1
	if s.MinLength != nil {
		n = max(n, *s.MinLength)
	}
	return strings.Repeat("a", n)
}

// simplest prefers an alternative that is not null.
func simplest(options []*jsonschema.Schema) *jsonschema.Schema {
	for _, o := range options {
		if !o.Is("null") {
			return o
		}
	}
	return options[0]
}
