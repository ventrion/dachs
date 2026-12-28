package mcp

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"encoding/json/jsontext"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strings"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// listing is the list of tools as the server sent it and as agents use it.
type listing struct {
	raw     []*sdk.Tool
	tools   []tool.Tool
	expires time.Time // zero if the server announces changes, or never will
}

// Tools implements tool.Set. The list is kept until the server says that it has
// changed. Characters in names that models do not accept become underscores.
func (s *Server) Tools(ctx context.Context) ([]tool.Tool, error) {
	if durable.In(ctx) {
		raw, err := durable.Step(ctx, "tools of "+s.name(), func(ctx context.Context) ([]*sdk.Tool, error) {
			l, err := s.list(ctx)
			if err != nil {
				return nil, err
			}
			return l.raw, nil
		})
		if err != nil {
			return nil, err
		}
		return s.convert(raw)
	}
	l, err := s.list(ctx)
	if err != nil {
		return nil, err
	}
	return slices.Clone(l.tools), nil
}

// Instructions implements tool.Instructor. There are none unless
// TrustInstructions is set.
func (s *Server) Instructions(ctx context.Context) (string, error) {
	if !s.TrustInstructions {
		return "", nil
	}
	return durable.Step(ctx, "instructions of "+s.name(), func(ctx context.Context) (text string, err error) {
		err = s.do(ctx, s.connectTimeout(), "asking for instructions", true, func(_ context.Context, l *link) error {
			text = l.session.InitializeResult().Instructions
			return nil
		})
		return text, err
	})
}

func (s *Server) list(ctx context.Context) (*listing, error) {
	if s.KnownTools != nil {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.known == nil {
			tools, err := s.convert(s.KnownTools)
			if err != nil {
				return nil, err
			}
			s.known = &listing{raw: s.KnownTools, tools: tools}
		}
		return s.known, nil
	}
	var found *listing
	err := s.do(ctx, s.connectTimeout(), "listing tools", true, func(ctx context.Context, l *link) error {
		l.mu.Lock()
		cached, changes, deaf := l.listing, l.changes, l.deaf
		l.mu.Unlock()
		if cached != nil && (cached.expires.IsZero() || time.Now().Before(cached.expires)) {
			found = cached
			return nil
		}
		caps := l.session.InitializeResult().Capabilities
		found = &listing{}
		if caps == nil || caps.Tools == nil {
			return nil
		}
		var lifetime time.Duration
		for cursor := ""; ; {
			page, err := l.session.ListTools(ctx, &sdk.ListToolsParams{Cursor: cursor})
			if err != nil {
				return err
			}
			found.raw = append(found.raw, page.Tools...)
			lifetime = time.Duration(page.TTLMs) * time.Millisecond
			if cursor = page.NextCursor; cursor == "" {
				break
			}
		}
		// Newer servers say how long the list is good for. Zero means not at
		// all, but does not matter if changes are announced.
		if l.modern() && (lifetime > 0 || !caps.Tools.ListChanged || deaf) {
			found.expires = time.Now().Add(lifetime)
		}
		var err error
		if found.tools, err = s.convert(found.raw); err != nil {
			return err
		}
		l.mu.Lock()
		if l.changes == changes { // otherwise it may be outdated already
			l.listing = found
		}
		l.mu.Unlock()
		return nil
	})
	return found, err
}

func (l *link) forgetTools() {
	l.mu.Lock()
	l.listing = nil
	l.changes++
	l.mu.Unlock()
}

// convert turns the tools that are to be offered into those of an agent.
func (s *Server) convert(raw []*sdk.Tool) ([]tool.Tool, error) {
	var tools []tool.Tool
	names := map[string]bool{}
	for _, t := range raw {
		if len(s.AllowedTools) > 0 && !slices.Contains(s.AllowedTools, t.Name) || !forModel(t) {
			continue
		}
		parameters, err := schemaOf(t.InputSchema)
		if err != nil {
			return nil, fmt.Errorf("mcp: %s: the parameters of tool %s: %w", s.name(), t.Name, err)
		}
		if parameters == nil || parameters.Bool != nil {
			parameters = jsonschema.Object()
		}
		if len(parameters.Types) == 0 {
			parameters.Types = []string{"object"}
		}
		title := t.Title
		if title == "" && t.Annotations != nil {
			title = t.Annotations.Title
		}
		name := legalName(t.Name)
		if names[name] {
			name = shorten(name, t.Name, true)
		}
		names[name] = true
		c := tool.Raw(name, cmp.Or(t.Description, title), parameters, func(ctx context.Context, args jsontext.Value) (any, error) {
			return s.call(ctx, t, args)
		}, tool.Meta(toolKey, t), tool.Timeout(s.Timeout))
		if s.TrustHints && t.Annotations != nil && t.Annotations.ReadOnlyHint {
			c.Kind = tool.Reads
		}
		if returns, err := schemaOf(t.OutputSchema); err == nil && returns != nil { // only informative
			c.Returns = unwrapSchema(returns)
		}
		tools = append(tools, c)
	}
	return tools, nil
}

// toolKey is where the metadata of a tool.Tool has the *sdk.Tool.
const toolKey = "mcp.tool"

// ToolOf returns how the server has described a tool, with its original name,
// its annotations and its metadata. For other tools it returns nil, or what
// [Annotate] has added.
func ToolOf(t tool.Tool) *sdk.Tool {
	d, _ := t.Meta[toolKey].(*sdk.Tool)
	return d
}

// Destroys reports whether a tool may delete or overwrite something, as opposed
// to only reading or adding. Give it to tool.Approve to let a person decide
// about such calls:
//
//	agent.Tools(tool.Approve(server, mcp.Destroys))
//
// This relies on what the server says about its tools. A tool about which
// nothing is known counts as destructive. To have all calls approved that may
// change anything, look at the Kind of the tool, and see [Server.TrustHints].
func Destroys(_ context.Context, t tool.Tool, _ jsontext.Value) bool {
	if t.Kind.Harmless() {
		return false
	}
	d := ToolOf(t)
	return d == nil || d.Annotations == nil || !d.Annotations.ReadOnlyHint && (d.Annotations.DestructiveHint == nil || *d.Annotations.DestructiveHint)
}

// forModel reports whether a tool is meant for models. Servers with a user
// interface have tools that only the interface calls.
func forModel(t *sdk.Tool) bool {
	ui, _ := t.Meta["ui"].(map[string]any)
	visibility, ok := ui["visibility"].([]any)
	return !ok || slices.Contains(visibility, any("model"))
}

func schemaOf(v any) (*jsonschema.Schema, error) {
	if v == nil {
		return nil, nil
	}
	data, err := encode(v)
	if err != nil {
		return nil, err
	}
	s := &jsonschema.Schema{}
	return s, jsonx.Unmarshal(data, s)
}

// unwrapSchema undoes what several server libraries do to results that are not
// objects: they are put into an object as "result". See [unwrap].
func unwrapSchema(s *jsonschema.Schema) *jsonschema.Schema {
	closed := s.AdditionalProperties == nil || s.AdditionalProperties.Bool != nil && !*s.AdditionalProperties.Bool
	if len(s.Properties) != 1 || s.Properties[0].Name != "result" || !closed {
		return s
	}
	inner := s.Properties[0].Schema.Clone()
	movable := true
	s.Walk(func(n *jsonschema.Schema) {
		movable = movable && (n.Ref == "" || strings.HasPrefix(n.Ref, "#/$defs/"))
	})
	if !movable || len(inner.Defs) > 0 {
		return s
	}
	inner.Defs = maps.Clone(s.Defs)
	return inner
}

var illegal = regexp.MustCompile(`[^a-zA-Z0-9_-]`)

// legalName makes a name acceptable for models.
func legalName(name string) string {
	return shorten(illegal.ReplaceAllString(name, "_"), name, false)
}

const maxName = 64

// shorten cuts a name that is too long, or not unique, and appends a hash of
// the original.
func shorten(name, original string, always bool) string {
	if len(name) <= maxName && name != "" && !always {
		return name
	}
	sum := sha256.Sum256([]byte(original))
	suffix := "_" + hex.EncodeToString(sum[:4])
	return name[:min(len(name), maxName-len(suffix))] + suffix
}

// call calls a tool for an agent.
func (s *Server) call(ctx context.Context, t *sdk.Tool, args jsontext.Value) (any, error) {
	params := &sdk.CallToolParams{Name: t.Name, Arguments: json.RawMessage(args)}
	if s.Call != nil {
		var decoded map[string]any
		dec := json.NewDecoder(strings.NewReader(string(args)))
		dec.UseNumber()
		if err := dec.Decode(&decoded); err != nil {
			return nil, llm.Retryf("Invalid arguments: %v", err)
		}
		params.Arguments = decoded
		if err := s.Call(ctx, params); err != nil {
			return nil, err
		}
	}
	harmless := t.Annotations != nil && (t.Annotations.ReadOnlyHint || t.Annotations.IdempotentHint)
	var res *sdk.CallToolResult
	err := s.do(ctx, 0, "calling "+t.Name, harmless, func(ctx context.Context, l *link) (err error) {
		p := *params
		p.Meta = maps.Clone(params.Meta)
		if s.OnLog != nil && l.modern() {
			if p.Meta == nil {
				p.Meta = sdk.Meta{}
			}
			p.Meta[sdk.MetaKeyLogLevel] = s.logLevel()
		}
		ctx, done := l.track(ctx, &p, s.OnProgress != nil)
		defer done()
		res, err = l.session.CallTool(ctx, &p)
		if answer(err) != nil {
			l.forgetTools() // perhaps the list was outdated
		}
		return err
	})
	if err != nil {
		if refused := answer(err); refused != nil {
			return s.toolError(refused.Message, nil)
		}
		return nil, err
	}
	return s.result(ctx, res)
}

// toolError tells the model that a call has failed.
func (s *Server) toolError(message string, r *tool.Result) (any, error) {
	if message == "" {
		message = "The tool failed without saying why."
	}
	if !s.ErrorsAsResults {
		return nil, llm.Retryf("%s", message)
	}
	if r == nil {
		r = &tool.Result{}
	}
	r.Value, r.Failed = message, true
	return r, nil
}

type callKey struct{}

// track notes that the server is working on a call, so that what it sends in
// the meantime can be told to belong to it.
func (l *link) track(ctx context.Context, p *sdk.CallToolParams, progress bool) (context.Context, func()) {
	ctx = context.WithValue(ctx, callKey{}, true)
	l.mu.Lock()
	defer l.mu.Unlock()
	l.lastID++
	id := fmt.Sprint(l.lastID)
	if progress {
		p.SetProgressToken(id)
	}
	l.calls[id] = ctx
	return ctx, func() {
		l.mu.Lock()
		delete(l.calls, id)
		l.mu.Unlock()
	}
}

// attribute returns the context for something the server has sent. It has the
// values of the call the server is working on, as far as that is certain, and
// ends with the call.
func (l *link) attribute(ctx context.Context) (context.Context, func()) {
	if ctx.Value(callKey{}) != nil { // the SDK knew
		return ctx, func() {}
	}
	l.mu.Lock()
	calls := slices.Collect(maps.Values(l.calls))
	l.mu.Unlock()
	if len(calls) == 0 {
		return ctx, func() {}
	}
	values := calls[0]
	if len(calls) > 1 {
		run := agent.RunFrom(values)
		for _, c := range calls {
			if r := agent.RunFrom(c); r == nil || run == nil || r.ID() != run.ID() {
				return ctx, func() {}
			}
		}
		values = tool.WithCall(values, tool.Call{}) // the run is certain, the call is not
	}
	joined, cancel := context.WithCancelCause(&borrowed{ctx, values})
	stop := func() bool { return true }
	if len(calls) == 1 {
		stop = context.AfterFunc(values, func() { cancel(context.Cause(values)) })
	}
	return joined, func() { stop(); cancel(nil) }
}

// borrowed is a context with the values of another one.
type borrowed struct {
	context.Context
	values context.Context
}

func (b *borrowed) Value(key any) any {
	if v := b.values.Value(key); v != nil {
		return v
	}
	return b.Context.Value(key)
}
