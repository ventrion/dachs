// Package spec builds agents from data, so that they can be configured in a
// file or a database instead of in code.
//
//	{
//	  "model": "anthropic:claude-sonnet-5-6",
//	  "instructions": "You help {{.Name}} plan trips.",
//	  "settings": {"max_tokens": 4000},
//	  "use": ["thinking", {"web_search": {"max_uses": 5}}]
//	}
//
// What a spec can use is decided by the program: it adds abilities to a
// [Registry] under names, each with a type for its configuration. [New]
// returns a registry with those that need nothing else.
//
//	reg := spec.New()
//	reg.Add("notes", "Remembers things about the user.", func(ctx context.Context, c NotesConfig) (agent.Option, error) { … })
//
//	s, err := spec.Parse(data)
//	opts, err := reg.Options(ctx, s)
//	a, err := agent.New[string](nil, opts...)
//	r, err := a.Run(ctx, "Where to?", spec.Data(user))
//
// A spec has as much power as the abilities in the registry give it. Only use
// specs from people you trust with those.
package spec

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"text/template"
	"text/template/parse"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/registry"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

// Spec describes an agent. Texts can be templates in the syntax of package
// text/template, which get the value passed to [Data].
type Spec struct {
	Model       *Model `json:"model,omitempty"`
	Name        string `json:"name,omitzero" description:"Name of the agent, for traces"`
	Description string `json:"description,omitzero" description:"What the agent does, for other agents and for people"`
	// Fallback models are asked in this order when the one before fails.
	Fallback     []Model      `json:"fallback,omitempty" description:"Models to ask, in this order, when the one before fails"`
	Instructions Texts        `json:"instructions,omitempty"`
	Settings     llm.Settings `json:"settings,omitzero"`
	Use          []Ability    `json:"use,omitempty" description:"Abilities of the agent"`
	// Output describes the output instead of plain text. It is then a
	// map[string]any, so the agent has to be an Agent[any].
	Output *jsonschema.Schema `json:"output,omitempty" description:"JSON Schema of the output, if it is not text"`
	// Data describes the value for templates. If it is set, fields that
	// templates use must be among its properties.
	Data *jsonschema.Schema `json:"data,omitempty" description:"JSON Schema of the data for templates"`

	ToolRetries    *int           `json:"tool_retries,omitzero" description:"How often the model may correct a tool call" minimum:"0"`
	OutputRetries  *int           `json:"output_retries,omitzero" description:"How often the model may correct its output" minimum:"0"`
	End            string         `json:"end,omitzero" description:"What happens to other tool calls when there is an output" enum:"graceful,early,exhaustive"`
	Timeout        Duration       `json:"timeout,omitzero"`
	ToolTimeout    Duration       `json:"tool_timeout,omitzero"`
	RequestTimeout Duration       `json:"request_timeout,omitzero"`
	Limits         *Limits        `json:"limits,omitempty"`
	Meta           map[string]any `json:"meta,omitempty" description:"Values attached to every run"`
}

// Limits are those of a run.
type Limits struct {
	Requests     int     `json:"requests,omitzero"`
	ToolCalls    int     `json:"tool_calls,omitzero"`
	InputTokens  int     `json:"input_tokens,omitzero"`
	OutputTokens int     `json:"output_tokens,omitzero"`
	TotalTokens  int     `json:"total_tokens,omitzero"`
	Cost         float64 `json:"cost,omitzero" description:"US dollars"`
}

// Model names a model, such as "openai:gpt-5.2". In JSON it is a string unless
// it has other fields.
type Model struct {
	// Name can have several names with commas between them. Then it is the first
	// one that can be opened, because there is a key for its provider.
	Name    string `json:"name" description:"Provider and model, such as openai:gpt-5.2. Of several, separated by commas, the first is used for which there is a key"`
	BaseURL string `json:"base_url,omitzero" description:"Address of another service with the same API"`
	// Key is where the API key is. The key itself cannot be part of a spec.
	Key     *Env              `json:"key,omitempty"`
	Headers map[string]string `json:"headers,omitempty"`
	// Instructions are for this model only, not for others the agent may use.
	Instructions string `json:"instructions,omitzero" description:"Additional instructions for this model only"`
}

// Env refers to an environment variable.
type Env struct {
	Env string `json:"env" description:"Name of an environment variable"`
}

// Value returns the value of the variable, or an error if it is empty.
func (e *Env) Value() (string, error) {
	if e == nil {
		return "", nil
	}
	v := os.Getenv(e.Env)
	if v == "" {
		return "", fmt.Errorf("the environment variable %s is not set", e.Env)
	}
	return v, nil
}

// UnmarshalJSON accepts a name as well as an object.
func (m *Model) UnmarshalJSON(data []byte) error {
	if jsontext.Value(data).Kind() == '"' {
		return jsonx.Unmarshal(data, &m.Name)
	}
	type plain Model
	return jsonx.Unmarshal(data, (*plain)(m), jsonx.Strict)
}

// MarshalJSON writes just the name if there is nothing else.
func (m Model) MarshalJSON() ([]byte, error) {
	if m.BaseURL == "" && m.Key == nil && len(m.Headers) == 0 && m.Instructions == "" {
		return jsonx.Marshal(m.Name)
	}
	type plain Model
	return jsonx.Marshal(plain(m))
}

// JSONSchema implements [jsonschema.Schemer].
func (Model) JSONSchema() *jsonschema.Schema {
	type plain Model
	s, err := jsonschema.For[plain]()
	if err != nil {
		panic(err)
	}
	return &jsonschema.Schema{AnyOf: []*jsonschema.Schema{jsonschema.String("Provider and model, such as openai:gpt-5.2"), s}}
}

// Texts is a list of texts, or a single one.
type Texts []string

// UnmarshalJSON accepts a string or a list.
func (t *Texts) UnmarshalJSON(data []byte) error {
	if jsontext.Value(data).Kind() == '"' {
		*t = Texts{""}
		return jsonx.Unmarshal(data, &(*t)[0])
	}
	return jsonx.Unmarshal(data, (*[]string)(t))
}

// JSONSchema implements [jsonschema.Schemer].
func (Texts) JSONSchema() *jsonschema.Schema {
	return &jsonschema.Schema{Description: "Instructions for the model", AnyOf: []*jsonschema.Schema{jsonschema.String(""), {Types: []string{"array"}, Items: jsonschema.String("")}}}
}

// Duration is written like "1m30s".
type Duration time.Duration

// UnmarshalText implements encoding.TextUnmarshaler.
func (d *Duration) UnmarshalText(text []byte) error {
	v, err := time.ParseDuration(string(text))
	*d = Duration(v)
	return err
}

// MarshalText implements encoding.TextMarshaler.
func (d Duration) MarshalText() ([]byte, error) { return []byte(time.Duration(d).String()), nil }

// JSONSchema implements [jsonschema.Schemer].
func (Duration) JSONSchema() *jsonschema.Schema { return jsonschema.String("Duration such as 1m30s") }

// Ability is something from a [Registry]. In JSON it is its name, or an
// object with the name as only key and the configuration as its value.
type Ability struct {
	Name   string
	Config jsontext.Value
}

// UnmarshalJSON implements json.Unmarshaler.
func (a *Ability) UnmarshalJSON(data []byte) error {
	if jsontext.Value(data).Kind() == '"' {
		return jsonx.Unmarshal(data, &a.Name)
	}
	var m map[string]jsontext.Value
	if err := jsonx.Unmarshal(data, &m); err != nil {
		return err
	}
	if len(m) != 1 {
		return errors.New(`an ability is a name or an object with one key, such as {"web_search": {"max_uses": 5}}`)
	}
	for a.Name, a.Config = range m {
	}
	return nil
}

// MarshalJSON implements json.Marshaler.
func (a Ability) MarshalJSON() ([]byte, error) {
	if len(a.Config) == 0 {
		return jsonx.Marshal(a.Name)
	}
	return jsonx.Marshal(map[string]jsontext.Value{a.Name: a.Config})
}

// Parse reads a spec from JSON. Unknown fields are errors, except "$schema".
// Package github.com/ventrion/dachs/yaml reads YAML.
func Parse(data []byte) (*Spec, error) {
	var s struct {
		Schema string `json:"$schema,omitzero"`
		Spec   `json:",inline"`
	}
	if err := jsonx.Unmarshal(data, &s, jsonx.Strict); err != nil {
		return nil, fmt.Errorf("spec: %w", err)
	}
	return &s.Spec, nil
}

type dataKey struct{ value any }

// Data provides the value for the templates of a spec.
func Data(value any) agent.Option { return agent.Deps(dataKey{value}) }

// Render returns a function that executes a template with the value passed to
// [Data]. A field that does not exist is an error.
func Render(text string) (func(ctx context.Context) (string, error), error) {
	if !strings.Contains(text, "{{") {
		return func(context.Context) (string, error) { return text, nil }, nil
	}
	t, err := template.New("spec").Option("missingkey=error").Parse(text)
	if err != nil {
		return nil, fmt.Errorf("spec: %w", err)
	}
	return func(ctx context.Context) (string, error) {
		d, _ := deps.Lookup[dataKey](ctx)
		var b bytes.Buffer
		if err := t.Execute(&b, d.value); err != nil {
			return "", fmt.Errorf("spec: %w (values for templates come from spec.Data)", err)
		}
		return b.String(), nil
	}, nil
}

// checkFields makes sure that a template uses only known fields.
func checkFields(text string, known *jsonschema.Schema) error {
	t, err := template.New("spec").Parse(text)
	if err != nil {
		return err
	}
	var visit func(n parse.Node, top bool) error
	list := func(l *parse.ListNode, top bool) error {
		if l == nil {
			return nil
		}
		for _, n := range l.Nodes {
			if err := visit(n, top); err != nil {
				return err
			}
		}
		return nil
	}
	pipe := func(p *parse.PipeNode, top bool) error {
		if p == nil {
			return nil
		}
		for _, c := range p.Cmds {
			for _, a := range c.Args {
				if err := visit(a, top); err != nil {
					return err
				}
			}
		}
		return nil
	}
	visit = func(n parse.Node, top bool) error {
		switch n := n.(type) {
		case *parse.ActionNode:
			return pipe(n.Pipe, top)
		case *parse.PipeNode:
			return pipe(n, top)
		case *parse.IfNode:
			return errors.Join(pipe(n.Pipe, top), list(n.List, top), list(n.ElseList, top))
		case *parse.RangeNode: // the dot is something else inside
			return errors.Join(pipe(n.Pipe, top), list(n.List, false), list(n.ElseList, top))
		case *parse.WithNode:
			return errors.Join(pipe(n.Pipe, top), list(n.List, false), list(n.ElseList, top))
		case *parse.FieldNode:
			if top && !slices.ContainsFunc(known.Properties, func(p jsonschema.Property) bool { return p.Name == n.Ident[0] }) {
				return fmt.Errorf("the template uses %s, which is not part of the data", n)
			}
		}
		return nil
	}
	return list(t.Root, true)
}

// Registry knows the abilities that specs can use.
type Registry struct {
	// Open returns a model that a spec asks for. By default llm.Open is used,
	// which cannot change the address or the key; the registry of package
	// spec/full can.
	Open func(ctx context.Context, m Model) (llm.Model, error)

	abilities map[string]ability
}

type ability struct {
	description string
	config      func() (*jsonschema.Schema, error)
	apply       func(ctx context.Context, config jsontext.Value) (agent.Option, error)
}

// Add adds an ability. The configuration is decoded into a C and checked
// against its JSON Schema; without one, use the type struct{}. It replaces an
// ability with the same name.
func (r *Registry) Add[C any](name, description string, make func(ctx context.Context, config C) (agent.Option, error)) {
	if r.abilities == nil {
		r.abilities = map[string]ability{}
	}
	r.abilities[name] = ability{
		description: description,
		config:      func() (*jsonschema.Schema, error) { return jsonschema.For[C]() },
		apply: func(ctx context.Context, raw jsontext.Value) (agent.Option, error) {
			var c C
			if len(raw) == 0 {
				raw = jsontext.Value("{}")
			}
			s, err := jsonschema.For[C]()
			if err != nil {
				return nil, err
			}
			if raw, err = s.ValidateJSON(raw); err != nil {
				return nil, err
			}
			if err := jsonx.Unmarshal(raw, &c, jsonx.Strict); err != nil {
				return nil, err
			}
			return make(ctx, c)
		},
	}
}

// Remove takes abilities away.
func (r *Registry) Remove(names ...string) {
	for _, n := range names {
		delete(r.abilities, n)
	}
}

// Names returns the names of all abilities.
func (r *Registry) Names() []string {
	names := make([]string, 0, len(r.abilities))
	for n := range r.abilities {
		names = append(names, n)
	}
	slices.Sort(names)
	return names
}

// Model opens a model that a spec asks for, also for the use of abilities.
func (r *Registry) Model(ctx context.Context, m Model) (llm.Model, error) {
	opened, err := registry.First(strings.Split(m.Name, ","), func(name string) (llm.Model, error) {
		m.Name = strings.TrimSpace(name)
		return r.open(ctx, m)
	})
	if err != nil || m.Instructions == "" {
		return opened, err
	}
	return llm.WithInstructions(opened, m.Instructions), nil
}

func (r *Registry) open(ctx context.Context, m Model) (llm.Model, error) {
	if r.Open != nil {
		return r.Open(ctx, m)
	}
	if m.BaseURL != "" || m.Key != nil || len(m.Headers) > 0 {
		return nil, fmt.Errorf("model %s: only the name of a model can be set without Registry.Open", m.Name)
	}
	return llm.Open(m.Name)
}

var ends = map[string]agent.EndStrategy{"": agent.EndGracefully, "graceful": agent.EndGracefully, "early": agent.EndEarly, "exhaustive": agent.EndExhaustively}

// Options returns the options for an agent, in the order: what the spec says
// about the agent itself, then its abilities. Options given to agent.New after
// them take precedence. The context is only for creating the abilities.
func (r *Registry) Options(ctx context.Context, s *Spec) ([]agent.Option, error) {
	var opts []agent.Option
	fail := func(what string, err error) ([]agent.Option, error) {
		return nil, fmt.Errorf("spec: %s: %w", what, err)
	}
	if s.Model != nil {
		m, err := r.Model(ctx, *s.Model)
		if err != nil {
			return fail("model", err)
		}
		if len(s.Fallback) > 0 {
			models := []llm.Model{m}
			for _, f := range s.Fallback {
				m, err := r.Model(ctx, f)
				if err != nil {
					return fail("fallback", err)
				}
				models = append(models, m)
			}
			m = llm.NewFallback(models...)
		}
		opts = append(opts, agent.Model(m))
	} else if len(s.Fallback) > 0 {
		return fail("fallback", errors.New("there is no model to fall back from"))
	}
	if s.Name != "" {
		opts = append(opts, agent.Name(s.Name))
	}
	if s.Description != "" {
		opts = append(opts, agent.Description(s.Description))
	}
	for _, text := range s.Instructions {
		if s.Data != nil {
			if err := checkFields(text, s.Data); err != nil {
				return fail("instructions", err)
			}
		}
		render, err := Render(text)
		if err != nil {
			return fail("instructions", err)
		}
		if strings.Contains(text, "{{") {
			opts = append(opts, agent.InstructionsFunc(render))
		} else {
			opts = append(opts, agent.Instructions(text))
		}
	}
	settings := s.Settings
	if s.RequestTimeout > 0 {
		settings.Timeout = time.Duration(s.RequestTimeout)
	}
	opts = append(opts, agent.Settings(settings))
	if s.Output != nil {
		opts = append(opts, agent.Output(agent.VariantSchema(s.Output.Title, s.Output.Description, s.Output)))
	}
	if s.ToolRetries != nil {
		opts = append(opts, agent.ToolRetries(*s.ToolRetries))
	}
	if s.OutputRetries != nil {
		opts = append(opts, agent.OutputRetries(*s.OutputRetries))
	}
	end, ok := ends[s.End]
	if !ok {
		return fail("end", fmt.Errorf("%q is not one of graceful, early and exhaustive", s.End))
	}
	opts = append(opts, agent.End(end))
	if s.Timeout > 0 {
		opts = append(opts, agent.Timeout(time.Duration(s.Timeout)))
	}
	if s.ToolTimeout > 0 {
		opts = append(opts, agent.ToolTimeout(time.Duration(s.ToolTimeout)))
	}
	if l := s.Limits; l != nil {
		opts = append(opts, agent.Limit(agent.Limits{Requests: l.Requests, ToolCalls: l.ToolCalls, InputTokens: l.InputTokens, OutputTokens: l.OutputTokens, TotalTokens: l.TotalTokens, Cost: l.Cost}))
	}
	for k, v := range s.Meta {
		opts = append(opts, agent.Meta(k, v))
	}
	for _, u := range s.Use {
		a, ok := r.abilities[u.Name]
		if !ok {
			return fail("use", fmt.Errorf("there is no ability %q; there are: %s", u.Name, strings.Join(r.Names(), ", ")))
		}
		o, err := a.apply(ctx, u.Config)
		if err != nil {
			return fail(u.Name, err)
		}
		opts = append(opts, o)
	}
	return opts, nil
}

// Schema returns a JSON Schema for specs, which lets editors complete and
// check them. It includes the abilities of the registry.
func (r *Registry) Schema() (*jsonschema.Schema, error) {
	s, err := jsonschema.For[Spec]()
	if err != nil {
		return nil, err
	}
	var forms []*jsonschema.Schema
	for _, name := range r.Names() {
		a := r.abilities[name]
		config, err := a.config()
		if err != nil {
			return nil, fmt.Errorf("spec: ability %s: %w", name, err)
		}
		plain := jsonschema.Enum(name)
		plain.Description = a.description
		full := jsonschema.Object(jsonschema.Prop(name, config))
		full.Description = a.description
		forms = append(forms, plain, full)
	}
	for i, p := range s.Properties {
		if p.Name == "use" && len(forms) > 0 {
			s.Properties[i].Schema.Items = &jsonschema.Schema{AnyOf: forms}
		}
	}
	s.Properties = append(s.Properties, jsonschema.Prop("$schema", jsonschema.String("Address of this schema")))
	return s, nil
}

// JSONSchema implements [jsonschema.Schemer].
func (Ability) JSONSchema() *jsonschema.Schema {
	return &jsonschema.Schema{Description: "Name of an ability, or an object with the name as key and its configuration"}
}

// New returns a registry with abilities that need nothing but the model.
func New() *Registry {
	r := &Registry{}
	r.Add("thinking", "Lets the model think before it answers.", func(_ context.Context, c struct {
		Effort llm.Effort `json:"effort,omitzero" description:"How much to think"`
	}) (agent.Option, error) {
		if c.Effort == "" {
			c.Effort = llm.EffortMedium
		}
		return agent.Thinking(c.Effort), nil
	})
	r.Add("caching", "Caches the prompt at the provider.", func(_ context.Context, c struct {
		Policy llm.Cache `json:"policy,omitzero" description:"How long to keep it"`
	}) (agent.Option, error) {
		if c.Policy == "" {
			c.Policy = llm.CacheShort
		}
		return agent.Caching(c.Policy), nil
	})
	r.Add("retry", "Repeats requests that failed for a passing reason.", func(_ context.Context, c struct {
		Attempts int `json:"attempts,omitzero" description:"Requests altogether" minimum:"1"`
	}) (agent.Option, error) {
		return retry(c.Attempts), nil
	})
	r.Add("tool_search", "Hides tools marked as deferred until the model searches for them.", func(_ context.Context, c struct {
		Max   int  `json:"max,omitzero" description:"Tools found by one search"`
		Local bool `json:"local,omitzero" description:"Do not use the provider's own search"`
	}) (agent.Option, error) {
		return agent.ToolSearch(agent.SearchConfig{Max: c.Max, Local: c.Local}), nil
	})
	r.Add("return_schemas", "Shows the model what tools return.", func(context.Context, struct{}) (agent.Option, error) {
		return agent.MapTools(func(s tool.Set) tool.Set { return tool.Apply(s, tool.ShowReturns()) }), nil
	})
	r.Add("report_tool_errors", "Tells the model about errors of tools instead of ending the run.", func(context.Context, struct{}) (agent.Option, error) {
		return agent.ReportToolErrors(), nil
	})
	r.Add("native_web_search", "Lets the provider search the web.", nativeTool[native.WebSearch])
	r.Add("native_web_fetch", "Lets the provider read web pages.", nativeTool[native.WebFetch])
	r.Add("native_x_search", "Lets the provider search posts on X.", nativeTool[native.XSearch])
	r.Add("native_code_execution", "Lets the provider run code.", nativeTool[native.CodeExecution])
	r.Add("native_image_generation", "Lets the provider generate images.", nativeTool[native.ImageGeneration])
	r.Add("native_file_search", "Lets the provider search uploaded files.", nativeTool[native.FileSearch])
	r.Add("native_mcp", "Lets the provider use an MCP server.", nativeTool[native.MCP])
	return r
}

func nativeTool[T any, P interface {
	*T
	llm.NativeTool
}](_ context.Context, c T) (agent.Option, error) {
	return agent.Native(P(&c)), nil
}

func retry(attempts int) agent.Option {
	return func(s *agent.Setup) error {
		s.Last(func(s *agent.Setup) error {
			if m := s.Model(); m != nil {
				return s.Apply(agent.Model(llm.WithRetry(m, llm.RetryPolicy{Attempts: attempts})))
			}
			return nil
		})
		return nil
	}
}
