package evals

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// Registry knows the evaluators that datasets in files can use. The zero value
// has none; [Builtin] returns one with those of this package.
type Registry struct {
	kinds map[string]kind
}

type kind struct {
	t      reflect.Type
	schema func() (*jsonschema.Schema, error)
	decode func(jsontext.Value) (Evaluator, error)
}

// Add adds a type of evaluators. Its exported fields are what can be set in a
// file. It replaces another type with the same name.
//
//	reg.Add[MaxWords]("max_words")
func (r *Registry) Add[E Evaluator](name string) {
	if r.kinds == nil {
		r.kinds = map[string]kind{}
	}
	schema := func() (*jsonschema.Schema, error) { return jsonschema.For[E]() }
	r.kinds[name] = kind{reflect.TypeFor[E](), schema, func(config jsontext.Value) (Evaluator, error) {
		s, err := schema()
		if err != nil {
			return nil, err
		}
		if config, err = s.ValidateJSON(config); err != nil {
			return nil, err
		}
		var e E
		return e, jsonx.Unmarshal(config, &e, jsonx.Strict)
	}}
}

// Builtin returns a registry with the evaluators of this package.
func Builtin() *Registry {
	r := &Registry{}
	r.Add[Equal]("equal")
	r.Add[Contains]("contains")
	r.Add[Matches]("matches")
	r.Add[Conforms]("conforms")
	r.Add[MaxDuration]("max_duration")
	r.Add[MaxMetric]("max_metric")
	r.Add[HasSpan]("has_span")
	r.Add[CalledTools]("called_tools")
	r.Add[Trajectory]("trajectory")
	r.Add[CalledWith]("called_with")
	r.Add[Judge]("judge")
	r.Add[Questions]("questions")
	r.Add[GEval]("g_eval")
	return r
}

func (r *Registry) names() []string { return order(r.kinds) }

// decode reads an evaluator in a file: its name, or an object with the name as
// only key. An object can also have "as" to give it another name in reports.

func (r *Registry) decode(data jsontext.Value) (Evaluator, error) {
	if data.Kind() == '"' {
		var name string
		if err := jsonx.Unmarshal(data, &name); err != nil {
			return nil, err
		}
		return r.make(name, jsontext.Value("{}"))
	}
	var m map[string]jsontext.Value
	if err := jsonx.Unmarshal(data, &m); err != nil {
		return nil, err
	}
	var as string
	if raw, ok := m["as"]; ok {
		if err := jsonx.Unmarshal(raw, &as); err != nil {
			return nil, err
		}
		delete(m, "as")
	}
	if len(m) != 1 {
		return nil, errors.New(`an evaluator is a name or an object with one key, such as {"contains": {"value": "x"}}`)
	}
	for name, config := range m {
		e, err := r.make(name, config)
		if err == nil && as != "" {
			e = Named(as, e)
		}
		return e, err
	}
	panic("unreachable")
}

func (r *Registry) make(name string, config jsontext.Value) (Evaluator, error) {
	k, ok := r.kinds[name]
	if !ok {
		return nil, fmt.Errorf("there is no evaluator %q; there are: %s", name, strings.Join(r.names(), ", "))
	}
	e, err := k.decode(config)
	if err != nil {
		return nil, fmt.Errorf("evaluator %s: %w", name, err)
	}
	return e, nil
}

func (r *Registry) encode(e Evaluator) (any, error) {
	if n, ok := e.(*named); ok {
		inner, err := r.encode(n.Evaluator)
		if err != nil {
			return nil, err
		}
		m, ok := inner.(map[string]any)
		if !ok {
			m = map[string]any{inner.(string): struct{}{}}
		}
		m["as"] = n.name
		return m, nil
	}
	for _, name := range r.names() {
		if r.kinds[name].t != reflect.TypeOf(e) {
			continue
		}
		if j, ok := modelOf(e); ok {
			return nil, fmt.Errorf("evaluator %s: the model %s has to be given by its ID in the field Open to be saved", name, j.Info().ID())
		}
		config, err := jsonx.Marshal(e)
		if err != nil {
			return nil, fmt.Errorf("evaluator %s: %w", name, err)
		}
		if string(config) == "{}" {
			return name, nil
		}
		return map[string]any{name: jsontext.Value(config)}, nil
	}
	return nil, fmt.Errorf("the evaluator %s (%T) is not in the registry", nameOf(e), e)
}

// modelOf returns the model of a judge, which cannot be written to a file.
func modelOf(e Evaluator) (llm.Model, bool) {
	var m llm.Model
	switch e := e.(type) {
	case Judge:
		m = e.Model
	case Questions:
		m = e.Model
	case GEval:
		m = e.Model
	}
	return m, m != nil
}

type file[In, Out any] struct {
	Schema     string              `json:"$schema,omitzero"`
	Name       string              `json:"name,omitzero"`
	Cases      []fileCase[In, Out] `json:"cases"`
	Evaluators []jsontext.Value    `json:"evaluators,omitempty"`
}

type fileCase[In, Out any] struct {
	Name       string           `json:"name,omitzero"`
	Input      In               `json:"input"`
	Want       *Out             `json:"want,omitempty"`
	Meta       map[string]any   `json:"meta,omitempty"`
	Evaluators []jsontext.Value `json:"evaluators,omitempty"`
}

// Parse reads a dataset from JSON:
//
//	{
//	  "name": "capitals",
//	  "cases": [
//	    {"name": "France", "input": "What is the capital of France?", "want": "Paris"}
//	  ],
//	  "evaluators": [{"contains": {"want": true, "fold": true}}, {"max_duration": {"limit": "5s"}}]
//	}
//
// A nil registry means [Builtin]. Package github.com/ventrion/dachs/yaml reads YAML.
func Parse[In, Out any](data []byte, reg *Registry) (*Dataset[In, Out], error) {
	if reg == nil {
		reg = Builtin()
	}
	var f file[In, Out]
	if err := jsonx.Unmarshal(data, &f, jsonx.Strict); err != nil {
		return nil, fmt.Errorf("evals: reading a dataset: %w", err)
	}
	list := func(where string, raw []jsontext.Value) ([]Evaluator, error) {
		var out []Evaluator
		for _, v := range raw {
			e, err := reg.decode(v)
			if err != nil {
				return nil, fmt.Errorf("evals: reading a dataset: %s: %w", where, err)
			}
			out = append(out, e)
		}
		return out, nil
	}
	d := &Dataset[In, Out]{Name: f.Name}
	var err error
	if d.Evaluators, err = list("evaluators", f.Evaluators); err != nil {
		return nil, err
	}
	for i, c := range f.Cases {
		e, err := list(cmp.Or(c.Name, fmt.Sprintf("case %d", i+1)), c.Evaluators)
		if err != nil {
			return nil, err
		}
		d.Cases = append(d.Cases, Case[In, Out]{c.Name, c.Input, c.Want, c.Meta, e})
	}
	return d, nil
}

// Format writes a dataset as JSON for [Parse]. Every evaluator must have a type
// that is in the registry; nil means [Builtin]. Functions and analyzers cannot
// be written.
func (d Dataset[In, Out]) Format(reg *Registry) ([]byte, error) {
	if reg == nil {
		reg = Builtin()
	}
	if len(d.Analyzers) > 0 {
		return nil, errors.New("evals: writing a dataset: analyzers cannot be written")
	}
	list := func(evaluators []Evaluator) ([]jsontext.Value, error) {
		var out []jsontext.Value
		for _, e := range evaluators {
			v, err := reg.encode(e)
			if err != nil {
				return nil, fmt.Errorf("evals: writing a dataset: %w", err)
			}
			raw, err := jsonx.Marshal(v)
			if err != nil {
				return nil, err
			}
			out = append(out, raw)
		}
		return out, nil
	}
	f := file[In, Out]{Name: d.Name, Cases: []fileCase[In, Out]{}}
	var err error
	if f.Evaluators, err = list(d.Evaluators); err != nil {
		return nil, err
	}
	for _, c := range d.Cases {
		e, err := list(c.Evaluators)
		if err != nil {
			return nil, err
		}
		f.Cases = append(f.Cases, fileCase[In, Out]{c.Name, c.Input, c.Want, c.Meta, e})
	}
	return jsonx.Marshal(f, jsontext.WithIndent("  "))
}

// Schema returns a JSON Schema for dataset files, with which editors can
// complete and check them. A nil registry means [Builtin].
func Schema[In, Out any](reg *Registry) (*jsonschema.Schema, error) {
	if reg == nil {
		reg = Builtin()
	}
	s, err := jsonschema.For[file[In, Out]]()
	if err != nil {
		return nil, err
	}
	as := jsonschema.Prop("as", jsonschema.String("Name in reports"))
	var forms []*jsonschema.Schema
	for _, name := range reg.names() {
		config, err := reg.kinds[name].schema()
		if err != nil {
			return nil, fmt.Errorf("evals: evaluator %s: %w", name, err)
		}
		if len(config.Required) == 0 {
			forms = append(forms, jsonschema.Enum(name))
		}
		full := jsonschema.Object(jsonschema.Prop(name, config), as)
		full.Required = []string{name}
		forms = append(forms, full)
	}
	list := &jsonschema.Schema{Types: []string{"array"}, Items: &jsonschema.Schema{AnyOf: forms}}
	property := func(s *jsonschema.Schema, name string) *jsonschema.Schema {
		i := slices.IndexFunc(s.Properties, func(p jsonschema.Property) bool { return p.Name == name })
		return s.Properties[i].Schema
	}
	*property(s, "evaluators") = *list
	*property(property(s, "cases").Items, "evaluators") = *list
	return s, nil
}

// Generate has a model think up a dataset with n cases for a function that is
// described in the instructions. Look through them before you rely on them.
func Generate[In, Out any](ctx context.Context, m llm.Model, reg *Registry, n int, instructions string) (*Dataset[In, Out], error) {
	schema, err := Schema[In, Out](reg)
	if err != nil {
		return nil, err
	}
	schema.Properties = slices.DeleteFunc(schema.Properties, func(p jsonschema.Property) bool { return p.Name == "$schema" })
	a, err := agent.New[any](m, agent.Name("dataset generator"),
		agent.Instructions(fmt.Sprintf("You write test cases for a function that uses a language model. Write %d cases that differ from each other, are realistic and include difficult ones. Add evaluators that tell good outputs from bad ones.", n)),
		agent.Output(agent.VariantSchema("dataset", "The cases and how to judge outputs.", schema)))
	if err != nil {
		return nil, err
	}
	r, err := a.Run(ctx, instructions)
	if err != nil {
		return nil, err
	}
	data, err := jsonx.Marshal(r.Output)
	if err != nil {
		return nil, err
	}
	return Parse[In, Out](data, reg)
}
