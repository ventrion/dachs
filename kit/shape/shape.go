// Package shape lets a model decide on the structure of its result. That is for
// open tasks where nobody knows beforehand what the answer looks like: the
// assessment of an unfamiliar set of data, or a report whose sections depend on
// what is found. If the structure is known, use a Go type as output instead.
//
//	a, err := agent.New[shape.Document](model, shape.Designed(shape.Config{Store: store}))
//	r, err := a.Run(ctx, "Work out how to compare these offers, then compare them.")
//	r.Output.Schema // what the model came up with
//	r.Output.Data   // the result, which conforms to it
//
// The model designs the shape with the tool design_output, as a JSON Schema.
// From then on it has the tool submit_output, whose arguments have that shape
// and are checked like those of any tool. With a store, shapes are kept as
// numbered versions, and the model can use one from an earlier run.
package shape

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

const (
	designName = "design_output"
	chooseName = "choose_output"
	submitName = "submit_output"
	metaShape  = "shape"

	maxSize = 64 << 10
)

// Shape is a structure a model has designed.
type Shape struct {
	Name string `json:"name"`
	// Version counts from 1 for each name. Without a store it is always 1.
	Version int                `json:"version"`
	Schema  *jsonschema.Schema `json:"schema"`
	Time    time.Time          `json:"time,omitzero"`
}

// Document is a result together with its shape.
type Document struct {
	Shape
	Data jsontext.Value `json:"data"`
}

// Decode decodes the result into a value whose type fits the shape.
func (d Document) Decode(v any) error { return jsonx.Unmarshal(d.Data, v) }

// Config configures [Designed].
type Config struct {
	// Store keeps shapes for later runs. Without it, a shape lasts for a
	// conversation.
	Store store.Store
	// Space tells shapes in the store apart, such as those of different
	// customers. A model sees and uses all shapes in its space.
	Space string
	// Start is the shape in the beginning. The model can still design another.
	Start *Shape
	// Check may reject a schema. The model is told why.
	Check func(ctx context.Context, name string, s *jsonschema.Schema) error
	// Guide replaces the instructions.
	Guide string
}

const guide = `You decide on the structure of the final result. Once you know what the task calls for, design it with design_output: a JSON Schema with type object, with a description for each property, and required for everything that must not be missing. Then deliver the result with submit_output. If something in the structure turns out to be wrong, design it anew under the same name.`

const guideStore = ` Shapes from earlier work are listed by choose_output; use one of them if it fits.`

// Designed has the model design the structure of its output and deliver it. The
// output type of the agent has to be [Document], or an interface if there are
// other kinds of output.
//
// The option replaces the way the agent delivers output. To allow for others,
// such as text, add [agent.Output] after it.
func Designed(c Config) agent.Option {
	return func(s *agent.Setup) error {
		if c.Start != nil {
			if err := lint(c.Start.Schema); c.Start.Name == "" || err != nil {
				return fmt.Errorf("shape: the first shape needs a name and a schema: %w", cmp.Or(err, errors.New("it has no name")))
			}
		}
		design := tool.New(designName, "Defines the structure of the final result.", c.design, tool.Exclusive(), tool.OfKind(tool.Thinks))
		tools := []tool.Set{design, tool.Func(c.submit)}
		text := guide
		if c.Store != nil {
			text += guideStore
			tools = append(tools, tool.New(chooseName, "Uses a structure from earlier work for the final result. Without a name, it lists what there is.", c.choose, tool.Exclusive(), tool.OfKind(tool.Reads)))
		}
		return s.Apply(
			agent.Instructions(cmp.Or(c.Guide, text)),
			agent.Tools(tools...),
			agent.Output(agent.TextFunc(func(context.Context, string) (Document, error) {
				return Document{}, llm.Retryf("Deliver the result with %s. If there is no such tool yet, define its structure with %s.", submitName, designName)
			})),
		)
	}
}

type draft struct {
	Name   string         `json:"name" description:"Name of the structure in snake case, such as offer_comparison" pattern:"^[a-z][a-z0-9_]{0,47}$"`
	Schema map[string]any `json:"schema" description:"JSON Schema of type object"`
}

func (c Config) design(ctx context.Context, d draft) (any, error) {
	data, err := jsonx.Marshal(d.Schema)
	if err != nil {
		return nil, err
	}
	schema, err := jsonschema.Parse(data)
	if err != nil {
		return nil, llm.Retryf("This is not a JSON Schema: %v", err)
	}
	if len(data) > maxSize {
		return nil, llm.Retryf("The schema is too large.")
	}
	if err := lint(schema); err != nil {
		return nil, llm.Retryf("The schema cannot be used: %v.", err)
	}
	if c.Check != nil {
		if err := c.Check(ctx, d.Name, schema); err != nil {
			return nil, err
		}
	}
	s := Shape{Name: d.Name, Version: 1, Schema: schema, Time: time.Now()}
	if c.Store != nil {
		if s, err = c.save(ctx, s); err != nil {
			return nil, err
		}
	}
	text := fmt.Sprintf("%s now takes %s, version %d.", submitName, s.Name, s.Version)
	if missing := undescribed(schema); len(missing) > 0 {
		text += " These properties have no description: " + strings.Join(missing, ", ") + "."
	}
	return tool.Result{Value: text, Meta: map[string]any{metaShape: s}}, nil
}

type choice struct {
	Name string `json:"name,omitzero" description:"Name of a structure"`
}

func (c Config) choose(ctx context.Context, in choice) (any, error) {
	all, err := c.Shapes(ctx)
	if err != nil {
		return nil, err
	}
	// Only the latest version of each is of interest.
	latest := map[string]Shape{}
	var list []string
	for _, s := range all {
		if _, ok := latest[s.Name]; !ok {
			list = append(list, "- "+s.Name+": "+cmp.Or(s.Schema.Description, "no description")+" ("+strings.Join(names(s.Schema), ", ")+")")
			latest[s.Name] = s
		}
	}
	if len(list) == 0 {
		return "There are none yet. Design one with " + designName + ".", nil
	}
	if in.Name == "" {
		return strings.Join(list, "\n"), nil
	}
	s, ok := latest[in.Name]
	if !ok {
		return nil, llm.Retryf("There is no %q, only:\n%s", in.Name, strings.Join(list, "\n"))
	}
	return tool.Result{Value: fmt.Sprintf("%s now takes %s, version %d.", submitName, s.Name, s.Version), Meta: map[string]any{metaShape: s}}, nil
}

// submit returns the tool that takes the output, if it has a shape.
func (c Config) submit(ctx context.Context) ([]tool.Tool, error) {
	run := agent.RunFrom(ctx)
	if run == nil {
		return nil, nil
	}
	s := c.current(run.Messages())
	if s == nil {
		return nil, nil
	}
	return []tool.Tool{tool.Raw(submitName, "Delivers the final result, with the structure "+s.Name+".", s.Schema, func(ctx context.Context, args jsontext.Value) (any, error) {
		return "Delivered.", agent.RunFrom(ctx).SubmitOutput(ctx, Document{Shape: *s, Data: args.Clone()})
	}, tool.OfKind(tool.Thinks))}, nil
}

// current returns the shape that was designed or chosen last.
func (c Config) current(h llm.History) *Shape {
	for _, m := range slices.Backward(h) {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range slices.Backward(r.Parts) {
			if t, ok := p.(*llm.ToolResultPart); ok && (t.Tool == designName || t.Tool == chooseName) && t.Meta[metaShape] != nil {
				var s Shape
				if err := jsonx.Convert(t.Meta[metaShape], &s); err == nil && s.Schema != nil {
					return &s
				}
			}
		}
	}
	return c.Start
}

func (c Config) prefix() string { return store.Key("shapes", c.Space) + "/" }

func (c Config) save(ctx context.Context, s Shape) (Shape, error) {
	all, err := c.Shapes(ctx)
	if err != nil {
		return s, err
	}
	for _, old := range all {
		if old.Name != s.Name {
			continue
		}
		if old.Schema.String() == s.Schema.String() {
			return old, nil
		}
		s.Version = old.Version + 1
		break
	}
	for {
		_, err := store.Save(ctx, c.Store, c.prefix()+store.Key(s.Name, fmt.Sprintf("%06d", s.Version)), s, store.New)
		if !errors.Is(err, store.ErrConflict) {
			return s, err
		}
		s.Version++
	}
}

// Shapes returns all shapes in the store, by name and with the latest version
// first.
func (c Config) Shapes(ctx context.Context) ([]Shape, error) {
	if c.Store == nil {
		return nil, nil
	}
	var all []Shape
	for it, err := range c.Store.List(ctx, store.Query{Prefix: c.prefix()}) {
		if err != nil {
			return nil, err
		}
		var s Shape
		if err := jsonx.Unmarshal(it.Value, &s); err != nil {
			return nil, fmt.Errorf("shape: %s: %w", it.Key, err)
		}
		all = append(all, s)
	}
	slices.SortStableFunc(all, func(a, b Shape) int {
		return cmp.Or(strings.Compare(a.Name, b.Name), cmp.Compare(b.Version, a.Version))
	})
	return all, nil
}

// lint says why a schema cannot be used as the parameters of a tool.
func lint(s *jsonschema.Schema) (err error) {
	if s == nil {
		return errors.New("there is none")
	}
	if !s.Is("object") || len(s.Types) != 1 {
		return errors.New("its type has to be object")
	}
	if len(s.Properties) == 0 {
		return errors.New("it has no properties")
	}
	s.Walk(func(sub *jsonschema.Schema) {
		if err != nil {
			return
		}
		if sub.Ref != "" && sub.Ref != "#" {
			name, ok := strings.CutPrefix(sub.Ref, "#/$defs/")
			if !ok || s.Defs[name] == nil {
				err = fmt.Errorf("$ref %q does not refer to one of its $defs", sub.Ref)
				return
			}
		}
		patterns := []string{sub.Pattern}
		for p := range sub.PatternProperties {
			patterns = append(patterns, p)
		}
		for _, p := range patterns {
			if _, e := regexp.Compile(p); e != nil {
				err = fmt.Errorf("the pattern %q is not supported", p)
			}
		}
		for key := range sub.Extra {
			if key != "$schema" && key != "$comment" {
				err = fmt.Errorf("the keyword %q is not supported", key)
			}
		}
	})
	return err
}

func names(s *jsonschema.Schema) (list []string) {
	for _, p := range s.Properties {
		list = append(list, p.Name)
	}
	return list
}

func undescribed(s *jsonschema.Schema) (list []string) {
	for _, p := range s.Properties {
		if p.Schema.Description == "" && p.Schema.Ref == "" {
			list = append(list, p.Name)
		}
	}
	return list
}
