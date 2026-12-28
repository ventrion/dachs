package decision

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// Names and texts of package agent that say nothing to a model.
const (
	outputName   = "final_result"
	stockPurpose = "The final answer. Calling this ends the conversation."
	wrapper      = "result" // the property around an output that is no object
)

// route is a tool, or an output, that can be chosen.
type route struct {
	tool  llm.ToolSpec
	label string // what the model knows it by
	form  form
	err   error // why it cannot be filled in
}

// form is a schema as questions.
type form struct {
	questions []Named
	schema    *jsonschema.Schema
	root      filler
}

// filler makes a value from the answers. ok is false if it is to be left out.
type filler func(*reader) (value any, ok bool)

// reader reads the answers to a form.
type reader struct {
	answers []Answer
	options Options
	fields  map[string]map[string]float64
	doubt   *HandOff // the first answer that is not likely enough
}

func (r *reader) sure(field string, p float64) {
	if r.doubt == nil && p < r.options.Answer {
		r.doubt = &HandOff{Field: field, Probability: p, Threshold: r.options.Answer}
	}
}

func (r *reader) yes(field string, question int) bool {
	p := r.answers[question].Yes
	r.fields[field] = map[string]float64{"true": p, "false": 1 - p}
	if p >= r.options.Yes {
		r.sure(field, p)
		return true
	}
	r.sure(field, 1-p)
	return false
}

// fill returns the arguments for a call, and the probabilities by field.
func (f *form) fill(answers []Answer, o Options) (args any, fields map[string]map[string]float64, doubt *HandOff) {
	r := &reader{answers: answers, options: o, fields: map[string]map[string]float64{}}
	args, _ = f.root(r)
	if r.doubt == nil && f.schema != nil {
		// Each answer is valid, but the schema can also have rules for all of
		// them together, such as the number of items.
		data, err := jsonx.Marshal(args)
		if err == nil {
			_, err = f.schema.ValidateJSON(data)
		}
		if err != nil {
			r.doubt = &HandOff{Err: err}
		}
	}
	return args, r.fields, r.doubt
}

// routes makes a route of each tool.
func (m *Model) routes(tools []llm.ToolSpec, instructions string) []*route {
	// The outputs come first, and are the ones to give way if two have the same
	// label.
	tools = slices.Clone(tools)
	slices.SortStableFunc(tools, func(a, b llm.ToolSpec) int {
		if a.Output == b.Output {
			return 0
		} else if a.Output {
			return -1
		}
		return 1
	})
	taken := map[string]bool{}
	for _, t := range tools {
		taken[t.Name] = taken[t.Name] || !t.Output
	}
	routes := make([]*route, len(tools))
	for i, t := range tools {
		r := &route{tool: t, label: t.Name}
		if t.Output {
			switch rest, ok := strings.CutPrefix(t.Name, outputName); {
			case ok && rest == "":
				r.label = "output"
				if t.Parameters != nil && t.Parameters.Title != "" {
					r.label = t.Parameters.Title
				}
			case ok && len(rest) > 1 && rest[0] == '_':
				r.label = rest[1:]
			}
			for taken[r.label] {
				r.label += " (output)"
			}
			taken[r.label] = true
		}
		// What a question is about only holds if this is what is chosen.
		aim := Note{"premise", "If the user's request calls for " + r.label + "."}
		purpose := r.described()
		if purpose != "" {
			aim.Text = strings.TrimSuffix(aim.Text, ".") + ": " + purpose
		}
		if len(tools) == 1 && t.Output {
			aim = Note{"goal", purpose}
		}
		r.form, r.err = m.compile(t, instructions, aim)
		routes[i] = r
	}
	return routes
}

// asks reports whether there is anything to fill in.
func (r *route) asks() bool { return r.err != nil || len(r.form.questions) > 0 }

// described returns what the user has written about a tool.
func (r *route) described() string {
	if r.tool.Output && r.tool.Description == stockPurpose {
		return ""
	}
	return r.tool.Description
}

// purpose is described, or else what is said about the only value of an output.
func (r *route) purpose() string {
	if s := r.described(); s != "" || !r.tool.Output || !wrapped(r.tool.Parameters) {
		return s
	}
	return r.tool.Parameters.Properties[0].Schema.Description
}

// wrapped reports whether a schema is an object that was put around another
// type of output.
func wrapped(s *jsonschema.Schema) bool {
	return s != nil && len(s.Properties) == 1 && s.Properties[0].Name == wrapper
}

// compiler turns a schema into questions.
type compiler struct {
	limits       Limits
	instructions string
	aim          Note
	wrapped      bool

	questions []Named
	names     map[string]bool
}

func (m *Model) compile(t llm.ToolSpec, instructions string, aim Note) (form, error) {
	c := &compiler{limits: m.Limits, instructions: instructions, aim: aim, wrapped: t.Output && wrapped(t.Parameters), names: map[string]bool{}}
	if t.Parameters == nil {
		t.Parameters = jsonschema.Object()
	}
	s, _ := jsonschema.Inline(t.Parameters)
	s, _, _ = resolve(s)
	var root filler
	var err error
	if len(s.Properties) == 0 && (t.Output || s.PropertyNames != nil) {
		root, err = c.field("", s, false, nil)
	} else {
		root, err = c.object("", s, nil)
	}
	if err != nil {
		return form{}, err
	}
	if n := c.limits.Questions; n > 0 && len(c.questions) > n {
		return form{}, fmt.Errorf("it takes %d questions, but the model answers at most %d at once", len(c.questions), n)
	}
	return form{questions: c.questions, schema: t.Parameters, root: root}, nil
}

// add takes a question and returns its number.
func (c *compiler) add(name string, q Question) int {
	for c.names[name] {
		name += "_"
	}
	c.names[name] = true
	c.questions = append(c.questions, Named{name, q})
	return len(c.questions) - 1
}

// ask returns the text and the context for a question about a field.
func (c *compiler) ask(path, description string, about []string, more ...Note) (string, []Note) {
	var notes []Note
	note := func(name, text string) {
		if text != "" {
			notes = append(notes, Note{name, text})
		}
	}
	if c.wrapped {
		// The instructions are the question if there is nothing else to ask.
		path = strings.TrimPrefix(strings.TrimPrefix(path, wrapper), ".")
	}
	if description == "" && path == "" {
		description = c.instructions
	} else {
		note("background", c.instructions)
	}
	note(c.aim.Name, c.aim.Text)
	note("context", strings.Join(about, "\n"))
	note("field", path)
	return description, append(notes, more...)
}

// object returns a filler for the properties of an object.
func (c *compiler) object(path string, s *jsonschema.Schema, about []string) (filler, error) {
	type member struct {
		name string
		fill filler
	}
	var members []member
	for _, p := range s.Properties {
		name := join(path, p.Name)
		optional := !slices.Contains(s.Required, p.Name)
		before := len(c.questions)
		fill, err := c.field(name, p.Schema, optional, about)
		if err != nil {
			// It can be left out, together with what was already asked for it.
			for _, q := range c.questions[before:] {
				delete(c.names, q.Name)
			}
			c.questions = c.questions[:before]
			if optional || p.Schema.Default != nil {
				continue
			}
			return nil, err
		}
		members = append(members, member{p.Name, fill})
	}
	return func(r *reader) (any, bool) {
		object := map[string]any{}
		for _, m := range members {
			if v, ok := m.fill(r); ok {
				object[m.name] = v
			}
		}
		return object, true
	}, nil
}

func join(path, name string) string {
	if path == "" {
		return name
	}
	return path + "." + name
}

// fail returns the reason why a field cannot be asked for.
func fail(path, format string, args ...any) error {
	err := fmt.Errorf(format, args...)
	if path == "" {
		return err
	}
	return fmt.Errorf("%s: %w", path, err)
}

// noneOfThese describes the option for null.
const noneOfThese = "None of these."

const nothingToAsk = "there is nothing to ask; give the agent instructions, or the output a description"

// field returns a filler for a value, or an error if it cannot be asked for.
func (c *compiler) field(path string, s *jsonschema.Schema, optional bool, about []string) (filler, error) {
	s, nullable, null := resolve(s)
	if s.Const != nil {
		if nullable {
			s = &jsonschema.Schema{Description: s.Description, Default: s.Default, Enum: []any{s.Const}}
		} else {
			value := s.Const
			return func(*reader) (any, bool) { return value, true }, nil
		}
	}
	options, err := choices(s)
	if err != nil {
		return nil, fail(path, "%w", err)
	}
	if len(options) > 0 {
		return c.options(path, s, options, optional, nullable, null, about)
	}
	if nullable {
		return nil, fail(path, "only a choice can be null")
	}
	text, notes := c.ask(path, s.Description, about)
	switch {
	case s.Is("boolean"):
		if text == "" && len(notes) == 0 {
			return nil, fail(path, nothingToAsk)
		}
		q := c.add(path, YesNo{Text: text, Context: notes})
		return func(r *reader) (any, bool) { return r.yes(path, q), true }, nil

	case s.Is("number") && s.Minimum != nil && *s.Minimum == 0 && s.Maximum != nil && *s.Maximum > 0 &&
		s.MultipleOf == nil && s.ExclusiveMinimum == nil && s.ExclusiveMaximum == nil:
		if text == "" && len(notes) == 0 {
			return nil, fail(path, nothingToAsk)
		}
		q, unit := c.add(path, YesNo{Text: text, Context: notes}), *s.Maximum
		return func(r *reader) (any, bool) {
			p := r.answers[q].Yes
			r.fields[path] = map[string]float64{"true": p, "false": 1 - p}
			return p * unit, true
		}, nil

	case s.Is("array") && s.Items != nil:
		items, _, _ := resolve(s.Items)
		options, err := choices(items)
		if err != nil {
			return nil, fail(path, "%w", err)
		}
		if len(options) == 0 || isBool(options[0].value) {
			return nil, fail(path, "a list can only be asked for if its items are an enum")
		}
		asked := c.each(path, s.Description, options, about)
		return func(r *reader) (any, bool) {
			list := []any{}
			for i, o := range options {
				if r.yes(join(path, o.name), asked+i) {
					list = append(list, o.value)
				}
			}
			return list, true
		}, nil

	case s.Is("object") && len(s.Properties) > 0:
		if s.Description != "" {
			about = append(slices.Clip(about), path+": "+s.Description)
		}
		return c.nested(path, s, optional, about)

	case s.Is("object") && s.PropertyNames != nil && s.AdditionalProperties != nil && s.AdditionalProperties.Is("boolean"):
		names, _, _ := resolve(s.PropertyNames)
		options, err := choices(names)
		if err != nil || len(options) == 0 {
			return nil, fail(path, "an object can only be asked for if its names are an enum")
		}
		asked := c.each(path, s.Description, options, about)
		return func(r *reader) (any, bool) {
			object := map[string]any{}
			for i, o := range options {
				object[o.name] = r.yes(join(path, o.name), asked+i)
			}
			return object, true
		}, nil

	case s.Is("object") && s.AdditionalProperties != nil && s.AdditionalProperties.Bool != nil && !*s.AdditionalProperties.Bool:
		return func(*reader) (any, bool) { return map[string]any{}, true }, nil
	}
	return nil, fail(path, "a decision model cannot make up a value of type %s", cmp.Or(strings.Join(s.Types, " or "), "any"))
}

// nested is an object inside of another. It is left out if nothing is in it.
func (c *compiler) nested(path string, s *jsonschema.Schema, optional bool, about []string) (filler, error) {
	fill, err := c.object(path, s, about)
	if err != nil || !optional {
		return fill, err
	}
	return func(r *reader) (any, bool) {
		v, _ := fill(r)
		return v, len(v.(map[string]any)) > 0
	}, nil
}

// each asks whether each of several options applies, and returns the number of
// the first question.
func (c *compiler) each(path, description string, options []choice, about []string) int {
	first := len(c.questions)
	for _, o := range options {
		option := o.name
		if o.description != "" {
			option += ": " + o.description
		}
		text, notes := c.ask(path, description, about, Note{"option", option})
		c.add(join(path, o.name), YesNo{Text: text, Context: notes})
	}
	return first
}

// options asks for one of several values.
func (c *compiler) options(path string, s *jsonschema.Schema, options []choice, optional, nullable bool, null string, about []string) (filler, error) {
	text, notes := c.ask(path, s.Description, about)
	if isBool(options[0].value) && !nullable && len(options) == 2 {
		yes, no := options[0], options[1]
		if yes.value == false {
			yes, no = no, yes
		}
		if text == "" && len(notes) == 0 && yes.description == "" && no.description == "" {
			return nil, fail(path, nothingToAsk)
		}
		q := c.add(path, YesNo{Text: text, Yes: yes.description, No: no.description, Context: notes})
		return func(r *reader) (any, bool) { return r.yes(path, q), true }, nil
	}
	if lowest, levels := rubric(options); levels != nil && !nullable && (c.limits.Levels == 0 || len(levels) <= c.limits.Levels) {
		q := c.add(path, Score{Text: text, Levels: levels, Context: notes})
		return func(r *reader) (any, bool) {
			a := r.answers[q]
			level := min(int(a.Score+0.5), len(levels)-1)
			p := map[string]float64{}
			for i := range levels {
				p[levelName(lowest+float64(i))] = a.Probabilities[strconv.Itoa(i)]
			}
			r.fields[path] = p
			value := lowest + float64(level)
			r.sure(path, p[levelName(value)])
			return value, true
		}, nil
	}

	q := Choice{Text: text, Context: notes}
	none := ""
	for _, o := range options {
		q.Options = append(q.Options, Option{o.name, o.description})
	}
	if nullable || optional && s.Default == nil {
		none = "none"
		for slices.ContainsFunc(options, func(o choice) bool { return o.name == none }) {
			none += "_"
		}
		q.Options = append(q.Options, Option{none, cmp.Or(null, noneOfThese)})
	}
	if len(q.Options) == 1 {
		return func(*reader) (any, bool) { return options[0].value, true }, nil
	}
	if n := c.limits.Options; n > 0 && len(q.Options) > n {
		return nil, fail(path, "there are %d options, but the model takes at most %d", len(q.Options), n)
	}
	i := c.add(path, q)
	return func(r *reader) (any, bool) {
		a := r.answers[i]
		r.fields[path] = a.Probabilities
		r.sure(path, a.Probabilities[a.Choice])
		if a.Choice == none {
			return nil, nullable && s.Default == nil
		}
		return options[slices.IndexFunc(options, func(o choice) bool { return o.name == a.Choice })].value, true
	}, nil
}

// choice is a value of an enum.
type choice struct {
	value       any
	name        string // that the model knows it by
	description string
}

// levelName is the name of a number among the options and in a certainty.
func levelName(v float64) string { return strconv.FormatFloat(v, 'f', -1, 64) }

func isBool(v any) bool { _, ok := v.(bool); return ok }

// choices returns the values of an enum, or none if s is something else.
func choices(s *jsonschema.Schema) ([]choice, error) {
	var list []choice
	for _, v := range s.Enum {
		list = append(list, choice{value: v})
	}
	if s.Enum == nil {
		for _, o := range slices.Concat(s.OneOf, s.AnyOf) {
			switch {
			case o.Const != nil:
				list = append(list, choice{value: o.Const, description: cmp.Or(o.Description, o.Title)})
			case len(o.Enum) == 1:
				list = append(list, choice{value: o.Enum[0], description: cmp.Or(o.Description, o.Title)})
			default:
				return nil, nil
			}
		}
	}
	texts, bools := map[string]bool{}, 0
	for i := range list {
		// Values can be of any Go type if the schema was not read from JSON.
		var value any
		if err := jsonx.Convert(list[i].value, &value); err != nil {
			return nil, err
		}
		list[i].value = value
		switch v := list[i].value.(type) {
		case string:
			list[i].name, texts[v] = v, true
		case bool:
			bools++
			list[i].name = strconv.FormatBool(v)
		}
	}
	if bools > 0 && bools < len(list) {
		return nil, errors.New("an enum can only be asked for if all values are texts or numbers")
	}
	for i := range list {
		switch v := list[i].value.(type) {
		case string:
			if v == "" {
				return nil, errors.New("an empty text cannot be an option; make the field optional instead")
			}
		case float64:
			list[i].name = levelName(v)
			for texts[list[i].name] {
				list[i].name += " (number)"
			}
		case bool:
		default:
			return nil, errors.New("an enum can only be asked for if all values are texts or numbers")
		}
	}
	return list, nil
}

// rubric returns the levels of a rubric: successive whole numbers that all have
// a description.
func rubric(options []choice) (lowest float64, levels []string) {
	sorted := slices.Clone(options)
	for _, o := range options {
		if v, ok := o.value.(float64); !ok || v != float64(int(v)) || o.description == "" {
			return 0, nil
		}
	}
	slices.SortFunc(sorted, func(a, b choice) int { return cmp.Compare(a.value.(float64), b.value.(float64)) })
	lowest = sorted[0].value.(float64)
	for i, o := range sorted {
		if o.value != lowest+float64(i) {
			return 0, nil
		}
		levels = append(levels, o.description)
	}
	if len(levels) < 2 {
		return 0, nil
	}
	return lowest, levels
}

// resolve takes null out of a schema, and removes what is only wrapped around
// another schema. null is what the schema says about null.
func resolve(s *jsonschema.Schema) (value *jsonschema.Schema, nullable bool, null string) {
	s = new(*s)
	isNull := func(s *jsonschema.Schema) bool {
		return s.Is("null") || len(s.Enum) == 1 && s.Enum[0] == nil
	}
	if len(s.Types) > 1 && slices.Contains(s.Types, "null") {
		nullable = true
		s.Types = slices.DeleteFunc(slices.Clone(s.Types), func(t string) bool { return t == "null" })
	}
	if len(s.Enum) > 1 && slices.Contains(s.Enum, nil) {
		nullable = true
		s.Enum = slices.DeleteFunc(slices.Clone(s.Enum), func(v any) bool { return v == nil })
	}
	for _, list := range []*[]*jsonschema.Schema{&s.AnyOf, &s.OneOf} {
		if i := slices.IndexFunc(*list, isNull); i >= 0 && len(*list) > 1 {
			nullable, null = true, (*list)[i].Description
			*list = slices.Delete(slices.Clone(*list), i, i+1)
		}
	}
	for _, list := range [][]*jsonschema.Schema{s.AnyOf, s.OneOf, s.AllOf} {
		if len(list) != 1 || len(s.AnyOf)+len(s.OneOf)+len(s.AllOf) > 1 || len(s.Properties) > 0 || s.Enum != nil {
			continue
		}
		inner, n, text := resolve(list[0])
		inner.Description = cmp.Or(s.Description, inner.Description)
		inner.Title = cmp.Or(s.Title, inner.Title)
		if s.Default != nil {
			inner.Default = s.Default
		}
		return inner, nullable || n, cmp.Or(null, text)
	}
	return s, nullable, null
}
