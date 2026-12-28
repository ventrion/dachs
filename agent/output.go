package agent

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// DefaultOutputName is the name under which a model delivers an answer of the
// agent's output type, unless [DescribeOutput] changes it.
const DefaultOutputName = "final_result"

const defaultOutputDescription = "The final answer. Calling this ends the conversation."

// OutputKind is one form the final output of an agent can take. By default an
// agent has a single kind that follows from its output type: text for string,
// an image for *llm.File, and structured data for everything else. Give
// several to [Output] to let the model choose, with an interface as the
// agent's output type:
//
//	type Reply interface{ isReply() }
//
//	agent.New[Reply](model, agent.Output(
//		agent.Variant[Answer]("answer", "Answers the question."),
//		agent.Variant[Clarify]("clarify", "Asks the user for missing details."),
//	))
type OutputKind struct {
	name, description string
	schema            *jsonschema.Schema
	wrapped           bool // schema is an object with the value in "result"
	strict            *bool
	typ               reflect.Type // of the value it produces

	decode  func(ctx context.Context, data jsontext.Value) (any, error)
	partial func(data jsontext.Value) (any, error)
	text    func(ctx context.Context, text string) (any, error)
	image   bool
	err     error
}

// Strict turns constrained decoding on or off for this kind of output.
func (k OutputKind) Strict(on bool) OutputKind { k.strict = &on; return k }

// Variant is output of type T. If T has a method Validate() error or
// Validate(context.Context) error, the model has to correct what it rejects.
func Variant[T any](name, description string) OutputKind {
	return structured(name, description, func(_ context.Context, v T) (T, error) { return v, nil })
}

// VariantFunc has the model call fn to finish. The run's output is what fn
// returns, and fn can send the model back to work with llm.Retryf. This suits
// agents whose result is an action, or data the model should not have to copy.
func VariantFunc[In, T any](name, description string, fn func(ctx context.Context, in In) (T, error)) OutputKind {
	return structured(name, description, fn)
}

func structured[In, T any](name, description string, fn func(context.Context, In) (T, error)) OutputKind {
	k := OutputKind{name: name, description: description, typ: reflect.TypeFor[T]()}
	k.schema, k.err = jsonschema.For[In]()
	if k.err != nil {
		k.err = fmt.Errorf("output %s: %w", name, k.err)
		return k
	}
	k.wrap()
	k.decode = func(ctx context.Context, data jsontext.Value) (any, error) {
		var in In
		if err := jsonx.Unmarshal(data, &in); err != nil {
			return nil, llm.Retryf("Invalid %s: %v", name, err)
		}
		if err := tool.ValidateValue(ctx, &in); err != nil {
			return nil, err
		}
		return fn(ctx, in)
	}
	if reflect.TypeFor[In]() == reflect.TypeFor[T]() {
		k.partial = func(data jsontext.Value) (any, error) {
			var in In
			err := jsonx.Unmarshal(data, &in)
			return in, err
		}
	}
	return k
}

func (k *OutputKind) wrap() {
	if !k.schema.Is("object") {
		k.wrapped = true
		k.schema = jsonschema.Object(jsonschema.Prop("result", k.schema))
	}
}

// VariantSchema is output with a schema that is only known at run time. Its
// values are of type map[string]any, or whatever the schema describes if that
// is not an object.
func VariantSchema(name, description string, schema *jsonschema.Schema) OutputKind {
	k := OutputKind{name: name, description: description, schema: schema, typ: reflect.TypeFor[any]()}
	if schema.Is("object") {
		k.typ = reflect.TypeFor[map[string]any]()
	}
	k.wrap()
	k.partial = func(data jsontext.Value) (any, error) {
		var v any
		err := jsonx.Unmarshal(data, &v)
		return v, err
	}
	k.decode = func(_ context.Context, data jsontext.Value) (any, error) { return k.partial(data) }
	return k
}

// Choice is output that is one of the given values, for classification with
// labels known at run time.
func Choice[T any](name, description string, values ...T) OutputKind {
	k := OutputKind{name: name, description: description, typ: reflect.TypeFor[T]()}
	labels := make([]any, len(values))
	for i, v := range values {
		if s, ok := any(v).(fmt.Stringer); ok {
			labels[i] = s.String()
		} else if err := jsonx.Convert(v, &labels[i]); err != nil {
			k.err = fmt.Errorf("output %s: %w", name, err)
			return k
		}
	}
	k.schema = &jsonschema.Schema{Enum: labels}
	k.wrap()
	k.decode = func(_ context.Context, data jsontext.Value) (any, error) {
		var label any
		if err := jsonx.Unmarshal(data, &label); err != nil {
			return nil, llm.Retryf("Invalid %s: %v", name, err)
		}
		if i := slices.IndexFunc(labels, func(l any) bool { return reflect.DeepEqual(l, label) }); i >= 0 {
			return values[i], nil
		}
		return nil, llm.Retryf("%s must be one of %v", name, labels)
	}
	return k
}

// Text accepts plain text as output, of type string.
func Text() OutputKind {
	return TextFunc(func(_ context.Context, text string) (string, error) { return text, nil })
}

// TextFunc passes the model's text to fn, whose result is the output. Return
// llm.Retryf to have the text corrected.
func TextFunc[T any](fn func(ctx context.Context, text string) (T, error)) OutputKind {
	return OutputKind{
		typ:  reflect.TypeFor[T](),
		text: func(ctx context.Context, text string) (any, error) { return fn(ctx, text) },
	}
}

// Image accepts an image as output, of type *llm.File.
func Image() OutputKind { return OutputKind{image: true, typ: reflect.TypeFor[*llm.File]()} }

type outputConfig struct {
	typ         reflect.Type // the agent's output type
	kinds       []OutputKind
	explicit    bool
	name        string
	description string
	strict      *bool
	mode        llm.OutputMode
	allowEmpty  bool
	template    string
	validators  []func(ctx context.Context, v any) error
}

// Output sets the kinds of output the model can choose from.
func Output(kinds ...OutputKind) Option {
	return func(s *Setup) error {
		if len(kinds) == 0 {
			return errors.New("agent.Output: no kinds of output")
		}
		s.out.kinds, s.out.explicit = kinds, true
		return nil
	}
}

// DescribeOutput names and describes the output for the model, when it is
// derived from the agent's output type. An empty name keeps the default.
func DescribeOutput(name, description string) Option {
	return func(s *Setup) error { s.out.name, s.out.description = name, description; return nil }
}

// OutputMode sets how structured output is obtained. By default the best way
// the model supports is used.
func OutputMode(m llm.OutputMode) Option {
	return func(s *Setup) error { s.out.mode = m; return nil }
}

// OutputTemplate replaces the instruction used with llm.OutputPrompted. The
// text {schema} in it stands for the JSON schema.
func OutputTemplate(text string) Option {
	return func(s *Setup) error { s.out.template = text; return nil }
}

// AllowEmpty accepts a response without any output, which then is the zero
// value of the output type. It suits agents that act through tools and may
// have nothing to say.
func AllowEmpty() Option { return func(s *Setup) error { s.out.allowEmpty = true; return nil } }

// CheckOutput adds a check of the final output. T is the agent's output type or
// one of its variants; output of other types is not checked. Return llm.Retryf
// to have the model correct the output; other errors end the run.
func CheckOutput[T any](check func(ctx context.Context, out T) error) Option {
	return func(s *Setup) error {
		s.out.validators = append(s.out.validators, func(ctx context.Context, v any) error {
			if t, ok := v.(T); ok {
				return check(ctx, t)
			}
			return nil
		})
		return nil
	}
}

// outputType returns the option that sets the agent's output type.
func outputType[O any]() Option {
	return func(s *Setup) error {
		s.out.typ = reflect.TypeFor[O]()
		s.out.kinds, s.out.explicit = nil, false
		s.Last(func(s *Setup) error {
			if s.out.typ == reflect.TypeFor[O]() {
				return resolveOutput[O](s)
			}
			return nil
		})
		return nil
	}
}

func resolveOutput[O any](s *Setup) error {
	o := &s.out
	structuredMode := o.mode != llm.OutputAuto
	if !o.explicit {
		switch o.typ {
		case reflect.TypeFor[string]():
			o.kinds = []OutputKind{Text()}
			if structuredMode {
				o.kinds = []OutputKind{Variant[string]("", "")}
			}
		case reflect.TypeFor[any]():
			o.kinds = []OutputKind{Text()}
		case reflect.TypeFor[*llm.File]():
			o.kinds = []OutputKind{Image()}
		default:
			if o.typ.Kind() == reflect.Interface {
				return fmt.Errorf("agent: output type %s is an interface; list its variants with agent.Output", o.typ)
			}
			o.kinds = []OutputKind{Variant[O]("", "")}
		}
	}
	o.kinds = slices.Clone(o.kinds)
	seen := map[string]bool{}
	var text, image bool
	for i := range o.kinds {
		k := &o.kinds[i]
		if k.err != nil {
			return fmt.Errorf("agent: %w", k.err)
		}
		if !k.typ.AssignableTo(o.typ) && k.typ != reflect.TypeFor[any]() {
			return fmt.Errorf("agent: output of type %s cannot be used as %s", k.typ, o.typ)
		}
		if k.text != nil && text || k.image && image {
			return errors.New("agent: only one kind of text output and one kind of image output are possible")
		}
		text, image = text || k.text != nil, image || k.image
		if k.schema == nil {
			continue
		}
		if !o.explicit {
			k.name, k.description = o.name, o.description
		}
		if k.name == "" {
			k.name = DefaultOutputName
		}
		if k.description == "" {
			k.description = k.schema.Description
		}
		if k.description == "" {
			k.description = defaultOutputDescription
		}
		if k.strict == nil {
			k.strict = o.strict
		}
		if seen[k.name] {
			return fmt.Errorf("agent: two kinds of output are named %s", k.name)
		}
		seen[k.name] = true
	}
	return nil
}

func (o *outputConfig) structured() []OutputKind {
	return slices.DeleteFunc(slices.Clone(o.kinds), func(k OutputKind) bool { return k.schema == nil })
}

func (o *outputConfig) textKind() *OutputKind {
	return o.find(func(k *OutputKind) bool { return k.text != nil })
}
func (o *outputConfig) imageKind() *OutputKind {
	return o.find(func(k *OutputKind) bool { return k.image })
}
func (o *outputConfig) named(name string) *OutputKind {
	return o.find(func(k *OutputKind) bool { return k.schema != nil && k.name == name })
}

func (o *outputConfig) find(ok func(*OutputKind) bool) *OutputKind {
	for i := range o.kinds {
		if ok(&o.kinds[i]) {
			return &o.kinds[i]
		}
	}
	return nil
}

const defaultTemplate = `Give your final answer as JSON that matches this schema:

{schema}

Write only the JSON, without a code fence or any text around it.`

// plan decides how a model is asked for the output.
func (o *outputConfig) plan(p llm.Profile, tools, native bool) (llm.OutputMode, error) {
	if native && p.NativeAlone { // which rules out tools for the output as well
		p.Tools, tools = false, true
	}
	kinds, text := o.structured(), o.textKind() != nil
	if len(kinds) == 0 {
		return llm.OutputAuto, nil
	}
	nativeWorks := p.JSONSchema && !text && (!tools || p.SchemaWithTools)
	switch o.mode {
	case llm.OutputTool:
		if !p.Tools {
			return "", llm.Unsupportedf("structured output through tools")
		}
	case llm.OutputNative:
		switch {
		case !p.JSONSchema:
			return "", llm.Unsupportedf("output constrained by a schema")
		case text:
			return "", errors.New("agent: text output cannot be combined with native structured output")
		case !nativeWorks:
			return "", llm.Unsupportedf("output constrained by a schema together with tools; use llm.OutputTool")
		}
	case llm.OutputPrompted:
		if text {
			return "", errors.New("agent: text output cannot be combined with prompted structured output")
		}
	default:
		switch {
		case p.DefaultOutput == llm.OutputNative && nativeWorks:
			return llm.OutputNative, nil
		case p.DefaultOutput == llm.OutputPrompted && !text:
			return llm.OutputPrompted, nil
		case p.Tools:
			return llm.OutputTool, nil
		case nativeWorks:
			return llm.OutputNative, nil
		case text:
			return "", llm.Unsupportedf("a choice of text and structured output without tools")
		}
		return llm.OutputPrompted, nil
	}
	return o.mode, nil
}

// apply adds to a prompt what the model must know about the output.
func (o *outputConfig) apply(p *llm.Prompt, mode llm.OutputMode) {
	p.WantsImage = o.imageKind() != nil
	kinds := o.structured()
	switch mode {
	case llm.OutputTool:
		for _, k := range kinds {
			p.Tools = append(p.Tools, llm.ToolSpec{Name: k.name, Description: k.description, Parameters: k.schema, Strict: k.strict, Output: true})
		}
		p.NeedsTool = o.textKind() == nil && !p.WantsImage && !o.allowEmpty
	case llm.OutputNative, llm.OutputPrompted:
		spec := &llm.OutputSpec{Mode: mode, Name: kinds[0].name, Description: kinds[0].description, Schema: kinds[0].schema, Strict: kinds[0].strict}
		if len(kinds) > 1 {
			spec.Name, spec.Description, spec.Schema = DefaultOutputName, "", union(kinds)
		}
		if spec.Description == defaultOutputDescription { // only makes sense for a tool
			spec.Description = ""
		}
		p.Output = spec
		if mode == llm.OutputPrompted {
			text := o.template
			if text == "" {
				text = defaultTemplate
			}
			schema, _ := jsonx.Marshal(spec.Schema, jsontext.WithIndent("  "))
			p.Instructions = append(p.Instructions, llm.Instruction{Text: strings.ReplaceAll(text, "{schema}", string(schema))})
		}
	}
}

// union is the schema for a choice between kinds when there are no tools to choose from.
func union(kinds []OutputKind) *jsonschema.Schema {
	var options []*jsonschema.Schema
	for _, k := range kinds {
		s := jsonschema.Object(
			jsonschema.Prop("kind", &jsonschema.Schema{Types: []string{"string"}, Const: k.name}),
			jsonschema.Prop("data", k.schema),
		)
		s.Description = k.description
		options = append(options, s)
	}
	return jsonschema.Object(jsonschema.Prop("result", &jsonschema.Schema{AnyOf: options}))
}

// pick finds the kind of output in JSON text produced in native or prompted mode.
func (o *outputConfig) pick(text string) (*OutputKind, jsontext.Value, error) {
	data := jsontext.Value(extractJSON(text))
	kinds := o.structured()
	if len(kinds) == 1 {
		return o.named(kinds[0].name), data, nil
	}
	var choice struct {
		Result struct {
			Kind string         `json:"kind"`
			Data jsontext.Value `json:"data"`
		} `json:"result"`
	}
	if err := jsonx.Unmarshal(data, &choice); err != nil {
		return nil, nil, llm.Retryf("The answer is not valid JSON: %v", err)
	}
	k := o.named(choice.Result.Kind)
	if k == nil {
		return nil, nil, llm.Retryf("%q is not a possible kind of result.", choice.Result.Kind)
	}
	return k, choice.Result.Data, nil
}

// extractJSON removes what models put around JSON although told not to.
func extractJSON(text string) string {
	text = strings.TrimSpace(text)
	if jsontext.Value(text).IsValid() {
		return text
	}
	if _, rest, ok := strings.Cut(text, "```"); ok {
		rest = strings.TrimPrefix(rest, "json")
		if body, _, _ := strings.Cut(rest, "```"); jsontext.Value(strings.TrimSpace(body)).IsValid() {
			return strings.TrimSpace(body)
		}
	}
	for _, pair := range []string{"{}", "[]"} {
		from, to := strings.IndexByte(text, pair[0]), strings.LastIndexByte(text, pair[1])
		if from >= 0 && to > from && jsontext.Value(text[from:to+1]).IsValid() {
			return text[from : to+1]
		}
	}
	return text
}

// value decodes and validates JSON the model wrote for this kind.
func (k *OutputKind) value(ctx context.Context, raw string) (any, error) {
	if raw == "" {
		raw = "{}"
	}
	data, err := k.schema.ValidateJSON([]byte(raw))
	if err != nil {
		return nil, llm.Retryf("Invalid %s: %v", k.name, err)
	}
	return k.decode(ctx, k.unwrap(data))
}

func (k *OutputKind) unwrap(data jsontext.Value) jsontext.Value {
	if !k.wrapped {
		return data
	}
	var w struct {
		Result jsontext.Value `json:"result"`
	}
	if jsonx.Unmarshal(data, &w) != nil {
		return nil
	}
	return w.Result
}

// peek decodes what has arrived of a value.
func (k *OutputKind) peek(raw string) (any, bool) {
	if k.partial == nil {
		return nil, false
	}
	data := k.unwrap(jsontext.Value(jsonx.Complete(raw)))
	if len(data) == 0 {
		return nil, false
	}
	v, err := k.partial(data)
	return v, err == nil
}

// expected describes the possible forms of output to a model that gave none.
func (o *outputConfig) expected(mode llm.OutputMode) string {
	var ways []string
	kinds := o.structured()
	switch mode {
	case llm.OutputTool:
		var names []string
		for _, k := range kinds {
			names = append(names, k.name)
		}
		ways = append(ways, "call the tool "+strings.Join(names, " or "))
	case llm.OutputNative, llm.OutputPrompted:
		ways = append(ways, "answer with JSON that matches the schema")
	}
	if o.textKind() != nil {
		ways = append(ways, "answer with text")
	}
	if o.imageKind() != nil {
		ways = append(ways, "answer with an image")
	}
	return "Your response had no final answer. To finish, " + strings.Join(ways, " or ") + "."
}
