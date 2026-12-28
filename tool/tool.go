// Package tool turns Go functions into tools a language model can call.
//
// A tool is an ordinary function from a context and a struct to a result:
//
//	type RefundArgs struct {
//		Order string `json:"order" description:"The order number, like A-1042"`
//	}
//
//	func (s *Shop) Refund(ctx context.Context, in RefundArgs) (Receipt, error) { ... }
//
//	refund := tool.New("refund", "Refund an order in full.", shop.Refund, tool.NeedsApproval())
//
// The parameters the model sees are derived from the struct (package
// jsonschema), and arguments are checked against them before the function is
// called. Tools get their dependencies the way other Go functions do, from a
// receiver or a closure; [Inject] adds typed dependencies that vary per run.
//
// Tools are plain values. Copy one and change a field to get a variation, or
// use [Filter], [Prefix], [Wrap] and the other functions on a [Set].
package tool

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"regexp"
	"time"

	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// Handler runs a tool. args is a JSON object that matches the tool's
// parameters. See [Render] for how the result is shown to the model.
type Handler func(ctx context.Context, args jsontext.Value) (any, error)

// Tool is a function a model can call.
type Tool struct {
	Name        string
	Description string
	Parameters  *jsonschema.Schema
	// Returns describes the result. It is shown to the model only if
	// ShowReturns is set.
	Returns     *jsonschema.Schema
	ShowReturns bool

	// Kind says what calls do. Leave it empty if they may do anything.
	Kind Kind

	Handler Handler

	// Check validates arguments beyond what the schema can express. It runs
	// before approval is requested, so that people only see calls that make sense.
	Check func(ctx context.Context, args jsontext.Value) error
	// Prepare is called before every request. It may change the tool, which is
	// a copy, or return false to hide it from the model.
	Prepare func(ctx context.Context, t *Tool) (bool, error)

	// Approval makes calls wait for a person's consent.
	Approval bool
	// External tools are run by whoever talks to the agent, such as a front end
	// in a browser. The agent pauses and is resumed with their results. For
	// results that must not come from there, use a function that returns
	// [AwaitResult].
	External bool
	// Deferred tools are left out of the prompt until the model searches for them.
	Deferred bool
	// Hidden tools are not offered to the model at all. Only other tools can
	// call them, with agent.Run.Call.
	Hidden bool
	// Exclusive tools run alone: calls made before finish first, calls made
	// after wait.
	Exclusive bool
	// Strict asks for constrained decoding of arguments. Nil leaves it to the provider.
	Strict *bool

	// Retries is how often the model may correct a call before the run fails.
	// Nil means the agent's default.
	Retries *int
	// Timeout limits one call. The model is told when it is exceeded.
	Timeout time.Duration
	// Meta is for the application and capabilities. It is not sent to the model.
	Meta map[string]any

	needs []reflect.Type
	err   error
}

// Option changes a tool while it is constructed.
type Option func(*Tool)

// NeedsApproval makes calls wait for a person's consent.
func NeedsApproval() Option { return func(t *Tool) { t.Approval = true } }

// Deferred leaves the tool out of the prompt until the model searches for it.
func Deferred() Option { return func(t *Tool) { t.Deferred = true } }

// Exclusive keeps the tool from running at the same time as others.
func Exclusive() Option { return func(t *Tool) { t.Exclusive = true } }

// Timeout limits the duration of one call.
func Timeout(d time.Duration) Option { return func(t *Tool) { t.Timeout = d } }

// Retries sets how often the model may correct a call before the run fails.
func Retries(n int) Option { return func(t *Tool) { t.Retries = &n } }

// Strict turns constrained decoding of arguments on or off.
func Strict(on bool) Option { return func(t *Tool) { t.Strict = &on } }

// Meta attaches a value for the application.
func Meta(key string, value any) Option {
	return func(t *Tool) {
		t.Meta = maps.Clone(t.Meta)
		if t.Meta == nil {
			t.Meta = map[string]any{}
		}
		t.Meta[key] = value
	}
}

// ShowReturns tells the model what the tool returns.
func ShowReturns() Option { return func(t *Tool) { t.ShowReturns = true } }

// Schema replaces the parameters derived from the argument type.
func Schema(s *jsonschema.Schema) Option { return func(t *Tool) { t.Parameters = s } }

// PreparedBy sets [Tool.Prepare].
func PreparedBy(fn func(ctx context.Context, t *Tool) (bool, error)) Option {
	return func(t *Tool) { t.Prepare = fn }
}

// CheckedBy adds a check of the decoded arguments that runs before approval is
// requested and before the tool is called. Return llm.Retryf to have the model
// correct them.
func CheckedBy[In any](check func(ctx context.Context, in In) error) Option {
	return func(t *Tool) {
		t.Check = func(ctx context.Context, args jsontext.Value) error {
			in, err := decode[In](ctx, args)
			if err != nil {
				return err
			}
			return check(ctx, in)
		}
	}
}

// New returns a tool that calls fn. In must be a struct, or a map with string
// keys; use struct{} for a tool without parameters. If In has a method
// Validate() error or Validate(context.Context) error it is called on the
// decoded arguments, and its error is sent to the model.
//
// Mistakes such as an argument type without a JSON form are reported when the
// tool is given to an agent, see [Tool.Err].
func New[In, Out any](name, description string, fn func(ctx context.Context, in In) (Out, error), opts ...Option) Tool {
	t := Tool{Name: name, Description: description}
	t.Parameters, t.err = parameters[In]()
	if t.err == nil {
		t.Returns, _ = jsonschema.For[Out]() // only informative; any Go value can be rendered
	}
	t.Handler = func(ctx context.Context, args jsontext.Value) (any, error) {
		in, err := decode[In](ctx, args)
		if err != nil {
			return nil, err
		}
		return fn(ctx, in)
	}
	return t.With(opts...)
}

// Inject is like [New] for functions that take a dependency which differs from
// run to run. The agent checks that the run provides a D before it makes the
// first request.
func Inject[D, In, Out any](name, description string, fn func(ctx context.Context, d D, in In) (Out, error), opts ...Option) Tool {
	t := New(name, description, func(ctx context.Context, in In) (Out, error) {
		d, ok := deps.Lookup[D](ctx)
		if !ok {
			var zero Out
			return zero, &deps.MissingError{Type: reflect.TypeFor[D]()}
		}
		return fn(ctx, d, in)
	}, opts...)
	t.needs = append(t.needs, reflect.TypeFor[D]())
	return t
}

// Raw returns a tool with a hand-written schema, for tools that are only known
// at run time.
func Raw(name, description string, parameters *jsonschema.Schema, h Handler, opts ...Option) Tool {
	return Tool{Name: name, Description: description, Parameters: parameters, Handler: h}.With(opts...)
}

// External returns a tool that is run outside of the agent. See [Tool.External].
func External[In any](name, description string, opts ...Option) Tool {
	t := Tool{Name: name, Description: description, External: true}
	t.Parameters, t.err = parameters[In]()
	return t.With(opts...)
}

// With returns a copy of t with options applied.
func (t Tool) With(opts ...Option) Tool {
	for _, o := range opts {
		o(&t)
	}
	return t
}

var validName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

// Err returns what is wrong with the definition of the tool, if anything.
func (t Tool) Err() error {
	switch {
	case t.err != nil:
		return fmt.Errorf("tool %s: %w", t.Name, t.err)
	case !validName.MatchString(t.Name):
		return fmt.Errorf("tool %q: a name must consist of 1 to 64 letters, digits, dashes and underscores", t.Name)
	case t.Handler == nil && !t.External:
		return fmt.Errorf("tool %s: no handler", t.Name)
	case t.Parameters != nil && !t.Parameters.Is("object"):
		return fmt.Errorf("tool %s: parameters must be an object, so take a struct", t.Name)
	}
	return nil
}

// Needs returns the types of the dependencies the tool looks up in its context.
func (t Tool) Needs() []reflect.Type { return t.needs }

// Spec returns what a model is told about the tool.
func (t Tool) Spec() llm.ToolSpec {
	s := llm.ToolSpec{
		Name: t.Name, Description: t.Description, Parameters: t.Parameters,
		Strict: t.Strict, Deferred: t.Deferred, Meta: t.Meta,
	}
	if s.Parameters == nil {
		s.Parameters = jsonschema.Object()
	}
	if t.ShowReturns {
		s.Returns = t.Returns
	}
	return s
}

// Tools implements [Set], so that a tool can be used wherever a set can.
func (t Tool) Tools(context.Context) ([]Tool, error) { return []Tool{t}, nil }

// Validate checks arguments written by a model and returns them with defaults
// filled in. Errors that the model can correct are *llm.RetryError.
func (t Tool) Validate(ctx context.Context, args string) (jsontext.Value, error) {
	if args == "" {
		args = "{}"
	}
	out := jsontext.Value(args)
	if t.Parameters != nil {
		var err error
		if out, err = t.Parameters.ValidateJSON(out); err != nil {
			return nil, llm.Retryf("Invalid arguments for %s: %v", t.Name, err)
		}
	} else if !out.IsValid() {
		return nil, llm.Retryf("Invalid arguments for %s: not valid JSON", t.Name)
	}
	if t.Check != nil {
		if err := t.Check(ctx, out); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func parameters[In any]() (*jsonschema.Schema, error) {
	s, err := jsonschema.For[In]()
	if err != nil {
		return nil, err
	}
	if !s.Is("object") {
		return nil, fmt.Errorf("arguments must be a struct, not %s", reflect.TypeFor[In]())
	}
	return s, nil
}

func decode[In any](ctx context.Context, args jsontext.Value) (In, error) {
	var in In
	if err := jsonx.Unmarshal(args, &in); err != nil {
		return in, llm.Retryf("Invalid arguments: %v", err)
	}
	return in, ValidateValue(ctx, &in)
}

// ValidateValue calls the Validate method of the value ptr points to, if it has
// one. Plain errors become *llm.RetryError, so that the model is asked to fix
// the value.
func ValidateValue(ctx context.Context, ptr any) error {
	var err error
	switch v := ptr.(type) {
	case interface{ Validate(context.Context) error }:
		err = v.Validate(ctx)
	case interface{ Validate() error }:
		err = v.Validate()
	default:
		// ptr may point to a pointer or an interface whose method set differs.
		if e := reflect.ValueOf(ptr).Elem(); e.Kind() == reflect.Pointer && !e.IsNil() || e.Kind() == reflect.Interface && !e.IsNil() {
			switch v := e.Interface().(type) {
			case interface{ Validate(context.Context) error }:
				err = v.Validate(ctx)
			case interface{ Validate() error }:
				err = v.Validate()
			}
		}
	}
	if err == nil || IsSignal(err) {
		return err
	}
	return llm.Retryf("%v", err)
}

// IsSignal reports whether err tells the agent how to react: llm.Retryf,
// llm.Failf and [PauseError]. Any other error ends the run.
func IsSignal(err error) bool {
	var (
		retry   *llm.RetryError
		failure *llm.FailureError
		pause   *PauseError
	)
	return errors.As(err, &retry) || errors.As(err, &failure) || errors.As(err, &pause)
}
