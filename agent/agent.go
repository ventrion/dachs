package agent

import (
	"context"
	"errors"
	"iter"
	"reflect"
	"slices"
	"strings"

	"github.com/ventrion/dachs/llm"
)

// Agent runs a model with tools until it has an answer of type O. It has no
// state of its own and is safe for concurrent use.
type Agent[O any] struct {
	name, description string
	opts              []Option
}

// New returns an agent. O decides what the model has to deliver: text for
// string, an image for *llm.File, and structured data that matches the type
// for anything else. See [Output] for more possibilities.
//
// model can be nil if the options or every run provide one. Mistakes in the
// options are reported here rather than by the first run.
func New[O any](model llm.Model, opts ...Option) (*Agent[O], error) {
	all := []Option{outputType[O]()}
	if model != nil {
		all = append(all, Model(model))
	}
	return build[O](append(all, opts...))
}

func build[O any](opts []Option) (*Agent[O], error) {
	s, err := setup(context.Background(), nil, opts)
	if err != nil {
		return nil, err
	}
	return &Agent[O]{name: s.name, description: s.description, opts: slices.Clip(opts)}, nil
}

// Must returns a and panics if err is not nil. It is for agents in package
// variables:
//
//	var writer = agent.Must(agent.New[string](model, ...))
func Must[O any](a *Agent[O], err error) *Agent[O] {
	if err != nil {
		panic(err)
	}
	return a
}

// Name returns the agent's name.
func (a *Agent[O]) Name() string { return a.name }

// Description returns what the agent is good for.
func (a *Agent[O]) Description() string { return a.description }

// With returns an agent with further options, for example another model.
func (a *Agent[O]) With(opts ...Option) (*Agent[O], error) {
	return build[O](append(a.opts, opts...))
}

// As returns an agent that does the same but delivers a T.
func (a *Agent[O]) As[T any](opts ...Option) (*Agent[T], error) {
	return build[T](append(append(a.opts, outputType[T]()), opts...))
}

// Any returns the agent with its output as a value of type any. Code that deals
// with agents of different types, such as a server, uses it.
func (a *Agent[O]) Any() *Agent[any] {
	return &Agent[any]{name: a.name, description: a.description, opts: a.opts}
}

// Result is the outcome of a successful run.
type Result[O any] struct {
	Output O
	// Conversation can be passed to [Continue] for the next run.
	Conversation Conversation
	// Usage is what this run has consumed, including agents called by its tools.
	Usage llm.Usage
	RunID string
	// Meta has the values set with [Meta] and [Run.SetMeta].
	Meta map[string]any
}

// Messages returns the messages added by this run.
func (r *Result[O]) Messages() llm.History {
	return slices.DeleteFunc(slices.Clone(r.Conversation.Messages), func(m llm.Message) bool {
		switch m := m.(type) {
		case *llm.Request:
			return m.RunID != r.RunID
		case *llm.Response:
			return m.RunID != r.RunID
		}
		return true
	})
}

// Response returns the last response of the model.
func (r *Result[O]) Response() *llm.Response { return r.Conversation.Messages.LastResponse() }

// Run runs the agent. The prompt is what the user says; it can be empty if an
// option provides a history to continue from. The error is a [*Paused] if the
// run waits for a decision, and otherwise a [*RunError].
//
// Run returns only after all tools it has started have returned. When ctx ends,
// tools are expected to notice.
func (a *Agent[O]) Run(ctx context.Context, prompt string, opts ...Option) (*Result[O], error) {
	e, release, err := begin(ctx, prompt, append(a.opts, opts...))
	defer release()
	if err != nil {
		return nil, e.failure(err)
	}
	out, err := e.execute(nil)
	return finishRun[O](e, out, err)
}

func finishRun[O any](e *engine, out any, err error) (*Result[O], error) {
	if err != nil {
		return nil, err
	}
	res := &Result[O]{RunID: e.run.ID(), Usage: e.run.Usage(), Meta: e.run.Meta(), Conversation: e.run.Conversation()}
	if out != nil {
		o, ok := out.(O)
		if !ok {
			return nil, e.failure(errors.New("output of type " + reflect.TypeOf(out).String() + " is not a " + reflect.TypeFor[O]().String()))
		}
		res.Output = o
	}
	return res, nil
}

// Stream runs the agent and delivers what happens as it happens. The run makes
// progress only while one of the iterators is consumed, or [Stream.Result] is
// called; it does not need to be closed.
func (a *Agent[O]) Stream(ctx context.Context, prompt string, opts ...Option) *Stream[O] {
	s := &Stream[O]{}
	s.engine, s.release, s.err = begin(ctx, prompt, append(a.opts, opts...))
	if s.err != nil {
		s.err = s.engine.failure(s.err)
		s.done = true
		s.release()
	}
	return s
}

// Stream is a run in progress. Use one of its iterators, once, and then call
// Result:
//
//	s := a.Stream(ctx, "Tell me a story.")
//	for text := range s.Text() {
//		fmt.Print(text)
//	}
//	res, err := s.Result()
type Stream[O any] struct {
	engine  *engine
	release context.CancelFunc
	started bool
	done    bool
	result  *Result[O]
	err     error
}

// Run returns the handle of the run, with which other goroutines can steer or
// cancel it.
func (s *Stream[O]) Run() *Run { return s.engine.run }

// Events returns everything that happens. Leaving the loop early cancels the
// run.
func (s *Stream[O]) Events() iter.Seq[Event] {
	return func(yield func(Event) bool) { s.consume(yield) }
}

func (s *Stream[O]) consume(yield func(Event) bool) {
	if s.done {
		return
	}
	if s.started {
		panic("agent: the stream is already being consumed")
	}
	s.started = true
	defer func() {
		s.done = true
		s.release()
	}()
	out, err := s.engine.execute(yield)
	s.result, s.err = finishRun[O](s.engine, out, err)
}

// Text returns the text the model writes, piece by piece, including what it
// says between tool calls. Paragraphs separate the texts of different responses.
func (s *Stream[O]) Text() iter.Seq[string] {
	return func(yield func(string) bool) {
		wrote, fresh := false, false
		var last llm.ResponsePart
		s.consume(func(ev Event) bool {
			var text string
			switch ev := ev.(type) {
			case *llm.PartStart:
				if p, ok := ev.Part.(*llm.TextPart); ok {
					text, fresh = p.Text, !p.Continues(last)
				}
				last = ev.Part
			case *RequestStarted:
				last = nil
			case *llm.PartDelta:
				text = ev.Text
			}
			if text == "" {
				return true
			}
			if fresh && wrote && !yield("\n\n") {
				return false
			}
			wrote, fresh = true, false
			return yield(text)
		})
	}
}

// Partial returns the output as far as it has arrived, each time it has grown.
// Partial output is not validated: fields can be missing or cut short. Output
// that is the result of a function given to [VariantFunc] or [TextFunc] is only
// available at the end.
func (s *Stream[O]) Partial() iter.Seq[O] {
	return func(yield func(O) bool) {
		var (
			raw   strings.Builder
			kind  *OutputKind
			index = -1
			last  any
		)
		show := func() bool {
			var v any = raw.String()
			ok := true
			if kind.schema != nil {
				v, ok = kind.peek(raw.String())
			}
			o, fits := v.(O)
			if !ok || !fits || reflect.DeepEqual(v, last) {
				return true
			}
			last = v
			return yield(o)
		}
		s.consume(func(ev Event) bool {
			switch ev := ev.(type) {
			case *llm.PartStart:
				k, start := s.partialKind(ev.Part)
				if k == nil {
					return true
				}
				raw.Reset()
				raw.WriteString(start)
				kind, index, last = k, ev.Index, nil
				if start == "" {
					return true
				}
				return show()
			case *llm.PartDelta:
				if ev.Index != index || kind == nil || ev.Text+ev.Args == "" {
					return true
				}
				raw.WriteString(ev.Text + ev.Args)
				return show()
			case *ResponseReceived:
				index, kind = -1, nil
			}
			return true
		})
		if s.err == nil && s.result != nil && !reflect.DeepEqual(any(s.result.Output), last) {
			yield(s.result.Output)
		}
	}
}

func (s *Stream[O]) partialKind(p llm.ResponsePart) (*OutputKind, string) {
	e := s.engine
	switch p := p.(type) {
	case *llm.ToolCallPart:
		return e.out.named(p.Tool), p.Args
	case *llm.TextPart:
		if e.mode == llm.OutputNative || e.mode == llm.OutputPrompted {
			if k := e.out.structured(); len(k) == 1 {
				return e.out.named(k[0].name), p.Text
			}
			return nil, ""
		}
		if k := e.out.textKind(); k != nil && k.typ == reflect.TypeFor[string]() {
			return k, p.Text
		}
	}
	return nil, ""
}

// Result returns the outcome of the run. It consumes the rest of the stream if
// that has not been done yet.
func (s *Stream[O]) Result() (*Result[O], error) {
	s.consume(func(Event) bool { return true })
	return s.result, s.err
}
