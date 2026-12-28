package agent

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"time"

	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/internal/jsonrepair"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Option configures an agent or a run. See the package documentation.
type Option func(*Setup) error

// Setup is a run under construction. Options change it by applying other options.
type Setup struct {
	ctx context.Context
	run *Run // nil while New checks the options

	name, description string
	model             llm.Model
	selectModel       func(ctx context.Context) (llm.Model, error)
	instructions      []instruction
	system            []instruction
	settings          []func(context.Context) (llm.Settings, error)
	sets              []tool.Set
	native            []func(context.Context) ([]llm.NativeTool, error)
	choice            func(context.Context) llm.ToolChoice
	hooks             []Hooks
	out               outputConfig

	limits        Limits
	toolRetries   int
	outputRetries int
	toolTimeout   time.Duration
	timeout       time.Duration
	end           EndStrategy
	sequential    bool
	runtime       Runtime

	needs []reflect.Type

	conversation Conversation
	attached     []llm.Content
	decisions    Decisions
	author       string // of the prompt

	search   *SearchConfig
	onDemand []*bundle
	after    []func(*Setup) error
}

type instruction struct {
	text    func(context.Context) (string, error)
	dynamic bool
}

func newSetup(ctx context.Context, run *Run) *Setup {
	return &Setup{ctx: ctx, run: run, limits: DefaultLimits, toolRetries: 2, outputRetries: 2, runtime: defaultRuntime{}}
}

// setup applies the options of a run, or checks them if run is nil.
func setup(ctx context.Context, run *Run, opts []Option) (*Setup, error) {
	s := newSetup(ctx, run)
	if err := s.Apply(opts...); err != nil {
		return nil, err
	}
	return s, s.finish()
}

// Apply applies options in order and stops at the first error.
func (s *Setup) Apply(opts ...Option) error {
	for _, o := range opts {
		if o == nil {
			continue
		}
		if err := o(s); err != nil {
			return err
		}
	}
	return nil
}

// Context returns the context of the run. While [New] checks its options it is
// an empty context.
func (s *Setup) Context() context.Context { return s.ctx }

// Run returns the run that is being set up, or nil while [New] checks its
// options. Options must cope with both.
func (s *Setup) Run() *Run { return s.run }

// Name returns the name given to the agent so far.
func (s *Setup) Name() string { return s.name }

// Model returns the model chosen so far, or nil.
func (s *Setup) Model() llm.Model { return s.model }

// Last defers fn until all options have been applied, for options that depend
// on what the others did.
func (s *Setup) Last(fn func(*Setup) error) { s.after = append(s.after, fn) }

// Surround adds hooks that are outside of all those added so far. Together with
// [Setup.Last] an option can so see what the others have made of something.
func (s *Setup) Surround(h Hooks) { s.hooks = slices.Insert(s.hooks, 0, h) }

func (s *Setup) finish() error {
	for len(s.after) > 0 {
		fn := s.after[0]
		s.after = s.after[1:]
		if err := fn(s); err != nil {
			return err
		}
	}
	return s.finishOnDemand()
}

// Options bundles options into one.
func Options(opts ...Option) Option { return func(s *Setup) error { return s.Apply(opts...) } }

// When applies options only to runs for which cond returns true. It is called
// once at the start of each run, after all other options have been applied, so
// that dependencies given to the run are available.
func When(cond func(ctx context.Context) bool, opts ...Option) Option {
	return func(s *Setup) error {
		s.Last(func(s *Setup) error {
			if s.run == nil || cond(s.ctx) {
				return s.Apply(opts...)
			}
			return nil
		})
		return nil
	}
}

// Name names the agent in traces, errors and messages of other agents.
func Name(name string) Option { return func(s *Setup) error { s.name = name; return nil } }

// Description says what the agent is good for. It is shown to other agents
// that can delegate to it.
func Description(text string) Option {
	return func(s *Setup) error { s.description = text; return nil }
}

// Model sets the model.
func Model(m llm.Model) Option {
	return func(s *Setup) error {
		if m == nil {
			return errors.New("agent.Model: nil model")
		}
		s.model, s.selectModel = m, nil
		return nil
	}
}

// ModelFunc chooses the model before every request, for example by the number
// of steps taken or by the current user.
func ModelFunc(choose func(ctx context.Context) (llm.Model, error)) Option {
	return func(s *Setup) error { s.selectModel = choose; return nil }
}

// Instructions adds text to the system prompt. Instructions are not part of
// the history: a run that continues a conversation uses its own.
func Instructions(texts ...string) Option {
	return func(s *Setup) error {
		for _, t := range texts {
			s.instructions = append(s.instructions, instruction{text: func(context.Context) (string, error) { return t, nil }})
		}
		return nil
	}
}

// InstructionsFunc adds instructions that are computed before every request.
// An empty string adds nothing. Text that changes within a conversation makes
// prompt caches useless; consider [State] for it.
func InstructionsFunc(fn func(ctx context.Context) (string, error)) Option {
	return func(s *Setup) error {
		s.instructions = append(s.instructions, instruction{fn, true})
		return nil
	}
}

// SystemPrompt adds text to the start of the conversation. Unlike
// [Instructions] it is stored in the history, and it is only added if the
// history has none.
func SystemPrompt(texts ...string) Option {
	return func(s *Setup) error {
		for _, t := range texts {
			s.system = append(s.system, instruction{text: func(context.Context) (string, error) { return t, nil }})
		}
		return nil
	}
}

// Settings changes model settings. Fields that are not set keep the value of
// earlier options.
func Settings(settings llm.Settings) Option {
	return SettingsFunc(func(context.Context) (llm.Settings, error) { return settings, nil })
}

// SettingsFunc computes settings before every request.
func SettingsFunc(fn func(ctx context.Context) (llm.Settings, error)) Option {
	return func(s *Setup) error { s.settings = append(s.settings, fn); return nil }
}

// Thinking sets how much the model reasons before it answers.
func Thinking(e llm.Effort) Option { return Settings(llm.Settings{Thinking: e}) }

// Caching asks the provider to cache the prompt. Agents send the same prefix
// again with every step, so this usually pays off; some providers cache
// without being asked.
func Caching(c llm.Cache) Option { return Settings(llm.Settings{Cache: c}) }

// Tools adds tools and sets of tools.
func Tools(sets ...tool.Set) Option {
	return func(s *Setup) error {
		for _, set := range sets {
			if set == nil {
				return errors.New("agent.Tools: nil tool set")
			}
			if s.run != nil {
				continue // New has checked them
			}
			switch set := set.(type) {
			case tool.Tool:
				if err := set.Err(); err != nil {
					return err
				}
			case tool.List:
				for _, t := range set {
					if err := t.Err(); err != nil {
						return err
					}
				}
			}
		}
		s.sets = append(s.sets, sets...)
		return nil
	}
}

// MapTools changes the tools of all other options, for example to show the model
// what each of them returns:
//
//	agent.MapTools(func(s tool.Set) tool.Set { return tool.Apply(s, tool.ShowReturns()) })
func MapTools(fn func(tool.Set) tool.Set) Option {
	return func(s *Setup) error {
		s.Last(func(s *Setup) error {
			s.sets = []tool.Set{fn(tool.Join(s.sets...))}
			return nil
		})
		return nil
	}
}

// NoTools removes the tools added so far.
func NoTools() Option { return func(s *Setup) error { s.sets, s.native = nil, nil; return nil } }

// Native adds tools the provider runs itself; see package native.
func Native(tools ...llm.NativeTool) Option {
	return NativeFunc(func(context.Context) ([]llm.NativeTool, error) { return tools, nil })
}

// NativeFunc chooses native tools before every request.
func NativeFunc(fn func(ctx context.Context) ([]llm.NativeTool, error)) Option {
	return func(s *Setup) error { s.native = append(s.native, fn); return nil }
}

// ToolChoice controls whether and which tools the model may or must call. It
// is asked before every request. Forcing a call every time never lets the model
// answer, so look at the step:
//
//	agent.ToolChoice(func(ctx context.Context) llm.ToolChoice {
//		if agent.RunFrom(ctx).Step() == 1 {
//			return llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"search"}}
//		}
//		return llm.ToolChoice{}
//	})
func ToolChoice(choose func(ctx context.Context) llm.ToolChoice) Option {
	return func(s *Setup) error { s.choice = choose; return nil }
}

// Use adds hooks. Hooks added first are outermost.
func Use(h Hooks) Option {
	return func(s *Setup) error { s.hooks = append(s.hooks, h); return nil }
}

// OnEvent calls fn for everything that happens during a run. Installing it
// makes the agent stream responses from the model.
//
// If it reaches agents called by tools, through [Override], fn gets their events
// twice: from their own runs, and in a [*Nested] from the run that called them.
// Only the latter are in order with the events of that run.
func OnEvent(fn func(ctx context.Context, ev Event)) Option {
	return Use(Hooks{Event: func(ctx context.Context, ev Event, next func(Event)) {
		fn(ctx, ev)
		next(ev)
	}})
}

// OnPaused resolves tool calls that wait for approval or a result, while the
// run goes on. Calls it does not decide are passed to handlers added before,
// and at last to the caller of Run as a [*Paused] error.
func OnPaused(fn func(ctx context.Context, calls []PendingCall) (Decisions, error)) Option {
	return Use(Hooks{Paused: fn})
}

// ToolRetries sets how often the model may correct calls of one tool in a row.
// The default is 2.
func ToolRetries(n int) Option { return func(s *Setup) error { s.toolRetries = n; return nil } }

// OutputRetries sets how often the model may correct its output. The default is 2.
func OutputRetries(n int) Option { return func(s *Setup) error { s.outputRetries = n; return nil } }

// ToolTimeout limits every tool call that has no timeout of its own.
func ToolTimeout(d time.Duration) Option {
	return func(s *Setup) error { s.toolTimeout = d; return nil }
}

// Timeout limits the duration of a run.
func Timeout(d time.Duration) Option { return func(s *Setup) error { s.timeout = d; return nil } }

// ReportToolErrors tells the model about every error a tool returns, instead
// of ending the run for errors other than llm.Retryf and llm.Failf. Mind that
// error messages can contain details not meant for the model or its user.
func ReportToolErrors() Option {
	return Use(Hooks{Tool: func(ctx context.Context, c *ToolCall, next ToolFunc) (any, error) {
		v, err := next(ctx, c)
		if err != nil && !tool.IsSignal(err) && forwarded(err) == nil && ctx.Err() == nil {
			return nil, llm.Failf("%v", err)
		}
		return v, err
	}})
}

// RepairArguments has the agent make sense of tool arguments that are not valid
// JSON, instead of asking the model to write them again: superfluous commas,
// brackets that were not closed, single quotes, and the like. They are checked
// against the parameters of the tool afterwards as always. Arguments that were
// cut off in the middle of a string are not repaired. The history keeps what
// the model has written.
//
// It is of use with small models. The large ones rarely make such mistakes.
func RepairArguments() Option {
	return Use(Hooks{Args: func(_ context.Context, c *ToolCall) error {
		if fixed, ok := jsonrepair.Repair(string(c.Args)); ok {
			c.Args = jsontext.Value(fixed)
		}
		return nil
	}})
}

// Sequential runs tool calls one after the other instead of in parallel.
func Sequential() Option { return func(s *Setup) error { s.sequential = true; return nil } }

// EndStrategy decides what happens to other tool calls in a response that also
// contains the final output.
type EndStrategy int

const (
	// EndGracefully runs the function tools of the response first. If one of
	// them has to be corrected the output is not used, since it may depend on
	// the result. Only the first valid output counts.
	EndGracefully EndStrategy = iota
	// EndEarly stops at the first valid output and skips the other calls.
	EndEarly
	// EndExhaustively also runs the remaining output tools for their side effects.
	EndExhaustively
)

// End sets the strategy for tool calls that accompany the final output.
func End(e EndStrategy) Option { return func(s *Setup) error { s.end = e; return nil } }

// Deps provides dependencies to tools and instructions; see package deps.
func Deps(values ...any) Option {
	return func(s *Setup) error {
		for _, v := range values {
			if v == nil {
				return errors.New("agent.Deps: nil dependency")
			}
		}
		s.ctx = deps.With(s.ctx, values...)
		return nil
	}
}

// Needs declares that runs require a dependency of type T, so that a run
// without it fails before the first request.
func Needs[T any]() Option {
	return func(s *Setup) error { s.needs = append(s.needs, reflect.TypeFor[T]()); return nil }
}

// History continues from the given messages. Tool calls that are open in the
// last response are executed if there is no new prompt. If the messages come from
// somebody who must not decide what is executed, pass h.Repair(true), which
// closes them.
func History(h llm.History) Option {
	return func(s *Setup) error { s.conversation.Messages = h; return nil }
}

// Continue carries on a conversation: its messages, ID and usage. Tool calls it
// was still waiting for are abandoned if the run has a new prompt.
func Continue(c Conversation) Option { return func(s *Setup) error { s.conversation = c; return nil } }

// ConversationID sets the ID that ties the runs of a conversation together. By
// default it is made up by the first run.
func ConversationID(id string) Option {
	return func(s *Setup) error { s.conversation.ID = id; return nil }
}

// Attach adds files or other content to the prompt.
func Attach(content ...llm.Content) Option {
	return func(s *Setup) error { s.attached = append(s.attached, content...); return nil }
}

// UserID says on whose behalf the run is made, for tracing and for providers
// that ask for it.
func UserID(id string) Option {
	return func(s *Setup) error {
		if s.run != nil {
			s.run.userID = id
		}
		return nil
	}
}

// Meta attaches a value to the run; see [Run.Meta].
func Meta(key string, value any) Option {
	return func(s *Setup) error {
		if s.run != nil {
			s.run.SetMeta(key, value)
		}
		return nil
	}
}

// MaxConcurrentRuns lets at most n runs of the agent proceed at a time. Others
// wait until their context ends. Runs that a tool of such a run starts do not
// count, since the first one waits for them.
func MaxConcurrentRuns(n int) Option {
	type key struct{ slots chan struct{} }
	slots := make(chan struct{}, n)
	return Use(Hooks{Run: func(ctx context.Context, next func(context.Context) error) error {
		if ctx.Value(key{slots}) != nil {
			return next(ctx)
		}
		select {
		case slots <- struct{}{}:
			defer func() { <-slots }()
			return next(context.WithValue(ctx, key{slots}, true))
		case <-ctx.Done():
			return fmt.Errorf("waiting for one of %d concurrent runs to end: %w", n, context.Cause(ctx))
		}
	}})
}

// WithRuntime replaces how the agent tells time, makes identifiers and runs
// things in parallel. Durable workflow engines need it.
//
// It has to come before options that ask the run for its ID.
func WithRuntime(r Runtime) Option {
	return func(s *Setup) error {
		s.runtime = r
		if s.run != nil {
			s.run.runtime = r
		}
		return nil
	}
}

type overrideKey struct{}

// Override returns a context in which opts apply to every run, after the
// options of the agent and of the call. It reaches agents that are called
// somewhere deep in a program, for example to replace their model in a test or
// to watch what they do. Agents called by tools of other agents are included.
func Override(ctx context.Context, opts ...Option) context.Context {
	before, _ := ctx.Value(overrideKey{}).([]Option)
	return context.WithValue(ctx, overrideKey{}, append(slices.Clip(before), opts...))
}
