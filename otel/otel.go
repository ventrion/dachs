// Package otel records what agents do as traces and metrics of OpenTelemetry,
// after its semantic conventions for generative AI.
//
//	a, err := agent.New[string](model, agent.Name("support"), otel.Trace(otel.Config{}))
//
// Every run is then a span, with the requests to the model and the calls of
// tools inside of it. An agent called by a tool is inside the span of the tool.
// To watch all agents of a program, also those in libraries, put the option into
// the context it starts with:
//
//	ctx = agent.Override(ctx, otel.Trace(otel.Config{}))
//
// An application sets up OpenTelemetry as usual, with exporters of its choice.
// Spans and metrics go to the global providers unless [Config] names others.
//
// # Content
//
// Prompts, answers, and the arguments and results of tools are recorded unless
// [Config.NoContent] is set. The conventions suggest the opposite. But the
// question that traces have to answer is most often why a model did what it
// did, and nothing leaves the program before the application has decided where
// to. If your users' texts must not get there, set NoContent, or change them
// with [Config.Redact].
//
// # Workflows
//
// When a workflow of package durable is repeated, the steps that are only
// remembered are not recorded again. Each attempt at the workflow that does
// something in a run gets a span for the run, with what was done in that
// attempt. With engines that do each step in a process of its own, such as
// Temporal, that is one for every step.
//
// # Beyond the conventions
//
// The conventions are still in development, and so names can change with new
// versions of this package. It adds these:
//
//   - the attribute and the histogram operation.cost, in US dollars
//   - the event dachs.retry on a request that asks the model to correct
//     something, with the name of the tool and the reason
//   - the event dachs.paused on a run or call that waits for a decision, which
//     is not an error
//   - the attribute dachs.tool.approved on a call that a person has allowed
package otel

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"strconv"
	"sync"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/log"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.45.0"
	"go.opentelemetry.io/otel/trace"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/graph"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/pricing"
	"github.com/ventrion/dachs/tool"
)

const scope = "github.com/ventrion/dachs/otel"

// Config says what is recorded and where it goes. The zero value uses the
// global providers and records everything but the bytes of files.
type Config struct {
	Tracers trace.TracerProvider
	Meters  metric.MeterProvider
	Loggers log.LoggerProvider // for Scores

	// NoContent leaves out everything that people, models and tools have
	// written, including the texts of errors. Names, numbers, types and the
	// descriptions of tools remain.
	NoContent bool
	// Files includes the bytes of images and other files, which can be large.
	// Without it, only their type and size are recorded.
	Files bool
	// OnlyNew records only what was added to the conversation since the last
	// response. Otherwise each request has all that the model was given, which
	// adds up in long conversations.
	OnlyNew bool
	// Redact may change texts before they are recorded: messages, errors, URLs,
	// and the arguments and results of tools as JSON. It can be called
	// concurrently.
	Redact func(text string) string

	// Attributes returns more attributes for each span, for example the tenant
	// or something from the metadata of the run:
	//
	//	func(ctx context.Context) []attribute.KeyValue {
	//		if run := agent.RunFrom(ctx); run != nil {
	//			return []attribute.KeyValue{semconv.UserID(run.UserID())}
	//		}
	//		return nil
	//	}
	Attributes func(ctx context.Context) []attribute.KeyValue

	// Prices are used for responses without a cost. Nil means pricing.Default.
	Prices *pricing.Table
}

// Trace is an option that records the runs of an agent. If it is given more than
// once, the first one counts, so that an agent can have a configuration of its
// own although there is one for the whole program.
//
// It sees the requests and calls that are really made, after all hooks: a call
// that a hook has refused has no span.
//
// Trace wraps the model with [Model]. It cannot do that with models from
// agent.ModelFunc. Use Model for them too, or else it is not known when the first
// part of an answer arrives, and what a request has used that went over a limit.
func Trace(c Config) agent.Option {
	t := newTelemetry(c)
	return func(s *agent.Setup) error {
		run := s.Run()
		if run == nil {
			return nil
		}
		added := run.Value(tracedKey{}, func() any { return new(bool) }).(*bool)
		if *added {
			return nil
		}
		*added = true
		r := &runTrace{telemetry: t, run: run}
		install := func(s *agent.Setup) error {
			if m := s.Model(); m != nil {
				if err := s.Apply(agent.Model(&model{m, t})); err != nil {
					return err
				}
			}
			return s.Apply(agent.Use(agent.Hooks{Request: r.request, Tool: r.tool, Output: r.output}))
		}
		// Behind durable.Agent, which goes behind those that want to be last:
		// what is only remembered must not be recorded.
		s.Last(func(s *agent.Setup) error {
			s.Last(func(s *agent.Setup) error {
				s.Last(install)
				return nil
			})
			return nil
		})
		return s.Apply(agent.Use(agent.Hooks{Run: r.whole}))
	}
}

// Workflow records fn as a workflow of the given name. What agents do in it is
// inside its span:
//
//	report, err := otel.Workflow(ctx, cfg, "research", func(ctx context.Context) (Report, error) {
//		return g.Run(ctx, &State{}, "badgers") // a graph, or anything else
//	})
//
// For the parts of a workflow, start spans with OpenTelemetry itself.
func Workflow[T any](ctx context.Context, c Config, name string, fn func(ctx context.Context) (T, error)) (T, error) {
	ctx, span := c.start(ctx, "invoke_workflow", name, trace.SpanKindInternal, attribute.String("gen_ai.workflow.name", name))
	defer span.End()
	out, err := fn(ctx)
	c.fail(span, err)
	return out, err
}

type tracedKey struct{}

// runTrace records one run.
type runTrace struct {
	*telemetry
	run *agent.Run
	who []attribute.KeyValue // the name of the agent, if it has one

	// Of a run in a workflow it is not known at first whether it does anything,
	// or is only repeated. Its span starts with the first thing that it does.
	late  bool
	begin context.Context
	start time.Time

	mu       sync.Mutex
	span     trace.Span // nil before it has started
	usage    llm.Usage  // without that of agents called by tools
	calls    int
	model    string
	question []attribute.KeyValue // what the first request asked
	answer   *llm.Response
}

// inside returns ctx within the span of the run.
func (r *runTrace) inside(ctx context.Context) context.Context {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.span == nil {
		_, r.span = r.Config.start(r.begin, "invoke_agent", r.run.Agent(), trace.SpanKindInternal, append(r.root(), r.conversation())...)
	} else if !r.late {
		return ctx // other hooks may have added spans of their own
	}
	return trace.ContextWithSpan(ctx, r.span)
}

func (r *runTrace) conversation() attribute.KeyValue {
	return attribute.String("gen_ai.conversation.id", r.run.ConversationID())
}

// root returns the name of the agent, and whether it was called by another one.
func (r *runTrace) root() []attribute.KeyValue {
	if r.run.Parent() != nil {
		return slices.Clip(r.who)
	}
	return append(slices.Clip(r.who), attribute.Bool("gen_ai.agent.invocation.root", true))
}

func (r *runTrace) whole(ctx context.Context, next func(context.Context) error) error {
	r.begin, r.start, r.late = ctx, time.Now(), durable.In(ctx)
	if name := r.run.Agent(); name != "" {
		r.who = []attribute.KeyValue{attribute.String("gen_ai.agent.name", name)}
	}
	if !r.late {
		ctx = r.inside(ctx)
	}
	defer func() {
		if r.span != nil {
			r.span.End()
		}
	}()
	err := next(ctx)

	r.mu.Lock()
	defer r.mu.Unlock()
	if r.span == nil {
		return err
	}
	attrs := usageOf(r.usage)
	if r.model != "" {
		attrs = append(attrs, attribute.String("gen_ai.request.model", r.model))
	}
	if r.answer != nil && r.answer.FinishReason != "" {
		attrs = append(attrs, finishedBecause(string(r.answer.FinishReason)))
	}
	attrs = append(attrs, r.question...)
	if r.records(r.span) && r.answer != nil {
		attrs = append(attrs, r.json("gen_ai.output.messages", []message{r.response(r.answer)}))
	}
	r.span.SetAttributes(attrs...)
	if r.late && errors.Is(ctx.Err(), context.Canceled) {
		return err // the workflow was interrupted and will go on with the run
	}
	labels := append(r.fail(r.span, err), operation("invoke_agent"))
	labels = append(labels, r.root()...)
	if r.model != "" {
		labels = append(labels, attribute.String("gen_ai.request.model", r.model))
	}
	set := metric.WithAttributeSet(attribute.NewSet(labels...))
	ctx = trace.ContextWithSpan(ctx, r.span)
	r.runs.Record(ctx, time.Since(r.start).Seconds(), set)
	r.runRequests.Record(ctx, int64(r.usage.Requests), set)
	r.runCalls.Record(ctx, int64(r.calls), set)
	return err
}

func (r *runTrace) request(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
	ctx = context.WithValue(r.inside(ctx), runKey{}, r)
	if _, ok := llm.As[*model](r.run.Model()); ok {
		return next(ctx, p) // it records itself, and knows more about what happens
	}
	ctx, q := r.ask(ctx, r.run.Model().Info(), p)
	defer q.span.End()
	resp, err := next(ctx, p)
	q.answered(resp, err)
	return resp, err
}

type runKey struct{} // of the *runTrace in the context of a request

// add counts a request that has been answered or has failed.
func (r *runTrace) add(q *question, model string, resp *llm.Response) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.usage.Requests++; r.usage.Requests == 1 {
		r.question = q.content
	}
	r.model = model
	if resp != nil {
		u := resp.Usage
		u.Requests, u.Cost = 0, q.cost
		r.usage, r.answer = r.usage.Add(u), resp
	}
}

func (r *runTrace) tool(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	return r.call(r.inside(ctx), c.Tool.Name, c.ID, c.Tool.Description, string(c.Args), c.Approved, func(ctx context.Context) (any, error) { return next(ctx, c) })
}

// output records the call of an output tool, which the model does not tell apart
// from other tools.
func (r *runTrace) output(ctx context.Context, o *agent.OutputCall, next agent.OutputFunc) (any, error) {
	r.mu.Lock()
	idle := r.span == nil // in a workflow that is being repeated
	r.mu.Unlock()
	if o.CallID == "" || idle {
		return next(ctx, o)
	}
	return r.call(r.inside(ctx), o.Name, o.CallID, "", o.Raw, false, func(ctx context.Context) (any, error) { return next(ctx, o) })
}

func (r *runTrace) call(ctx context.Context, name, id, description, args string, approved bool, do func(context.Context) (any, error)) (any, error) {
	labels := append(slices.Clip(r.who), attribute.String("gen_ai.tool.name", name))
	attrs := append(slices.Clip(labels), r.conversation(), attribute.String("gen_ai.tool.call.id", id), attribute.String("gen_ai.tool.type", "function"))
	if description != "" {
		attrs = append(attrs, attribute.String("gen_ai.tool.description", description))
	}
	if approved {
		attrs = append(attrs, attribute.Bool("dachs.tool.approved", true))
	}
	start := time.Now()
	ctx, span := r.Config.start(ctx, "execute_tool", name, trace.SpanKindInternal, attrs...)
	defer span.End()
	if r.records(span) {
		span.SetAttributes(attribute.String("gen_ai.tool.call.arguments", r.text(args)))
	}
	r.mu.Lock()
	r.calls++
	r.mu.Unlock()

	v, err := do(ctx)
	labels = append(labels, operation("execute_tool"))
	if _, ok := errors.AsType[*agent.KeepGoingError](err); !ok {
		labels = append(labels, r.fail(span, err)...)
	}
	if err == nil {
		result, text, _ := tool.Render(v) // the agent reports the error
		if result.Failed {
			failed := semconv.ErrorTypeOther
			span.SetAttributes(failed)
			span.SetStatus(codes.Error, r.text(text))
			labels = append(labels, failed)
		}
		if r.records(span) {
			span.SetAttributes(attribute.String("gen_ai.tool.call.result", r.text(text)))
		}
	}
	r.tools.Record(ctx, time.Since(start).Seconds(), metric.WithAttributes(labels...))
	return v, err
}

func operation(name string) attribute.KeyValue {
	return attribute.String("gen_ai.operation.name", name)
}

// start begins a span for something done with or by what has the given name.
func (c Config) start(ctx context.Context, op, name string, kind trace.SpanKind, attrs ...attribute.KeyValue) (context.Context, trace.Span) {
	title := op
	if name != "" {
		title += " " + name
	}
	if c.Attributes != nil {
		attrs = append(attrs, c.Attributes(ctx)...)
	}
	tracers := c.Tracers
	if tracers == nil {
		tracers = otel.GetTracerProvider()
	}
	tracer := tracers.Tracer(scope, trace.WithSchemaURL(semconv.SchemaURL))
	return tracer.Start(ctx, title, trace.WithSpanKind(kind), trace.WithAttributes(append(attrs, operation(op))...))
}

// fail records an error, if err is one, and returns its attributes for metrics.
func (c Config) fail(span trace.Span, err error) []attribute.KeyValue {
	if err == nil {
		return nil
	}
	if waitsFor, ok := paused(err); ok {
		span.AddEvent("dachs.paused", trace.WithAttributes(attribute.StringSlice("dachs.waits_for", waitsFor)))
		return nil
	}
	kind := semconv.ErrorTypeKey.String(errorType(err))
	span.SetAttributes(kind)
	span.SetStatus(codes.Error, c.text(err.Error()))
	return []attribute.KeyValue{kind}
}

// paused reports whether err only says that something waits, and what for.
func paused(err error) (waitsFor []string, ok bool) {
	if p, ok := errors.AsType[*agent.Paused](err); ok {
		for _, c := range p.Calls {
			waitsFor = append(waitsFor, c.Tool)
		}
		return waitsFor, true
	}
	if p, ok := errors.AsType[*graph.Paused](err); ok {
		for _, q := range p.Questions {
			waitsFor = append(waitsFor, q.Node)
		}
		return waitsFor, true
	}
	if p, ok := errors.AsType[*tool.PauseError](err); ok {
		return []string{string(p.Kind)}, true
	}
	return nil, false
}

// errorType returns a short name for what kind of error it is.
func errorType(err error) string {
	if e, ok := errors.AsType[*llm.APIError](err); ok {
		if e.Status != 0 {
			return strconv.Itoa(e.Status)
		}
		return cmp.Or(e.Code, "_OTHER")
	}
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return "timeout"
	case errors.Is(err, context.Canceled):
		return "canceled"
	}
	if e, ok := errors.AsType[*agent.RunError](err); ok {
		err = e.Err
	}
	if e, ok := errors.AsType[*agent.ToolError](err); ok {
		err = e.Err
	}
	if name := semconv.ErrorType(err).Value.AsString(); name != "*errors.errorString" && name != "*errors.joinError" {
		return name
	}
	return "_OTHER"
}

// text prepares something that somebody has written.
func (c Config) text(s string) string {
	switch {
	case c.NoContent:
		return ""
	case c.Redact != nil:
		return c.Redact(s)
	}
	return s
}

// records reports whether a span takes content.
func (c Config) records(span trace.Span) bool { return !c.NoContent && span.IsRecording() }
