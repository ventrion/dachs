// Package temporal runs durable functions and agents of Dachs on Temporal.
//
// A [Workflow] is an ordinary Go function, the same kind that durable.Engine
// takes. Its steps, among them every model request and every tool call of an
// agent with the option durable.Agent, become activities:
//
//	support := agent.Must(agent.New[string](model, agent.Name("support"), agent.Tools(refund), durable.Agent()))
//
//	var handle = &temporal.Workflow[string, string]{
//		Name: "handle ticket",
//		Run: func(ctx context.Context, ticket string) (string, error) {
//			r, err := support.Run(ctx, ticket)
//			if p, ok := errors.AsType[*agent.Paused](err); ok {
//				decisions, err := temporal.Receive[agent.Decisions](ctx, "decisions") // a signal
//				…
//				r, err = support.Run(ctx, "", agent.Resume(p.Conversation, decisions))
//			}
//			…
//		},
//	}
//
//	w := worker.New(client, "support", worker.Options{})
//	handle.Register(w)
//	…
//	client.ExecuteWorkflow(ctx, options, "handle ticket", ticket)
//
// Workflows written directly for Temporal use a function like this as one of
// their parts with [Workflow.Call].
//
// # How it works
//
// Temporal separates workflow code, which is repeated from the history of the
// workflow and must not touch the outside world, from activities, which are
// registered functions that may run on another machine. A step however is a
// closure: it refers to a prompt, a model and tools that exist only in the
// memory of the process that made it. What such a closure needs cannot be sent
// to another machine, but it can be made again there, because a durable
// function does the same thing every time it is run with the same results of
// its steps.
//
// So a workflow has a single activity. Its input is the input of the function,
// the results of the steps that are finished, and the name of the one to do.
// The worker that gets it calls the function, answers the finished steps from
// the input, and when the function arrives at the step in question, really does
// it. The result is the result of the activity; the rest of the function is
// abandoned. The workflow itself only ever sees results.
//
// All workers of a task queue must therefore register the same version of the
// function, which Temporal calls for anyway; use its worker versioning when you
// change one that has unfinished workflows.
//
// # What to know
//
//   - The function is workflow code. Between steps it must not do anything
//     slow, random or visible from outside, nor use goroutines, channels and
//     timers of Go. The same goes for hooks, instructions and tool sets of agents;
//     what they load or look up belongs into a durable.Step. Parallel steps
//     come from agents, or from [Native] and a workflow of their own.
//   - An agent without the option durable.Agent would send its requests from
//     workflow code. Give the option to every agent.
//   - Use [Sleep] and [Receive] instead of the functions of the same name in
//     package durable, and [Native] for everything else Temporal offers.
//   - Deadlines set by the function, for example with agent.Timeout, are refused,
//     because they would expire at another time when the workflow is repeated.
//     Set timeouts in the options of the activities and of the workflow. The
//     timeouts of tools work.
//   - A tool runs entirely in one activity, including the agents it calls. If
//     one of those should wait for approvals, or if its steps should be
//     activities as well, wrap the tool in durable.Volatile: then it runs as
//     part of the workflow.
//   - The results of finished steps are part of the input of each step, so the
//     history of a workflow grows like that of a chat which sends all earlier
//     messages with each new one. Temporal limits a history to 50 MB and a
//     single input to 2 MB. converter.NewZlibCodec in the options of the client
//     reduces both by a lot. Very long workflows should continue as new, by
//     returning workflow.NewContinueAsNewError from [Native].
//   - A step that was interrupted is repeated, as activities are. durable.Key
//     returns an idempotency key for it.
package temporal

import (
	"context"
	"errors"
	"fmt"
	"time"
	"uuid"

	"go.temporal.io/sdk/activity"
	"go.temporal.io/sdk/temporal"
	"go.temporal.io/sdk/worker"
	"go.temporal.io/sdk/workflow"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
)

// Workflow is a durable function that runs on Temporal. Its input and output
// are encoded by the data converter of the client, as JSON unless configured
// otherwise.
type Workflow[In, Out any] struct {
	// Name is the workflow type. The activity type of its steps is the name
	// followed by ".step".
	Name string
	// Run does the work. See the package documentation for what it may do.
	Run func(ctx context.Context, in In) (Out, error)
	// Options returns the options for the activity of a step, given the name of
	// the step, such as "agent support/request#2" or "agent support/tool refund
	// call_1". A field that is zero gets its default: ten minutes for each
	// attempt, a heartbeat timeout of 30 seconds, after which the step of a
	// worker that has died is given to another, and up to ten attempts.
	Options func(step string) workflow.ActivityOptions
	// OnEvent is called in activities for what happens during a step, while it
	// happens: parts of a response as the model writes it, the start and the end
	// of a tool call, and what the tool emits. It is the way to show progress to
	// somebody, usually through a message broker. A step that is repeated emits its
	// events again. Setting OnEvent makes agents stream responses.
	//
	// The Event hooks of agents are of no use for that. They are called by the
	// workflow, once a step is finished and whenever it is repeated.
	OnEvent func(ctx context.Context, ev agent.Event)
}

// Register makes a worker able to run the workflow and its steps.
func (w *Workflow[In, Out]) Register(r worker.Registry) {
	r.RegisterWorkflowWithOptions(w.Call, workflow.RegisterOptions{Name: w.Name})
	r.RegisterActivityWithOptions(w.step, activity.RegisterOptions{Name: w.activity()})
}

func (w *Workflow[In, Out]) activity() string { return w.Name + ".step" }

// errCancelled is the cause of a context that ends because the workflow was
// cancelled. Temporal looks for its own error in what a workflow returns.
var errCancelled = fmt.Errorf("the workflow was cancelled: %w (%w)", temporal.NewCanceledError(), context.Canceled)

// Call runs the function as a part of a workflow that is written for Temporal.
// Any number of calls can run at the same time in one workflow. The worker needs
// [Workflow.Register] nevertheless.
func (w *Workflow[In, Out]) Call(ctx workflow.Context, in In) (Out, error) {
	var none Out
	var id string
	if err := workflow.SideEffect(ctx, func(workflow.Context) any { return uuid.NewV7().String() }).Get(&id); err != nil {
		return none, err
	}
	// Only the Go context tells the function that it is cancelled, so that it can
	// use steps to clean up with a context.WithoutCancel, as everywhere else.
	base, stop := workflow.NewDisconnectedContext(ctx)
	defer stop()
	run, cancel := context.WithCancelCause(context.Background())
	defer cancel(nil)
	workflow.Go(base, func(c workflow.Context) {
		_ = workflow.Await(c, func() bool { return ctx.Err() != nil || run.Err() != nil })
		cancel(errCancelled)
	})
	f := &flow{
		id: id, started: workflow.Now(ctx), run: run, current: base, done: map[string]entry{}, options: w.Options,
		activity: func(c workflow.Context, s stepInput) workflow.Future {
			return workflow.ExecuteActivity(c, w.activity(), s, in)
		},
	}
	return w.Run(durable.With(context.WithValue(run, stateKey{}, true), f, id), in)
}

type (
	stateKey  struct{} // set in all contexts of a workflow
	nativeKey struct{} // set for steps made with Native
	callerKey struct{} // the workflow.Context of such a step
)

// Native runs fn as a step in which everything that Temporal offers to a
// workflow can be used: child workflows, timers, signals, selectors, versions.
// fn is workflow code in the sense of Temporal. The context it gets ends when
// ctx does.
//
// Decide inside of fn what to do about a certain error. Steps that follow see
// only its message.
func Native[T any](ctx context.Context, name string, fn func(ctx workflow.Context) (T, error)) (T, error) {
	if ctx.Value(stateKey{}) == nil {
		var none T
		return none, errors.New("temporal: " + name + " needs a workflow of this package")
	}
	return durable.Step(context.WithValue(ctx, nativeKey{}, true), name, func(ctx context.Context) (T, error) {
		return fn(ctx.Value(callerKey{}).(workflow.Context))
	})
}

// Sleep waits, with a timer of Temporal.
func Sleep(ctx context.Context, d time.Duration) error {
	_, err := Native(ctx, "sleep", func(ctx workflow.Context) (struct{}, error) { return struct{}{}, workflow.Sleep(ctx, d) })
	return err
}

// Receive waits for a signal with the given name and returns what was sent with
// it. Signals are received in the order in which they were sent.
func Receive[T any](ctx context.Context, signal string) (T, error) {
	return Native(ctx, "receive "+signal, func(ctx workflow.Context) (T, error) {
		var out T
		var err error
		workflow.NewSelector(ctx).
			AddReceive(workflow.GetSignalChannel(ctx, signal), func(c workflow.ReceiveChannel, _ bool) { c.Receive(ctx, &out) }).
			AddReceive(ctx.Done(), func(workflow.ReceiveChannel, bool) { err = ctx.Err() }).
			Select(ctx)
		return out, err
	})
}
