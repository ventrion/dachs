package temporal_test

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	historypb "go.temporal.io/api/history/v1"
	"go.temporal.io/sdk/client"
	sdk "go.temporal.io/sdk/temporal"
	"go.temporal.io/sdk/testsuite"
	"go.temporal.io/sdk/worker"
	"go.temporal.io/sdk/workflow"
	"google.golang.org/protobuf/encoding/protojson"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/durable/temporal"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

var update = flag.Bool("update", false, "write the recorded histories")

// world counts what happens outside.
type world struct {
	mu   sync.Mutex
	done map[string]int
}

func (w *world) do(what string) int {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.done == nil {
		w.done = map[string]int{}
	}
	w.done[what]++
	return w.done[what]
}

type registrar interface{ Register(worker.Registry) }

// run executes a workflow on two workers, each with its own copy of everything
// as if they were on different machines, and returns its result as the client sees it.
func run(t *testing.T, s *server, define func() registrar, name string, onStart func(client.Client)) (string, error) {
	t.Helper()
	c := s.start(t)
	for range 2 {
		w := worker.New(c, "q", worker.Options{})
		define().Register(w)
		if err := w.Start(); err != nil {
			t.Fatal(err)
		}
		defer w.Stop()
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	e, err := c.ExecuteWorkflow(ctx, client.StartWorkflowOptions{ID: "id", TaskQueue: "q"}, name, "in")
	if err != nil {
		t.Fatal(err)
	}
	if onStart != nil {
		onStart(c)
	}
	var out string
	err = e.Get(ctx, &out)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.broken != "" {
		t.Fatal("a workflow task failed: ", s.broken)
	}
	return out, err
}

func results(p *llm.Prompt) string {
	var texts []string
	for _, part := range p.Messages[len(p.Messages)-1].(*llm.Request).Parts {
		switch part := part.(type) {
		case *llm.ToolResultPart:
			texts = append(texts, part.Text)
		case *llm.UserPart:
			texts = append(texts, "note")
		}
	}
	return strings.Join(texts, ",")
}

func said(parts ...llm.ResponsePart) *llm.Response {
	return &llm.Response{Parts: parts, Usage: llm.Usage{InputTokens: 10}}
}

// ticket is a workflow with most of what can be in one: parallel tool calls, of
// which one needs approval, an agent behind a tool, a request that fails once,
// steps of its own, a timer and signals.
func ticket(w *world) *temporal.Workflow[string, string] {
	model := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		n := len(p.Messages)
		times := w.do(fmt.Sprint("request ", n))
		switch n {
		case 1:
			return said(&llm.ToolCallPart{Tool: "pay", CallID: "1", Args: `{"n":1}`}, &llm.ToolCallPart{Tool: "count", CallID: "2", Args: `{"n":2}`}), nil
		case 3:
			if r := results(p); r != "paid 1,counted 2" {
				return nil, fmt.Errorf("got %q", r)
			}
			return said(&llm.ToolCallPart{Tool: "ask", CallID: "4", Args: `{"prompt":"why"}`}, &llm.ToolCallPart{Tool: "count", CallID: "3", Args: `{"n":3}`}), nil
		case 5:
			if times == 1 {
				return nil, &llm.APIError{Status: 503, Kind: llm.ErrOverloaded}
			}
		}
		return said(&llm.TextPart{Text: "done: " + results(p)}), nil
	})
	expert := agent.Must(agent.New[string](agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		w.do(fmt.Sprint("expert ", len(p.Messages)))
		if len(p.Messages) == 1 {
			return said(&llm.ToolCallPart{Tool: "look", CallID: "1", Args: `{}`}), nil
		}
		return said(&llm.TextPart{Text: "because " + results(p)}), nil
	}), agent.Name("expert"), durable.Agent(), agent.Tools(
		tool.New("look", "Look.", func(ctx context.Context, _ struct{}) (string, error) { w.do("look"); return "seen", nil }),
	)))
	type args struct {
		N int `json:"n"`
	}
	a := agent.Must(agent.New[string](model, durable.Agent(), agent.Tools(
		tool.New("pay", "Pay.", func(ctx context.Context, in args) (string, error) {
			if !tool.CallFrom(ctx).Approved {
				return "", tool.AskApproval(nil)
			}
			if durable.Key(ctx) == "" {
				return "", errors.New("no key")
			}
			w.do("pay")
			return fmt.Sprint("paid ", in.N), nil
		}),
		tool.New("count", "Count.", func(ctx context.Context, in args) (string, error) {
			w.do(fmt.Sprint("count ", in.N))
			run := agent.RunFrom(ctx)
			run.SetMeta("counted", in.N)
			var err error
			if in.N == 3 {
				_, err = run.Steer(llm.Text("a note"))
			}
			return fmt.Sprint("counted ", in.N), err
		}),
		durable.Volatile(expert.Tool("ask", "Ask.")),
	)))
	return &temporal.Workflow[string, string]{Name: "ticket", Run: func(ctx context.Context, in string) (string, error) {
		who, err := durable.Step(ctx, "look up", func(context.Context) (string, error) { w.do("look up"); return strings.ToUpper(in), nil })
		if err != nil {
			return "", err
		}
		r, err := a.Run(ctx, who)
		if p, ok := errors.AsType[*agent.Paused](err); ok {
			d, rerr := temporal.Receive[agent.Decisions](ctx, "decisions")
			if rerr != nil {
				return "", rerr
			}
			if len(p.Calls) != 1 || p.Calls[0].Tool != "pay" {
				return "", fmt.Errorf("paused for %v", p.Calls)
			}
			r, err = a.Run(ctx, "", agent.Resume(p.Conversation, d))
		}
		if err != nil {
			return "", err
		}
		if err := temporal.Sleep(ctx, 5*time.Millisecond); err != nil {
			return "", err
		}
		last, err := temporal.Receive[string](ctx, "last")
		return fmt.Sprint(who, " ", r.Output, " ", r.Usage.Requests, " ", r.Usage.ToolCalls, " ", r.Meta["counted"], " ", last), err
	}}
}

const ticketResult = "IN done: because seen,counted 3,note 4 4 3 bye"

func signal(t *testing.T) func(client.Client) {
	return func(c client.Client) {
		if err := errors.Join(
			c.SignalWorkflow(t.Context(), "id", "", "last", "bye"),
			c.SignalWorkflow(t.Context(), "id", "", "decisions", agent.Decisions{"1": agent.Approve()}),
		); err != nil {
			t.Error(err)
		}
	}
}

// TestCrash loses each answer that a worker gives to the server, once before and
// once after it has been recorded. As workers keep nothing between two tasks, this
// covers what can happen when they crash.
func TestCrash(t *testing.T) {
	w := &world{}
	whole := &server{}
	got, err := run(t, whole, func() registrar { return ticket(w) }, "ticket", signal(t))
	if err != nil || got != ticketResult {
		t.Fatalf("got %q, %v", got, err)
	}
	for what, n := range w.done {
		if want := map[bool]int{true: 2, false: 1}[what == "request 5"]; n != want { // which fails once
			t.Errorf("without a crash, %s happened %d times", what, n)
		}
	}
	for n := 1; n <= whole.answers; n++ {
		for _, keep := range []bool{false, true} {
			t.Run(fmt.Sprintf("%d of %d recorded=%v", n, whole.answers, keep), func(t *testing.T) {
				t.Parallel()
				w := &world{}
				s := &server{lose: n, keep: keep}
				got, err := run(t, s, func() registrar { return ticket(w) }, "ticket", signal(t))
				if err != nil || got != ticketResult {
					t.Fatalf("got %q, %v", got, err)
				}
				again := 0
				for what, n := range w.done {
					if what == "request 5" {
						n--
					}
					again += n - 1
				}
				if again > 1 || keep && again > 0 {
					t.Errorf("things happened again: %v", w.done)
				}
			})
		}
	}
}

// TestReplay replays histories recorded by an earlier version of this package,
// so that workflows survive its updates. Run it with -update to record them.
func TestReplay(t *testing.T) {
	const file = "testdata/ticket.json"
	if *update {
		s := &server{}
		if _, err := run(t, s, func() registrar { return ticket(&world{}) }, "ticket", signal(t)); err != nil {
			t.Fatal(err)
		}
		data, err := protojson.MarshalOptions{Multiline: true, Indent: " "}.Marshal(&historypb.History{Events: s.history})
		if err := errors.Join(err, os.MkdirAll("testdata", 0o777), os.WriteFile(file, data, 0o666)); err != nil {
			t.Fatal(err)
		}
	}
	w := &world{}
	r := worker.NewWorkflowReplayer()
	r.RegisterWorkflowWithOptions(ticket(w).Call, workflow.RegisterOptions{Name: "ticket"})
	if err := r.ReplayWorkflowHistoryFromJSONFile(quiet{}, file); err != nil {
		t.Error(err)
	}
	if len(w.done) > 0 {
		t.Errorf("replaying did %v", w.done)
	}

	other := &temporal.Workflow[string, string]{Name: "ticket", Run: func(ctx context.Context, in string) (string, error) {
		return in, temporal.Sleep(ctx, time.Second)
	}}
	r = worker.NewWorkflowReplayer()
	r.RegisterWorkflowWithOptions(other.Call, workflow.RegisterOptions{Name: "ticket"})
	if err := r.ReplayWorkflowHistoryFromJSONFile(quiet{}, file); err == nil {
		t.Error("another workflow fits the history as well")
	}
}

func TestErrors(t *testing.T) {
	w := &world{}
	check := func(what string, ok bool) error {
		if !ok {
			return errors.New(what)
		}
		return nil
	}
	flow := func() registrar {
		return &temporal.Workflow[string, string]{Name: "errors",
			Options: func(step string) workflow.ActivityOptions {
				return workflow.ActivityOptions{RetryPolicy: &sdk.RetryPolicy{MaximumAttempts: 2}, HeartbeatTimeout: 100 * time.Millisecond}
			},
			Run: func(ctx context.Context, in string) (string, error) {
				step := func(name string, err error) error {
					_, got := durable.Step(ctx, name, func(context.Context) (string, error) { w.do(name); return "", err })
					return got
				}
				var errs []error
				retry, ok := errors.AsType[*llm.RetryError](step("retry", llm.Retryf("again")))
				errs = append(errs, check("retry", ok && retry.Message == "again"))
				failure, ok := errors.AsType[*llm.FailureError](step("failure", fmt.Errorf("wrapped: %w", llm.Failf("no"))))
				errs = append(errs, check("failure", ok && failure.Message == "no"))
				pause, ok := errors.AsType[*tool.PauseError](step("pause", tool.AskApproval(map[string]any{"a": "b"})))
				errs = append(errs, check("pause", ok && pause.Meta["a"] == "b"))
				limit, ok := errors.AsType[*agent.LimitError](step("limit", &agent.LimitError{What: "requests", Limit: 1, Used: 2}))
				errs = append(errs, check("limit", ok && limit.What == "requests" && limit.Used == 2))
				api, ok := errors.AsType[*llm.APIError](step("refused", &llm.APIError{Status: 400, Kind: llm.ErrInvalidRequest}))
				errs = append(errs, check("refused", ok && errors.Is(api, llm.ErrInvalidRequest)))
				errs = append(errs, check("overloaded", errors.Is(step("overloaded", &llm.APIError{Status: 503, Kind: llm.ErrOverloaded, RetryAfter: time.Millisecond}), llm.ErrOverloaded)))
				errs = append(errs, check("final", step("final", sdk.NewNonRetryableApplicationError("over", "test", nil)) != nil))
				unknown, ok := errors.AsType[*durable.Error](step("unknown", errors.New("boom")))
				errs = append(errs, check("unknown", ok && unknown.Message == "boom"))
				return "", errors.Join(append(errs, errors.New("the end"))...)
			}}
	}
	_, err := run(t, &server{}, flow, "errors", nil)
	if app, ok := errors.AsType[*sdk.ApplicationError](err); !ok || !strings.HasSuffix(app.Message(), "the end") || strings.Contains(app.Message(), "\n") {
		t.Error(err)
	}
	for what, n := range w.done {
		if want := map[bool]int{true: 2, false: 1}[what == "overloaded" || what == "unknown"]; n != want {
			t.Errorf("%s was tried %d times", what, n)
		}
	}
}

func TestLimit(t *testing.T) {
	w := &world{}
	flow := func() registrar {
		a := agent.Must(agent.New[string](agenttest.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
			w.do("request")
			return said(&llm.ToolCallPart{Tool: "x", CallID: "1", Args: `{}`}), nil
		}), durable.Agent(), agent.Limit(agent.Limits{Requests: 2}),
			agent.Tools(tool.New("x", "X.", func(context.Context, struct{}) (string, error) { return "", nil }))))
		return &temporal.Workflow[string, string]{Name: "limit", Run: func(ctx context.Context, in string) (string, error) {
			_, err := a.Run(ctx, in)
			limit, ok := errors.AsType[*agent.LimitError](err)
			if !ok {
				return "", errors.Join(errors.New("no limit"), err)
			}
			return limit.Error(), nil
		}}
	}
	got, err := run(t, &server{}, flow, "limit", nil)
	if want := "limit of 2 requests exceeded (3)"; got != want || err != nil || w.done["request"] != 2 {
		t.Error(got, err, w.done)
	}
}

func TestCancel(t *testing.T) {
	w := &world{}
	started, stopped := make(chan struct{}, 2), make(chan error, 2)
	flow := func() registrar {
		a := agent.Must(agent.New[string](agenttest.Script(agenttest.Parts(agenttest.ToolCall("slow", `{}`), agenttest.ToolCall("slow", `{}`))), durable.Agent(),
			agent.Tools(tool.New("slow", "Slow.", func(ctx context.Context, _ struct{}) (string, error) {
				started <- struct{}{}
				<-ctx.Done()
				stopped <- ctx.Err()
				return "", ctx.Err()
			}))))
		return &temporal.Workflow[string, string]{Name: "cancel",
			Options: func(step string) workflow.ActivityOptions {
				return workflow.ActivityOptions{HeartbeatTimeout: 100 * time.Millisecond}
			},
			Run: func(ctx context.Context, in string) (string, error) {
				_, err := a.Run(ctx, in)
				if !errors.Is(err, context.Canceled) {
					return "", fmt.Errorf("not cancelled: %w", err)
				}
				if err := temporal.Sleep(ctx, time.Hour); !errors.Is(err, context.Canceled) {
					return "", fmt.Errorf("slept: %w", err)
				}
				for i := range 2 { // to clean up
					if _, err := durable.Step(context.WithoutCancel(ctx), fmt.Sprint("undo ", i), func(context.Context) (int, error) { return w.do(fmt.Sprint("undo ", i)), nil }); err != nil {
						return "", err
					}
				}
				return "", err
			}}
	}
	s := &server{}
	_, err := run(t, s, flow, "cancel", func(c client.Client) {
		<-started
		<-started
		if err := c.CancelWorkflow(t.Context(), "id", ""); err != nil {
			t.Error(err)
		}
		for range 2 {
			if err := <-stopped; !errors.Is(err, context.Canceled) {
				t.Error("a tool was stopped by", err)
			}
		}
	})
	if !sdk.IsCanceledError(err) || w.done["undo 0"] != 1 || w.done["undo 1"] != 1 {
		t.Error(err, w.done)
	}
}

func TestSiblings(t *testing.T) {
	// When one of two parallel calls ends the run, the other is cancelled, and
	// the workflow can go on with something else.
	flow := func() registrar {
		a := agent.Must(agent.New[string](agenttest.Script(agenttest.Parts(agenttest.ToolCall("fails", `{}`), agenttest.ToolCall("slow", `{}`))), durable.Agent(), agent.Tools(
			tool.New("fails", "Fails.", func(ctx context.Context, _ struct{}) (string, error) {
				return "", sdk.NewNonRetryableApplicationError("broken", "test", nil)
			}),
			tool.New("slow", "Slow.", func(ctx context.Context, _ struct{}) (string, error) { <-ctx.Done(); return "", ctx.Err() }),
		)))
		return &temporal.Workflow[string, string]{Name: "siblings",
			Options: func(string) workflow.ActivityOptions {
				return workflow.ActivityOptions{ScheduleToCloseTimeout: time.Minute, HeartbeatTimeout: 100 * time.Millisecond}
			},
			Run: func(ctx context.Context, in string) (string, error) {
				_, err := a.Run(ctx, in)
				return durable.Step(ctx, "after", func(context.Context) (string, error) { return fmt.Sprint("after: ", err), nil })
			}}
	}
	got, err := run(t, &server{}, flow, "siblings", nil)
	if want := "after: agent: tool fails: broken"; !strings.HasPrefix(got, want) || err != nil {
		t.Error(got, err)
	}
}

func TestEvents(t *testing.T) {
	var mu sync.Mutex
	var got []string
	flow := func() registrar {
		inner := agent.Must(agent.New[string](agenttest.Func(agenttest.Text("inner")), agent.Name("inner")))
		a := agent.Must(agent.New[string](agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			if len(p.Messages) == 1 {
				return said(&llm.ToolCallPart{Tool: "ask", CallID: "1", Args: `{"prompt":"x"}`}, &llm.ToolCallPart{Tool: "ask", CallID: "2", Args: `{"prompt":"y"}`}), nil
			}
			return said(&llm.TextPart{Text: "outer"}), nil
		}), durable.Agent(), agent.Tools(inner.Tool("ask", "Ask."))))
		return &temporal.Workflow[string, string]{Name: "events",
			OnEvent: func(ctx context.Context, ev agent.Event) {
				mu.Lock()
				defer mu.Unlock()
				switch ev := ev.(type) {
				case *llm.PartDelta:
					got = append(got, "delta")
				case *agent.ToolStarted:
					got = append(got, "started "+ev.CallID)
				case *agent.ToolFinished:
					got = append(got, "finished "+ev.Result.CallID)
				case *agent.Nested:
					if end, ok := ev.Event.(*llm.PartEnd); ok {
						got = append(got, fmt.Sprintf("nested %T", end.Part))
					}
				case *llm.PartEnd:
					got = append(got, fmt.Sprintf("%T", ev.Part))
				}
			},
			Run: func(ctx context.Context, in string) (string, error) {
				r, err := a.Run(ctx, in)
				if err != nil {
					return "", err
				}
				return r.Output, nil
			}}
	}
	if out, err := run(t, &server{}, flow, "events", nil); out != "outer" || err != nil {
		t.Fatal(out, err)
	}
	slices.Sort(got)
	got = slices.DeleteFunc(got, func(s string) bool { return s == "delta" })
	want := []string{"*llm.TextPart", "*llm.ToolCallPart", "*llm.ToolCallPart", "finished 1", "finished 2", "nested *llm.TextPart", "nested *llm.TextPart", "started 1", "started 2"}
	if !slices.Equal(got, want) {
		t.Errorf("got  %q\nwant %q", got, want)
	}
}

// TestSuite uses the test environment of the SDK, which skips time.
func TestSuite(t *testing.T) {
	w := &world{}
	a := agent.Must(agent.New[string](agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		return said(&llm.TextPart{Text: fmt.Sprint("request ", w.do(fmt.Sprint(p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Content[0])))}), nil
	}), durable.Agent()))
	part := &temporal.Workflow[string, string]{Name: "part", Run: func(ctx context.Context, in string) (string, error) {
		before, err := durable.Now(ctx)
		if err != nil {
			return "", err
		}
		if err := temporal.Sleep(ctx, 24*time.Hour); err != nil {
			return "", err
		}
		r, err := a.Run(ctx, in)
		if err != nil {
			return "", err
		}
		child, err := temporal.Native(ctx, "child", func(ctx workflow.Context) (out string, err error) {
			err = workflow.ExecuteChildWorkflow(ctx, "child", in).Get(ctx, &out)
			return out, err
		})
		if err != nil {
			return "", err
		}
		return durable.Step(ctx, "end", func(context.Context) (string, error) {
			if r.Messages()[0].(*llm.Request).Time.Before(before.Add(-time.Hour)) {
				return "", errors.New("time went back")
			}
			return r.Output + " " + child, nil
		})
	}}
	var suite testsuite.WorkflowTestSuite
	suite.SetLogger(quiet{})
	env := suite.NewTestWorkflowEnvironment()
	part.Register(env)
	env.RegisterWorkflowWithOptions(func(_ workflow.Context, in string) (string, error) { return "child " + in, nil }, workflow.RegisterOptions{Name: "child"})
	env.ExecuteWorkflow(func(ctx workflow.Context, in string) (string, error) {
		// Two at the same time, as a part of a workflow written for Temporal.
		var out [2]string
		var errs [2]error
		wg := workflow.NewWaitGroup(ctx)
		for i := range out {
			wg.Add(1)
			workflow.Go(ctx, func(ctx workflow.Context) {
				defer wg.Done()
				out[i], errs[i] = part.Call(ctx, fmt.Sprint(in, i))
			})
		}
		wg.Wait(ctx)
		return strings.Join(out[:], ", "), errors.Join(errs[:]...)
	}, "x")
	var got string
	if err := errors.Join(env.GetWorkflowError(), env.GetWorkflowResult(&got)); err != nil || got != "request 1 child x0, request 1 child x1" {
		t.Error(got, err)
	}
}

func TestRefused(t *testing.T) {
	silent := func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		if len(p.Messages) == 1 {
			return said(&llm.ToolCallPart{Tool: "x", CallID: "1", Args: `{"prompt":"p"}`}), nil
		}
		return said(&llm.TextPart{Text: "done"}), nil
	}
	type args struct {
		Prompt string `json:"prompt"`
	}
	x := func(fn func(context.Context, args) (string, error)) tool.Tool { return tool.New("x", "X.", fn) }
	call := func(x tool.Tool, opts ...agent.Option) func(context.Context, string) (string, error) {
		a := agent.Must(agent.New[string](agenttest.Func(silent), append(opts, durable.Agent(), agent.Tools(x))...))
		return func(ctx context.Context, in string) (string, error) {
			_, err := a.Run(ctx, in)
			return "", err
		}
	}
	asks := agent.Must(agent.New[string](agenttest.Script(agenttest.Call("y", `{}`)), agent.Tools(tool.New("y", "Y.", func(context.Context, struct{}) (string, error) { return "", tool.AskApproval(nil) }))))
	var times atomic.Int32
	for want, fn := range map[string]func(context.Context, string) (string, error){
		"did not get to the step": func(ctx context.Context, _ string) (string, error) {
			if times.Add(1) == 2 { // in the activity
				return "", nil
			}
			return durable.Step(ctx, "a", func(context.Context) (string, error) { return "", nil })
		},
		"deadline from workflow code": call(x(func(context.Context, args) (string, error) { return "", nil }), agent.Timeout(time.Hour)),
		"work that a tool leaves in the background": call(x(func(ctx context.Context, _ args) (string, error) {
			return "", agent.RunFrom(ctx).Go(ctx, func(context.Context) error { return nil })
		})),
		"waits for a decision": call(asks.Tool("x", "X.")),
		"not possible inside of a step": func(ctx context.Context, _ string) (string, error) {
			return durable.Step(ctx, "outer", func(ctx context.Context) (string, error) { return "", temporal.Sleep(ctx, 1) })
		},
	} {
		s := &server{}
		_, err := run(t, s, func() registrar {
			return &temporal.Workflow[string, string]{Name: "refused", Run: fn, Options: func(string) workflow.ActivityOptions {
				return workflow.ActivityOptions{RetryPolicy: &sdk.RetryPolicy{MaximumAttempts: 1}}
			}}
		}, "refused", nil)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: got %v", want, err)
		}
	}
	if err := temporal.Sleep(t.Context(), 1); err == nil {
		t.Error("sleeping outside of a workflow is possible")
	}
}

// TestNested interrupts an activity in the middle of an agent called by a tool.
func TestNested(t *testing.T) {
	w := &world{}
	flow := func() registrar {
		inner := agent.Must(agent.New[string](agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			if w.do(fmt.Sprint("inner ", len(p.Messages))); len(p.Messages) == 1 {
				return said(&llm.ToolCallPart{Tool: "y", CallID: "1", Args: `{}`}), nil
			}
			if w.done["inner 3"] == 1 {
				return nil, &llm.APIError{Status: 503, Kind: llm.ErrOverloaded}
			}
			return said(&llm.TextPart{Text: "inner"}), nil
		}), durable.Agent(), agent.Tools(tool.New("y", "Y.", func(context.Context, struct{}) (string, error) { w.do("y"); return "", nil }))))
		a := agent.Must(agent.New[string](agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			if len(p.Messages) == 1 {
				return said(&llm.ToolCallPart{Tool: "x", CallID: "1", Args: `{"prompt":"p"}`}), nil
			}
			return said(&llm.TextPart{Text: results(p)}), nil
		}), durable.Agent(), agent.Tools(inner.Tool("x", "X."))))
		return &temporal.Workflow[string, string]{Name: "nested", Run: func(ctx context.Context, in string) (string, error) {
			r, err := a.Run(ctx, in)
			if err != nil {
				return "", err
			}
			return fmt.Sprint(r.Output, " ", r.Usage.Requests), nil
		}}
	}
	got, err := run(t, &server{}, flow, "nested", nil)
	if got != "inner 4" || err != nil || w.done["inner 1"] != 1 || w.done["y"] != 1 || w.done["inner 3"] != 2 {
		t.Error(got, err, w.done)
	}
}
