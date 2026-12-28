package dbos_test

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	sdk "github.com/dbos-inc/dbos-transact-golang/dbos"
	_ "github.com/dbos-inc/dbos-transact-golang/dbos/driver/sqlite"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/durable/dbos"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// TestMain turns the test program into the one that crashes; see TestCrash.
func TestMain(m *testing.M) {
	if dir := os.Getenv("DACHS_TEST_DIR"); dir != "" {
		if err := child(dir, os.Getenv("DACHS_TEST_CRASH")); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// world records what happens outside in a file, and lets the process die before
// or after something happens.
type world struct {
	mu    sync.Mutex
	log   string
	left  int // things to do before the crash, 0 for never
	after bool
}

func (w *world) do(what string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.left--
	if w.left == 0 && !w.after {
		os.Exit(3)
	}
	f, err := os.OpenFile(w.log, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o666)
	if err == nil {
		_, err = fmt.Fprintln(f, what)
	}
	if err := errors.Join(err, f.Close()); err != nil {
		panic(err)
	}
	if w.left == 0 {
		os.Exit(3)
	}
}

func (w *world) done() map[string]int {
	data, _ := os.ReadFile(w.log)
	out := map[string]int{}
	for line := range strings.Lines(string(data)) {
		out[strings.TrimSpace(line)]++
	}
	return out
}

func open(ctx context.Context, dir string) (sdk.Context, error) {
	return sdk.NewContext(ctx, sdk.Config{
		AppName: "test", DatabaseURL: "sqlite:" + filepath.Join(dir, "db.sqlite"), ApplicationVersion: "1", ExecutorID: "test",
		Logger: slog.New(slog.DiscardHandler),
	})
}

const ticketResult = "IN done: because seen,counted 3,note 4 4 3 bye"

// child runs the workflow, or continues it if it has been started before.
func child(dir, crash string) error {
	app, err := open(context.Background(), dir)
	if err != nil {
		return err
	}
	w := &world{log: filepath.Join(dir, "log")}
	if n, ok := strings.CutPrefix(crash, "after "); ok {
		w.after, crash = true, n
	}
	w.left, _ = strconv.Atoi(crash)
	flow := ticket(w)
	sdk.RegisterWorkflow(app, flow, sdk.WithWorkflowName("ticket"))
	if err := app.Launch(); err != nil {
		return err
	}
	handle, err := sdk.RunWorkflow(app, flow, "in", sdk.WithWorkflowID("id"))
	if err != nil {
		return err
	}
	if _, err := os.Stat(filepath.Join(dir, "sent")); err != nil {
		if err := errors.Join(
			sdk.Send(app, "id", "bye", "last"),
			sdk.Send(app, "id", agent.Decisions{"1": agent.Approve()}, "decisions"),
			os.WriteFile(filepath.Join(dir, "sent"), nil, 0o666),
		); err != nil {
			return err
		}
	}
	got, err := handle.GetResult()
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "result"), []byte(got), 0o666)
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

func said(parts ...llm.ResponsePart) *llm.Response { return &llm.Response{Parts: parts} }

// ticket is a workflow with most of what can be in one: steps of DBOS and of
// its own, parallel tool calls, of which one needs approval, an agent behind a
// tool, and messages.
func ticket(w *world) sdk.Workflow[string, string] {
	model := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		n := len(p.Messages)
		w.do(fmt.Sprint("request ", n))
		switch n {
		case 1:
			return said(&llm.ToolCallPart{Tool: "pay", CallID: "1", Args: `{"n":1}`}, &llm.ToolCallPart{Tool: "count", CallID: "2", Args: `{"n":2}`}), nil
		case 3:
			if r := results(p); r != "paid 1,counted 2" {
				return nil, fmt.Errorf("got %q", r)
			}
			return said(&llm.ToolCallPart{Tool: "ask", CallID: "4", Args: `{"prompt":"why"}`}, &llm.ToolCallPart{Tool: "count", CallID: "3", Args: `{"n":3}`}), nil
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
	return func(ctx sdk.Context, in string) (string, error) {
		step := func(name, out string) (string, error) {
			return sdk.RunAsStep(ctx, func(context.Context) (string, error) { w.do(name); return out, nil }, sdk.WithStepName(name))
		}
		who, err := step("look up", strings.ToUpper(in))
		if err != nil {
			return "", err
		}
		answer, err := dbos.Run(ctx, func(ctx context.Context) (string, error) {
			r, err := a.Run(ctx, who)
			if p, ok := errors.AsType[*agent.Paused](err); ok {
				d, rerr := dbos.Receive[agent.Decisions](ctx, "decisions")
				if rerr != nil {
					return "", rerr
				}
				r, err = a.Run(ctx, "", agent.Resume(p.Conversation, d))
			}
			if err != nil {
				return "", err
			}
			return fmt.Sprint(r.Output, " ", r.Usage.Requests, " ", r.Usage.ToolCalls, " ", r.Meta["counted"]), durable.Sleep(ctx, time.Millisecond)
		})
		if err != nil {
			return "", err
		}
		if _, err := step("between", ""); err != nil {
			return "", err
		}
		last, err := dbos.Run(ctx, func(ctx context.Context) (string, error) { return dbos.Receive[string](ctx, "last") })
		return fmt.Sprint(who, " ", answer, " ", last), err
	}
}

// TestCrash runs the workflow in a process that dies before or after each thing
// it does, and then in another one that continues it.
func TestCrash(t *testing.T) {
	program, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	run := func(t *testing.T, dir, crash string) {
		t.Helper()
		c := exec.CommandContext(t.Context(), program)
		c.Env = append(os.Environ(), "DACHS_TEST_DIR="+dir, "DACHS_TEST_CRASH="+crash, "GORACE=exitcode=66")
		out, err := c.CombinedOutput()
		if e, ok := errors.AsType[*exec.ExitError](err); crash != "" && ok && e.ExitCode() == 3 {
			return
		}
		if err != nil || crash != "" {
			t.Fatalf("%v (crash %q)\n%s", err, crash, out)
		}
		if got, err := os.ReadFile(filepath.Join(dir, "result")); string(got) != ticketResult {
			t.Errorf("got %q, %v", got, err)
		}
	}
	dir := t.TempDir()
	run(t, dir, "")
	all := (&world{log: filepath.Join(dir, "log")}).done()
	things := 0
	for what, n := range all {
		if things += n; n != 1 {
			t.Errorf("without a crash, %s happened %d times", what, n)
		}
	}
	if things != 11 {
		t.Errorf("did %v", all)
	}
	for n := 1; n <= things; n++ {
		for _, when := range []string{"", "after "} {
			t.Run(when+strconv.Itoa(n), func(t *testing.T) {
				t.Parallel()
				dir := t.TempDir()
				run(t, dir, when+strconv.Itoa(n))
				run(t, dir, "")
				done, again := (&world{log: filepath.Join(dir, "log")}).done(), 0
				for _, n := range done {
					again += n - 1
				}
				// A crash can hit two tool calls that run at the same time.
				if again > 2 || len(done) != len(all) {
					t.Errorf("things happened again: %v", done)
				}
			})
		}
	}
}

// launch starts an application with one workflow.
func launch(t *testing.T, flow sdk.Workflow[string, string]) sdk.Context {
	t.Helper()
	app, err := open(t.Context(), t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	sdk.RegisterWorkflow(app, flow, sdk.WithWorkflowName("flow"))
	if err := app.Launch(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := sdk.Shutdown(app, 10*time.Second); err != nil {
			t.Error(err)
		}
	})
	return app
}

// TestReplay compares what a workflow sees when it runs and when it is repeated.
func TestReplay(t *testing.T) {
	var mu sync.Mutex
	done := map[string]int{}
	count := func(what string) { mu.Lock(); defer mu.Unlock(); done[what]++ }
	limited := agent.Must(agent.New[string](agenttest.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
		count("request")
		return said(&llm.ToolCallPart{Tool: "x", CallID: "1", Args: `{}`}), nil
	}), durable.Agent(), agent.Name("limited"), agent.Limit(agent.Limits{Requests: 2}),
		agent.Tools(tool.New("x", "X.", func(context.Context, struct{}) (string, error) { return "", nil }))))
	siblings := agent.Must(agent.New[string](agenttest.Func(agenttest.Parts(agenttest.ToolCall("slow", `{}`), agenttest.ToolCall("fails", `{}`))), durable.Agent(), agent.Name("siblings"), agent.Tools(
		tool.New("fails", "Fails.", func(ctx context.Context, _ struct{}) (string, error) { count("fails"); return "", errors.New("broken") }),
		tool.New("slow", "Slow.", func(ctx context.Context, _ struct{}) (string, error) { <-ctx.Done(); return "", ctx.Err() }),
	)))
	asks := agent.Must(agent.New[string](agenttest.Func(agenttest.Call("y", `{}`)), agent.Tools(tool.New("y", "Y.", func(context.Context, struct{}) (string, error) { return "", tool.AskApproval(nil) }))))
	outer := agent.Must(agent.New[string](agenttest.Func(agenttest.Call("x", `{"prompt":"p"}`)), durable.Agent(), agent.Name("outer"), agent.Tools(asks.Tool("x", "X."))))
	flow := func(ctx sdk.Context, in string) (string, error) {
		out, err := dbos.Run(ctx, func(ctx context.Context) (string, error) {
			var out []string
			step := func(name string, err error) error {
				_, got := durable.Step(ctx, name, func(context.Context) (string, error) { count(name); return "", err })
				return got
			}
			retry, ok := errors.AsType[*llm.RetryError](step("retry", llm.Retryf("again")))
			out = append(out, fmt.Sprint(ok, retry))
			failure, ok := errors.AsType[*llm.FailureError](step("failure", llm.Failf("no")))
			out = append(out, fmt.Sprint(ok, failure))
			out = append(out, fmt.Sprint(errors.Is(step("overloaded", &llm.APIError{Status: 503, Kind: llm.ErrOverloaded}), llm.ErrOverloaded)))
			_, err := limited.Run(ctx, in)
			limit, ok := errors.AsType[*agent.LimitError](err)
			out = append(out, fmt.Sprint(ok, limit))
			_, err = siblings.Run(ctx, in)
			out = append(out, fmt.Sprint(err))
			_, err = outer.Run(ctx, in)
			out = append(out, fmt.Sprint(strings.Contains(fmt.Sprint(err), "durable.Volatile")))
			_, err = durable.Step(ctx, "outer", func(ctx context.Context) (string, error) { return dbos.Receive[string](ctx, "x") })
			out = append(out, fmt.Sprint(err))
			return strings.Join(out, "\n"), nil
		})
		if err != nil {
			return "", err
		}
		return sdk.RunAsStep(ctx, func(context.Context) (string, error) { return out, nil }, sdk.WithStepName("end"))
	}
	app := launch(t, flow)
	first, err := sdk.RunWorkflow(app, flow, "in", sdk.WithWorkflowID("id"))
	if err != nil {
		t.Fatal(err)
	}
	want, err := first.GetResult()
	if err != nil || strings.Contains(want, "false") || !strings.Contains(want, "limit of 2 requests exceeded (3)") || !strings.Contains(want, "tool fails: broken") {
		t.Fatal(want, err)
	}
	steps, err := sdk.GetWorkflowSteps(app, "id")
	if err != nil {
		t.Fatal(err)
	}
	before := maps.Clone(done)
	repeat := func(id string, from int) {
		h, err := sdk.ForkWorkflow[string](app, sdk.ForkWorkflowInput{OriginalWorkflowID: id, StartStep: uint(from)})
		if err != nil {
			t.Error(err)
			return
		}
		if got, err := h.GetResult(); got != want || err != nil {
			t.Errorf("when repeated from step %d: %v\n%s\nand first\n%s", from, err, got, want)
		}
	}
	repeat("id", len(steps)-1)
	if !maps.Equal(done, before) {
		t.Errorf("did %v, and with the repetitions %v", before, done)
	}
	var wg sync.WaitGroup
	for from := range len(steps) - 1 {
		wg.Go(func() { repeat("id", from) })
	}
	wg.Wait()
}

// TestShutdown ends the application twice while one of two parallel steps is
// done and the other one is not.
func TestShutdown(t *testing.T) {
	dir := t.TempDir()
	var fast, slow, attempt int
	var blocked chan struct{}
	flow := func(ctx sdk.Context, in string) (string, error) {
		return dbos.Run(ctx, func(ctx context.Context) (string, error) {
			second := make(chan string, 1)
			started := make(chan struct{})
			go func() {
				out, _ := durable.Step(ctx, "slow", func(ctx context.Context) (string, error) {
					slow++
					close(started)
					if attempt < 3 {
						<-ctx.Done()
						return "", ctx.Err()
					}
					return "slow", nil
				})
				second <- out
			}()
			<-started
			out, err := durable.Step(ctx, "fast", func(context.Context) (string, error) { fast++; return "fast", nil })
			if err != nil {
				return "", err
			}
			close(blocked)
			return out + " " + <-second, ctx.Err()
		})
	}
	for attempt = 1; attempt <= 3; attempt++ {
		blocked = make(chan struct{})
		app, err := open(t.Context(), dir)
		if err != nil {
			t.Fatal(err)
		}
		sdk.RegisterWorkflow(app, flow, sdk.WithWorkflowName("flow"))
		if err := app.Launch(); err != nil {
			t.Fatal(err)
		}
		h, err := sdk.RunWorkflow(app, flow, "in", sdk.WithWorkflowID("id"))
		if err != nil {
			t.Fatal(err)
		}
		<-blocked
		if attempt == 3 {
			if got, err := h.GetResult(); got != "fast slow" || err != nil {
				t.Error(got, err)
			}
		}
		if err := sdk.Shutdown(app, 10*time.Second); err != nil {
			t.Error(err)
		}
	}
	if fast != 1 || slow != 3 {
		t.Errorf("the fast step was done %d times, the slow one %d times", fast, slow)
	}
}

func TestCancel(t *testing.T) {
	started, stopped := make(chan struct{}), make(chan error, 1)
	a := agent.Must(agent.New[string](agenttest.Func(agenttest.Call("slow", `{}`)), durable.Agent(), agent.Tools(
		tool.New("slow", "Slow.", func(ctx context.Context, _ struct{}) (string, error) {
			close(started)
			<-ctx.Done()
			stopped <- ctx.Err()
			return "", ctx.Err()
		}))))
	flow := func(ctx sdk.Context, in string) (string, error) {
		return dbos.Run(ctx, func(ctx context.Context) (string, error) {
			_, err := a.Run(ctx, in)
			return "", err
		})
	}
	app := launch(t, flow)
	ctx, cancel := sdk.WithTimeout(app, time.Hour)
	defer cancel()
	h, err := sdk.RunWorkflow(ctx, flow, "in", sdk.WithWorkflowID("id"))
	if err != nil {
		t.Fatal(err)
	}
	<-started
	cancel()
	if err := <-stopped; !errors.Is(err, context.Canceled) {
		t.Error("the tool was stopped by", err)
	}
	if _, err := h.GetResult(); !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
	h, err = sdk.RetrieveWorkflow[string](app, "id")
	if err != nil {
		t.Fatal(err)
	}
	if s, err := h.GetStatus(); err != nil || s.Status != sdk.WorkflowStatusCancelled {
		t.Error(s.Status, err)
	}
}

func TestOutside(t *testing.T) {
	app, err := open(t.Context(), t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := dbos.Run(app, func(context.Context) (int, error) { return 1, nil }); err == nil {
		t.Error("Run needs no workflow")
	}
	if _, err := dbos.Receive[int](t.Context(), "x"); err == nil {
		t.Error("Receive needs no workflow")
	}
}
