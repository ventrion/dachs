package codemode

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"go.starlark.net/starlark"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// A program runs as the "model" of an agent of its own: where a model would
// write tool calls, the program says which ones it needs, and where a model
// would read the results, the program goes on with them. So everything that has
// to do with calls that wait for a person is left to package agent, and the
// conversation of this inner agent is the record of what has been done. When a
// run is resumed, the program is started again and gets the results that are
// recorded, until it arrives where it was.

// runner runs the programs of one run of an agent.
type runner struct {
	budget
	gate gate
	// allowed is asked before calls are made that have not been made before.
	allowed func(calls []*call) error
}

// execution is one program on its way.
type execution struct {
	*runner
	run       *agent.Run
	functions []function
	start     func(ctx context.Context) (*machine, error)

	machine *machine
	used    atomic.Int64 // steps of saved programs that the machine has not paid for yet
	record  []entry      // the calls so far, in the order in which the program made them
	seen    int          // messages that are in the record
	batch   []*call
	next    int // of the record, for the program
	done    bool
	err     error
}

// entry is a call in the conversation of the inner agent.
type entry struct {
	call   *llm.ToolCallPart
	result *llm.ToolResultPart
}

var errOverridden = errors.New("codemode: the program was not run, because a Request hook given with agent.Override has answered instead")

// execute runs a program as part of a tool call. If it returns an error, that
// is what the tool has to return.
func (r *runner) execute(ctx context.Context, code string, functions []function, vars map[string]jsontext.Value) (*execution, error) {
	run := agent.RunFrom(ctx)
	if run == nil {
		return nil, errors.New("codemode: programs can only be run by an agent")
	}
	if strings.TrimSpace(code) == "" {
		return nil, llm.Retryf("The program is empty.")
	}
	x := &execution{runner: r, run: run, functions: functions}
	limits := r.budget
	mine, _ := ctx.Value(shareKey{}).(*share)
	if mine != nil {
		limits.steps = mine.steps
	}
	x.start = func(ctx context.Context) (*machine, error) { return newMachine(ctx, code, functions, vars, limits) }
	defer func() {
		if x.machine != nil {
			x.machine.close()
			if mine != nil {
				mine.used.Add(int64(limits.steps - x.machine.left))
			}
		}
	}()
	program, err := agent.New[string](run.Model(),
		agent.WithRuntime(&innerRuntime{Runtime: run.Runtime(), prefix: tool.CallFrom(ctx).ID}),
		agent.Limit(agent.Limits{}),
		agent.ToolRetries(math.MaxInt),
		agent.Tools(x.tools()),
		agent.Use(agent.Hooks{
			Request: x.request,
			Event:   func(context.Context, agent.Event, func(agent.Event)) {}, // the calls have events of their own
		}),
	)
	if err != nil {
		return nil, fmt.Errorf("codemode: %w", err)
	}
	_, err = program.Nested(ctx, code)
	if e, ok := errors.AsType[*agent.RunError](err); ok {
		err = e.Err
	}
	switch {
	case err != nil:
		return nil, err
	case !x.done:
		return nil, errOverridden
	case x.err != nil:
		return nil, x.failure()
	}
	return x, nil
}

// innerRuntime is that of the agent, except that IDs can be asked for by several
// programs at the same time.
type innerRuntime struct {
	agent.Runtime
	prefix string
	ids    atomic.Int64
}

func (r *innerRuntime) NewID() string { return fmt.Sprintf("%s-%d", r.prefix, r.ids.Add(1)) }

// request answers in place of a model.
func (x *execution) request(ctx context.Context, p *llm.Prompt, _ agent.RequestFunc) (*llm.Response, error) {
	x.read(p.Messages)
	end := func(err error) (*llm.Response, error) {
		if ctx.Err() != nil {
			return nil, context.Cause(ctx)
		}
		x.done, x.err = true, err
		return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Done."}}}, nil
	}
	if x.machine == nil {
		m, err := x.start(ctx)
		if err != nil {
			if len(x.record) > 0 {
				err = &stopped{"It was interrupted and cannot go on, because its functions have changed."}
			}
			return end(err)
		}
		x.machine = m
	}
	_ = x.machine.pay(int(x.used.Swap(0))) // if that was too much, the program ends
	for {
		if x.batch == nil {
			if x.batch = x.machine.next(); x.batch == nil {
				return end(x.machine.err)
			}
		}
		if x.next == len(x.record) {
			if x.allowed != nil {
				if err := x.allowed(x.batch); err != nil {
					return end(err)
				}
			}
			resp := &llm.Response{FinishReason: llm.FinishToolCalls}
			for i, c := range x.batch {
				resp.Parts = append(resp.Parts, &llm.ToolCallPart{Tool: c.f.tool.Name, CallID: strconv.Itoa(x.next + i + 1), Args: c.args})
			}
			return resp, nil
		}
		for _, c := range x.batch {
			if x.next == len(x.record) || x.record[x.next].result == nil || x.record[x.next].call.Tool != c.f.tool.Name || x.record[x.next].call.Args != c.args {
				return end(&stopped{fmt.Sprintf("It was interrupted, and now that it goes on, it calls %s(%s) where it had made another call. So the functions or their results have changed.", c.f.name, brief(c.args))})
			}
			c.result = x.record[x.next].result
			x.next++
		}
		x.batch = nil
	}
}

// read completes the record with messages that have come since the last time.
func (x *execution) read(h llm.History) {
	for _, m := range h[x.seen:] {
		switch m := m.(type) {
		case *llm.Response:
			for _, c := range m.ToolCalls() {
				x.record = append(x.record, entry{call: c})
			}
		case *llm.Request:
			for _, p := range m.Parts {
				if r, ok := p.(*llm.ToolResultPart); ok {
					if n, err := strconv.Atoi(r.CallID); err == nil && n > 0 && n <= len(x.record) {
						r = new(*r)
						r.Text = strings.TrimSuffix(r.Text, "\n\nFix the problem and try again.") // it is not for programs
						x.record[n-1].result = r
					}
				}
			}
		}
	}
	x.seen = len(h)
}

// tools returns the tools of the inner agent, which call those of the outer one.
func (x *execution) tools() tool.Set {
	var list tool.List
	for _, f := range x.functions {
		t := tool.Raw(f.tool.Name, "", nil, x.call)
		t.Exclusive = f.tool.Exclusive
		list = append(list, t)
	}
	return list
}

func (x *execution) call(ctx context.Context, args jsontext.Value) (any, error) {
	call := tool.CallFrom(ctx)
	// The inner agent has counted the call as well.
	_ = agent.RunFrom(ctx).Spend(llm.Usage{ToolCalls: -1})
	var mine *share
	if slices.ContainsFunc(x.functions, func(f function) bool { return f.tool.Name == call.Tool && f.saved() }) {
		mine = x.share(ctx) // and no turn, since it waits for its own calls
	} else {
		if err := x.gate.enter(ctx, x.run.Runtime()); err != nil {
			return nil, err
		}
		defer x.gate.leave()
	}
	ctx = context.WithValue(ctx, shareKey{}, mine)
	if call.Approved {
		ctx = context.WithValue(ctx, consentKey{}, &consent{meta: call.Meta})
	}
	return x.run.Call(durable.Scope(ctx, "call "+call.ID), call.Tool, string(args))
}

// share is the part of a program's steps that a saved program it calls may use.
// So a program cannot get around its limit by calling others.
type share struct {
	steps int
	used  *atomic.Int64
}

type shareKey struct{}

// share divides the steps that are left among the calls that are made at the
// same time.
func (x *execution) share(ctx context.Context) *share {
	left := x.budget.steps
	if x.machine != nil { // or else the calls are those a person has decided about, and come first
		left = x.machine.left
	}
	calls := 1
	for _, m := range slices.Backward(agent.RunFrom(ctx).Messages()) {
		if r, ok := m.(*llm.Response); ok {
			calls = max(1, len(r.ToolCalls()))
			break
		}
	}
	return &share{left / calls, &x.used}
}

// consent is what a person has said about a call that a program makes.
type consent struct {
	meta map[string]any
	used atomic.Bool
}

type consentKey struct{}

// passConsent is an Args hook. The consent is for one call, and not for those
// that its tool makes in turn.
func passConsent(ctx context.Context, c *agent.ToolCall) error {
	if g, ok := ctx.Value(consentKey{}).(*consent); ok && g.used.CompareAndSwap(false, true) {
		c.Approved, c.Meta = true, g.meta
	}
	return nil
}

// gate limits how many calls are made at the same time.
type gate struct {
	mu      sync.Mutex
	free    int
	waiting map[chan struct{}]bool
}

func (g *gate) enter(ctx context.Context, rt agent.Runtime) error {
	wake := make(chan struct{}, 1)
	g.mu.Lock()
	if g.waiting == nil {
		g.waiting = map[chan struct{}]bool{}
	}
	g.waiting[wake] = true
	g.mu.Unlock()
	inside := false
	err := rt.Wait(ctx, wake, func() bool {
		g.mu.Lock()
		defer g.mu.Unlock()
		if !inside && g.free > 0 {
			g.free--
			inside = true
		}
		return inside
	})
	g.mu.Lock()
	delete(g.waiting, wake)
	g.mu.Unlock()
	if err != nil && inside {
		g.leave()
	}
	return err
}

func (g *gate) leave() {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.free++
	for wake := range g.waiting {
		select {
		case wake <- struct{}{}:
		default:
		}
	}
}

// failure tells the model why a program has failed and what it had done.
func (x *execution) failure() error {
	if signal, ok := errors.AsType[*llm.RetryError](x.err); ok { // it was not run at all
		return signal
	}
	var b strings.Builder
	reason := strings.TrimPrefix(x.err.Error(), "fail: ")
	if x.machine != nil && x.machine.dead != nil {
		reason = x.machine.dead.Error()
	}
	fmt.Fprintf(&b, "The program has failed: %s\n", cut(reason, 4000)) // a program can make it as long as it likes
	if x.machine != nil {
		b.WriteString(x.machine.trace(x.err))
	}
	if n := len(x.record); n > 0 {
		b.WriteString("\nBefore that it had made these calls. What they have done is not undone, so do not repeat those that change something:\n")
		const most = 20
		if n > most {
			fmt.Fprintf(&b, "(%d more)\n", n-most)
		}
		for i, c := range x.record {
			if i < n-most {
				continue
			}
			fmt.Fprintf(&b, "%d. %s(%s)", i+1, c.call.Tool, brief(c.call.Args))
			switch r := c.result; {
			case r == nil:
			case r.Outcome == llm.Succeeded || r.Outcome == "":
				b.WriteString(" returned " + preview(r.Text))
			default:
				b.WriteString(" failed: " + preview(r.Text))
			}
			b.WriteString("\n")
		}
	}
	if x.machine != nil {
		if out := x.machine.printed(); out != "" {
			b.WriteString("\nIt had printed:\n" + out)
		}
	}
	text := strings.TrimSpace(b.String())
	if c, ok := errors.AsType[*callError](x.err); ok && c.result.Outcome != llm.Retried {
		return &llm.FailureError{Message: text} // it is not a mistake in the program
	}
	return &llm.RetryError{Message: text}
}

// value is that of the last line, or of the variable result.
func (x *execution) value() (starlark.Value, error) {
	m := x.machine
	value := cmp.Or(m.globals[resultName], m.globals["result"], starlark.Value(starlark.None))
	if err := m.pay(deep(m.left, value)); err != nil {
		x.err = err
		return nil, x.failure()
	}
	return value, nil
}

// data is the result for another program.
func (x *execution) data() (tool.Result, error) {
	value, err := x.value()
	if err != nil {
		return tool.Result{}, err
	}
	b, err := encode(nil, value, 0)
	if err != nil {
		x.err = err
		return tool.Result{}, x.failure()
	}
	return tool.Result{Value: string(b), Files: x.files()}, nil
}

func (x *execution) files() (files []*llm.File) {
	for _, c := range x.record {
		files = append(files, c.result.Files...)
	}
	return files
}

// result is what the model reads when the program has done its work.
func (x *execution) result() (tool.Result, error) {
	m := x.machine
	value, err := x.value()
	if err != nil {
		return tool.Result{}, err
	}
	text := ""
	if value != starlark.None {
		if s, ok := value.(starlark.String); ok {
			text = strings.ToValidUTF8(string(s), "\uFFFD")
		} else if b, err := encode(nil, value, 0); err == nil {
			text = string(b)
		} else {
			text = value.String()
		}
		if len(text) > m.output {
			text = strings.ToValidUTF8(text[:m.output], "") + fmt.Sprintf("\n[%d more bytes are left out. Return only what you need: choose, count, summarize.]", len(text)-m.output)
		}
	}
	switch printed := m.printed(); {
	case printed != "" && text != "":
		text = printed + "\nResult: " + text
	case printed != "":
		text = printed
	case text == "":
		text = "The program is done. It has printed nothing, and its last line has no value."
	}
	return tool.Result{Value: text, Files: x.files()}, nil
}

func preview(text string) string { return cut(strings.Join(strings.Fields(cut(text, 1000)), " "), 300) }

func plural(n int, thing string) string {
	if n == 1 {
		return "one " + thing
	}
	return fmt.Sprintf("%d %ss", n, thing)
}

func (m *machine) printed() string {
	s := strings.ToValidUTF8(strings.TrimRight(m.out.String(), "\n"), "\uFFFD")
	if m.lost > 0 {
		s += fmt.Sprintf("\n[%d more bytes were printed but are left out.]", m.lost)
	}
	return s
}
