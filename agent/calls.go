package agent

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"time"
	"uuid"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// job is a tool call on its way to a result.
type job struct {
	call *llm.ToolCallPart
	tool tool.Tool

	approved bool
	meta     map[string]any
	args     jsontext.Value // replaces the arguments the model wrote
	repaired jsontext.Value // what became of arguments that were not JSON
	resume   *nestedResume

	counted bool         // towards the limits
	asked   *PendingCall // the last decision that was needed

	result  *llm.ToolResultPart
	pending *PendingCall
	err     error // ends the run
}

const (
	textDelivered = "Final result processed."
	textNotNeeded = "Not executed: the final result had already been delivered."
	textNotUsed   = "Not used, because another tool call of the same response has to be corrected first."
	textNews      = "Not processed yet, because there is new information. Take it into account and deliver the final result again."
	textDenied    = "The user declined this tool call."
	textTryAgain  = "\n\nFix the problem and try again."
)

// handleCalls executes the tool calls of a response and accepts output among
// them. Results are recorded in the order of the calls.
func (e *engine) handleCalls(resp *llm.Response, calls []*llm.ToolCallPart, answered []llm.RequestPart) (_ *llm.Request, err error) {
	results := map[string]llm.RequestPart{}
	for _, p := range answered {
		if r, ok := p.(*llm.ToolResultPart); ok {
			results[r.CallID] = r
		}
	}
	request := func() *llm.Request {
		req := &llm.Request{}
		for _, c := range calls {
			if r := results[c.CallID]; r != nil {
				req.Parts = append(req.Parts, r)
			}
		}
		return req
	}
	defer func() {
		if err != nil { // what is known stays known
			e.run.reopen(e.run.Messages(), request().Parts)
		}
	}()
	answer := func(c *llm.ToolCallPart, outcome llm.Outcome, text string) {
		results[c.CallID] = &llm.ToolResultPart{Tool: c.Tool, CallID: c.CallID, Outcome: outcome, Text: text, Time: e.runtime.Now()}
	}

	var outputs []*llm.ToolCallPart
	var jobs []*job
	tools := e.callable()
	for _, c := range calls {
		if results[c.CallID] != nil {
			continue
		}
		if e.out.named(c.Tool) != nil && e.toolNamed(tools, c.Tool) == nil {
			outputs = append(outputs, c)
			continue
		}
		j := &job{call: c}
		if t := e.toolNamed(tools, c.Tool); t != nil {
			j.tool = *t
		} else {
			j.tool = tool.Tool{Name: c.Tool}
			answerUnknown(j, tools, e.runtime.Now())
		}
		jobs = append(jobs, j)
	}

	next := &llm.Request{} // what is delivered besides the results
	accepted := false
	tryOutputs := func() error {
		for _, c := range outputs {
			switch {
			case accepted && e.end != EndExhaustively:
				answer(c, llm.Skipped, textNotNeeded)
				continue
			case len(next.Parts) > 0:
				answer(c, llm.Skipped, textNews)
				continue
			}
			k := e.out.named(c.Tool)
			o := &OutputCall{Name: k.name, CallID: c.CallID, Raw: c.Args, Attempt: e.outputTries + 1}
			produce := func(ctx context.Context, o *OutputCall) (any, error) { return k.value(ctx, o.Raw) }
			var err error
			if accepted {
				_, err = e.accept(e.ctx, o, produce)
			} else {
				err = e.offer(o, produce, next)
			}
			var goOn *KeepGoingError
			switch {
			case err == nil && len(next.Parts) > 0:
				answer(c, llm.Skipped, textNews)
			case err == nil:
				answer(c, llm.Succeeded, textDelivered)
				accepted = true
			case errors.As(err, &goOn):
				answer(c, llm.Skipped, goOn.Message)
			default:
				var failure *llm.FailureError
				retry := isRetry(err)
				if retry == nil && !errors.As(err, &failure) {
					return err
				}
				if retry != nil {
					answer(c, llm.Retried, retry.Error()+textTryAgain)
				} else {
					answer(c, failure.Outcome(), failure.Error())
				}
				if !accepted {
					e.emit(&ResponseRejected{Step: e.run.Step(), Response: resp, Reason: err.Error()})
					if err := e.countOutputRetry(err); err != nil {
						return err
					}
				}
			}
		}
		return nil
	}

	if e.end == EndEarly {
		if err := tryOutputs(); err != nil {
			return nil, err
		}
		if !accepted && len(outputs) == 0 && !slices.ContainsFunc(jobs, func(j *job) bool { return j.tool.External || j.tool.Approval || j.result != nil }) {
			if o, produce, err := e.plainOutput(resp); err == nil && produce != nil {
				accepted = e.offer(o, produce, next) == nil && e.finished
			}
		}
		if accepted {
			for _, j := range jobs {
				answer(j.call, llm.Skipped, textNotNeeded)
			}
			e.saveFinal(request())
			return nil, nil
		}
		outputs = nil
	}

	corrected, err := e.runJobs(jobs, results)
	if err != nil {
		return nil, err
	}
	if corrected {
		for _, c := range outputs {
			answer(c, llm.Skipped, textNotUsed)
		}
	} else if err := tryOutputs(); err != nil {
		return nil, err
	}
	if !accepted && e.submitted != nil {
		if refused, err := e.busy(next); err != nil {
			return nil, err
		} else if !refused {
			accepted = e.finish(*e.submitted)
		}
		e.submitted = nil
	}
	if accepted {
		e.saveFinal(request())
		return nil, nil
	}
	req := request()
	req.Parts = append(req.Parts, next.Parts...)
	return req, nil
}

// saveFinal records the results that belong to the last response, so that the
// history is complete and can be continued.
func (e *engine) saveFinal(req *llm.Request) {
	if len(req.Parts) == 0 {
		return
	}
	req.Time = e.runtime.Now()
	req.RunID, req.ConversationID = e.run.ID(), e.run.ConversationID()
	e.run.proceed(req)
}

func (e *engine) toolNamed(tools []tool.Tool, name string) *tool.Tool {
	if i := slices.IndexFunc(tools, func(t tool.Tool) bool { return t.Name == name }); i >= 0 {
		return &tools[i]
	}
	return nil
}

func answerUnknown(j *job, tools []tool.Tool, now time.Time) {
	names := make([]string, len(tools))
	for i, t := range tools {
		names[i] = t.Name
	}
	text := fmt.Sprintf("There is no tool named %q.", j.call.Tool)
	if len(names) > 0 {
		text += " Available tools: " + strings.Join(names, ", ") + "."
	}
	j.result = &llm.ToolResultPart{Tool: j.call.Tool, CallID: j.call.CallID, Outcome: llm.Retried, Text: text, Time: now}
}

// runJobs executes function tools and stores their results. It returns a
// [*Paused] error if some remain undecided, and reports whether the model has
// to correct a call.
func (e *engine) runJobs(jobs []*job, results map[string]llm.RequestPart) (corrected bool, err error) {
	err = e.work(jobs)
	corrected = e.collect(jobs, results)
	if err == nil {
		err = e.countRetries(jobs)
	}
	if waiting := pendingOf(jobs); err == nil && len(waiting) > 0 {
		err = &Paused{Calls: waiting, Conversation: Conversation{ID: e.run.ConversationID()}}
	}

	// Whoever continues the conversation needs to know what is open.
	open := slices.DeleteFunc(slices.Clone(jobs), func(j *job) bool { return j.result != nil })
	var pending []PendingCall
	for _, j := range open {
		if p := cmp.Or(j.pending, j.asked); p != nil {
			pending = append(pending, *p)
		}
	}
	var output jsontext.Value
	if len(open) > 0 && e.submitted != nil {
		var failed error
		if output, failed = jsonx.Marshal(*e.submitted); failed != nil {
			return corrected, fmt.Errorf("encoding the output: %w", failed)
		}
	}
	e.run.wait(pending, output)
	return corrected, err
}

// maxRounds is how often decisions about the calls of a response are asked for.
// Tools can need more than one, but not without end.
const maxRounds = 100

// work executes jobs, as far as that is possible without a decision by
// somebody who is not there.
func (e *engine) work(jobs []*job) error {
	for _, j := range jobs {
		if p, ok := e.pending[j.call.CallID]; ok && j.result == nil {
			delete(e.pending, p.CallID)
			j.pending, j.args = &p, p.Args
			if len(p.flatten()) == 0 { // the agent behind it has failed, not paused
				j.resume = &nestedResume{conversation: *p.Nested}
				j.pending, j.asked, j.approved = nil, &p, true
			}
		}
	}
	e.decide(jobs, e.decisions)
	for range maxRounds {
		if err := e.runReady(jobs); err != nil {
			return err
		}
		waiting := pendingOf(jobs)
		if len(waiting) == 0 {
			return nil
		}
		if err := e.ctx.Err(); err != nil {
			return err
		}
		e.emit(&CallsPending{Calls: waiting})
		decisions, err := e.askHooks(waiting)
		if err != nil {
			return err
		}
		if !e.decide(jobs, decisions) {
			return nil
		}
	}
	return fmt.Errorf("the calls of a response still need decisions after %d of them", maxRounds)
}

// pendingOf lists what somebody has to decide. Calls that agents behind a tool
// are waiting for take the place of the call to that tool.
func pendingOf(jobs []*job) []PendingCall {
	var calls []PendingCall
	for _, j := range jobs {
		if j.pending != nil {
			calls = append(calls, j.pending.flatten()...)
		}
	}
	return calls
}

// askHooks collects decisions, starting with the innermost hook.
func (e *engine) askHooks(calls []PendingCall) (Decisions, error) {
	all := Decisions{}
	for _, h := range slices.Backward(e.hooks) {
		if h.Paused == nil || len(calls) == 0 {
			continue
		}
		d, err := h.Paused(e.ctx, calls)
		if err != nil {
			return nil, err
		}
		calls = slices.DeleteFunc(slices.Clone(calls), func(c PendingCall) bool {
			decision, ok := d[c.CallID]
			if ok {
				all[c.CallID] = decision
			}
			return ok
		})
	}
	return all, nil
}

// decide applies decisions to pending calls. It reports whether there was one.
func (e *engine) decide(jobs []*job, decisions Decisions) bool {
	any := false
	for _, j := range jobs {
		if j.result != nil {
			continue
		}
		if j.pending != nil && j.pending.Nested != nil {
			inner := Decisions{}
			for id, d := range decisions {
				if rest, ok := strings.CutPrefix(id, j.call.CallID+"/"); ok {
					inner[rest] = d
				}
			}
			if len(inner) > 0 {
				j.resume = &nestedResume{conversation: *j.pending.Nested, decisions: inner}
				j.asked = j.pending
				j.pending, j.approved, any = nil, true, true
			}
			continue
		}
		d, ok := decisions[j.call.CallID]
		if !ok {
			continue
		}
		any = true
		if j.pending != nil {
			j.asked = j.pending
		}
		j.pending = nil
		done := func(outcome llm.Outcome, text string) {
			j.result = &llm.ToolResultPart{Tool: j.call.Tool, CallID: j.call.CallID, Outcome: outcome, Text: text, Time: e.runtime.Now()}
		}
		switch d.Action {
		case ActionApprove:
			if j.asked != nil && j.asked.Kind != tool.ForApproval {
				j.err = fmt.Errorf("call %s of %s cannot be approved: it waits for the %s", j.call.CallID, j.call.Tool, j.asked.Kind)
				continue
			}
			j.approved, j.meta = true, d.Meta
			if len(d.Args) > 0 {
				j.args = d.Args
			}
			continue
		case ActionDeny:
			done(llm.Denied, orDefault(d.Text, textDenied))
		case ActionAnswer:
			e.conclude(j, d.Result, nil)
		case ActionFail:
			done(llm.Failed, orDefault(d.Text, "The tool call failed."))
		case ActionRetry:
			done(llm.Retried, d.Text+textTryAgain)
		default:
			j.err = fmt.Errorf("decision about call %s has the unknown action %q", j.call.CallID, d.Action)
		}
		if j.result != nil {
			e.run.Emit(&ToolFinished{Result: j.result, Value: d.Result})
		}
	}
	return any
}

func orDefault(s, def string) string {
	if s == "" {
		return def
	}
	return s
}

// runReady executes the jobs that are neither finished nor waiting.
func (e *engine) runReady(jobs []*job) error {
	ready := slices.DeleteFunc(slices.Clone(jobs), func(j *job) bool { return j.result != nil || j.pending != nil || j.err != nil })
	if err := e.reserveCalls(ready); err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(e.ctx)
	defer cancel()
	for len(ready) > 0 {
		// A batch is either one exclusive call or all calls up to the next one.
		n := 1
		if !e.sequential && !ready[0].tool.Exclusive {
			for n < len(ready) && !ready[n].tool.Exclusive {
				n++
			}
		}
		g := &group{run: e.run}
		for _, j := range ready[:n] {
			g.start(ctx, func() {
				e.runJob(ctx, j)
				if j.err != nil {
					cancel() // the others need not finish
				}
			})
		}
		g.wait(ctx, e.flush)
		for _, j := range ready[:n] {
			if j.repaired != nil && j.call.Stub == "" {
				e.run.rewrite(j.call, string(j.repaired))
			}
		}
		ready = ready[n:]
		if slices.ContainsFunc(jobs, func(j *job) bool { return j.err != nil }) {
			break
		}
	}
	// A call that failed because another one had failed is not the reason.
	var first error
	for _, j := range jobs {
		if j.err != nil && (first == nil || errors.Is(first, context.Canceled) && !errors.Is(j.err, context.Canceled)) {
			first = j.err
		}
	}
	return first
}

// reserveCalls counts tool calls that are about to run.
func (e *engine) reserveCalls(ready []*job) error {
	n := 0
	for _, j := range ready {
		if !j.tool.External && j.resume == nil && !j.counted {
			j.counted = true
			n++
		}
	}
	return e.countCalls(n)
}

func (e *engine) countCalls(n int) error {
	if n == 0 {
		return nil
	}
	release, err := e.run.reserve(llm.Usage{ToolCalls: n})
	if err != nil {
		return err
	}
	e.run.spend(llm.Usage{ToolCalls: n})
	release()
	return nil
}

// runJob executes one call. It runs in the goroutine of the call.
func (e *engine) runJob(ctx context.Context, j *job) {
	e.triesMu.Lock()
	tries := e.toolTries[j.call.Tool]
	e.triesMu.Unlock()
	c := &ToolCall{ID: j.call.CallID, Tool: j.tool, Args: jsontext.Value(j.call.Args), Attempt: tries + 1, ByModel: true, Approved: j.approved, Meta: j.meta}
	if j.args != nil {
		c.Args = j.args
	}
	if j.resume != nil {
		ctx = context.WithValue(ctx, nestedResumeKey{}, j.resume)
	}
	start := e.runtime.Now()
	value, err := e.runTool(ctx, c)
	if !validJSON(j.call.Args) && c.Args.Kind() == '{' && c.Args.IsValid() {
		j.repaired = c.Args
	}

	if p := forwarded(err); p != nil {
		conv := p.Conversation
		j.pending = &PendingCall{CallID: c.ID, Tool: c.Tool.Name, Args: c.Args, Kind: tool.ForApproval, Nested: &conv}
		return
	}
	if p, ok := errors.AsType[*tool.PauseError](err); ok {
		j.pending = &PendingCall{CallID: c.ID, Tool: c.Tool.Name, Args: c.Args, Kind: p.Kind, Meta: p.Meta, External: p.Kind == tool.ForResult && c.Tool.External}
		return
	}
	if failed, ok := errors.AsType[*RunError](err); ok && failed.forwarded {
		// Whoever continues the conversation gets what the agent has done so far.
		conv := failed.Conversation
		j.asked = &PendingCall{CallID: c.ID, Tool: c.Tool.Name, Args: c.Args, Kind: tool.ForApproval, Nested: &conv}
	}
	e.conclude(j, value, err)
	if j.result != nil {
		e.run.Emit(&ToolFinished{Result: j.result, Value: value, Duration: since(e.runtime, start)})
	}
}

// conclude turns what a tool returned into what the model reads.
func (e *engine) conclude(j *job, value any, err error) {
	part := &llm.ToolResultPart{Tool: j.call.Tool, CallID: j.call.CallID, Time: e.runtime.Now()}
	var failure *llm.FailureError
	switch retry := isRetry(err); {
	case retry != nil:
		part.Outcome, part.Text = llm.Retried, retry.Error()+textTryAgain
	case errors.As(err, &failure):
		part.Outcome, part.Text = failure.Outcome(), failure.Error()
	case err != nil:
		j.err = &ToolError{Tool: j.call.Tool, CallID: j.call.CallID, Err: err}
		return
	default:
		r, text, err := tool.Render(value)
		if err != nil {
			j.err = &ToolError{Tool: j.call.Tool, CallID: j.call.CallID, Err: err}
			return
		}
		part.Text, part.Files, part.Meta = text, r.Files, r.Meta
		if r.Failed {
			part.Outcome = llm.Failed
		}
	}
	j.result = part
}

// runTool validates and executes a call, with all hooks. It runs in the
// goroutine of the call.
func (e *engine) runTool(ctx context.Context, c *ToolCall) (any, error) {
	ctx = context.WithValue(ctx, runKey{}, &Run{runState: e.run.runState, effects: &Effects{}})
	for _, h := range e.hooks {
		if h.Args != nil {
			if err := h.Args(ctx, c); err != nil {
				return nil, err
			}
		}
	}
	retries := e.retriesOf(c.Tool)
	ctx = tool.WithCall(ctx, tool.Call{
		ID: c.ID, Tool: c.Tool.Name, Attempt: c.Attempt, LastAttempt: c.Attempt > retries, Approved: c.Approved, Meta: c.Meta,
	})
	args, err := c.Tool.Validate(ctx, string(c.Args))
	if err != nil {
		return nil, err
	}
	c.Args = args
	if c.Tool.Approval && !c.Approved {
		return nil, tool.AskApproval(nil)
	}
	if c.Tool.External {
		return nil, tool.AwaitResult(nil)
	}
	e.run.Emit(&ToolStarted{CallID: c.ID, Tool: c.Tool.Name, Args: string(c.Args)})

	v, err := e.hookTool(func(ctx context.Context, c *ToolCall) (any, error) {
		limit := c.Tool.Timeout
		if limit == 0 {
			limit = e.toolTimeout
		}
		if limit <= 0 {
			return c.Tool.Handler(ctx, c.Args)
		}
		tctx, cancel := context.WithTimeout(ctx, limit)
		defer cancel()
		v, err := c.Tool.Handler(tctx, c.Args)
		if err != nil && tctx.Err() != nil && ctx.Err() == nil && errors.Is(err, context.DeadlineExceeded) {
			return nil, llm.Retryf("The call took longer than %v and was stopped.", limit)
		}
		return v, err
	})(ctx, c)

	if p, ok := errors.AsType[*Paused](err); ok && !p.forwarded {
		return nil, fmt.Errorf("an agent it called is waiting for a decision, which only tools made with Agent.Tool can pass on (%v)", p)
	}
	return v, err
}

func (e *engine) retriesOf(t tool.Tool) int {
	if t.Retries != nil {
		return *t.Retries
	}
	return e.toolRetries
}

// collect stores results and reports whether one of them asks for a correction.
func (e *engine) collect(jobs []*job, results map[string]llm.RequestPart) (corrected bool) {
	for _, j := range jobs {
		if j.result != nil {
			results[j.call.CallID] = j.result
			corrected = corrected || j.result.Outcome == llm.Retried
		}
	}
	return corrected
}

// countRetries gives up when a tool was called wrongly too often in a row.
// Several wrong calls in one response count as one.
func (e *engine) countRetries(jobs []*job) error {
	e.triesMu.Lock()
	defer e.triesMu.Unlock()
	wrong := map[string]*job{}
	for _, j := range jobs {
		if j.result != nil && j.result.Outcome == llm.Retried {
			wrong[j.call.Tool] = j
		}
	}
	for _, j := range jobs {
		name := j.call.Tool
		if j.result == nil {
			continue
		}
		if wrong[name] == nil {
			delete(e.toolTries, name)
			continue
		}
		if wrong[name] != j {
			continue
		}
		e.toolTries[name]++
		if max := e.retriesOf(j.tool); e.toolTries[name] > max {
			return &RetriesError{Tool: name, Retries: max, Err: errors.New(strings.TrimSuffix(j.result.Text, textTryAgain))}
		}
	}
	return nil
}

// callFromTool calls a tool on behalf of another one. c has what is special
// about the call.
func (e *engine) callFromTool(ctx context.Context, c *ToolCall, name string) (any, error) {
	t := e.toolNamed(e.run.Tools(), name)
	if t == nil {
		return nil, fmt.Errorf("no tool named %q", name)
	}
	if err := e.countCalls(1); err != nil {
		return nil, err
	}
	c.ID, c.Tool = uuid.NewV7().String(), *t
	j := &job{call: &llm.ToolCallPart{Tool: name, CallID: c.ID, Args: string(c.Args)}, tool: *t}
	start := e.runtime.Now()
	v, err := e.runTool(ctx, c)
	e.conclude(j, v, err)
	if j.result != nil {
		e.run.Emit(&ToolFinished{Result: j.result, Value: v, Duration: since(e.runtime, start)})
	}
	return v, err
}

// perform executes a call of a model that a hook talks to; see [Run.Perform].
func (e *engine) perform(ctx context.Context, call *llm.ToolCallPart) (*llm.ToolResultPart, error) {
	j := &job{call: call}
	tools := e.callable()
	t := e.toolNamed(tools, call.Tool)
	if t == nil {
		answerUnknown(j, tools, e.runtime.Now())
		return j.result, nil
	}
	j.tool = *t
	if err := e.reserveCalls([]*job{j}); err != nil {
		return nil, err
	}
	for range maxRounds {
		e.runJob(ctx, j)
		if j.pending == nil {
			break
		}
		waiting := pendingOf([]*job{j})
		e.run.Emit(&CallsPending{Calls: waiting})
		decisions, err := e.askHooks(waiting)
		if err != nil {
			return nil, err
		}
		if !e.decide([]*job{j}, decisions) {
			return nil, &Paused{Calls: waiting, Conversation: Conversation{ID: e.run.ConversationID()}}
		}
		if j.result != nil || j.err != nil {
			break
		}
	}
	if j.err == nil && j.result == nil {
		j.err = fmt.Errorf("call %s of %s still needs decisions after %d of them", call.CallID, call.Tool, maxRounds)
	}
	if j.err == nil {
		j.err = e.countRetries([]*job{j})
	}
	return j.result, j.err
}

func validJSON(s string) bool { return jsontext.Value(s).IsValid() }

// flatten lists what a pending call is waiting for.
func (c PendingCall) flatten() []PendingCall {
	if c.Nested == nil {
		return []PendingCall{c}
	}
	var out []PendingCall
	for _, p := range c.Nested.Pending {
		for _, f := range p.flatten() {
			f.CallID = c.CallID + "/" + f.CallID
			if f.Agent == "" {
				f.Agent = c.Agent
			}
			out = append(out, f)
		}
	}
	return out
}

// forwarded returns the pause of an agent behind a tool, which its caller
// takes part in.
func forwarded(err error) *Paused {
	if p, ok := errors.AsType[*Paused](err); ok && p.forwarded {
		return p
	}
	return nil
}

// nestedResume tells a tool made with [Agent.Tool] to go on where the agent
// behind it has paused.
type nestedResume struct {
	conversation Conversation
	decisions    Decisions
	used         atomic.Bool
}

type nestedResumeKey struct{}
