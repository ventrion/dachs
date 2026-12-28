package agent

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// engine executes one run. Its methods are called by the goroutine that
// consumes the run, except where noted.
type engine struct {
	*Setup
	// sink receives events. It is nil if nobody listens, and returns false when
	// the listener has gone.
	sink    func(Event) bool
	stopped bool
	emitter func(Event)

	mode        llm.OutputMode // of the last request
	pending     map[string]PendingCall
	toolTries   map[string]int
	triesMu     sync.Mutex // calls of a model that a hook talks to can overlap
	outputTries int
	deliveries  int           // how often the queue was looked at
	partial     *llm.Response // what has arrived of a response that failed

	finished  bool // a final output was accepted
	output    any
	submitted *any // by a tool; becomes the output once all tools have returned
}

// errStopped ends a run whose stream is no longer read.
var errStopped = errors.New("the stream was closed before the run ended")

// begin prepares a run. The options are applied here, so that what is wrong
// with them is reported before anything else happens.
func begin(ctx context.Context, prompt string, opts []Option) (*engine, context.CancelFunc, error) {
	run := &Run{runState: &runState{prompt: prompt, parent: RunFrom(ctx), runtime: defaultRuntime{}, wake: make(chan struct{}, 1)}}
	ctx, cancel := context.WithCancelCause(ctx)
	run.ctx, run.cancel = ctx, cancel
	run.tasks.run = run
	release := func() { cancel(context.Canceled) }
	ctx = context.WithValue(ctx, runKey{}, run)

	if o, _ := ctx.Value(overrideKey{}).([]Option); o != nil {
		opts = append(slices.Clip(opts), o...)
	}
	s, err := setup(ctx, run, opts)
	e := &engine{Setup: s, toolTries: map[string]int{}, pending: map[string]PendingCall{}}
	if err != nil {
		run.cleanUp()
		e.Setup = &Setup{run: run, ctx: ctx, runtime: run.runtime}
		return e, release, err
	}
	run.agent, run.limits = s.name, s.limits
	run.mu.Lock()
	c := s.conversation
	run.conversationID, run.before = c.ID, c.Usage
	run.messages, run.pending, run.output = slices.Clone(c.Messages), c.Pending, c.Output // even if the run does not get far
	for _, m := range c.Queued {
		run.queue = append(run.queue, queued{id: m.ID, parts: m.Request.Parts, idle: m.Idle})
	}
	run.mu.Unlock()
	for _, p := range s.conversation.Pending {
		e.pending[p.CallID] = p
	}
	if s.timeout > 0 {
		var stop context.CancelFunc
		s.ctx, stop = context.WithTimeoutCause(s.ctx, s.timeout, fmt.Errorf("run timed out after %v: %w", s.timeout, context.DeadlineExceeded))
		release = func() { stop(); cancel(context.Canceled) }
	}
	return e, release, nil
}

// execute runs the agent and returns its output. A run ends in one of three
// ways: with an output, with a *Paused, or with a *RunError.
func (e *engine) execute(sink func(Event) bool) (any, error) {
	e.sink = sink
	returned := false
	defer func() {
		if !returned { // a tool or a hook has panicked
			e.run.cancel(errors.New("something has panicked"))
			e.run.tasks.await(e.ctx)
			e.run.cleanUp()
		}
	}()
	out, err := e.executeRun()
	returned = true
	return out, err
}

func (e *engine) executeRun() (any, error) {
	e.run.mu.Lock()
	e.run.listening = e.sink != nil || e.wantsEvents()
	e.run.typ, e.run.submit = e.out.typ, e.submit
	e.run.call = func(ctx context.Context, name, args string) (any, error) {
		return e.callFromTool(ctx, &ToolCall{Args: jsontext.Value(args), Attempt: 1}, name)
	}
	e.run.perform = e.perform
	e.run.flush = e.flush
	e.run.mu.Unlock()

	err := e.hookRun(e.ctx, func(ctx context.Context) error {
		e.ctx = ctx
		e.emitter = e.hookEvent(ctx, func(ev Event) {
			if e.sink != nil && !e.stopped && !e.sink(ev) {
				e.stopped = true
				e.run.cancel(errStopped)
			}
		})
		if err := deps.Check(ctx, e.needs...); err != nil {
			return err
		}
		e.emit(&RunStarted{RunID: e.run.ID(), ConversationID: e.run.ConversationID(), Agent: e.name})
		err := e.loop()
		_, paused := errors.AsType[*Paused](err)
		if err != nil && !paused {
			e.run.cancel(err) // stop background tasks
		}
		failed := e.awaitTasks(true)
		if err != nil {
			e.run.settle()
		}
		if paused && failed != nil {
			return failed // the conversation can still be resumed
		}
		return errors.Join(err, failed)
	})
	e.run.cleanUp()
	if e.emitter != nil {
		e.flush()
	}
	if err == nil && !e.finished && e.submitted != nil { // by a Run hook
		e.finish(*e.submitted)
	}
	if err == nil && !e.finished {
		err = errors.New("the run ended without an output; a Run hook has to submit one if it does not call next")
	}
	if err != nil {
		e.close()
		return nil, e.failure(err)
	}
	stopped := e.stopped // afterwards it makes no difference
	if e.emitter != nil {
		e.emit(&RunFinished{Output: e.output, Usage: e.run.Usage()})
	}
	e.close()
	if stopped {
		return nil, e.failure(errStopped)
	}
	return e.output, nil
}

func (e *engine) close() {
	e.run.mu.Lock()
	defer e.run.mu.Unlock()
	e.run.ended, e.run.closed = true, true
	e.run.events = nil
}

func (e *engine) failure(err error) error {
	if p, ok := errors.AsType[*Paused](err); ok && p.Conversation.ID == e.run.ConversationID() {
		p.Conversation, p.Usage = e.run.Conversation(), e.run.Usage()
		return p
	}
	// The context's cause says more than "context canceled".
	if ctxErr := e.ctx.Err(); ctxErr != nil && errors.Is(err, ctxErr) {
		err = context.Cause(e.ctx)
	}
	return &RunError{Agent: e.name, RunID: e.run.ID(), Conversation: e.run.Conversation(), Usage: e.run.Usage(), Err: err}
}

// emit delivers an event after those that tools have queued.
func (e *engine) emit(ev Event) {
	if !e.run.listening {
		return
	}
	e.flush()
	e.emitter(ev)
}

func (e *engine) flush() {
	for {
		e.run.mu.Lock()
		events := e.run.events
		e.run.events = nil
		e.run.mu.Unlock()
		if len(events) == 0 {
			return
		}
		for _, ev := range events {
			e.emitter(ev)
		}
	}
}

// awaitTasks waits for background tasks. Unless all is set it returns as soon
// as there is something for the model to read.
func (e *engine) awaitTasks(all bool) error {
	r := e.run
	ctx := e.ctx
	if all {
		ctx = context.WithoutCancel(ctx)
	}
	for {
		e.flush()
		if r.tasks.done() || !all && r.hasQueued() {
			break
		}
		if err := r.runtime.Wait(ctx, r.wake, func() bool {
			return r.tasks.done() || r.hasEvents() || !all && r.hasQueued()
		}); err != nil {
			return err
		}
	}
	r.tasks.repanic()
	if err := ctx.Err(); err != nil {
		return err // tasks that end because of it are not done
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	err := r.taskErr
	r.taskErr = nil
	return err
}

// loop alternates between the model and its tools until there is an output.
func (e *engine) loop() error {
	next, resp, err := e.first()
	if err != nil || e.finished {
		return err
	}
	for {
		if resp == nil {
			if resp, err = e.step(next); err != nil {
				return err
			}
		}
		if next, err = e.handle(resp, nil); err != nil || e.finished {
			return err
		}
		resp = nil
	}
}

// first determines where the run starts: with a request to send, or with a
// response of the history that has not been dealt with.
func (e *engine) first() (*llm.Request, *llm.Response, error) {
	// Decisions are about the calls the conversation has been waiting for. They
	// must not apply to a later call that happens to have the same ID.
	defer func() {
		e.decisions = nil
		clear(e.pending)
	}()
	h := e.conversation.Messages.Repair(false)
	if n := len(h); n > 0 && len(e.conversation.Pending) == 0 {
		if r, ok := h[n-1].(*llm.Response); ok && r.State == llm.Interrupted && e.run.prompt == "" && len(e.attached) == 0 {
			h = h[:n-1] // it broke off, so the model has to answer again
		}
	}
	var user []llm.Content
	if e.run.prompt != "" {
		user = append(user, llm.Text(e.run.prompt))
	}
	user = append(user, e.attached...)

	req := &llm.Request{}
	if !hasSystemPrompt(h) {
		for _, i := range e.system {
			text, err := i.text(e.ctx)
			if err != nil {
				return nil, nil, fmt.Errorf("system prompt: %w", err)
			}
			req.Parts = append(req.Parts, &llm.SystemPart{Text: text})
		}
	}
	if len(h) == 0 {
		if _, err := e.deliver(req, true); err != nil {
			return nil, nil, err
		}
		if len(user) == 0 && len(req.Parts) == 0 {
			return nil, nil, errors.New("nothing to respond to: neither a prompt nor a history")
		}
	} else if len(req.Parts) > 0 {
		h, req = startWith(h, req.Parts), &llm.Request{}
	}

	last, answered := openCalls(h)
	switch {
	case last != nil && (len(user) == 0 || len(e.decisions) > 0):
		// Finish what the last run has started. A prompt is delivered as soon
		// as the model is asked again.
		if len(answered) > 0 {
			h = h[:len(h)-1]
		}
		if len(user) > 0 {
			if _, err := e.run.enqueue(false, &llm.UserPart{Content: user, Time: e.runtime.Now(), Author: e.author}); err != nil {
				return nil, nil, err
			}
		}
		e.run.reopen(h, answered)
		if err := e.reenter(h); err != nil {
			return nil, nil, err
		}
		if e.conversation.Output != nil {
			v, err := e.run.decodeOutput(e.conversation.Output)
			if err != nil {
				return nil, nil, err
			}
			e.submitted = &v
		}
		next, err := e.handle(last, answered)
		return next, nil, err
	case len(user) > 0:
		h = h.Repair(true)
		if _, err := e.deliver(req, true); err != nil {
			return nil, nil, err
		}
		req.Parts = append(req.Parts, &llm.UserPart{Content: user, Time: e.runtime.Now(), Author: e.author})
	case len(h) > 0:
		switch m := h[len(h)-1].(type) {
		case *llm.Response:
			e.run.setMessages(h)
			return nil, m, e.reenter(h)
		case *llm.Request:
			e.run.setMessages(h[:len(h)-1])
			m = new(*m) // it belongs to the caller
			m.Parts = slices.Clone(m.Parts)
			return m, nil, nil
		}
	}
	e.run.setMessages(h)
	return req, nil, nil
}

func hasSystemPrompt(h llm.History) bool {
	return slices.ContainsFunc(h, func(m llm.Message) bool {
		r, ok := m.(*llm.Request)
		return ok && slices.ContainsFunc(r.Parts, func(p llm.RequestPart) bool { _, ok := p.(*llm.SystemPart); return ok })
	})
}

// startWith returns h with parts in front.
func startWith(h llm.History, parts []llm.RequestPart) llm.History {
	first, ok := h[0].(*llm.Request)
	if !ok {
		return slices.Insert(slices.Clone(h), 0, llm.Message(&llm.Request{Parts: parts}))
	}
	h, first = slices.Clone(h), new(*first)
	first.Parts = slices.Concat(parts, first.Parts)
	h[0] = first
	return h
}

// openCalls returns the last response of h if some of its tool calls have no
// result yet, together with the results of the others.
func openCalls(h llm.History) (*llm.Response, []llm.RequestPart) {
	if len(h) == 0 {
		return nil, nil
	}
	var answered []llm.RequestPart
	i := len(h) - 1
	if r, ok := h[i].(*llm.Request); ok {
		answered = r.Parts
		i--
	}
	if i < 0 {
		return nil, nil
	}
	resp, ok := h[i].(*llm.Response)
	if !ok || len(resp.ToolCalls()) <= len(answered) { // Repair has made sure that all parts are results
		return nil, nil
	}
	return resp, answered
}

// step sends the next request and returns the response. req is nil when the
// model only has to continue.
func (e *engine) step(req *llm.Request) (*llm.Response, error) {
	e.run.nextStep()
	if req == nil {
		req = &llm.Request{}
	}
	err := e.compose(req)
	if len(req.Parts) > 0 { // also if it has failed: tools have run for these results
		req.State = llm.Complete
		if req.Time.IsZero() {
			req.Time = e.runtime.Now()
		}
		req.RunID, req.ConversationID = e.run.ID(), e.run.ConversationID()
		e.run.proceed(req)
	}
	if err != nil {
		return nil, err
	}
	h := e.run.Messages()
	if err := e.chooseModel(); err != nil {
		return nil, err
	}
	for _, hook := range e.hooks {
		if hook.History != nil {
			var err error
			if h, err = hook.History(e.ctx, h); err != nil {
				return nil, err
			}
			e.run.setMessages(h)
		}
	}
	if h, err = e.inform(h); err != nil {
		return nil, err
	}

	resp, err := e.request(h)
	for range 3 { // the first attempt to shorten it may not be enough
		if !errors.Is(err, llm.ErrContextTooLong) {
			break
		}
		shorter, failed := e.shorten(h)
		if failed != nil {
			return nil, errors.Join(err, failed)
		}
		if shorter == nil {
			break
		}
		if h, failed = e.inform(shorter); failed != nil {
			return nil, failed
		}
		resp, err = e.request(h)
	}
	if err != nil {
		if e.partial != nil { // unless a hook has tried again
			e.run.addMessage(e.partial)
		}
		return nil, err
	}
	resp.RunID, resp.ConversationID = e.run.ID(), e.run.ConversationID()
	e.run.addMessage(resp)
	e.emit(&ResponseReceived{Step: e.run.Step(), Response: resp})
	if e.stopped {
		return nil, errStopped
	}
	return resp, nil
}

// inform makes h the conversation, completed with what hooks miss in it.
func (e *engine) inform(h llm.History) (llm.History, error) {
	e.run.setMessages(h)
	provider := ""
	if m := e.run.Model(); m != nil {
		provider = m.Info().Provider
	}
	var parts []llm.RequestPart
	for _, hook := range e.hooks {
		if hook.Inform != nil {
			more, err := hook.Inform(e.ctx, h[h.InView(provider):])
			if err != nil {
				return nil, err
			}
			parts = append(parts, more...)
		}
	}
	if len(parts) == 0 {
		return h, nil
	}
	h = slices.Clone(h)
	if len(h) > 0 {
		if r, ok := h[len(h)-1].(*llm.Request); ok {
			r = new(*r)
			r.Parts = slices.Concat(r.Parts, parts)
			h[len(h)-1] = r
			e.run.setMessages(h)
			return h, nil
		}
	}
	h = append(h, &llm.Request{Parts: parts, State: llm.Complete, Time: e.runtime.Now(), RunID: e.run.ID(), ConversationID: e.run.ConversationID()})
	e.run.setMessages(h)
	return h, nil
}

// request asks the model to continue h.
func (e *engine) request(h llm.History) (*llm.Response, error) {
	model, prompt, err := e.prompt(h)
	if err != nil {
		return nil, err
	}
	send := e.hookRequest(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) { return e.call(ctx, model, p) })
	e.partial = nil
	return send(e.ctx, prompt)
}

// shorten asks the hooks for a shorter conversation. It returns nil if there is none.
func (e *engine) shorten(h llm.History) (llm.History, error) {
	for _, hook := range e.hooks {
		if hook.TooLong != nil {
			if shorter, err := hook.TooLong(e.ctx, h); shorter != nil || err != nil {
				return shorter, err
			}
		}
	}
	return nil, nil
}

// compose completes a request with queued messages and what hooks add.
func (e *engine) compose(req *llm.Request) error {
	if _, err := e.deliver(req, false); err != nil {
		return err
	}
	for _, hook := range e.hooks {
		if hook.Compose != nil {
			if err := hook.Compose(e.ctx, req); err != nil {
				return err
			}
		}
	}
	return nil
}

// deliver moves queued messages into req and reports whether there were any.
func (e *engine) deliver(req *llm.Request, idle bool) (bool, error) {
	messages := func() []QueuedMessage { return e.run.waiting(idle) }
	var list []QueuedMessage
	e.deliveries++
	if tasks := &e.run.tasks; !tasks.used() || tasks.done() && !e.run.hasQueued() {
		list = messages() // it does not depend on time
	} else {
		var err error
		if list, err = e.runtime.Deliver(e.ctx, fmt.Sprintf("messages %d", e.deliveries), messages); err != nil {
			return false, err
		}
	}
	e.run.take(list)
	for _, m := range list {
		req.Parts = append(req.Parts, m.Request.Parts...)
		e.emit(&MessageDelivered{ID: m.ID, Parts: m.Request.Parts})
	}
	return len(list) > 0, nil
}

// prompt assembles everything the model is given.
func (e *engine) prompt(h llm.History) (llm.Model, *llm.Prompt, error) {
	p := &llm.Prompt{Messages: h.Repair(false)}
	model, tools, err := e.equip(p)
	if err != nil {
		return nil, nil, err
	}
	for _, t := range tools {
		p.Tools = append(p.Tools, t.Spec())
	}
	e.out.apply(p, e.mode)
	names := map[string]bool{}
	for _, t := range p.Tools {
		if names[t.Name] {
			return nil, nil, fmt.Errorf("two tools are named %s; rename one with tool.Rename or tool.Prefix", t.Name)
		}
		names[t.Name] = true
	}
	for _, fn := range e.settings {
		s, err := fn(e.ctx)
		if err != nil {
			return nil, nil, fmt.Errorf("settings: %w", err)
		}
		p.Settings = p.Settings.Merge(s)
	}
	// Keep what stays the same in front, for the benefit of prompt caches.
	slices.SortStableFunc(p.Instructions, func(a, b llm.Instruction) int { return btoi(a.Dynamic) - btoi(b.Dynamic) })
	if e.choice != nil {
		p.ToolChoice = e.choice(e.ctx)
	}
	return model, p, nil
}

// reenter prepares the run for going on after a response from an earlier one,
// which is the last message of h.
func (e *engine) reenter(h llm.History) error {
	if err := e.chooseModel(); err != nil {
		return err
	}
	_, _, err := e.equip(&llm.Prompt{Messages: h})
	return err
}

// chooseModel decides which model gets the next request.
func (e *engine) chooseModel() error {
	model := e.model
	if e.selectModel != nil {
		var err error
		if model, err = e.selectModel(e.ctx); err != nil {
			return fmt.Errorf("selecting a model: %w", err)
		}
	}
	if model == nil {
		return errors.New("no model; pass one to agent.New or use agent.Model")
	}
	e.run.setModel(model)
	return nil
}

// equip chooses the tools of a step, and decides how the model has to deliver
// its output. It adds instructions and native tools to p.
func (e *engine) equip(p *llm.Prompt) (llm.Model, []tool.Tool, error) {
	model := e.run.Model()
	profile := model.Info().Profile

	tools, err := e.gather(p)
	if err != nil {
		return nil, nil, err
	}
	for _, fn := range e.native {
		n, err := fn(e.ctx)
		if err != nil {
			return nil, nil, fmt.Errorf("native tools: %w", err)
		}
		p.NativeTools = append(p.NativeTools, n...)
	}
	e.run.setTools(tools)
	tools = slices.DeleteFunc(slices.Clone(tools), isHidden)
	if tools, err = e.arrangeDeferred(profile, tools, p); err != nil {
		return nil, nil, err
	}
	if len(tools) > 0 && !profile.Tools {
		return nil, nil, llm.Unsupportedf("tools with %s", model.Info().ID())
	}
	e.mode, err = e.out.plan(profile, len(tools) > 0, len(p.NativeTools) > 0)
	return model, tools, err
}

func isHidden(t tool.Tool) bool { return t.Hidden }

// callable returns the tools the model can call in this step.
func (e *engine) callable() []tool.Tool { return slices.DeleteFunc(e.run.Tools(), isHidden) }

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// gather collects instructions and the tools that are available in this step.
func (e *engine) gather(p *llm.Prompt) ([]tool.Tool, error) {
	for _, i := range e.instructions {
		text, err := i.text(e.ctx)
		if err != nil {
			return nil, fmt.Errorf("instructions: %w", err)
		}
		if text = strings.TrimSpace(text); text != "" {
			p.Instructions = append(p.Instructions, llm.Instruction{Text: text, Dynamic: i.dynamic})
		}
	}
	var tools []tool.Tool
	for _, set := range e.sets {
		list, err := set.Tools(e.ctx)
		if err != nil {
			return nil, fmt.Errorf("listing tools: %w", err)
		}
		for _, t := range list {
			if err := t.Err(); err != nil {
				return nil, err
			}
			if t.Prepare != nil {
				show, err := t.Prepare(e.ctx, &t)
				if err != nil {
					return nil, fmt.Errorf("preparing tool %s: %w", t.Name, err)
				}
				if !show {
					continue
				}
			}
			if err := deps.Check(e.ctx, t.Needs()...); err != nil {
				return nil, fmt.Errorf("tool %s: %w", t.Name, err)
			}
			tools = append(tools, t)
		}
		if i, ok := set.(tool.Instructor); ok {
			text, err := i.Instructions(e.ctx)
			if err != nil {
				return nil, fmt.Errorf("instructions of tools: %w", err)
			}
			if text != "" {
				p.Instructions = append(p.Instructions, llm.Instruction{Text: text})
			}
		}
	}
	for _, hook := range e.hooks {
		if hook.Tools != nil {
			var err error
			if tools, err = hook.Tools(e.ctx, tools); err != nil {
				return nil, err
			}
		}
	}
	return tools, nil
}

// call makes one model request. If the response exceeds a limit, it is returned
// together with the error, for hooks that keep account of it.
func (e *engine) call(ctx context.Context, model llm.Model, p *llm.Prompt) (*llm.Response, error) {
	planned := llm.Usage{Requests: 1}
	release, err := e.run.reserve(planned)
	if err != nil {
		return nil, err
	}
	defer func() { release() }()
	if e.limits.CountFirst {
		if c, ok := llm.As[llm.TokenCounter](model); ok {
			n, err := c.CountTokens(ctx, p)
			if err != nil {
				return nil, fmt.Errorf("counting tokens: %w", err)
			}
			planned.InputTokens = n
			release()
			if release, err = e.run.reserve(planned); err != nil {
				release = func() {}
				return nil, err
			}
		}
	}
	e.emit(&RequestStarted{Step: e.run.Step(), Prompt: p})
	if e.stopped {
		return nil, errStopped
	}
	start := e.runtime.Now()
	resp, err := e.converse(ctx, model, p)
	if err != nil {
		return nil, err
	}
	if resp.Time.IsZero() {
		resp.Time = start
	}
	if resp.Duration == 0 {
		resp.Duration = e.runtime.Now().Sub(start)
	}
	resp.Usage.Requests = max(resp.Usage.Requests, 1)
	e.run.spend(resp.Usage)
	release()
	if err := e.run.Allow(llm.Usage{}); err != nil {
		e.run.addMessage(resp) // it has been paid for
		return resp, err
	}
	return resp, nil
}

// callIDs gives every call an ID that no other call of the conversation has. Not
// all providers take care of that, but results and decisions belong to one call
// only.
type callIDs struct {
	used  map[string]bool
	given map[int]string // by the index of the part in the stream
}

func newCallIDs(h llm.History) *callIDs {
	ids := &callIDs{used: map[string]bool{}, given: map[int]string{}}
	for _, m := range h {
		if r, ok := m.(*llm.Response); ok {
			for _, c := range r.ToolCalls() {
				ids.used[c.CallID] = true
			}
		}
	}
	return ids
}

func (ids *callIDs) next(id string) string {
	unique := id
	for n := 2; unique == "" || ids.used[unique]; n++ {
		unique = fmt.Sprintf("%s-%d", cmp.Or(id, "call"), n)
	}
	ids.used[unique] = true
	return unique
}

// part returns p, or a copy with another ID.
func (ids *callIDs) part(index int, p llm.ResponsePart) llm.ResponsePart {
	c, ok := p.(*llm.ToolCallPart)
	if !ok {
		return p
	}
	id, ok := ids.given[index]
	if !ok {
		id = ids.next(c.CallID)
		ids.given[index] = id
	}
	if id == c.CallID {
		return p
	}
	c = new(*c)
	c.CallID = id
	return c
}

func (ids *callIDs) event(ev llm.StreamEvent) llm.StreamEvent {
	switch e := ev.(type) {
	case *llm.PartStart:
		if p := ids.part(e.Index, e.Part); p != e.Part {
			return &llm.PartStart{Index: e.Index, Part: p}
		}
	case *llm.PartEnd:
		if p := ids.part(e.Index, e.Part); p != e.Part {
			return &llm.PartEnd{Index: e.Index, Part: p}
		}
	}
	return ev
}

// response changes the calls of a response as in the stream before it.
func (ids *callIDs) response(r *llm.Response) {
	streamed := slices.Sorted(maps.Keys(ids.given))
	copied := false
	n := 0
	for i, p := range r.Parts {
		if _, ok := p.(*llm.ToolCallPart); !ok {
			continue
		}
		index := -1 - n
		if n < len(streamed) {
			index = streamed[n]
		}
		n++
		if q := ids.part(index, p); q != p {
			if !copied {
				r.Parts, copied = slices.Clone(r.Parts), true
			}
			r.Parts[i] = q
		}
	}
}

func (e *engine) converse(ctx context.Context, model llm.Model, p *llm.Prompt) (*llm.Response, error) {
	ids := newCallIDs(e.run.Messages())
	if !e.run.listening {
		resp, err := model.Generate(ctx, p)
		if err == nil && resp == nil {
			err = llm.ErrBadResponse
		}
		if resp != nil {
			ids.response(resp)
		}
		return resp, err
	}
	var (
		soFar llm.Partial
		resp  *llm.Response
		found bool
	)
	keep := func() {
		if r := soFar.Response(); r != nil {
			r.RunID, r.ConversationID, r.Time = e.run.ID(), e.run.ConversationID(), e.runtime.Now()
			r.Provider, r.Model = model.Info().Provider, model.Info().Name
			e.partial = r
		}
	}
	for ev, err := range model.Stream(ctx, p) {
		if err != nil {
			keep()
			return nil, err
		}
		if f, ok := ev.(*llm.Finished); ok {
			resp = f.Response
			break
		}
		ev = ids.event(ev)
		soFar.Add(ev)
		if s, ok := ev.(*llm.PartStart); ok && !found {
			if o := e.outputStart(s.Part); o != nil {
				found = true
				e.emit(o)
			}
		}
		e.emit(ev)
		if e.stopped {
			keep()
			return nil, errStopped
		}
	}
	if resp == nil {
		keep()
		return nil, fmt.Errorf("%w: the stream ended early", llm.ErrBadResponse)
	}
	ids.response(resp)
	return resp, nil
}

// outputStart returns an event if the part looks like the final output.
func (e *engine) outputStart(p llm.ResponsePart) *OutputStarted {
	switch p := p.(type) {
	case *llm.TextPart:
		if e.out.textKind() != nil || e.mode == llm.OutputNative || e.mode == llm.OutputPrompted {
			return &OutputStarted{}
		}
	case *llm.ToolCallPart:
		if e.mode == llm.OutputTool && e.out.named(p.Tool) != nil {
			return &OutputStarted{Tool: p.Tool, CallID: p.CallID}
		}
	case *llm.FilePart:
		if e.out.imageKind() != nil {
			return &OutputStarted{}
		}
	}
	return nil
}

// handle deals with a response: it calls tools, or accepts the output. It
// returns the next request, which is nil if the model should just continue.
// answered are results of the response's calls that are known already.
func (e *engine) handle(resp *llm.Response, answered []llm.RequestPart) (*llm.Request, error) {
	if resp.State == llm.Suspended {
		return nil, nil
	}
	calls := resp.ToolCalls()
	if len(calls) > 0 {
		if err := cutOff(resp, calls); err != nil {
			return nil, err
		}
		return e.handleCalls(resp, calls, answered)
	}

	o, produce, err := e.plainOutput(resp)
	if err != nil {
		return nil, err
	}
	next := &llm.Request{}
	if produce == nil {
		return next, e.reject(resp, next, errors.New(e.out.expected(e.mode)))
	}
	switch err := e.offer(o, produce, next); {
	case err == nil:
		return next, nil
	case isRetry(err) != nil:
		if resp.FinishReason == llm.FinishLength && o.Name != "" {
			return nil, fmt.Errorf("%w: %w", ErrTruncated, err)
		}
		return next, e.reject(resp, next, err)
	default:
		return nil, err
	}
}

// cutOff reports calls that are incomplete because the response was cut off.
func cutOff(resp *llm.Response, calls []*llm.ToolCallPart) error {
	if resp.FinishReason != llm.FinishLength {
		return nil
	}
	if last := calls[len(calls)-1]; last.Args != "" && !validJSON(last.Args) {
		return fmt.Errorf("%w in the middle of a call to %s", ErrTruncated, last.Tool)
	}
	return nil
}

// plainOutput finds the output in a response without tool calls. It returns a
// nil function if there is none.
func (e *engine) plainOutput(resp *llm.Response) (*OutputCall, OutputFunc, error) {
	o := &OutputCall{Attempt: e.outputTries + 1}
	if k := e.out.imageKind(); k != nil {
		for _, f := range resp.Files() {
			if f.IsImage() {
				return o, func(context.Context, *OutputCall) (any, error) { return f, nil }, nil
			}
		}
	}
	o.Raw = answerText(resp)
	if o.Raw != "" {
		switch {
		case e.mode == llm.OutputNative || e.mode == llm.OutputPrompted:
			o.Name = DefaultOutputName
			if k := e.out.structured(); len(k) == 1 {
				o.Name = k[0].name
			}
			return o, func(ctx context.Context, o *OutputCall) (any, error) {
				k, data, err := e.out.pick(o.Raw)
				if err != nil {
					return nil, err
				}
				o.Name = k.name
				return k.value(ctx, string(data))
			}, nil
		case e.out.textKind() != nil:
			return o, func(ctx context.Context, o *OutputCall) (any, error) { return e.out.textKind().text(ctx, o.Raw) }, nil
		}
		return nil, nil, nil
	}
	switch resp.FinishReason {
	case llm.FinishLength:
		return nil, nil, fmt.Errorf("%w before the model gave an answer", ErrTruncated)
	case llm.FinishContentFilter:
		return nil, nil, llm.ErrContentFiltered
	}
	if e.out.allowEmpty {
		return o, func(context.Context, *OutputCall) (any, error) { return nil, nil }, nil
	}
	return nil, nil, nil
}

// answerText is the text of a response that can be its answer. What the model
// says before it uses a native tool is commentary, unless nothing follows.
func answerText(resp *llm.Response) string {
	after := &llm.Response{}
	var summary string
	for _, p := range resp.Parts {
		switch p := p.(type) {
		case *llm.NativeCallPart:
			if after.Text() != "" && hasText(resp.Parts, p) {
				after.Parts = nil
			}
		case *llm.CompactionPart:
			summary = p.Summary
		}
		after.Parts = append(after.Parts, p)
	}
	if t := after.Text(); strings.TrimSpace(t) != "" {
		return t
	}
	return summary
}

// hasText reports whether text follows the given part.
func hasText(parts []llm.ResponsePart, after llm.ResponsePart) bool {
	i := slices.Index(parts, after)
	return strings.TrimSpace((&llm.Response{Parts: parts[i+1:]}).Text()) != ""
}

// offer has an output validated. On success the run is finished, unless there
// is news for the model; then next holds it and the output is dropped.
func (e *engine) offer(o *OutputCall, produce OutputFunc, next *llm.Request) error {
	if refused, err := e.busy(next); refused || err != nil {
		return err
	}
	v, err := e.accept(e.ctx, o, produce)
	if err != nil {
		if k, ok := errors.AsType[*KeepGoingError](err); ok && o.CallID == "" {
			next.Parts = append(next.Parts, &llm.ContextPart{Source: "application", Text: k.Message, Authority: llm.OperatorAuthority, Time: e.runtime.Now()})
			return nil
		}
		return err
	}
	if !e.finish(v) { // something arrived while the output was validated
		_, err := e.busy(next)
		return err
	}
	return nil
}

// busy reports whether the run cannot end yet. It waits for background tasks.
func (e *engine) busy(next *llm.Request) (bool, error) {
	if some, err := e.deliver(next, false); some || err != nil {
		return some, err
	}
	if err := e.awaitTasks(false); err != nil {
		return false, err
	}
	if some, err := e.deliver(next, false); some || err != nil {
		return some, err
	}
	return e.deliver(next, true)
}

// finish ends the run with an output, unless there are messages for the model.
func (e *engine) finish(v any) bool {
	e.run.mu.Lock()
	defer e.run.mu.Unlock()
	if len(e.run.queue) > 0 {
		return false
	}
	e.output, e.finished, e.run.ended, e.run.final = v, true, true, v
	return true
}

// accept decodes and validates an output. It may be called by tools.
func (e *engine) accept(ctx context.Context, o *OutputCall, produce OutputFunc) (any, error) {
	return e.hookOutput(func(ctx context.Context, o *OutputCall) (any, error) {
		v, err := produce(ctx, o)
		if err != nil {
			return nil, err
		}
		return v, e.checkOutput(ctx, v)
	})(ctx, o)
}

func (e *engine) checkOutput(ctx context.Context, v any) error {
	for _, check := range e.out.validators {
		if err := check(ctx, v); err != nil {
			return err
		}
	}
	return nil
}

// reject asks the model for a better output, or gives up. A model that cannot
// call tools in this response reads the reason in next.
func (e *engine) reject(resp *llm.Response, next *llm.Request, reason error) error {
	e.emit(&ResponseRejected{Step: e.run.Step(), Response: resp, Reason: reason.Error()})
	next.Parts = append(next.Parts, &llm.RetryPart{Text: reason.Error(), Time: e.runtime.Now()})
	return e.countOutputRetry(reason)
}

func (e *engine) countOutputRetry(reason error) error {
	if e.outputTries++; e.outputTries > e.outputRetries {
		return &RetriesError{Retries: e.outputRetries, Err: reason}
	}
	return nil
}

// submit implements [Run.SubmitOutput]. It is called by tools.
func (e *engine) submit(ctx context.Context, v any) error {
	if t := reflect.TypeOf(v); v != nil && !t.AssignableTo(e.out.typ) {
		return fmt.Errorf("agent: %s is not the output type of the agent, %s", t, e.out.typ)
	}
	v, err := e.accept(ctx, &OutputCall{Attempt: 1}, func(context.Context, *OutputCall) (any, error) { return v, nil })
	if err != nil {
		return err
	}
	e.run.mu.Lock()
	defer e.run.mu.Unlock()
	if e.submitted == nil {
		e.submitted = &v
	}
	return nil
}

func isRetry(err error) *llm.RetryError {
	r, _ := errors.AsType[*llm.RetryError](err)
	return r
}

func since(rt Runtime, t time.Time) time.Duration { return rt.Now().Sub(t) }
