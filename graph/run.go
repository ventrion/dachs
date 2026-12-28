package graph

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"iter"
	"maps"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Run is what steps know about the run they are part of.
type Run[S any] struct {
	// The mutex guards State. Steps that can run at the same time must hold it
	// while they use the state. It is also held while a snapshot is taken.
	sync.Mutex
	State *S
}

// Event reports progress. See [Graph.Steps].
type Event struct {
	Kind EventKind
	Node string
	// Value is the input when a node starts, the output when it has finished,
	// and the question when a run waits.
	Value any
}

// EventKind says what has happened.
type EventKind string

const (
	Started  EventKind = "started"
	Emitted  EventKind = "emitted" // a generator has produced a value
	Finished EventKind = "finished"
	Asked    EventKind = "asked"
)

// Snapshot is a run between two steps. It can be stored as JSON.
type Snapshot struct {
	Graph string         `json:"graph"`
	State jsontext.Value `json:"state"`
	Next  []Pending      `json:"next"`            // steps to run, and open questions
	Joins []Gathered     `json:"joins,omitempty"` // what joins have collected so far
	// Serial is the last number given to a fork or question.
	Serial int `json:"serial,omitzero"`
	// Output is set when the run is over.
	Output jsontext.Value `json:"output,omitzero"`
}

// Pending is a step that has yet to run or to be repeated.
type Pending struct {
	Node     string         `json:"node"`
	Input    jsontext.Value `json:"input"`
	Forks    []int          `json:"forks,omitempty"`
	Question string         `json:"question,omitzero"` // the ID, if an answer is awaited
}

// Gathered is the state of a join.
type Gathered struct {
	Node  string         `json:"node"`
	Fork  int            `json:"fork"`
	Forks []int          `json:"forks,omitempty"`
	Value jsontext.Value `json:"value"`
	Got   bool           `json:"got,omitzero"`
}

// Paused is the error of a run that cannot go on without answers.
type Paused struct {
	Questions []Question
	Snapshot  *Snapshot
}

// Question is a value that reached a node made with [Graph.Ask].
type Question struct {
	ID    string
	Node  string
	Value any
}

func (p *Paused) Error() string {
	names := make([]string, len(p.Questions))
	for i, q := range p.Questions {
		names[i] = q.Node
	}
	return "graph: waiting for an answer to " + strings.Join(names, ", ")
}

// StepError is the error of a run in which a step has failed.
type StepError struct {
	Node string
	Err  error
}

func (e *StepError) Error() string { return fmt.Sprintf("graph: step %s: %v", e.Node, e.Err) }

func (e *StepError) Unwrap() error { return e.Err }

// Option changes how a graph runs.
type Option func(*options)

type options struct {
	workers int
	save    func(ctx context.Context, s *Snapshot) error
}

// Workers limits how many steps run at the same time.
func Workers(n int) Option { return func(o *options) { o.workers = n } }

// Save calls f with a snapshot whenever a step has finished. A run that was
// interrupted continues from the last snapshot with [Graph.Resume]; steps that
// were running at that time start again, so they should tolerate that. Inputs,
// state and collected values must survive being encoded as JSON.
func Save(f func(ctx context.Context, s *Snapshot) error) Option {
	return func(o *options) { o.save = f }
}

// Run runs the graph. A nil state stands for the zero value. The error is a
// [*StepError] if a step has failed and a [*Paused] if answers are needed.
func (g *Graph[S, In, Out]) Run(ctx context.Context, state *S, in In, opts ...Option) (Out, error) {
	return g.result(g.Steps(ctx, state, in, opts...))
}

// Resume continues a run from a snapshot. The keys of answers are IDs of
// questions. The questions without answer stay open.
func (g *Graph[S, In, Out]) Resume(ctx context.Context, s *Snapshot, answers map[string]any, opts ...Option) (Out, error) {
	return g.result(g.ResumeSteps(ctx, s, answers, opts...))
}

func (g *Graph[S, In, Out]) result(steps iter.Seq2[Event, error]) (Out, error) {
	var out Out
	for e, err := range steps {
		if err != nil {
			return out, err
		}
		if e.Kind == Finished && e.Node == "end" {
			out = as[Out](e.Value)
		}
	}
	return out, nil
}

// Steps runs the graph and yields what happens. The last event is that the
// node "end" has finished, with the output. An error ends the sequence.
// Steps run in goroutines of their own; when the loop is left they are
// cancelled and waited for.
func (g *Graph[S, In, Out]) Steps(ctx context.Context, state *S, in In, opts ...Option) iter.Seq2[Event, error] {
	return func(yield func(Event, error) bool) {
		if err := g.Check(); err != nil {
			yield(Event{}, err)
			return
		}
		if state == nil {
			state = new(S)
		}
		e := newEngine(ctx, g.Name, &g.graph, &Run[S]{State: state}, opts, yield)
		e.emit(g.graph.nodes[0], nil, in)
		e.loop()
	}
}

// ResumeSteps is to [Graph.Resume] what [Graph.Steps] is to [Graph.Run].
func (g *Graph[S, In, Out]) ResumeSteps(ctx context.Context, s *Snapshot, answers map[string]any, opts ...Option) iter.Seq2[Event, error] {
	return func(yield func(Event, error) bool) {
		if err := g.Check(); err != nil {
			yield(Event{}, err)
			return
		}
		run := &Run[S]{State: new(S)}
		if err := jsonx.Unmarshal(s.State, run.State); err != nil {
			yield(Event{}, fmt.Errorf("graph: reading the state: %w", err))
			return
		}
		e := newEngine(ctx, g.Name, &g.graph, run, opts, yield)
		if err := e.restore(s, answers); err != nil {
			yield(Event{}, fmt.Errorf("graph: resuming: %w", err))
			return
		}
		e.loop()
	}
}

// token is a value on its way into a node.
type token struct {
	node     *node
	in       any
	forks    []int  // the forks it has passed, outermost first
	question string // set if it waits for an answer
	own      int    // for a generator that runs: the fork of what it emits, also the last of forks
	cancel   context.CancelFunc
}

// group is what a join has collected from one fork.
type group struct {
	join  *node
	fork  int   // 0 if the join collects from the whole run
	forks []int // the forks outside of this one
	value any
	got   bool // something has arrived, or was dropped on the way
}

// message is sent by a running step to the loop.
type message struct {
	token    *token
	value    any
	err      error
	panicked string
	done     bool
}

// engine executes one run. All fields belong to the goroutine that ranges over
// the events; steps talk to it through the inbox.
type engine struct {
	options
	ctx         context.Context
	cancel      context.CancelFunc
	name        string
	graph       *structure
	run         any // *Run[S]
	encodeState func() (jsontext.Value, error)
	yield       func(Event, error) bool

	tokens  []*token
	groups  []*group
	serial  int // numbers forks and questions
	active  int // running goroutines
	inbox   chan message
	backlog []message // from the inbox, not handled yet
	over    bool
}

func newEngine[S any](ctx context.Context, name string, g *structure, run *Run[S], opts []Option, yield func(Event, error) bool) *engine {
	e := &engine{name: name, graph: g, run: run, yield: yield, inbox: make(chan message)}
	e.encodeState = func() (jsontext.Value, error) {
		if err := e.lock(run); err != nil {
			return nil, err
		}
		defer run.Unlock()
		return jsonx.Marshal(run.State)
	}
	for _, o := range opts {
		o(&e.options)
	}
	e.ctx, e.cancel = context.WithCancel(ctx)
	return e
}

// lock takes the lock of the state. A step that holds it can go on sending.
func (e *engine) lock(l sync.Locker) error {
	const waiting, taken, given = 0, 1, 2
	var state atomic.Int32
	locked := make(chan struct{})
	go func() {
		l.Lock()
		if !state.CompareAndSwap(waiting, taken) {
			l.Unlock()
		}
		close(locked)
	}()
	for {
		select {
		case <-locked:
			return nil
		case m := <-e.inbox:
			e.backlog = append(e.backlog, m)
		case <-e.ctx.Done():
			if state.CompareAndSwap(waiting, given) {
				return context.Cause(e.ctx)
			}
			<-locked
			return nil
		}
	}
}

// next returns what the steps have sent, in this order. It returns false if the
// context ends first.
func (e *engine) next(ctx context.Context) (message, bool) {
	if len(e.backlog) > 0 {
		m := e.backlog[0]
		e.backlog = e.backlog[1:]
		return m, true
	}
	select {
	case m := <-e.inbox:
		return m, true
	case <-ctx.Done():
		return message{}, false
	}
}

func (e *engine) event(kind EventKind, n *node, v any) {
	if !e.over && !e.yield(Event{kind, n.name, v}, nil) {
		e.over = true
	}
}

func (e *engine) fail(err error) {
	if !e.over {
		e.over = true
		e.yield(Event{}, err)
	}
}

// loop runs until the graph is done, and then waits for all goroutines.
func (e *engine) loop() {
	defer func() {
		e.cancel()
		for e.active > 0 {
			if m, _ := e.next(context.Background()); m.done {
				e.active--
			}
		}
	}()
	for {
		e.gather()
		e.launch()
		if e.over {
			return
		}
		if e.active == 0 {
			e.settle()
			return
		}
		if m, ok := e.next(e.ctx); ok {
			e.receive(m)
		} else {
			e.fail(context.Cause(e.ctx))
		}
	}
}

// launch starts the steps that are ready.
func (e *engine) launch() {
	for _, t := range e.tokens {
		if t.cancel != nil || t.question != "" {
			continue
		}
		if e.workers > 0 && e.active >= e.workers {
			return
		}
		if e.event(Started, t.node, t.in); e.over {
			return
		}
		if t.node.many {
			t.forks = e.fork(t.node, t.forks)
			t.own = t.forks[len(t.forks)-1]
		}
		var ctx context.Context
		ctx, t.cancel = context.WithCancel(e.ctx)
		e.active++
		go func() {
			m := message{token: t, done: true}
			defer func() {
				if p := recover(); p != nil {
					m.panicked = fmt.Sprintf("%v\n\n%s", p, debug.Stack())
				}
				e.inbox <- m
			}()
			m.value, m.err = t.node.run(ctx, e.run, t.in, func(v any) error {
				if ctx.Err() == nil {
					e.inbox <- message{token: t, value: v}
				}
				return context.Cause(ctx)
			})
		}()
	}
}

// receive handles what a step has sent.
func (e *engine) receive(m message) {
	t := m.token
	if m.done {
		e.active--
		t.cancel()
	}
	if m.panicked != "" {
		panic("graph: step " + t.node.name + ": " + m.panicked)
	}
	if !slices.Contains(e.tokens, t) { // cancelled by a join that had enough
		return
	}
	switch {
	case !m.done:
		e.event(Emitted, t.node, m.value)
		e.emit(t.node, t.forks, m.value)
		return
	case m.err != nil:
		err := error(&StepError{t.node.name, m.err})
		if e.ctx.Err() != nil {
			err = context.Cause(e.ctx)
		}
		e.fail(err)
		return
	}
	e.remove(t)
	e.event(Finished, t.node, m.value)
	if t.node.many {
		e.skip(t.node, t.forks) // in case it has emitted nothing
	} else {
		e.emit(t.node, t.forks, m.value)
	}
	if e.save != nil && !e.over {
		s, err := e.snapshot()
		if err == nil {
			err = e.save(e.ctx, s)
		}
		if err != nil {
			e.fail(fmt.Errorf("graph: saving: %w", err))
		}
	}
}

// remove takes t out and reports whether it was still there.
func (e *engine) remove(t *token) bool {
	i := slices.Index(e.tokens, t)
	if i >= 0 {
		e.tokens = slices.Delete(e.tokens, i, i+1)
	}
	return i >= 0
}

// fork opens a new fork at n, with the joins that will collect from it.
func (e *engine) fork(n *node, forks []int) []int {
	e.serial++
	for _, j := range e.graph.nodes {
		if j.kind == joinNode && j.parent == n {
			e.groups = append(e.groups, &group{join: j, fork: e.serial, forks: forks, value: j.initial()})
		}
	}
	return append(slices.Clip(forks), e.serial)
}

// emit sends the output of a node along its edges.
func (e *engine) emit(n *node, forks []int, v any) {
	if n.forks() && !n.many {
		forks = e.fork(n, forks)
	}
	conditions, chosen := false, false
	var otherwise *edge
	for i := range n.edges {
		switch x := &n.edges[i]; {
		case x.each != nil:
			list := x.each(v)
			for _, v := range list {
				e.deliver(n, x.to, forks, v)
			}
			if len(list) == 0 {
				e.skip(n, forks)
			}
		case x.last:
			otherwise = x
		case x.match != nil:
			conditions = true
			if !chosen && x.match(v) {
				chosen = true
				e.deliver(n, x.to, forks, v)
			}
		default:
			e.deliver(n, x.to, forks, v)
		}
	}
	switch {
	case chosen:
	case otherwise != nil:
		e.deliver(n, otherwise.to, forks, v)
	case conditions:
		e.fail(&StepError{n.name, fmt.Errorf("the output %v meets no condition", v)})
	}
}

// skip notes that a branch ends at n, so that joins do not mistake a fork
// without values for one whose values went elsewhere.
func (e *engine) skip(n *node, forks []int) {
	own := 0
	if n.forks() {
		own = forks[len(forks)-1]
	}
	for _, g := range e.groups {
		if g.expects(n, forks, own) {
			g.got = true
		}
	}
}

// expects reports whether a value at n can still get to the group. The number
// of the fork that n itself has just made, if any, is own.
func (g *group) expects(n *node, forks []int, own int) bool {
	if g.fork != 0 && g.fork == own {
		return true
	}
	return g.join.upstream[n.index] && (g.fork == 0 || slices.Contains(forks, g.fork))
}

// expectsGroup reports whether what another join collects can get to the group.
func (g *group) expectsGroup(o *group) bool {
	return o != g && g.expects(o.join, append(slices.Clip(o.forks), o.fork), 0)
}

// deliver hands a value to a node.
func (e *engine) deliver(from, to *node, forks []int, v any) {
	if e.over {
		return
	}
	switch to.kind {
	case dropNode:
		e.skip(from, forks)
	case endNode:
		e.finish(to, v)
	case joinNode:
		e.join(to, forks, v)
	case askNode:
		e.serial++
		e.tokens = append(e.tokens, &token{node: to, in: v, forks: forks, question: fmt.Sprintf("%s-%d", to.name, e.serial)})
		e.event(Asked, to, v)
	default:
		e.tokens = append(e.tokens, &token{node: to, in: v, forks: forks})
	}
}

func (e *engine) join(n *node, forks []int, v any) {
	var g *group
	for _, o := range e.groups {
		if o.join == n && (o.fork == 0 || slices.Contains(forks, o.fork)) && (g == nil || o.fork > g.fork) {
			g = o
		}
	}
	if g == nil {
		if n.parent != nil {
			e.fail(&StepError{n.name, fmt.Errorf("a value got here a second time without passing %q", n.parent.name)})
			return
		}
		g = &group{join: n, value: n.initial()}
		e.groups = append(e.groups, g)
	}
	acc, err := n.add(g.value, v)
	if err != nil && !errors.Is(err, Enough) {
		e.fail(&StepError{n.name, err})
		return
	}
	g.value, g.got = acc, true
	if err == nil {
		return
	}
	// Stop everything the join no longer waits for.
	e.tokens = slices.DeleteFunc(e.tokens, func(t *token) bool {
		if !g.expects(t.node, t.forks, t.own) {
			return false
		}
		if t.cancel != nil {
			t.cancel()
		}
		return true
	})
	e.groups = slices.DeleteFunc(e.groups, g.expectsGroup)
}

// gather completes the joins to which nothing more can come.
func (e *engine) gather() {
	for !e.over {
		quiet := slices.DeleteFunc(slices.Clone(e.groups), func(g *group) bool {
			return slices.ContainsFunc(e.tokens, func(t *token) bool { return g.expects(t.node, t.forks, t.own) })
		})
		if len(quiet) == 0 {
			return
		}
		// Joins inside of a branch come before those that wait for the branch.
		g := quiet[0]
		for _, o := range quiet {
			if !slices.ContainsFunc(e.groups, o.expectsGroup) {
				g = o
				break
			}
		}
		e.groups = slices.DeleteFunc(e.groups, func(o *group) bool { return o == g })
		if g.got {
			e.event(Finished, g.join, g.value)
			e.emit(g.join, g.forks, g.value)
		}
	}
}

func (e *engine) finish(end *node, v any) {
	if e.save != nil {
		s := &Snapshot{Graph: e.name}
		var err error
		if s.State, err = e.encodeState(); err == nil {
			if s.Output, err = jsonx.Marshal(v); err == nil {
				err = e.save(e.ctx, s)
			}
		}
		if err != nil {
			e.fail(fmt.Errorf("graph: saving: %w", err))
			return
		}
	}
	e.event(Finished, end, v)
	e.over = true
}

// settle ends a run in which nothing is left to do.
func (e *engine) settle() {
	if len(e.tokens) == 0 {
		e.fail(errors.New("graph: no value has reached the end"))
		return
	}
	p := &Paused{}
	for _, t := range e.tokens {
		p.Questions = append(p.Questions, Question{t.question, t.node.name, t.in})
	}
	var err error
	if p.Snapshot, err = e.snapshot(); err != nil {
		e.fail(fmt.Errorf("graph: saving: %w", err))
		return
	}
	e.fail(p)
}

func (e *engine) snapshot() (*Snapshot, error) {
	s := &Snapshot{Graph: e.name, Serial: e.serial}
	var err error
	if s.State, err = e.encodeState(); err != nil {
		return nil, err
	}
	// A generator that has not finished starts again, so what it has emitted
	// must not be there twice.
	repeated := func(forks []int) bool {
		return slices.ContainsFunc(e.tokens, func(t *token) bool { return t.own != 0 && slices.Contains(forks, t.own) })
	}
	for _, t := range e.tokens {
		forks := t.forks
		if t.own != 0 {
			forks = forks[:len(forks)-1]
		}
		if repeated(forks) {
			continue
		}
		in, err := jsonx.Marshal(t.in)
		if err != nil {
			return nil, fmt.Errorf("the input of %s: %w", t.node.name, err)
		}
		s.Next = append(s.Next, Pending{Node: t.node.name, Input: in, Forks: forks, Question: t.question})
	}
	for _, g := range e.groups {
		if repeated([]int{g.fork}) || repeated(g.forks) {
			continue
		}
		v, err := jsonx.Marshal(g.value)
		if err != nil {
			return nil, fmt.Errorf("the value of %s: %w", g.join.name, err)
		}
		s.Joins = append(s.Joins, Gathered{Node: g.join.name, Fork: g.fork, Forks: g.forks, Value: v, Got: g.got})
	}
	return s, nil
}

func (e *engine) restore(s *Snapshot, answers map[string]any) error {
	if s.Graph != e.name {
		return fmt.Errorf("the snapshot is from the graph %q, not %q", s.Graph, e.name)
	}
	if s.Output != nil {
		v, err := e.graph.nodes[1].decode(s.Output)
		if err != nil {
			return err
		}
		e.save = nil
		e.finish(e.graph.nodes[1], v)
		return nil
	}
	find := func(name string, k kind) (*node, error) {
		for _, n := range e.graph.nodes {
			if n.name == name && (n.kind == joinNode) == (k == joinNode) {
				return n, nil
			}
		}
		return nil, fmt.Errorf("the graph no longer has the node %q", name)
	}
	e.serial = s.Serial
	for _, g := range s.Joins {
		n, err := find(g.Node, joinNode)
		if err != nil {
			return err
		}
		v, err := n.decodeAcc(g.Value)
		if err != nil {
			return fmt.Errorf("the value of %s: %w", g.Node, err)
		}
		e.groups = append(e.groups, &group{join: n, fork: g.Fork, forks: g.Forks, value: v, got: g.Got})
	}
	type reply struct {
		token *token
		value any
	}
	var replies []reply
	open := maps.Clone(answers)
	for _, p := range s.Next {
		n, err := find(p.Node, stepNode)
		if err != nil {
			return err
		}
		t := &token{node: n, forks: p.Forks, question: p.Question}
		if t.in, err = n.decode(p.Input); err != nil {
			return fmt.Errorf("the input of %s: %w", p.Node, err)
		}
		e.tokens = append(e.tokens, t)
		answer, ok := open[p.Question]
		if p.Question == "" || !ok {
			continue
		}
		delete(open, p.Question)
		if raw, isJSON := answer.(jsontext.Value); isJSON && !n.checkAnswer(answer) {
			if answer, err = n.decodeAnswer(raw); err != nil {
				return fmt.Errorf("the answer to %s: %w", p.Question, err)
			}
		}
		if !n.checkAnswer(answer) {
			return fmt.Errorf("the answer to %s has the wrong type %T", p.Question, answer)
		}
		replies = append(replies, reply{t, answer})
	}
	for id := range open {
		return fmt.Errorf("there is no open question %q", id)
	}
	for _, r := range replies { // when all tokens are in place
		if e.remove(r.token) {
			e.event(Finished, r.token.node, r.value)
			e.emit(r.token.node, r.token.forks, r.value)
		}
	}
	return nil
}
