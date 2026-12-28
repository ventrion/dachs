// Package graph runs workflows whose structure is worth drawing: steps with
// typed inputs and outputs, connected by edges, that branch, run in parallel,
// come together again, wait for people, and continue after a restart.
//
// Most workflows do not need it. A Go function that calls agents, with an
// if, a loop and an errgroup, is shorter and easier to follow. Use a graph when you
// want a diagram, or need to store a half-finished run and resume it.
//
//	type State struct{ Attempts int }
//
//	g := graph.New[State, string, Report]("research")
//	plan := g.Step("plan", func(ctx context.Context, r *graph.Run[State], topic string) ([]Query, error) { … })
//	search := g.Step("search", func(ctx context.Context, r *graph.Run[State], q Query) (Finding, error) { … })
//	collect := g.Join("collect", graph.Append[Finding])
//	write := g.Step("write", writeReport)
//
//	g.Start().To(plan)
//	graph.Each(plan, search) // one search per query, in parallel
//	search.To(collect)
//	collect.To(write)
//	write.To(g.End())
//
//	report, err := g.Run(ctx, &State{}, "badgers")
//
// The package knows nothing about language models.
package graph

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Graph is a workflow with a state of type S that turns an In into an Out.
// Build it once; it can then run any number of times, also concurrently.
type Graph[S, In, Out any] struct {
	Name string

	start *Node[In, In]
	end   *Node[Out, Out]
	graph structure

	once sync.Once
	err  error
}

// structure is the untyped part of a graph.
type structure struct {
	nodes []*node // nodes[0] is the start, nodes[1] the end
	errs  []error
}

type kind int

const (
	stepNode kind = iota
	joinNode
	askNode
	startNode
	endNode
	dropNode
)

type node struct {
	index  int
	name   string
	kind   kind
	many   bool // a generator: emits any number of values
	edges  []edge
	decode func(jsontext.Value) (any, error)

	// run executes a step. A generator calls emit, others return the output.
	run func(ctx context.Context, state any, in any, emit func(any) error) (any, error)

	// For joins.
	initial   func() any
	add       func(acc, v any) (any, error)
	decodeAcc func(jsontext.Value) (any, error)
	parent    *node        // the fork whose branches it collects, nil for the whole run
	upstream  map[int]bool // nodes from which it can be reached without passing parent

	// For questions.
	decodeAnswer func(jsontext.Value) (any, error)
	checkAnswer  func(any) bool
}

type edge struct {
	to    *node
	label string
	each  func(any) []any // spreads a list
	match func(any) bool  // nil for edges that are always taken
	last  bool            // taken if no other condition matched
}

// forks reports whether the node can have several successors at once.
func (n *node) forks() bool {
	if n.many {
		return true
	}
	always, choice := 0, 0
	for _, e := range n.edges {
		switch {
		case e.each != nil:
			return true
		case e.match != nil || e.last:
			choice = 1
		default:
			always++
		}
	}
	return always+choice > 1
}

// New returns a graph without steps.
func New[S, In, Out any](name string) *Graph[S, In, Out] {
	g := &Graph[S, In, Out]{Name: name}
	g.start = &Node[In, In]{g.graph.add(&node{name: "start", kind: startNode, decode: decode[In]}), &g.graph}
	g.end = &Node[Out, Out]{g.graph.add(&node{name: "end", kind: endNode, decode: decode[Out]}), &g.graph}
	return g
}

func (s *structure) add(n *node) *node {
	n.index = len(s.nodes)
	if n.name == "" {
		s.errs = append(s.errs, errors.New("a node has no name"))
	}
	if slices.ContainsFunc(s.nodes, func(o *node) bool { return o.name == n.name }) {
		s.errs = append(s.errs, fmt.Errorf("two nodes are named %q", n.name))
	}
	s.nodes = append(s.nodes, n)
	return n
}

func decode[T any](data jsontext.Value) (any, error) {
	var v T
	err := jsonx.Unmarshal(data, &v)
	return v, err
}

// Source is the origin of an edge that carries values of type T.
type Source[T any] interface{ source(T) (*node, *structure) }

// Sink is the target of an edge that carries values of type T.
type Sink[T any] interface{ sink(T) *node }

// Node is a step, a join or a question. It takes values of type I and hands on
// values of type O.
type Node[I, O any] struct {
	node  *node
	graph *structure
}

func (n *Node[I, O]) sink(I) *node                 { return n.node }
func (n *Node[I, O]) source(O) (*node, *structure) { return n.node, n.graph }

// Start is the node that hands on the input of the graph.
func (g *Graph[S, In, Out]) Start() *Node[In, In] { return g.start }

// End is the node that takes the output. The first value to get there ends the
// run, and what is still running is cancelled.
func (g *Graph[S, In, Out]) End() Sink[Out] { return g.end }

// Step adds a step that runs f. Names identify steps in stored runs, so do not
// change them carelessly.
func (g *Graph[S, In, Out]) Step[I, O any](name string, f func(ctx context.Context, r *Run[S], in I) (O, error)) *Node[I, O] {
	return &Node[I, O]{g.graph.add(&node{name: name, decode: decode[I],
		run: func(ctx context.Context, state, in any, _ func(any) error) (any, error) {
			return f(ctx, state.(*Run[S]), as[I](in))
		},
	}), &g.graph}
}

// Generate adds a step that emits any number of values. Its successors start
// with each value as soon as it is emitted. When emit returns an error, f must
// return it.
func (g *Graph[S, In, Out]) Generate[I, O any](name string, f func(ctx context.Context, r *Run[S], in I, emit func(O) error) error) *Node[I, O] {
	return &Node[I, O]{g.graph.add(&node{name: name, decode: decode[I], many: true,
		run: func(ctx context.Context, state, in any, emit func(any) error) (any, error) {
			return nil, f(ctx, state.(*Run[S]), as[I](in), func(v O) error { return emit(v) })
		},
	}), &g.graph}
}

// Ask adds a question to somebody outside of the program. A run that gets here
// goes on with what else there is to do and then ends with a [*Paused] error.
// [Graph.Resume] continues it with the answer.
func (g *Graph[S, In, Out]) Ask[Q, A any](name string) *Node[Q, A] {
	return &Node[Q, A]{g.graph.add(&node{name: name, kind: askNode, decode: decode[Q], decodeAnswer: decode[A],
		checkAnswer: func(v any) bool { _, ok := v.(A); return ok },
	}), &g.graph}
}

// Enough is returned by the function of a join that needs no more values. The
// branches it is still waiting for are cancelled.
var Enough = errors.New("graph: enough values")

// Join adds a node that brings parallel branches together. It starts with the
// zero value of A, calls add for each value in the order of their arrival, and
// hands on the result when no more values can come.
//
// A join collects the branches of the nearest fork that all paths to it pass:
// a node with several outgoing edges, an [Each] edge or a [Graph.Generate]
// node. So a join inside of a parallel branch collects for that branch only.
//
// If add returns [Enough], the join is done.
func (g *Graph[S, In, Out]) Join[V, A any](name string, add func(acc A, v V) (A, error)) *Node[V, A] {
	return &Node[V, A]{g.graph.add(&node{name: name, kind: joinNode, decode: decode[V], decodeAcc: decode[A],
		initial: func() any { var a A; return a },
		add:     func(acc, v any) (any, error) { return add(as[A](acc), as[V](v)) },
	}), &g.graph}
}

// Append collects values in a list. Use it with [Graph.Join].
func Append[T any](acc []T, v T) ([]T, error) { return append(acc, v), nil }

// Sum adds values up. Use it with [Graph.Join].
func Sum[T ~int | ~int64 | ~float64](acc, v T) (T, error) { return acc + v, nil }

// First keeps the first value and cancels the other branches. Use it with
// [Graph.Join].
func First[T any](_, v T) (T, error) { return v, Enough }

// Drop is a target for values that lead nowhere. A join that waits for the
// branch goes on without it.
func Drop[T any]() Sink[T] { return &Node[T, T]{&node{name: "drop", kind: dropNode, index: -1}, nil} }

// as converts v back to its static type. A nil interface is the zero value.
func as[T any](v any) T {
	t, _ := v.(T)
	return t
}

// To hands every value on to all of next, which run in parallel.
func (n *Node[I, O]) To(next ...Sink[O]) *Node[I, O] {
	var zero O
	for _, s := range next {
		n.node.edges = append(n.node.edges, edge{to: s.sink(zero)})
	}
	return n
}

// When hands a value on to next if it meets a condition. A node's conditions
// are tried in order, and only the first that is met counts. A value that
// meets none is an error unless there is an [Node.Else]. The label is shown in
// diagrams.
func (n *Node[I, O]) When(label string, condition func(O) bool, next Sink[O]) *Node[I, O] {
	var zero O
	n.node.edges = append(n.node.edges, edge{to: next.sink(zero), label: label, match: func(v any) bool { return condition(as[O](v)) }})
	return n
}

// Case hands a value on to next if its dynamic type is T, for nodes whose
// output is an interface. It is a condition like those of [Node.When].
func (n *Node[I, O]) Case[T any](next Sink[T]) *Node[I, O] {
	var zero T
	n.node.edges = append(n.node.edges, edge{to: next.sink(zero), label: strings.TrimPrefix(fmt.Sprintf("%T", zero), "*"),
		match: func(v any) bool { _, ok := v.(T); return ok }})
	return n
}

// Else hands a value on to next if it met no condition.
func (n *Node[I, O]) Else(next Sink[O]) *Node[I, O] {
	var zero O
	n.node.edges = append(n.node.edges, edge{to: next.sink(zero), label: "else", last: true})
	return n
}

// Each hands every element of a list on to next, in parallel.
func Each[T any, L ~[]T](from Source[L], next Sink[T]) {
	var list L
	var zero T
	n, _ := from.source(list)
	n.edges = append(n.edges, edge{to: next.sink(zero), label: "each", each: func(v any) []any {
		l := as[L](v)
		out := make([]any, len(l))
		for i, e := range l {
			out[i] = e
		}
		return out
	}})
}

// Check reports mistakes in the structure of the graph. [Graph.Run] calls it,
// so it is only needed in tests. The graph must not be changed afterwards.
func (g *Graph[S, In, Out]) Check() error {
	g.once.Do(func() {
		if err := g.graph.analyse(); err != nil {
			g.err = fmt.Errorf("graph %s: %w", g.Name, err)
		}
	})
	return g.err
}

func (s *structure) analyse() error {
	errs := slices.Clone(s.errs)
	start, end := s.nodes[0], s.nodes[1]
	reachable := map[int]bool{start.index: true}
	for queue := []*node{start}; len(queue) > 0; queue = queue[1:] {
		for _, e := range queue[0].edges {
			if e.to.kind == dropNode || reachable[e.to.index] {
				continue
			}
			if e.to.index >= len(s.nodes) || s.nodes[e.to.index] != e.to {
				return fmt.Errorf("%q leads to %q, which is part of another graph", queue[0].name, e.to.name)
			}
			reachable[e.to.index] = true
			queue = append(queue, e.to)
		}
	}
	for _, n := range s.nodes {
		switch {
		case !reachable[n.index]:
			errs = append(errs, fmt.Errorf("nothing leads to %q", n.name))
		case n != end && len(n.edges) == 0:
			errs = append(errs, fmt.Errorf("%q leads nowhere; use Drop if that is intended", n.name))
		}
	}
	if err := errors.Join(errs...); err != nil {
		return err
	}
	dom := s.dominators()
	for _, n := range s.nodes {
		if n.kind == joinNode {
			n.parent = s.parentFork(n, dom)
			n.upstream = s.upstream(n)
		}
	}
	return nil
}

// dominators returns the immediate dominator of each node: the last node that
// all paths to it have in common.
func (s *structure) dominators() []*node {
	all := make([]map[int]bool, len(s.nodes))
	preds := make([][]int, len(s.nodes))
	for _, n := range s.nodes {
		for _, e := range n.edges {
			if e.to.kind != dropNode {
				preds[e.to.index] = append(preds[e.to.index], n.index)
			}
		}
	}
	all[0] = map[int]bool{0: true}
	for changed := true; changed; {
		changed = false
		for i := 1; i < len(s.nodes); i++ {
			var d map[int]bool
			for _, p := range preds[i] {
				if all[p] == nil {
					continue
				}
				if d == nil {
					d = map[int]bool{}
					for k := range all[p] {
						d[k] = true
					}
					continue
				}
				for k := range d {
					if !all[p][k] {
						delete(d, k)
					}
				}
			}
			if d == nil {
				continue
			}
			d[i] = true
			if len(d) != len(all[i]) { // sets only shrink after the first round
				all[i], changed = d, true
			}
		}
	}
	out := make([]*node, len(s.nodes))
	for i, d := range all {
		for k := range d { // the immediate dominator is dominated by all others
			if k != i && (out[i] == nil || len(all[k]) > len(all[out[i].index])) {
				out[i] = s.nodes[k]
			}
		}
	}
	return out
}

// parentFork finds the fork whose branches a join collects.
func (s *structure) parentFork(join *node, dom []*node) *node {
	for d := dom[join.index]; d != nil; d = dom[d.index] {
		if d.kind == joinNode { // forks up to its own parent are already closed
			if d = s.parentFork(d, dom); d == nil {
				return nil
			}
			continue
		}
		if d.forks() {
			return d
		}
	}
	return nil
}

// upstream returns the nodes from which a join can be reached without passing
// the fork it belongs to, which would start a new round.
func (s *structure) upstream(join *node) map[int]bool {
	up := map[int]bool{}
	for changed := true; changed; {
		changed = false
		for _, n := range s.nodes {
			if up[n.index] || n == join.parent {
				continue
			}
			for _, e := range n.edges {
				if e.to == join || up[e.to.index] {
					up[n.index], changed = true, true
					break
				}
			}
		}
	}
	return up
}

// Mermaid returns a diagram of the graph in the language of mermaid.js, which
// GitHub and many editors display.
func (g *Graph[S, In, Out]) Mermaid() string {
	var b strings.Builder
	b.WriteString("flowchart TD\n")
	id := func(n *node) string { return fmt.Sprintf("n%d", n.index) }
	quote := func(s string) string { return strings.ReplaceAll(s, `"`, "#quot;") }
	for _, n := range g.graph.nodes {
		shape := [2]string{`["`, `"]`}
		switch n.kind {
		case startNode, endNode:
			shape = [2]string{`(["`, `"])`}
		case joinNode:
			shape = [2]string{`[/"`, `"\]`}
		case askNode:
			shape = [2]string{`{{"`, `"}}`}
		}
		fmt.Fprintf(&b, "    %s%s%s%s\n", id(n), shape[0], quote(n.name), shape[1])
	}
	drops := 0
	for _, n := range g.graph.nodes {
		for _, e := range n.edges {
			to := id(e.to)
			if e.to.kind == dropNode {
				drops++
				to = fmt.Sprintf("drop%d((( )))", drops)
			}
			arrow := "-->"
			if e.label != "" {
				arrow = fmt.Sprintf(`-->|"%s"|`, quote(e.label))
			}
			fmt.Fprintf(&b, "    %s %s %s\n", id(n), arrow, to)
		}
	}
	return b.String()
}
