package graph

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
)

type state struct {
	Log []string `json:"log"`
}

func (r *state) add(s string) { r.Log = append(r.Log, s) }

func pure[I, O any](f func(I) O) func(context.Context, *Run[state], I) (O, error) {
	return func(_ context.Context, r *Run[state], in I) (O, error) {
		out := f(in)
		r.Lock()
		defer r.Unlock()
		r.State.add(fmt.Sprintf("%v>%v", in, out))
		return out, nil
	}
}

func sorted(acc []int, v int) ([]int, error) {
	acc = append(acc, v)
	slices.Sort(acc)
	return acc, nil
}

func TestSequence(t *testing.T) {
	g := New[state, int, string]("seq")
	double := g.Step("double", pure(func(n int) int { return 2 * n }))
	format := g.Step("format", pure(func(n int) string { return fmt.Sprint("=", n) }))
	g.Start().To(double)
	double.To(format)
	format.To(g.End())
	var s state
	out, err := g.Run(t.Context(), &s, 4)
	if err != nil || out != "=8" || fmt.Sprint(s.Log) != "[4>8 8>=8]" {
		t.Error(out, err, s.Log)
	}
	var events []string
	for e, err := range g.Steps(t.Context(), nil, 1) {
		if err != nil {
			t.Fatal(err)
		}
		events = append(events, fmt.Sprint(e.Node, " ", e.Kind, " ", e.Value))
	}
	want := "double started 1|double finished 2|format started 2|format finished =2|end finished =2"
	if got := strings.Join(events, "|"); got != want {
		t.Error(got)
	}
	want = `flowchart TD
    n0(["start"])
    n1(["end"])
    n2["double"]
    n3["format"]
    n0 --> n2
    n2 --> n3
    n3 --> n1
`
	if got := g.Mermaid(); got != want {
		t.Error(got)
	}
}

// nested spreads twice and joins twice.
func nested() *Graph[state, []int, []int] {
	g := New[state, []int, []int]("nested")
	expand := g.Step("expand", pure(func(n int) []int {
		var l []int
		for i := range n {
			l = append(l, n*10+i)
		}
		return l
	}))
	inc := g.Step("inc", pure(func(n int) int { return n + 100 }))
	inner := g.Join("inner", Sum[int])
	outer := g.Join("outer", sorted)
	Each(g.Start(), expand)
	Each(expand, inc)
	inc.To(inner)
	inner.To(outer)
	outer.To(g.End())
	return g
}

func TestNestedForks(t *testing.T) {
	g := nested()
	for _, c := range []struct {
		in   []int
		want string
	}{
		{[]int{1, 2, 3}, "[110 241 393]"},
		{[]int{0, 1}, "[0 110]"}, // an empty list still has a sum
		{nil, "[]"},
	} {
		for _, workers := range []int{0, 1, 2} {
			out, err := g.Run(t.Context(), nil, c.in, Workers(workers))
			if err != nil || fmt.Sprint(out) != c.want {
				t.Error(c.in, out, err)
			}
		}
	}
}

func TestBroadcastAndBranches(t *testing.T) {
	g := New[state, int, string]("branches")
	a := g.Step("a", pure(func(n int) int { return n + 1 }))
	b := g.Step("b", pure(func(n int) int { return n + 2 }))
	sum := g.Join("sum", Sum[int])
	small := g.Step("small", pure(func(n int) string { return fmt.Sprint("small ", n) }))
	big := g.Step("big", pure(func(n int) string { return fmt.Sprint("big ", n) }))
	g.Start().To(a, b)
	a.To(sum)
	b.When("odd is dropped", func(n int) bool { return n%2 == 1 }, Drop[int]()).Else(sum)
	sum.Else(big).When("< 10", func(n int) bool { return n < 10 }, small)
	small.To(g.End())
	big.To(g.End())
	for in, want := range map[int]string{0: "small 3", 1: "small 2", 10: "big 23"} {
		if out, err := g.Run(t.Context(), nil, in); err != nil || out != want {
			t.Error(in, out, err)
		}
	}
	if d := g.Mermaid(); !strings.Contains(d, `n3 -->|"odd is dropped"| drop1((( )))`) || !strings.Contains(d, `n4 -->|"#lt; 10"|`) && !strings.Contains(d, `n4 -->|"< 10"| n5`) {
		t.Error(d)
	}
}

type shape interface{ area() float64 }
type square struct{ Side float64 }
type circle struct{ Radius float64 }

func (s square) area() float64  { return s.Side * s.Side }
func (c *circle) area() float64 { return 3 * c.Radius * c.Radius }

func TestCases(t *testing.T) {
	g := New[state, float64, string]("shapes")
	pick := g.Step("pick", pure(func(f float64) shape {
		switch {
		case f > 0:
			return square{f}
		case f < 0:
			return &circle{-f}
		}
		return nil
	}))
	sq := g.Step("square", pure(func(s square) string { return fmt.Sprint("square ", s.area()) }))
	ci := g.Step("circle", pure(func(c *circle) string { return fmt.Sprint("circle ", c.area()) }))
	g.Start().To(pick)
	pick.Case(sq).Case(ci)
	sq.To(g.End())
	ci.To(g.End())
	for in, want := range map[float64]string{2: "square 4", -1: "circle 3"} {
		if out, err := g.Run(t.Context(), nil, in); err != nil || out != want {
			t.Error(in, out, err)
		}
	}
	var e *StepError
	if _, err := g.Run(t.Context(), nil, 0); !errors.As(err, &e) || e.Node != "pick" {
		t.Error(err)
	}
}

func TestLoop(t *testing.T) {
	g := New[state, int, []int]("loop")
	inc := g.Step("inc", pure(func(n int) int { return n + 1 }))
	split := g.Step("split", pure(func(n int) []int { return []int{n, n} }))
	id := g.Step("id", pure(func(n int) int { return n }))
	all := g.Join("all", Append[int])
	first := g.Step("first", pure(func(l []int) int { return l[0] }))
	g.Start().To(inc)
	inc.To(split)
	Each(split, id)
	id.To(all)
	all.When("done", func(l []int) bool { return l[0] >= 3 }, g.End()).Else(first)
	first.To(inc)
	var s state
	out, err := g.Run(t.Context(), &s, 0)
	if err != nil || fmt.Sprint(out) != "[3 3]" || len(s.Log) != 3+3+6+2 {
		t.Error(out, err, s.Log)
	}
}

func TestEnoughCancels(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var cancelled atomic.Int32
		g := New[state, []int, int]("race")
		sleep := g.Step("sleep", func(ctx context.Context, _ *Run[state], n int) (int, error) {
			select {
			case <-time.After(time.Duration(n) * time.Hour):
				return n, nil
			case <-ctx.Done():
				cancelled.Add(1)
				return 0, ctx.Err()
			}
		})
		fastest := g.Join("fastest", First[int])
		pause := g.Step("pause", pure(func(n int) int { time.Sleep(time.Minute); return n }))
		Each(g.Start(), sleep)
		sleep.To(fastest)
		fastest.To(pause)
		pause.To(g.End())
		out, err := g.Run(t.Context(), nil, []int{3, 1, 2})
		if err != nil || out != 1 || cancelled.Load() != 2 {
			t.Error(out, err, cancelled.Load())
		}
	})
}

func TestGenerate(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		g := New[state, int, []string]("generate")
		start := time.Now()
		tick := g.Generate("tick", func(ctx context.Context, r *Run[state], n int, emit func(int) error) error {
			for i := range n {
				time.Sleep(time.Second)
				if err := emit(i); err != nil {
					return err
				}
			}
			return nil
		})
		stamp := g.Step("stamp", func(ctx context.Context, r *Run[state], n int) (string, error) {
			return fmt.Sprint(n, "@", time.Since(start)), nil
		})
		all := g.Join("all", Append[string])
		g.Start().To(tick)
		tick.To(stamp)
		stamp.To(all)
		all.To(g.End())
		if out, err := g.Run(t.Context(), nil, 3); err != nil || fmt.Sprint(out) != "[0@1s 1@2s 2@3s]" {
			t.Error(out, err)
		}
		if out, err := g.Run(t.Context(), nil, 0); err != nil || len(out) != 0 {
			t.Error(out, err)
		}
	})
}

func TestAsk(t *testing.T) {
	type question struct {
		Text string `json:"text"`
	}
	g := New[state, int, string]("ask")
	pose := g.Step("pose", pure(func(n int) question { return question{fmt.Sprint("is ", n, " ok?")} }))
	approve := g.Ask[question, bool]("approve")
	other := g.Step("other", pure(func(n int) bool { return n > 0 }))
	both := g.Join("both", func(acc []bool, v bool) ([]bool, error) { return append(acc, v), nil })
	format := g.Step("format", pure(func(l []bool) string { return fmt.Sprint(l) }))
	g.Start().To(pose, other)
	pose.To(approve)
	approve.To(both)
	other.To(both)
	both.To(format)
	format.To(g.End())

	s := state{}
	_, err := g.Run(t.Context(), &s, 7)
	var p *Paused
	if !errors.As(err, &p) || len(p.Questions) != 1 || p.Questions[0].Value != (question{"is 7 ok?"}) {
		t.Fatal(err)
	}
	stored := jsonx.MustMarshal(p.Snapshot)
	id := p.Questions[0].ID
	for _, c := range []struct {
		answers map[string]any
		want    string
	}{
		{map[string]any{id: false}, "[true false]"},
		{map[string]any{id: jsontext.Value("true")}, "[true true]"},
		{map[string]any{id: "yes"}, "graph: resuming: the answer to approve-2 has the wrong type string"},
		{map[string]any{"x": true}, `graph: resuming: there is no open question "x"`},
		{nil, "graph: waiting for an answer to approve"},
	} {
		var snap Snapshot
		if err := jsonx.Unmarshal(stored, &snap); err != nil {
			t.Fatal(err)
		}
		out, err := g.Resume(t.Context(), &snap, c.answers)
		if err != nil {
			out = err.Error()
		}
		if out != c.want {
			t.Errorf("%v: %s", c.answers, out)
		}
	}
}

// TestResumeAnywhere interrupts a run at each snapshot and checks that it
// arrives at the same result from there.
func TestResumeAnywhere(t *testing.T) {
	g := nested()
	tick := New[state, int, []int]("ticks")
	gen := tick.Generate("gen", func(ctx context.Context, r *Run[state], n int, emit func(int) error) error {
		for i := range n {
			if err := emit(i); err != nil {
				return err
			}
		}
		return nil
	})
	sq := tick.Step("sq", pure(func(n int) int { return n * n }))
	all := tick.Join("all", sorted)
	tick.Start().To(gen)
	gen.To(sq)
	sq.To(all)
	all.To(tick.End())

	run := func(name, want string, start func(Option) (any, error), resume func(*Snapshot) (any, error)) {
		var stored [][]byte
		out, err := start(Save(func(_ context.Context, s *Snapshot) error {
			b, err := jsonx.Marshal(s)
			stored = append(stored, b)
			return err
		}))
		if err != nil || fmt.Sprint(out) != want {
			t.Fatal(name, out, err)
		}
		if len(stored) < 5 {
			t.Error(name, "only", len(stored), "snapshots")
		}
		for i, b := range stored {
			var s Snapshot
			if err := jsonx.Unmarshal(b, &s); err != nil {
				t.Fatal(err)
			}
			if out, err := resume(&s); err != nil || fmt.Sprint(out) != want {
				t.Errorf("%s from snapshot %d: %v %v\n%s", name, i, out, err, b)
			}
		}
	}
	run("nested", "[110 241 393]",
		func(o Option) (any, error) { return g.Run(t.Context(), nil, []int{1, 2, 3}, o) },
		func(s *Snapshot) (any, error) { return g.Resume(t.Context(), s, nil) })
	run("ticks", "[0 1 4 9 16 25]",
		func(o Option) (any, error) { return tick.Run(t.Context(), nil, 6, o, Workers(2)) },
		func(s *Snapshot) (any, error) { return tick.Resume(t.Context(), s, nil) })
}

func TestFailures(t *testing.T) {
	boom := errors.New("boom")
	g := New[state, int, int]("fail")
	bad := g.Step("bad", func(context.Context, *Run[state], int) (int, error) { return 0, boom })
	slow := g.Step("slow", func(ctx context.Context, _ *Run[state], _ int) (int, error) { <-ctx.Done(); return 0, ctx.Err() })
	g.Start().To(bad, slow)
	bad.To(g.End())
	slow.To(g.End())
	if _, err := g.Run(t.Context(), nil, 1); !errors.Is(err, boom) || err.Error() != "graph: step bad: boom" {
		t.Error(err)
	}

	hang := New[state, int, int]("hang")
	wait := hang.Step("wait", func(ctx context.Context, _ *Run[state], _ int) (int, error) { <-ctx.Done(); return 0, ctx.Err() })
	hang.Start().To(wait)
	wait.To(hang.End())
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()
	if _, err := hang.Run(ctx, nil, 1); err != context.DeadlineExceeded {
		t.Error(err)
	}
	for range hang.Steps(t.Context(), nil, 1) {
		break // must not leak or block
	}

	broken := New[state, int, int]("broken")
	x := broken.Step("x", pure(func(n int) int { return n }))
	broken.Step("x", pure(func(n int) int { return n }))
	broken.Start().To(x)
	err := broken.Check()
	if err == nil || !strings.Contains(err.Error(), `two nodes are named "x"`) || !strings.Contains(err.Error(), `"x" leads nowhere`) || !strings.Contains(err.Error(), `nothing leads to "end"`) {
		t.Error(err)
	}

	drop := New[state, int, int]("drop")
	drop.Start().When("never", func(int) bool { return false }, drop.End()).Else(Drop[int]())
	if _, err := drop.Run(t.Context(), nil, 1); err == nil || err.Error() != "graph: no value has reached the end" {
		t.Error(err)
	}

	defer func() {
		if p := recover(); p == nil || !strings.Contains(fmt.Sprint(p), "step panics: ouch") {
			t.Error(p)
		}
	}()
	pan := New[state, int, int]("panic")
	panics := pan.Step("panics", pure(func(int) int { panic("ouch") }))
	pan.Start().To(panics)
	panics.To(pan.End())
	pan.Run(t.Context(), nil, 1)
}

// A generator can hold the lock while it emits, even if the run is saved
// meanwhile.
func TestEmitWithLock(t *testing.T) {
	g := New[state, string, []string]("g")
	list := g.Generate("list", func(_ context.Context, r *Run[state], _ string, emit func(string) error) error {
		r.Lock()
		defer r.Unlock()
		for _, s := range r.State.Log {
			if err := emit(s); err != nil {
				return err
			}
			time.Sleep(20 * time.Millisecond) // a mutex and synctest do not go together
		}
		return nil
	})
	work := g.Step("work", func(_ context.Context, _ *Run[state], s string) (string, error) { return s + "!", nil })
	all := g.Join("all", Append[string])
	g.Start().To(list)
	list.To(work)
	work.To(all)
	all.To(g.End())
	saved := 0
	save := Save(func(context.Context, *Snapshot) error { saved++; return nil })
	out, err := g.Run(t.Context(), &state{Log: []string{"a", "b", "c"}}, "", save)
	slices.Sort(out)
	if err != nil || fmt.Sprint(out) != "[a! b! c!]" || saved < 2 {
		t.Error(out, err, saved)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Millisecond)
	defer cancel()
	if _, err := g.Run(ctx, &state{Log: []string{"a", "b", "c"}}, "", save); !errors.Is(err, context.DeadlineExceeded) {
		t.Error(err)
	}
}
