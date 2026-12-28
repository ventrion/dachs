package remind

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// TimerConfig configures [Timers].
type TimerConfig struct {
	// Longest is the longest time a timer can be set to. The default is 24 hours.
	Longest time.Duration
	// Pending is how many timers there can be at a time. The default is 10.
	Pending int
	// Wait is how long a run waits for a timer to go off when the model is done
	// with everything else. By default it waits as long as it takes; with a
	// negative value it never waits. See [Pending] for timers that remain.
	Wait time.Duration
	// Guide replaces the instructions on how to use timers.
	Guide string
}

// Timer is a reminder the model has set for itself.
type Timer struct {
	Name string    `json:"name"`
	Text string    `json:"text"`
	Due  time.Time `json:"due"`
	// Every and Times are set for a timer that goes off several times. Times is
	// how many are left.
	Every time.Duration `json:"every,omitzero"`
	Times int           `json:"times,omitzero"`
}

const timerGuide = `You can set timers to come back to something later, for example to see whether a build has finished. Do not use them to put off what you can do now. If there is nothing else to do until a timer goes off, simply end your answer; you will be called again.`

const (
	metaSet     = "remind.timer"     // of the result that sets a timer
	metaCancel  = "remind.cancelled" // of the result that cancels one: its name
	metaFired   = "remind.fired"     // of the request that has the text of timers: their names and the time
	timerSource = "timer"
)

type fired struct {
	Names []string  `json:"names"`
	At    time.Time `json:"at"`
}

// Timers lets the model set timers, with the tools set_timer and cancel_timer.
// When a timer goes off, the model gets its text with the next request, and a
// run whose model is done otherwise waits for it.
//
// Timers are a part of the conversation. They are still there when a run is
// continued after a pause or in another process, or when a workflow is repeated
// after a crash.
func Timers(c TimerConfig) agent.Option {
	c.Longest, c.Pending = cmp.Or(c.Longest, 24*time.Hour), cmp.Or(c.Pending, 10)
	return func(s *agent.Setup) error {
		w := &watch{TimerConfig: c}
		return s.Apply(
			agent.Instructions(cmp.Or(c.Guide, timerGuide)),
			agent.Tools(
				tool.New("set_timer", "Sets a timer. A timer with the same name is replaced.", c.set, tool.OfKind(tool.Thinks)),
				tool.New("cancel_timer", "Cancels a timer.", cancelTimer, tool.OfKind(tool.Thinks)),
			),
			agent.Use(agent.Hooks{Compose: w.compose, Output: w.output, Tool: w.tool, Paused: w.paused}),
		)
	}
}

// Pending returns the timers of a conversation that have not gone off yet, the
// next one first. An application whose runs do not wait for them uses it to
// continue the conversation in time, for which it needs no prompt:
//
//	for _, t := range remind.Pending(r.Conversation.Messages) {
//		queue.At(t.Due, func() { a.Run(ctx, "", agent.Continue(r.Conversation)) })
//	}
func Pending(h llm.History) []Timer {
	all := map[string]Timer{}
	for _, m := range h {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range r.Parts {
			res, ok := p.(*llm.ToolResultPart)
			if !ok {
				continue
			}
			if t, ok := meta[Timer](res.Meta, metaSet); ok {
				all[t.Name] = t
			}
			if name, ok := meta[string](res.Meta, metaCancel); ok {
				delete(all, name)
			}
		}
		f, _ := meta[fired](r.Meta, metaFired)
		for _, name := range f.Names {
			t := all[name]
			if t.Times--; t.Times <= 0 {
				delete(all, name)
				continue
			}
			t.Due = f.At.Add(t.Every)
			all[name] = t
		}
	}
	return slices.SortedFunc(maps.Values(all), func(a, b Timer) int {
		return cmp.Or(a.Due.Compare(b.Due), strings.Compare(a.Name, b.Name))
	})
}

// meta returns a value, which may have been stored as JSON in the meantime.
func meta[T any](m map[string]any, key string) (v T, ok bool) {
	switch x := m[key].(type) {
	case nil:
		return v, false
	case T:
		return x, true
	default:
		return v, jsonx.Convert(x, &v) == nil
	}
}

type setArgs struct {
	Name  string        `json:"name" description:"A short name"`
	In    time.Duration `json:"in" description:"When it goes off, from now, such as 90s, 10m or 1h30m"`
	Text  string        `json:"text" description:"What you want to be told then: what to do and what you need to know for it"`
	Every time.Duration `json:"every,omitzero" description:"Let it go off again and again, with this time in between"`
	Times int           `json:"times,omitzero" minimum:"1" maximum:"100" description:"How often it goes off if every is given. Default: 10"`
}

func (c TimerConfig) set(ctx context.Context, in setArgs) (tool.Result, error) {
	run := agent.RunFrom(ctx)
	t := Timer{Name: strings.TrimSpace(in.Name), Text: strings.TrimSpace(in.Text), Times: 1}
	if t.Name == "" || t.Text == "" {
		return tool.Result{}, llm.Retryf("A timer needs a name and a text.")
	}
	if in.Every != 0 {
		t.Every, t.Times = in.Every, cmp.Or(in.Times, 10)
	}
	for _, d := range []time.Duration{in.In, cmp.Or(in.Every, time.Second)} {
		if d < time.Second || d > c.Longest {
			return tool.Result{}, llm.Retryf("Times have to be between 1s and %s.", c.Longest)
		}
	}
	others := slices.DeleteFunc(Pending(run.Messages()), func(o Timer) bool { return o.Name == t.Name })
	if len(others) >= c.Pending {
		return tool.Result{}, llm.Retryf("There can only be %d timers at a time. Cancel one of these first: %s", c.Pending, names(others))
	}
	t.Due = run.Runtime().Now().Add(in.In)
	return tool.Result{Value: "The timer is set.", Meta: map[string]any{metaSet: t}}, nil
}

type cancelArgs struct {
	Name string `json:"name"`
}

func cancelTimer(ctx context.Context, in cancelArgs) (tool.Result, error) {
	name, all := strings.TrimSpace(in.Name), Pending(agent.RunFrom(ctx).Messages())
	if !slices.ContainsFunc(all, func(t Timer) bool { return t.Name == name }) {
		return tool.Result{Value: fmt.Sprintf("There is no timer %q. Timers: %s", name, cmp.Or(names(all), "none"))}, nil
	}
	return tool.Result{Value: "The timer is cancelled.", Meta: map[string]any{metaCancel: name}}, nil
}

func names(timers []Timer) string {
	var list []string
	for _, t := range timers {
		list = append(list, fmt.Sprintf("%q", t.Name))
	}
	return strings.Join(list, ", ")
}

// watch looks after the timers during a run.
type watch struct {
	TimerConfig
	asked bool // the model has been asked in this run

	mu      sync.Mutex
	stop    chan struct{} // ends waiting for the next timer
	message string        // the ID of the message that ends the waiting of the run
}

// compose adds the texts of timers that have gone off to a request.
func (w *watch) compose(ctx context.Context, r *llm.Request) error {
	w.asked = true
	run := agent.RunFrom(ctx)
	w.rest(run)
	h := append(run.Messages(), r)
	timers := Pending(h)
	if len(timers) == 0 {
		return nil
	}
	now, err := now(ctx)
	if err != nil {
		return err
	}
	f := fired{At: now}
	for _, t := range timers {
		if t.Due.After(now) {
			continue
		}
		text := fmt.Sprintf("The timer %q that you have set went off. You wanted to be told: %s", t.Name, t.Text)
		if late := now.Sub(t.Due).Round(time.Minute); late >= time.Minute {
			text += fmt.Sprintf("\nIt was due %s ago.", late)
		}
		if t.Times > 1 {
			text += fmt.Sprintf("\nIt will go off again in %s, unless you cancel it.", t.Every)
		}
		part := &llm.ContextPart{Source: timerSource, Text: text, Time: now}
		r.Parts = append(r.Parts, part)
		run.Emit(&Reminded{part})
		f.Names = append(f.Names, t.Name)
	}
	if len(f.Names) > 0 {
		r.Meta = maps.Clone(r.Meta)
		if r.Meta == nil {
			r.Meta = map[string]any{}
		}
		r.Meta[metaFired] = f
		timers = Pending(h)
	}
	if len(timers) > 0 && (w.Wait == 0 || timers[0].Due.Sub(now) <= w.Wait) {
		return w.await(ctx, timers[0].Due)
	}
	return nil
}

// await keeps the run from ending until a timer goes off. The timer itself is
// dealt with in compose, so that everything happens in the same way when a
// workflow is repeated, only faster.
func (w *watch) await(ctx context.Context, due time.Time) error {
	run, stop := agent.RunFrom(ctx), make(chan struct{})
	w.mu.Lock()
	w.stop = stop
	w.mu.Unlock()
	return run.Go(ctx, func(ctx context.Context) error {
		alarm := time.NewTimer(time.Until(due))
		defer alarm.Stop()
		select {
		case <-alarm.C:
		case <-stop:
			return nil
		case <-ctx.Done():
			return nil
		}
		w.mu.Lock()
		defer w.mu.Unlock()
		if w.stop != stop {
			return nil
		}
		var err error
		w.message, err = run.Enqueue() // an empty message is enough for another request
		return err
	})
}

// rest stops waiting.
func (w *watch) rest(run *agent.Run) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.stop != nil {
		close(w.stop)
		w.stop = nil
	}
	if w.message != "" {
		run.Withdraw(w.message)
		w.message = ""
	}
}

// output looks for timers that went off since the last run, if this one begins
// where the other ended and the model would not be asked anything.
func (w *watch) output(ctx context.Context, o *agent.OutputCall, next agent.OutputFunc) (any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err // that is why the run waits no longer, and not because a timer went off
	}
	v, err := next(ctx, o)
	if w.asked || err != nil {
		return v, err
	}
	run := agent.RunFrom(ctx)
	timers := Pending(run.Messages())
	if len(timers) == 0 {
		return v, nil
	}
	now, err := now(ctx)
	if err != nil {
		return nil, err
	}
	if !timers[0].Due.After(now) {
		_, err = run.Enqueue()
	}
	return v, err
}

// tool lets the run end when a tool has submitted its output.
func (w *watch) tool(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	v, err := next(ctx, c)
	if run := agent.RunFrom(ctx); err == nil && run.Effects().Output != nil {
		w.rest(run)
	}
	return v, err
}

// paused lets the run end when it has to wait for a decision. If it goes on
// after all, the next request starts to wait again.
func (w *watch) paused(ctx context.Context, _ []agent.PendingCall) (agent.Decisions, error) {
	w.rest(agent.RunFrom(ctx))
	return nil, nil
}
