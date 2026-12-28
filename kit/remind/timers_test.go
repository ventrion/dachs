package remind_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/remind"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func set(args string) agenttest.Step { return agenttest.Call("set_timer", args) }

// clock notes when the model was asked, since the beginning.
func clock(times *[]time.Duration, steps ...agenttest.Step) *agenttest.Model {
	begin := time.Now()
	for i, step := range steps {
		steps[i] = func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			*times = append(*times, time.Since(begin).Round(time.Second))
			return step(ctx, p)
		}
	}
	return agenttest.Script(steps...)
}

func seconds(d []time.Duration) (out []string) {
	for _, d := range d {
		out = append(out, d.String())
	}
	return out
}

const buildDue = `The timer "build" that you have set went off. You wanted to be told: See if it is done.`

func TestTimers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var times []time.Duration
		m := clock(&times,
			set(`{"name":"build","in":"10m","text":"See if it is done."}`),
			agenttest.Text("I am waiting."),
			agenttest.Call("wait", `{}`),
			agenttest.Text("ok"),
		)
		wait := tool.New("wait", "", func(context.Context, struct{}) (string, error) { time.Sleep(time.Minute); return "", nil })
		r := start(t, m, "Go.", remind.Timers(remind.TimerConfig{}), agent.Tools(wait))
		equal(t, seconds(times), "0s", "0s", "10m0s", "11m0s")
		equal(t, told(r.Conversation.Messages), "", "", buildDue, "")
		if r.Output != "ok" || len(remind.Pending(r.Conversation.Messages)) != 0 {
			t.Error(r.Output)
		}
		if !strings.Contains(m.Prompts()[0].SystemText(), "timers") {
			t.Error("no instructions")
		}
	})
}

// A timer that goes off while the model is busy is told with the next request.
func TestTimerWhileBusy(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		wait := tool.New("wait", "", func(context.Context, struct{}) (string, error) { time.Sleep(5 * time.Minute); return "", nil })
		m := agenttest.Script(
			agenttest.Parts(
				&llm.ToolCallPart{Tool: "set_timer", CallID: "1", Args: `{"name":"a","in":"1m","text":"A"}`},
				&llm.ToolCallPart{Tool: "set_timer", CallID: "2", Args: `{"name":"b","in":"4m50s","text":"B"}`},
				&llm.ToolCallPart{Tool: "set_timer", CallID: "3", Args: `{"name":"c","in":"9m","text":"C"}`},
			),
			agenttest.Call("wait", `{}`),
			agenttest.Call("cancel_timer", `{"name":"d"}`),
			agenttest.Call("cancel_timer", `{"name":"c"}`),
			agenttest.Text("ok"),
		)
		begin := time.Now()
		r := start(t, m, "Go.", remind.Timers(remind.TimerConfig{}), agent.Tools(wait))
		got := told(r.Conversation.Messages)
		equal(t, got, "", "", "The timer \"a\" that you have set went off. You wanted to be told: A\nIt was due 4m0s ago.|The timer \"b\" that you have set went off. You wanted to be told: B", "", "")
		if took := time.Since(begin); took != 5*time.Minute {
			t.Error("took", took)
		}
		var results []string
		for _, m := range r.Conversation.Messages {
			if r, ok := m.(*llm.Request); ok {
				for _, p := range r.Parts {
					if p, ok := p.(*llm.ToolResultPart); ok && p.Tool == "cancel_timer" {
						results = append(results, p.Text)
					}
				}
			}
		}
		equal(t, results, `There is no timer "d". Timers: "c"`, "The timer is cancelled.")
	})
}

func TestRecurringTimer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var times []time.Duration
		m := clock(&times,
			set(`{"name":"x","in":"1m","every":"5m","times":3,"text":"Look."}`),
			agenttest.Text("1"), agenttest.Text("2"),
			set(`{"name":"x","in":"30s","every":"1h","text":"Look again."}`), // replaces it
			agenttest.Text("3"),
			agenttest.Call("cancel_timer", `{"name":"x"}`),
			agenttest.Text("ok"),
		)
		r := start(t, m, "Go.", remind.Timers(remind.TimerConfig{}))
		equal(t, seconds(times), "0s", "0s", "1m0s", "6m0s", "6m0s", "6m30s", "6m30s")
		const off = "The timer \"x\" that you have set went off. You wanted to be told: "
		equal(t, told(r.Conversation.Messages), "", "",
			off+"Look.\nIt will go off again in 5m0s, unless you cancel it.",
			off+"Look.\nIt will go off again in 5m0s, unless you cancel it.", "",
			off+"Look again.\nIt will go off again in 1h0m0s, unless you cancel it.", "")

		m = agenttest.Script(set(`{"name":"x","in":"1m","every":"5m","times":2,"text":"Look."}`), agenttest.Text("1"), agenttest.Text("2"), agenttest.Text("3"))
		begin := time.Now()
		r = start(t, m, "Go.", remind.Timers(remind.TimerConfig{}))
		if took := time.Since(begin); r.Output != "3" || took != 6*time.Minute {
			t.Error(r.Output, took)
		}
	})
}

// A run that does not wait leaves its timers to the application.
func TestPending(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		begin := time.Now()
		m := agenttest.Script(
			agenttest.Parts(
				&llm.ToolCallPart{Tool: "set_timer", CallID: "1", Args: `{"name":"later","in":"2h","text":"Later."}`},
				&llm.ToolCallPart{Tool: "set_timer", CallID: "2", Args: `{"name":"build","in":"10m","text":"See if it is done."}`},
				&llm.ToolCallPart{Tool: "set_timer", CallID: "3", Args: `{"name":"soon","in":"1m","text":"Soon."}`},
			),
			agenttest.Text("1"), agenttest.Text("2"), agenttest.Text("3"), agenttest.Text("4"),
		)
		o := remind.Timers(remind.TimerConfig{Wait: 5 * time.Minute})
		r := start(t, m, "Go.", o)
		if took := time.Since(begin); r.Output != "2" || took != time.Minute {
			t.Error(r.Output, took)
		}
		data, err := json.Marshal(r.Conversation)
		if err != nil {
			t.Fatal(err)
		}
		var stored agent.Conversation
		if err := json.Unmarshal(data, &stored); err != nil {
			t.Fatal(err)
		}
		timers := remind.Pending(stored.Messages)
		if len(timers) != 2 || timers[0] != (remind.Timer{Name: "build", Text: "See if it is done.", Due: timers[0].Due, Times: 1}) || timers[0].Due.Sub(begin) != 10*time.Minute || timers[1].Name != "later" {
			t.Fatalf("%+v", timers)
		}

		// Nothing is due yet, so there is nothing to ask the model.
		if r = start(t, m, "", o, agent.Continue(stored)); r.Output != "2" || len(m.Prompts()) != 3 {
			t.Error(r.Output, len(m.Prompts()))
		}
		time.Sleep(time.Until(timers[0].Due))
		r = start(t, m, "", o, agent.Continue(r.Conversation))
		got := told(r.Conversation.Messages)
		if r.Output != "3" || got[len(got)-1] != buildDue || len(remind.Pending(r.Conversation.Messages)) != 1 {
			t.Errorf("%s, %q", r.Output, got)
		}

		begin = time.Now()
		r = start(t, m, "How is it?", remind.Timers(remind.TimerConfig{Wait: -1}), agent.Continue(r.Conversation))
		if r.Output != "4" || time.Since(begin) != 0 {
			t.Error(r.Output, time.Since(begin))
		}
	})
}

func TestTimerMistakes(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		o := remind.Timers(remind.TimerConfig{Longest: time.Hour, Pending: 1, Wait: -1, Guide: "Set timers."})
		for args, want := range map[string]string{
			`{"name":"a","in":"2h","text":"x"}`:                 "between 1s and 1h0m0s",
			`{"name":"a","in":"0s","text":"x"}`:                 "between 1s",
			`{"name":"a","in":"1m","every":"-1m","text":"x"}`:   "between 1s",
			`{"name":" ","in":"1m","text":"x"}`:                 "needs a name",
			`{"name":"a","in":"soon","text":"x"}`:               "soon",
			`{"name":"other","in":"1m","text":"x"}`:             `only be 1 timers at a time. Cancel one of these first: "first"`,
			`{"name":"first","in":"2m","text":"replaces that"}`: "",
		} {
			m := agenttest.Script(set(`{"name":"first","in":"1m","text":"x"}`), set(args), agenttest.Text("ok"))
			r := start(t, m, "Go.", o)
			var retry string
			for _, m := range r.Conversation.Messages {
				if r, ok := m.(*llm.Request); ok {
					for _, p := range r.Parts {
						if p, ok := p.(*llm.ToolResultPart); ok && p.Outcome == llm.Retried {
							retry += p.Text
						}
					}
				}
			}
			if !strings.Contains(retry, want) || want == "" && retry != "" {
				t.Errorf("%s: %q", args, retry)
			}
			if timers := remind.Pending(r.Conversation.Messages); len(timers) != 1 || timers[0].Name != "first" {
				t.Errorf("%s: %+v", args, timers)
			}
		}
	})
}

// A run with timers ends at once when it is cancelled, or when a tool has
// delivered the output.
func TestTimersAndTheEnd(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		begin := time.Now()
		a := agent.Must(agent.New[string](agenttest.Script(set(`{"name":"a","in":"1h","text":"x"}`), agenttest.Text("ok")), remind.Timers(remind.TimerConfig{})))
		ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
		defer cancel()
		if _, err := a.Run(ctx, "Go."); !errors.Is(err, context.DeadlineExceeded) || time.Since(begin) != time.Minute {
			t.Error(err, time.Since(begin))
		}

		// The timer stops before the run notices that it has been cancelled.
		ctx, cancel = context.WithCancel(t.Context())
		a = agent.Must(agent.New[string](agenttest.Script(set(`{"name":"a","in":"1h","text":"x"}`), func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			cancel()
			time.Sleep(time.Second)
			return agenttest.Text("ok")(ctx, p)
		}), remind.Timers(remind.TimerConfig{})))
		if r, err := a.Run(ctx, "Go."); !errors.Is(err, context.Canceled) {
			t.Error(r, err)
		}

		begin = time.Now()
		submit := tool.New("submit", "", func(ctx context.Context, _ struct{}) (string, error) {
			return "", agent.RunFrom(ctx).SubmitOutput(ctx, "submitted")
		})
		m := agenttest.Script(set(`{"name":"a","in":"1h","text":"x"}`), agenttest.Call("submit", `{}`))
		if r := start(t, m, "Go.", agent.Tools(submit), remind.Timers(remind.TimerConfig{})); r.Output != "submitted" || time.Since(begin) != 0 {
			t.Error(r.Output, time.Since(begin))
		}
	})
}

// dying ends a workflow when a text is stored.
type dying struct {
	store.Store
	text string
	kill context.CancelFunc
}

func (d *dying) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	rev, err := d.Store.Put(ctx, key, value, revision)
	if strings.Contains(string(value), d.text) {
		d.kill()
	}
	return rev, err
}

// A workflow that is repeated after a crash asks the model the same things, and
// does not wait again for what is over.
func TestTimersInWorkflow(t *testing.T) {
	for _, text := range []string{"The timer is set.", "I am waiting.", "checked"} {
		t.Run(text, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				begin := time.Now()
				checks := 0
				check := tool.New("check", "", func(context.Context, struct{}) (string, error) {
					checks++
					time.Sleep(time.Minute)
					return "checked", nil
				})
				m := agenttest.Script(
					set(`{"name":"build","in":"10m","every":"10m","times":2,"text":"See if it is done."}`),
					agenttest.Text("I am waiting."),
					agenttest.Call("check", `{}`),
					agenttest.Text("Not yet."),
					agenttest.Text("ok"),
				)
				var h llm.History
				a := agent.Must(agent.New[string](m, agent.Tools(check), remind.Timers(remind.TimerConfig{}), remind.Time(remind.Clock{Every: time.Minute, Zone: time.UTC}), durable.Agent()))
				db := &store.Memory{}
				work := func(ctx context.Context, s store.Store) (string, error) {
					return (&durable.Engine{Store: s}).Workflow("work", func(ctx context.Context, in string) (string, error) {
						r, err := a.Run(ctx, in)
						if err != nil {
							return "", err
						}
						h = r.Conversation.Messages
						return r.Output, nil
					}).Run(ctx, "1", "Go.")
				}
				ctx, kill := context.WithCancel(t.Context())
				if out, err := work(ctx, &dying{db, text, kill}); err == nil {
					t.Fatal("not interrupted:", out)
				}
				time.Sleep(3 * time.Minute)
				out, err := work(t.Context(), db)
				if err != nil || out != "ok" || checks != 1 || len(m.Prompts()) != 5 {
					t.Fatal(out, err, checks, len(m.Prompts()))
				}
				if took := time.Since(begin); took != 20*time.Minute {
					t.Error("took", took)
				}
				var fired int
				for _, text := range told(h) {
					fired += strings.Count(text, `The timer "build"`)
				}
				if fired != 2 {
					t.Errorf("%q", told(h))
				}
			})
		})
	}
}

// A run that has to wait for a decision does not wait for timers. They are
// still there when it goes on.
func TestTimersAndPauses(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		begin := time.Now()
		m := agenttest.Script(
			set(`{"name":"build","in":"10m","text":"See if it is done."}`),
			agenttest.Call("deploy", `{}`),
			agenttest.Text("deployed"),
			agenttest.Text("ok"),
		)
		a := agent.Must(agent.New[string](m, remind.Timers(remind.TimerConfig{}), agent.Tools(do("deploy", tool.NeedsApproval()))))
		_, err := a.Run(t.Context(), "Go.")
		p, ok := errors.AsType[*agent.Paused](err)
		if !ok || time.Since(begin) != 0 {
			t.Fatal(err, time.Since(begin))
		}
		data, err := json.Marshal(p.Conversation)
		if err != nil {
			t.Fatal(err)
		}
		var stored agent.Conversation
		if err := json.Unmarshal(data, &stored); err != nil {
			t.Fatal(err)
		}
		time.Sleep(time.Minute)
		r, err := a.Run(t.Context(), "", agent.Resume(stored, agent.Decisions{"call_deploy": agent.Approve()}))
		if err != nil || r.Output != "ok" || time.Since(begin) != 10*time.Minute {
			t.Fatal(err, time.Since(begin))
		}
		got := told(r.Conversation.Messages)
		if got[len(got)-1] != buildDue {
			t.Errorf("%q", got)
		}

		// When somebody decides at once, the same run goes on to wait.
		begin = time.Now()
		m = agenttest.Script(
			set(`{"name":"build","in":"10m","text":"See if it is done."}`),
			agenttest.Call("deploy", `{}`),
			agenttest.Text("deployed"),
			agenttest.Text("ok"),
		)
		r = start(t, m, "Go.", agent.Tools(do("deploy", tool.NeedsApproval())),
			agent.OnPaused(func(context.Context, []agent.PendingCall) (agent.Decisions, error) {
				time.Sleep(time.Minute)
				return agent.Decisions{"call_deploy": agent.Approve()}, nil
			}), remind.Timers(remind.TimerConfig{}))
		if got := told(r.Conversation.Messages); r.Output != "ok" || time.Since(begin) != 10*time.Minute || got[len(got)-1] != buildDue {
			t.Errorf("%s after %s: %q", r.Output, time.Since(begin), got)
		}
	})
}
