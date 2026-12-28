package remind_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/remind"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// told returns what each request of a conversation tells the model beyond what
// the user and tools say.
func told(h llm.History) (out []string) {
	for _, m := range h {
		if r, ok := m.(*llm.Request); ok {
			var texts []string
			for _, p := range r.Parts {
				if c, ok := p.(*llm.ContextPart); ok {
					texts = append(texts, c.Text)
				}
			}
			out = append(out, strings.Join(texts, "|"))
		}
	}
	return out
}

func equal(t *testing.T, got []string, want ...string) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Errorf("got  %q\nwant %q", got, want)
	}
}

func do(name string, opts ...tool.Option) tool.Tool {
	return tool.New(name, "", func(context.Context, struct{}) (string, error) { return "done", nil }, opts...)
}

// script calls one tool after the other, and then says ok.
func script(tools ...string) (steps []agenttest.Step) {
	for _, name := range tools {
		if name == "" {
			steps = append(steps, agenttest.Text("ok"))
		} else {
			steps = append(steps, agenttest.Call(name, `{}`))
		}
	}
	return append(steps, agenttest.Text("ok"))
}

func start(t *testing.T, m llm.Model, prompt string, opts ...agent.Option) *agent.Result[string] {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), prompt)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestConditions(t *testing.T) {
	tools := agent.Tools(do("edit"), do("test"), do("look"))
	for _, c := range []struct {
		name string
		when remind.Condition
		want []string
	}{
		{"always", nil, []string{"x", "x", "x", "x", "x", "x", "x"}},
		{"every", remind.Every(2), []string{"", "", "x", "", "x", "", "x"}},
		{"never", remind.Every(0), []string{"", "", "", "", "", "", ""}},
		{"after", remind.After("edit", "test"), []string{"", "x", "", "", "x", "", ""}},
		{"without", remind.Without(2, "edit"), []string{"", "", "", "x", "", "", ""}},
		{"without another", remind.Without(1, "test"), []string{"", "x", "x", "x", "", "", "x"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			// The user says something else after the fifth response.
			m := agenttest.Script(script("edit", "look", "look", "test", "", "look")...)
			opts := []agent.Option{tools, remind.That(remind.Reminder{Text: "x", When: c.when})}
			r := start(t, m, "Go.", opts...)
			data, err := json.Marshal(r.Conversation)
			if err != nil {
				t.Fatal(err)
			}
			var stored agent.Conversation
			if err := json.Unmarshal(data, &stored); err != nil {
				t.Fatal(err)
			}
			r = start(t, m, "More.", append(opts, agent.Continue(stored))...)
			equal(t, told(r.Conversation.Messages), c.want...)
		})
	}
}

func TestThat(t *testing.T) {
	calls := 0
	var events []string
	m := agenttest.Script(script("a", "a", "a")...)
	r := start(t, m, "Go.", agent.Tools(do("a")),
		remind.That(
			remind.Reminder{Text: "once", When: remind.After("a"), Once: true},
			remind.Reminder{Text: "passing", When: remind.Every(2), Passing: true},
			remind.Reminder{Write: remind.Task, When: remind.Every(3)},
			remind.Reminder{Write: func(context.Context) (*llm.ContextPart, error) {
				if calls++; calls != 2 {
					return nil, nil
				}
				return &llm.ContextPart{Source: "weather", Text: "It rains."}, nil
			}},
		),
		agent.OnEvent(func(_ context.Context, ev agent.Event) {
			if ev, ok := ev.(*remind.Reminded); ok {
				events = append(events, ev.EventKind()+":"+ev.Part.Source+":"+ev.Part.Text)
			}
		}))
	const task = "You are still working on this request of the user:\nGo."
	equal(t, told(r.Conversation.Messages), "", "once|It rains.", "", task)
	var sent []string
	for _, p := range m.Prompts() {
		texts := told(p.Messages)
		sent = append(sent, texts[len(texts)-1])
	}
	equal(t, sent, "", "once|It rains.", "passing", task)
	equal(t, events, "reminded:reminder:once", "reminded:weather:It rains.", "reminded:reminder:passing", "reminded:reminder:"+task)
	for _, msg := range r.Conversation.Messages {
		if r, ok := msg.(*llm.Request); ok {
			for _, p := range r.Parts {
				if p, ok := p.(*llm.ContextPart); ok {
					want := map[string]llm.Authority{"once": llm.OperatorAuthority, "It rains.": llm.NoAuthority, task: llm.UserAuthority}[p.Text]
					if p.Authority != want || p.Time.IsZero() {
						t.Errorf("%q has the authority %v", p.Text, p.Authority)
					}
				}
			}
		}
	}

	if _, err := agent.New[string](m, remind.That(remind.Reminder{})); err == nil {
		t.Error("an empty reminder was accepted")
	}
	failing := remind.That(remind.Reminder{Write: func(context.Context) (*llm.ContextPart, error) { return nil, os.ErrClosed }})
	if _, err := agent.Must(agent.New[string](m, failing)).Run(t.Context(), "Go."); !errors.Is(err, os.ErrClosed) {
		t.Error(err)
	}
}

// Once counts what the model can still see.
func TestOnceAfterCompaction(t *testing.T) {
	m := agenttest.Script(agenttest.Text("ok"), agenttest.Text("ok"),
		agenttest.Parts(&llm.CompactionPart{Summary: "We talked."}, &llm.TextPart{Text: "ok"}), agenttest.Text("ok"))
	o := remind.That(remind.Reminder{Text: "x", Once: true})
	r := start(t, m, "1", o)
	for _, prompt := range []string{"2", "3", "4"} {
		r = start(t, m, prompt, o, agent.Continue(r.Conversation))
	}
	equal(t, told(r.Conversation.Messages), "x", "", "", "x")
}

func TestTask(t *testing.T) {
	var got []string
	m := agenttest.Script(
		func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			agent.RunFrom(ctx).Steer(llm.Text("Hurry."))
			return agenttest.Call("a", `{}`)(ctx, p)
		}, agenttest.Text("ok"), agenttest.Text("ok"))
	o := remind.That(remind.Reminder{Write: func(ctx context.Context) (*llm.ContextPart, error) {
		p, err := remind.Task(ctx)
		if p == nil {
			got = append(got, "")
		} else {
			got = append(got, strings.TrimPrefix(p.Text, "You are still working on this request of the user:\n"))
		}
		return p, err
	}, Passing: true})
	r := start(t, m, "Bake a cake.", o, agent.Tools(do("a")))
	start(t, m, "Eat it.", o, agent.Continue(r.Conversation))
	// The request about to be sent is not repeated, and what the user says in
	// between does not replace the task.
	equal(t, got, "", "Bake a cake.", "Bake a cake.")
}

func TestAt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		wait := tool.New("wait", "", func(context.Context, struct{}) (string, error) { time.Sleep(time.Minute); return "", nil })
		m := agenttest.Script(script("wait", "wait", "wait")...)
		r := start(t, m, "Go.", agent.Tools(wait), remind.That(remind.Reminder{Text: "Lunch.", When: remind.At(time.Now().Add(90 * time.Second))}))
		equal(t, told(r.Conversation.Messages), "", "", "Lunch.", "")
	})
}

func TestTime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) { // begins on Saturday, 1 January 2000, 00:00 UTC
		berlin, err := time.LoadLocation("Europe/Berlin")
		if err != nil {
			t.Skip(err)
		}
		wait := tool.New("wait", "", func(context.Context, struct{}) (string, error) { time.Sleep(20 * time.Minute); return "", nil })
		for _, c := range []struct {
			clock remind.Clock
			want  []string
		}{
			{remind.Clock{Zone: berlin}, []string{"Saturday, 1 January 2000 (CET)", "", "", ""}},
			{remind.Clock{Zone: time.UTC, Every: 30 * time.Minute}, []string{"Saturday, 1 January 2000, between 01:00 and 01:30 UTC", "", "Saturday, 1 January 2000, between 01:30 and 02:00 UTC", "Saturday, 1 January 2000, between 02:00 and 02:30 UTC"}},
			{remind.Clock{Zone: time.UTC, Every: 10 * time.Second}, []string{"02:00:00 and 02:00:10", "02:20:00 and", "02:40:00 and", "03:00:00 and"}},
		} {
			got := told(start(t, agenttest.Script(script("wait", "wait", "wait")...), "Go.", agent.Tools(wait), remind.Time(c.clock)).Conversation.Messages)
			for i, want := range c.want {
				if !strings.Contains(got[i], want) || want == "" && got[i] != "" {
					t.Errorf("request %d: %q", i+1, got[i])
				}
			}
		}
		if got := told(start(t, agenttest.Script(script()...), "Go.", remind.Time(remind.Clock{})).Conversation.Messages); !strings.Contains(got[0], "January 2000") && !strings.Contains(got[0], "December 1999") {
			t.Error(got)
		}
	})
}

func TestDirectory(t *testing.T) {
	dir := "/a"
	cd := tool.New("cd", "", func(context.Context, struct{}) (string, error) { dir = "/b\nx"; return "", nil })
	r := start(t, agenttest.Script(script("cd", "cd")...), "Go.", agent.Tools(cd), remind.Directory(func(context.Context) (string, error) { return dir, nil }))
	got := told(r.Conversation.Messages)
	if !strings.Contains(got[0], `"/a"`) || !strings.Contains(got[1], `"/b\nx"`) || got[2] != "" {
		t.Errorf("%q", got)
	}
	here, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if got := told(start(t, agenttest.Script(script()...), "Go.", remind.Directory(nil)).Conversation.Messages); !strings.Contains(got[0], here) {
		t.Error(got)
	}
}

// from has the test model answer as another one.
func from(provider, model string, step agenttest.Step) agenttest.Step {
	return func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		r, err := step(ctx, p)
		if r != nil {
			r.Provider, r.Model = provider, model
		}
		return r, err
	}
}

func TestOtherModels(t *testing.T) {
	small := agenttest.Script(from("a", "small-2026-01-01", agenttest.Text("1")), from("a", "small-2026-01-01", agenttest.Text("2")))
	small.ModelInfo = llm.Info{Provider: "a", Name: "small", Profile: llm.Profile{Tools: true}}
	large := agenttest.Script(from("b", "large", agenttest.Call("t", `{}`)), from("b", "large", agenttest.Text("3")),
		from("b", "large", agenttest.Parts(&llm.CompactionPart{Summary: "We talked."}, &llm.TextPart{Text: "4"})),
		from("b", "large", agenttest.Text("5")), from("b", "large", agenttest.Text("6")), from("b", "large", agenttest.Text("7")))
	large.ModelInfo = llm.Info{Provider: "b", Name: "large", Profile: llm.Profile{Tools: true}}
	o := agent.Options(remind.OtherModels(), agent.Tools(do("t")))
	r := start(t, small, "1", o)
	r = start(t, small, "2", o, agent.Continue(r.Conversation))
	for _, prompt := range []string{"3", "4", "5", "6"} {
		r = start(t, large, prompt, o, agent.Continue(r.Conversation))
	}
	const other = "another model"
	got := told(r.Conversation.Messages)
	for i, want := range []string{"", "", other, "", "", "", ""} {
		if want == "" && got[i] != "" || !strings.Contains(got[i], want) {
			t.Errorf("request %d: %q", i+1, got[i])
		}
	}
	if strings.Contains(strings.Join(got, ""), "small") {
		t.Error("the other model is named")
	}

	// What the note is about goes out of sight, but the note itself does not.
	h := slices.Insert(slices.Clone(r.Conversation.Messages), 4, llm.Message(&llm.Response{Parts: []llm.ResponsePart{&llm.CompactionPart{Summary: "We talked."}}}))
	r = start(t, large, "7", o, agent.Continue(agent.Conversation{Messages: h[:9]}))
	if got = told(r.Conversation.Messages); !strings.Contains(got[len(got)-1], "your own") {
		t.Errorf("%q", got)
	}
}
