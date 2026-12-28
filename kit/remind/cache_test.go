package remind_test

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/remind"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/tool"
)

// used answers a request with the given numbers of tokens, and calls a tool if
// it has a name.
func used(tool string, input, read, write int, parts ...llm.ResponsePart) agenttest.Step {
	return func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		if tool != "" {
			parts = append(parts, &llm.ToolCallPart{Tool: tool, CallID: "1", Args: `{}`})
		} else {
			parts = append(parts, &llm.TextPart{Text: "ok"})
		}
		r, err := agenttest.Parts(parts...)(ctx, p)
		if err == nil {
			r.Usage = llm.Usage{InputTokens: input, CacheReadTokens: read, CacheWriteTokens: write}
		}
		return r, err
	}
}

func TestWatchCache(t *testing.T) {
	search := &llm.NativeCallPart{Tool: "web_search", CallID: "n", Args: `{}`}
	short := agent.Caching(llm.CacheShort)
	// The instructions, the tools or the settings change with the second request.
	second := func(ctx context.Context) bool { return agent.RunFrom(ctx).Step() > 1 }
	for _, c := range []struct {
		name  string
		opts  agent.Option
		steps []agenttest.Step
		want  []string
	}{
		{"works", short, []agenttest.Step{used("a", 10000, 0, 10000), used("a", 12000, 10000, 2000), used("", 13000, 11900, 1100)}, nil},
		{"unexplained", short, []agenttest.Step{used("a", 10000, 0, 10000), used("", 12000, 4000, 8000)}, []string{"cache_lost 4000 of 10000: unexplained  0s"}},
		{"little", short, []agenttest.Step{used("a", 10000, 0, 10000), used("a", 12000, 8001, 3999), used("", 100000, 11000, 0)}, nil},
		{"small share", short, []agenttest.Step{used("a", 100000, 0, 100000), used("", 100000, 95000, 5000)}, nil},
		{"reported once", short, []agenttest.Step{used("a", 10000, 0, 10000), used("a", 10000, 0, 10000), used("a", 10000, 0, 10000), used("a", 10000, 10000, 0), used("", 10000, 0, 10000)},
			[]string{"cache_lost 0 of 10000: unexplained  0s", "cache_lost 0 of 10000: unexplained  0s"}},
		{"expired", short, []agenttest.Step{used("wait", 10000, 0, 10000), used("", 12000, 0, 12000)}, []string{"cache_lost 0 of 10000: expired  6m0s"}},
		{"kept for longer", agent.Caching(llm.CacheLong), []agenttest.Step{used("wait", 10000, 0, 10000), used("", 12000, 0, 12000)}, []string{"cache_lost 0 of 10000: unexplained  6m0s"}},
		{"instructions", agent.Options(short, agent.InstructionsFunc(func(ctx context.Context) (string, error) { return fmt.Sprint(second(ctx)), nil })),
			[]agenttest.Step{used("a", 10000, 0, 10000), used("", 12000, 1000, 11000)}, []string{"cache_lost 1000 of 10000: changed the instructions 0s"}},
		{"settings", agent.Options(short, agent.SettingsFunc(func(ctx context.Context) (s llm.Settings, err error) {
			if second(ctx) {
				s.Thinking = llm.EffortHigh
			}
			return s, nil
		})), []agenttest.Step{used("a", 10000, 0, 10000), used("", 12000, 1000, 11000)}, []string{"cache_lost 1000 of 10000: changed the settings 0s"}},
		{"messages", agent.Options(short, remind.That(remind.Reminder{Text: "x", When: remind.After("wait"), Passing: true})),
			[]agenttest.Step{used("wait", 10000, 0, 10000), used("a", 12000, 10000, 2000), used("", 20000, 0, 0)}, []string{"cache_lost 0 of 12000: changed message 3 of 3 0s"}},
		{"nothing reported", nil, []agenttest.Step{used("a", 10000, 9000, 0), used("", 12000, 0, 0)}, nil},
		{"compacted", short, []agenttest.Step{used("a", 10000, 0, 10000, &llm.CompactionPart{Summary: "We talked."}), used("", 12000, 0, 3000)}, nil},
		{"native tools", short, []agenttest.Step{used("a", 10000, 0, 10000), used("a", 40000, 30000, 10000, search), used("", 14000, 12000, 1000)}, nil},
		{"switched off", agent.Caching(llm.CacheOff), []agenttest.Step{used("a", 10000, 0, 10000), used("a", 10000, 0, 0), used("", 10000, 0, 0)}, nil},

		{"unused", nil, []agenttest.Step{used("a", 5000, 0, 0), used("a", 6000, 0, 0), used("", 7000, 0, 0)}, []string{"cache_unused 6000 false "}},
		{"cache_unused although requested", agent.Options(short, agent.InstructionsFunc(func(ctx context.Context) (string, error) { return fmt.Sprint(agent.RunFrom(ctx).Step()), nil })),
			[]agenttest.Step{used("a", 5000, 0, 0), used("", 6000, 0, 0)}, []string{"cache_unused 6000 true the instructions"}},
		{"small prompts", nil, []agenttest.Step{used("a", 4000, 0, 0), used("", 6000, 0, 0)}, nil},
		{"too late for a cache", nil, []agenttest.Step{used("wait", 5000, 0, 0), used("", 6000, 0, 0)}, nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var events []string
				opts := []agent.Option{agent.Tools(do("a"), pause("wait", 6*time.Minute)), remind.WatchCache(), watch(&events)}
				if c.opts != nil {
					opts = append(opts, c.opts)
				}
				start(t, agenttest.Script(c.steps...), "Go.", opts...)
				equal(t, events, c.want...)
			})
		})
	}
}

func pause(name string, d time.Duration) tool.Tool {
	return tool.New(name, "", func(context.Context, struct{}) (string, error) { time.Sleep(d); return "", nil })
}

// watch notes the events of WatchCache.
func watch(events *[]string) agent.Option {
	return agent.OnEvent(func(_ context.Context, ev agent.Event) {
		switch ev := ev.(type) {
		case *remind.CacheLost:
			*events = append(*events, fmt.Sprintf("%s %d of %d: %s %s %s", ev.EventKind(), ev.Read, ev.Expected, ev.Reason, ev.Changed, ev.Idle))
		case *remind.CacheUnused:
			*events = append(*events, fmt.Sprintf("%s %d %v %s", ev.EventKind(), ev.Tokens, ev.Requested, ev.Changed))
		}
	})
}

// Requests are compared with those of earlier runs, but only with those to the
// same model.
func TestWatchCacheAcrossRuns(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var events []string
		opts := []agent.Option{remind.WatchCache(), watch(&events), agent.Caching(llm.CacheShort)}
		m := agenttest.Script(
			from("a", "x", used("", 10000, 0, 10000)),
			from("a", "y", used("", 10000, 0, 10000)),
			from("a", "x", used("", 10000, 10000, 100)),
			agenttest.Fail(llm.ErrAuth),
			from("a", "y", used("", 10000, 1000, 9000)),
		)
		r := start(t, m, "1", opts...)
		for _, prompt := range []string{"2", "3"} {
			time.Sleep(time.Minute)
			r = start(t, m, prompt, append(opts, agent.Continue(r.Conversation))...)
		}
		if _, err := agent.Must(agent.New[string](m, opts...)).Run(t.Context(), "4", agent.Continue(r.Conversation)); err == nil {
			t.Error("no error")
		}
		equal(t, events)
		time.Sleep(time.Minute)
		start(t, m, "5", append(opts, agent.Continue(r.Conversation))...)
		equal(t, events, "cache_lost 1000 of 10000: unexplained  2m0s")
	})
}

func TestRegister(t *testing.T) {
	r := spec.New()
	remind.Register(r)
	if _, err := r.Schema(); err != nil {
		t.Error(err)
	}
	options := func(use string) ([]agent.Option, error) {
		s, err := spec.Parse([]byte(`{"use":[` + use + `]}`))
		if err != nil {
			return nil, err
		}
		return r.Options(t.Context(), s)
	}
	for use, want := range map[string][]string{
		`{"reminders":[{"text":"x","after":["edit"],"once":true},{"text":"y","every":1,"without":["test"]}]}`: {"", "x|y", "y", ""},
		`{"reminders":[{"task":true,"every":3,"after":["test"]}]}`:                                            {"", "", "", "You are still working on this request of the user:\nGo."},
		`{"reminders":[{"text":"x","at":"2020-01-01T00:00:00Z","passing":true}]}`:                             {"", "", "", ""},
		`{"timers":{"longest":"1h","pending":2,"wait":"5m","guide":"x"}},{"timers":{"no_wait":true}}`:         nil,
		`"working_directory","other_models","watch_cache"`:                                                    nil,
	} {
		opts, err := options(use)
		if err != nil {
			t.Errorf("%s: %v", use, err)
			continue
		}
		if want != nil {
			m := agenttest.Script(script("edit", "edit", "test")...)
			equal(t, told(start(t, m, "Go.", append(opts, agent.Tools(do("edit"), do("test")))...).Conversation.Messages), want...)
		}
	}
	opts, err := options(`{"current_time":{"zone":"UTC","every":"1h"}}`)
	if err != nil {
		t.Fatal(err)
	}
	if got := told(start(t, agenttest.Script(script()...), "Go.", opts...).Conversation.Messages); !strings.Contains(got[0], ":00 UTC") {
		t.Error(got)
	}
	for use, want := range map[string]string{
		`{"reminders":[{"text":"x"},{}]}`:                 "reminder 2: give either text or task",
		`{"reminders":[{"text":"x","task":true}]}`:        "either text or task",
		`{"reminders":[{"text":"x","without":["test"]}]}`: "without needs every",
		`{"current_time":{"zone":"Mars/Olympus"}}`:        "Mars/Olympus",
		`{"timers":{"wait":"soon"}}`:                      "soon",
		`{"reminders":[{"text":"x","unknown":1}]}`:        "unknown",
	} {
		if _, err := options(use); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", use, err)
		}
	}
}
