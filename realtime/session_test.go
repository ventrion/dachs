package realtime_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/realtime/realtimetest"
	"github.com/ventrion/dachs/tool"
)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func talker(opts ...agent.Option) *agent.Agent[string] {
	return agent.Must(agent.New[string](nil, opts...))
}

// show renders a history so that it can be compared.
func show(h llm.History) string {
	var b strings.Builder
	for _, m := range h {
		switch m := m.(type) {
		case *llm.Request:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.UserPart:
					b.WriteString("user:")
					for _, c := range p.Content {
						switch c := c.(type) {
						case llm.Text:
							fmt.Fprintf(&b, " %s", c)
						case *llm.File:
							fmt.Fprintf(&b, " <%s %d>", c.MediaType, len(c.Data))
						}
					}
					b.WriteString("\n")
				case *llm.ToolResultPart:
					fmt.Fprintf(&b, "result %s: %s%s\n", p.CallID, p.Outcome, " "+p.Text)
				case *llm.RetryPart:
					b.WriteString("retry\n")
				default:
					fmt.Fprintf(&b, "%T\n", p)
				}
			}
		case *llm.Response:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.SpeechPart:
					fmt.Fprintf(&b, "model: %s", p.Transcript)
					if p.InterruptedAt > 0 {
						fmt.Fprintf(&b, " /%v/", p.InterruptedAt)
					}
					if p.Audio != nil {
						fmt.Fprintf(&b, " <%s %d>", p.Audio.MediaType, len(p.Audio.Data))
					}
				case *llm.TextPart:
					fmt.Fprintf(&b, "text: %s", p.Text)
				case *llm.ToolCallPart:
					fmt.Fprintf(&b, "call %s %s", p.Tool, strings.Join(strings.Fields(p.Args), " "))
				default:
					fmt.Fprintf(&b, "%T", p)
				}
				if m.State != llm.Complete {
					fmt.Fprintf(&b, " (%s)", m.State)
				}
				b.WriteString("\n")
			}
		}
	}
	return b.String()
}

func want(t *testing.T, h llm.History, lines ...string) {
	t.Helper()
	if got, want := show(h), strings.Join(lines, "\n")+"\n"; got != want {
		t.Errorf("history:\n%swant:\n%s", got, want)
	}
}

// play reads the audio of a session at the speed at which a person hears it.
func play[O any](s *realtime.Session[O]) {
	b := make([]byte, 4800)
	for {
		n, err := s.Read(b)
		if err != nil {
			return
		}
		time.Sleep(realtime.Format{}.Duration(n))
	}
}

func kinds[O any](s *realtime.Session[O]) []string {
	var out []string
	for ev := range s.Events() {
		switch ev := ev.(type) {
		case *realtime.Heard:
			out = append(out, "heard "+ev.Text)
		case *realtime.Said:
			out = append(out, fmt.Sprintf("said %s %v", ev.Text, ev.Interrupted))
		case *realtime.Trouble:
			out = append(out, "trouble "+ev.Err.Error())
		case *llm.PartDelta, *llm.PartStart, *llm.PartEnd:
		default:
			out = append(out, ev.EventKind())
		}
	}
	return out
}

var weather = tool.New("weather", "Tells the weather.", func(_ context.Context, in struct{ City string }) (string, error) {
	return "Rain in " + in.City, nil
})

func TestConversation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := talker(agent.Instructions("Be brief."), agent.Tools(weather))
		m := realtimetest.Script(
			realtimetest.Hear("What is the weather in Oslo?"),
			realtimetest.Call("weather", `{"City":"Oslo"}`),
			realtimetest.Say("It is raining."),
			realtimetest.Pause(5*time.Second),
			realtimetest.Hear("Thanks."),
			realtimetest.Say("You are welcome."),
			realtimetest.Pause(5*time.Second),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), a, m)
		must(t, err)
		go play(s)
		got := kinds(s)
		wantEvents := []string{
			"run_started", "speech_started", "speech_stopped", "heard What is the weather in Oslo?",
			"tool_started", "tool_finished", "response_received", "said It is raining. false",
			"speech_started", "speech_stopped", "response_received", "heard Thanks.", "said You are welcome. false", "response_received", "run_finished",
		}
		if !slices.Equal(got, wantEvents) {
			t.Errorf("events: %q", got)
		}
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages,
			"user: What is the weather in Oslo?",
			`call weather {"City":"Oslo"}`,
			"result call_weather:  Rain in Oslo",
			"model: It is raining.",
			"user: Thanks.",
			"model: You are welcome.")
		if res.Output != "You are welcome." {
			t.Errorf("output %q", res.Output)
		}
		if u := res.Usage; u.Requests != 1 || u.InputTokens != 30 || u.OutputTokens != 15 || u.ToolCalls != 1 {
			t.Errorf("usage %+v", u)
		}
		if p := m.Configs()[0].Prompt; p.SystemText() != "Be brief." || len(p.Tools) != 1 || len(p.Messages) != 0 {
			t.Errorf("prompt %+v", p)
		}
		if n, err := s.Write(nil); err != io.ErrClosedPipe {
			t.Error(n, err)
		}
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
}

func TestBargeIn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := realtimetest.Script(
			realtimetest.Hear("Count to ten."),
			realtimetest.Say("One two three four five six seven eight nine ten."),
			realtimetest.Pause(2*time.Second+10*time.Millisecond),
			realtimetest.Speak(),
			realtimetest.Pause(time.Second),
			realtimetest.Hear("Stop!"),
			realtimetest.Say("Okay."),
			realtimetest.Pause(time.Second),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		go play(s)
		got := kinds(s)
		if !slices.Contains(got, "said One two three four true") {
			t.Errorf("events %q", got)
		}
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Count to ten.", "model: One two three four /2s/ (interrupted)", "user: Stop!", "model: Okay.")
		if cuts := m.Cuts(); len(cuts) != 1 || cuts[0].Heard != 2*time.Second || !strings.HasPrefix(cuts[0].Item, "speech_") {
			t.Errorf("cuts %+v", cuts)
		}
	})
}

func TestUnplayed(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		// A player that takes everything at once and plays it in its own time.
		var mu sync.Mutex
		var end time.Time
		left := func() time.Duration { mu.Lock(); defer mu.Unlock(); return max(0, time.Until(end)) }
		m := realtimetest.Script(
			realtimetest.Hear("Count."),
			realtimetest.Say("One two three four."),
			realtimetest.Pause(1100*time.Millisecond),
			realtimetest.Speak(),
			realtimetest.Hear("Stop."),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{Unplayed: left}))
		must(t, err)
		go func() {
			b := make([]byte, 1<<16)
			for {
				n, err := s.Read(b)
				if err != nil {
					return
				}
				mu.Lock()
				if end.Before(time.Now()) {
					end = time.Now()
				}
				end = end.Add(realtime.Format{}.Duration(n))
				mu.Unlock()
			}
		}()
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Count.", "model: One two /1.1s/ (interrupted)", "user: Stop.")
		if res.Output != "" {
			t.Errorf("output %q", res.Output)
		}
	})
}

func TestUnheardResponseIsNotInHistory(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		reading := make(chan struct{})
		m := realtimetest.Script(
			realtimetest.Hear("Hello?"),
			realtimetest.Pause(time.Second), // until somebody reads
			realtimetest.Say("Hello."),      // is read, and played for half a second
			realtimetest.Hear("Are you there?"),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		go func() { s.Read(make([]byte, 100)); close(reading) }()
		<-reading
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Hello?", "user: Are you there?")
	})
}

func TestToolsWhileTalking(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		slow := tool.New("slow", "Takes long.", func(ctx context.Context, in struct{ Seconds int }) (string, error) {
			select {
			case <-time.After(time.Duration(in.Seconds) * time.Second):
				return fmt.Sprint(in.Seconds, " seconds"), nil
			case <-ctx.Done():
				return "", ctx.Err()
			}
		})
		m := realtimetest.Script(
			realtimetest.Hear("Search for both."),
			realtimetest.Parts(&llm.ToolCallPart{Tool: "slow", CallID: "a", Args: `{"Seconds":3}`}, &llm.ToolCallPart{Tool: "slow", CallID: "b", Args: `{"Seconds":10}`}),
			realtimetest.Pause(time.Second),
			realtimetest.Hear("How are you meanwhile?"),
			realtimetest.Say("Fine."),
			realtimetest.Say("Both are done."), // once, after the second result
			realtimetest.Pause(time.Second),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(slow)), m)
		must(t, err)
		start := time.Now()
		res, err := s.Result()
		must(t, err)
		if d := time.Since(start).Round(time.Second); d != 11*time.Second {
			t.Errorf("took %v", d)
		}
		// The results are next to their calls, where every model expects them.
		want(t, res.Conversation.Messages, "user: Search for both.",
			`call slow {"Seconds":3}`, `call slow {"Seconds":10}`, "result a:  3 seconds", "result b:  10 seconds",
			"user: How are you meanwhile?", "model: Fine.", "model: Both are done.")
	})
}

func TestApproval(t *testing.T) {
	pay := tool.New("pay", "Pays.", func(context.Context, struct{}) (string, error) { return "Paid.", nil }, tool.NeedsApproval())
	for name, c := range map[string]struct {
		decision agent.Decision
		result   string
	}{
		"approved": {agent.Approve(), "result call_pay:  Paid."},
		"denied":   {agent.Deny("Too much."), "result call_pay: denied Too much."},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m := realtimetest.Script(
					realtimetest.Hear("Pay."),
					realtimetest.Call("pay", `{}`),
					realtimetest.Hear("Well?"),
					realtimetest.Say("I am waiting."),
					realtimetest.Say("Done."),
					realtimetest.HangUp(),
				)
				s, err := realtime.Connect(t.Context(), talker(agent.Tools(pay)), m)
				must(t, err)
				asked := 0
				for ev := range s.Events() {
					if p, ok := ev.(*agent.CallsPending); ok {
						asked++
						if err := s.Decide(agent.Decisions{"other": agent.Approve()}); err == nil {
							t.Error("decision about an unknown call")
						}
						time.Sleep(time.Minute)
						must(t, s.Decide(agent.Decisions{p.Calls[0].CallID: c.decision}))
					}
				}
				res, err := s.Result()
				must(t, err)
				if asked != 1 {
					t.Errorf("asked %d times", asked)
				}
				want(t, res.Conversation.Messages, "user: Pay.", "call pay {}", c.result, "user: Well?", "model: I am waiting.", "model: Done.")
			})
		})
	}
}

func TestStructuredOutput(t *testing.T) {
	type booking struct{ Seats int }
	synctest.Test(t, func(t *testing.T) {
		a := agent.Must(agent.New[booking](nil, agent.CheckOutput(func(_ context.Context, b booking) error {
			if b.Seats > 4 {
				return llm.Retryf("There are only 4 seats.")
			}
			return nil
		})))
		var name string
		call := func(args string) realtimetest.Step {
			return func(ctx context.Context, c *realtimetest.Conn) error {
				name = c.Config.Prompt.Tools[0].Name
				return realtimetest.Call(name, args)(ctx, c)
			}
		}
		m := realtimetest.Script(
			realtimetest.Hear("Five seats please."),
			call(`{"Seats":5}`),
			realtimetest.Say("There are only four."),
			realtimetest.Hear("Four then."),
			call(`{"Seats":4}`),
		)
		s, err := realtime.Connect(t.Context(), a, m)
		must(t, err)
		res, err := s.Result()
		must(t, err)
		if res.Output.Seats != 4 {
			t.Errorf("output %+v", res.Output)
		}
		if h := show(res.Conversation.Messages); !strings.Contains(h, "There are only four.\nuser: Four then.\ncall "+name) {
			t.Error(h)
		}

		// Without the output, the end of the call is an error.
		s, err = realtime.Connect(t.Context(), a, realtimetest.Script(realtimetest.Hear("Bye."), realtimetest.HangUp()))
		must(t, err)
		_, err = s.Result()
		if err == nil || !strings.Contains(err.Error(), "before the model gave its output") {
			t.Error(err)
		}
	})
}

func TestToolEndsSession(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		bye := tool.New("hang_up", "Ends the call.", func(ctx context.Context, _ struct{}) (string, error) {
			return "Bye.", agent.RunFrom(ctx).SubmitOutput(ctx, "ended")
		})
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(bye)), realtimetest.Script(realtimetest.Hear("Bye."), realtimetest.Call("hang_up", `{}`)))
		must(t, err)
		res, err := s.Result()
		must(t, err)
		if res.Output != "ended" {
			t.Errorf("output %q", res.Output)
		}
		want(t, res.Conversation.Messages, "user: Bye.", "call hang_up {}", "result call_hang_up:  Bye.")
	})
}

func TestReconnect(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		broken := errors.New("broken pipe")
		m := realtimetest.Script(
			realtimetest.Hear("Hello."),
			realtimetest.Say("Hi there."),
			realtimetest.Pause(2*time.Second),
			realtimetest.Hear("How are you?"),
			realtimetest.Drop(broken),
			realtimetest.Say("Fine."), // it is asked again
			realtimetest.Pause(2*time.Second),
			realtimetest.HangUp(),
		)
		failures := 2
		m.Refuse = func(method string) error {
			if method == "Connect" && len(m.Configs()) == 1 && failures > 0 {
				failures--
				return errors.New("no route to host")
			}
			return nil
		}
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		go play(s)
		var back *realtime.Reconnected
		for ev := range s.Events() {
			if r, ok := ev.(*realtime.Reconnected); ok {
				back = r
			}
		}
		res, err := s.Result()
		must(t, err)
		if back == nil || !errors.Is(back.Err, broken) || back.After != 750*time.Millisecond {
			t.Errorf("%+v", back)
		}
		want(t, res.Conversation.Messages, "user: Hello.", "model: Hi there.", "user: How are you?", "model: Fine.")
		c := m.Configs()
		if len(c) != 2 || c[1].Lost == nil {
			t.Fatalf("%d connections", len(c))
		}
		want(t, c[1].Prompt.Messages, "user: Hello.", "model: Hi there.", "user: How are you?")
		if res.Usage.Requests != 2 {
			t.Errorf("%d requests", res.Usage.Requests)
		}
	})
}

func TestConnectionIsLostForGood(t *testing.T) {
	for name, c := range map[string]struct {
		options realtime.Options
		lost    error
		connect error
		want    string
	}{
		"off":      {options: realtime.Options{Reconnects: -1}, lost: errors.New("broken"), want: "the connection was lost: broken"},
		"no use":   {lost: &llm.APIError{Provider: "test", Message: "no money", Kind: llm.ErrQuota}, want: "no money"},
		"too many": {options: realtime.Options{Reconnects: 2}, lost: errors.New("broken"), connect: errors.New("down"), want: "restoring the connection: down"},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m := realtimetest.Script(realtimetest.Hear("Hello."), realtimetest.Drop(c.lost))
				m.Refuse = func(method string) error {
					if method == "Connect" && len(m.Configs()) > 0 {
						return c.connect
					}
					return nil
				}
				s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(c.options))
				must(t, err)
				_, err = s.Result()
				if err == nil || !strings.Contains(err.Error(), c.want) {
					t.Fatal(err)
				}
				// What was said is not lost.
				if run, ok := errors.AsType[*agent.RunError](err); !ok {
					t.Errorf("%T", err)
				} else {
					want(t, run.Conversation.Messages, "user: Hello.")
				}
			})
		})
	}
	if _, err := realtime.Connect(t.Context(), talker(), nil); err == nil {
		t.Error("connected to nothing")
	}
	m := realtimetest.Script()
	m.Refuse = func(string) error { return llm.ErrAuth }
	if _, err := realtime.Connect(t.Context(), talker(), m); !errors.Is(err, llm.ErrAuth) {
		t.Error(err)
	}
}

func TestFlappingConnection(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var steps []realtimetest.Step
		for range 10 {
			steps = append(steps, realtimetest.Drop(errors.New("broken")))
		}
		m := realtimetest.Script(steps...)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		if _, err = s.Result(); err == nil || len(m.Configs()) != 6 {
			t.Errorf("%v after %d connections", err, len(m.Configs()))
		}
	})
}

func TestCancel(t *testing.T) {
	stuck := tool.New("stuck", "Never ends.", func(ctx context.Context, _ struct{}) (string, error) {
		<-ctx.Done()
		return "", ctx.Err()
	})
	script := func() *realtimetest.Model {
		return realtimetest.Script(realtimetest.Hear("Go."), realtimetest.Call("stuck", `{}`), realtimetest.Hear("Hello?"), realtimetest.Say("One moment please."))
	}
	wantAborted := func(t *testing.T, h llm.History) {
		t.Helper()
		want(t, h, "user: Go.", "call stuck {}", "result call_stuck: aborted "+llm.AbortedText, "user: Hello?", "model: One moment please.")
	}
	t.Run("close", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			s, err := realtime.Connect(t.Context(), talker(agent.Tools(stuck)), script())
			must(t, err)
			time.Sleep(time.Second)
			must(t, s.Close())
			res, err := s.Result()
			must(t, err)
			wantAborted(t, res.Conversation.Messages)
			if n, err := s.Read(make([]byte, 10)); n != 0 || err != io.EOF {
				t.Error(n, err)
			}
		})
	})
	t.Run("timeout", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			s, err := realtime.Connect(t.Context(), talker(agent.Tools(stuck)), script(), agent.Timeout(time.Minute))
			must(t, err)
			_, err = s.Result()
			if !errors.Is(err, llm.ErrTimeout) && !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("%v", err)
			}
			run, _ := errors.AsType[*agent.RunError](err)
			wantAborted(t, run.Conversation.Messages)
		})
	})
	t.Run("context", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx, cancel := context.WithCancelCause(t.Context())
			s, err := realtime.Connect(ctx, talker(agent.Tools(stuck)), script())
			must(t, err)
			time.Sleep(time.Second)
			reason := errors.New("the building is on fire")
			cancel(reason)
			if _, err = s.Result(); !errors.Is(err, reason) {
				t.Error(err)
			}
		})
	})
	t.Run("run", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			s, err := realtime.Connect(t.Context(), talker(agent.Tools(stuck)), script())
			must(t, err)
			time.Sleep(time.Second)
			reason := errors.New("enough")
			s.Run().Cancel(reason)
			if _, err = s.Result(); !errors.Is(err, reason) {
				t.Error(err)
			}
		})
	})
	t.Run("while connecting", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			m := realtimetest.Script(realtimetest.Drop(errors.New("broken")))
			m.Refuse = func(string) error {
				if len(m.Configs()) > 0 {
					return errors.New("down")
				}
				return nil
			}
			s, err := realtime.Connect(t.Context(), talker(), m)
			must(t, err)
			time.Sleep(100 * time.Millisecond)
			if _, err := s.Write(make([]byte, 100)); err != nil { // is dropped
				t.Error(err)
			}
			must(t, s.Close())
		})
	})
}

func TestLimits(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		script := realtimetest.Script(realtimetest.Hear("Go."), realtimetest.Say("Yes."), realtimetest.Hear("Go."), realtimetest.Say("Yes, again."))
		s, err := realtime.Connect(t.Context(), talker(), script, agent.Limit(agent.Limits{OutputTokens: 8}))
		must(t, err)
		_, err = s.Result()
		if _, ok := errors.AsType[*agent.LimitError](err); !ok {
			t.Errorf("%v", err)
		}
		run, _ := errors.AsType[*agent.RunError](err)
		want(t, run.Conversation.Messages, "user: Go.", "model: Yes.", "user: Go.", "model: Yes, again.")
	})
}

func TestTyping(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := talker(agent.InstructionsFunc(func(ctx context.Context) (string, error) {
			return fmt.Sprintf("Step %d.", agent.RunFrom(ctx).Step()), nil
		}))
		m := realtimetest.Script(
			realtimetest.Say("Welcome."),
			realtimetest.Write("It is a cat."),
		)
		s, err := realtime.Connect(t.Context(), a, m, agent.Attach(llm.Text("Greet the caller.")))
		must(t, err)
		synctest.Wait()
		must(t, s.Add(t.Context(), &llm.File{MediaType: "image/png", Data: []byte("cat")}))
		must(t, s.Show(t.Context(), &llm.File{MediaType: "image/png", Data: []byte("frame")}))
		must(t, s.Send(t.Context(), llm.Text("What is it?")))
		if err := s.Send(t.Context()); err == nil {
			t.Error("sent nothing")
		}
		if err := s.Commit(t.Context()); err == nil {
			t.Error("commit without manual turns")
		}
		must(t, s.Refresh(t.Context()))
		synctest.Wait()
		want(t, s.Conversation().Messages, "user: Greet the caller.", "model: Welcome.", "user: <image/png 3>", "user: What is it?", "text: It is a cat.")
		must(t, s.Close())
		if got := s.Conversation(); len(got.Messages) != 5 {
			t.Errorf("%d messages", len(got.Messages))
		}
		if err := s.Send(t.Context(), llm.Text("Hello?")); err != io.ErrClosedPipe {
			t.Error(err)
		}
		c := m.Configs()
		if len(c) != 2 || c[0].Prompt.SystemText() != "Step 1." || c[1].Prompt.SystemText() != "Step 2." {
			t.Errorf("%d configurations", len(c))
		}
		if len(m.Sent()) != 3 {
			t.Errorf("sent %d parts", len(m.Sent()))
		}
	})
}

func TestPushToTalk(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := realtimetest.Script(
			realtimetest.Hear("Hello."),
			realtimetest.Say("One two three four."),
			realtimetest.Hear("Stop."),
			realtimetest.Say("Okay."),
		)
		m.Hears = realtime.Format{Rate: 16000}
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{
			Turns: realtime.Turns{Manual: true}, KeepAudio: true, Format: realtime.Format{Encoding: realtime.MuLaw},
		}))
		must(t, err)
		go func() {
			for {
				n, err := s.Read(make([]byte, 80))
				if err != nil {
					return
				}
				time.Sleep(realtime.Format{Encoding: realtime.MuLaw}.Duration(n))
			}
		}()
		n, err := s.Write(make([]byte, 8000)) // a second
		if n != 8000 {
			t.Error(n, err)
		}
		must(t, s.Commit(t.Context()))
		time.Sleep(1205 * time.Millisecond)
		must(t, s.Interrupt(t.Context()))
		s.Write(make([]byte, 4000))
		must(t, s.Commit(t.Context()))
		time.Sleep(time.Second)
		must(t, s.Close())
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Hello. <audio/wav 8044>", "model: One two /1.198s/ <audio/wav 9628> (interrupted)",
			"user: Stop. <audio/wav 4044>", "model: Okay. <audio/wav 4044>")
		if n := len(m.Audio()); n < 47000 || n > 48000 {
			t.Errorf("the model heard %d bytes", n)
		}
	})
}

func TestSwitch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		first := realtimetest.Script(realtimetest.Hear("Hello."), realtimetest.Say("Hi."), realtimetest.Hear("Give me your colleague."))
		second := realtimetest.Script(realtimetest.Say("Hello, I am the colleague."))
		second.ModelInfo.Name = "colleague"
		s, err := realtime.Connect(t.Context(), talker(), first)
		must(t, err)
		synctest.Wait()
		broken := realtimetest.Script()
		broken.Refuse = func(string) error { return llm.ErrAuth }
		if err := s.Switch(t.Context(), broken); !errors.Is(err, llm.ErrAuth) {
			t.Error(err)
		}
		if err := s.Switch(t.Context(), nil); err == nil {
			t.Error("switched to nothing")
		}
		synctest.Wait()
		must(t, s.Switch(t.Context(), second))
		synctest.Wait()
		must(t, s.Close())
		if err := s.Switch(t.Context(), first); err != io.ErrClosedPipe {
			t.Error(err)
		}
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: Hello.", "model: Hi.", "user: Give me your colleague.", "model: Hello, I am the colleague.")
		want(t, second.Configs()[0].Prompt.Messages, "user: Hello.", "model: Hi.", "user: Give me your colleague.")
		if second.Configs()[0].Lost != nil {
			t.Error("the new model cannot continue the old connection")
		}
		if r := res.Conversation.Messages[3].(*llm.Response); r.Model != "colleague" {
			t.Error(r.Model)
		}
	})
}

func TestHandover(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		// From writing to talking and back.
		text := agenttest.Script(agenttest.Text("Hello Ann."), agenttest.Text("You said blue."))
		a := talker(agent.Model(text))
		written, err := a.Run(t.Context(), "I am Ann.")
		must(t, err)
		m := realtimetest.Script(realtimetest.Hear("My favourite colour is blue."), realtimetest.Say("I see."), realtimetest.HangUp())
		s, err := realtime.Connect(t.Context(), a, m, agent.Continue(written.Conversation))
		must(t, err)
		spoken, err := s.Result()
		must(t, err)
		want(t, m.Configs()[0].Prompt.Messages, "user: I am Ann.", "text: Hello Ann.")
		res, err := a.Run(t.Context(), "Which colour?", agent.Continue(spoken.Conversation))
		must(t, err)
		want(t, res.Conversation.Messages, "user: I am Ann.", "text: Hello Ann.", "user: My favourite colour is blue.", "model: I see.", "user: Which colour?", "text: You said blue.")
		if res.Conversation.ID != written.Conversation.ID {
			t.Error("another conversation")
		}
	})
}

func TestTranscripts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		turn := func(id string) *realtime.Signal {
			return &realtime.Signal{Kind: realtime.TurnTaken, Item: id, Responds: true}
		}
		heard := func(id, text string, final bool, err error) *realtime.Signal {
			return &realtime.Signal{Kind: realtime.Transcript, Item: id, Text: text, Final: final, Err: err}
		}
		signal := func(s ...*realtime.Signal) realtimetest.Step {
			return func(_ context.Context, c *realtimetest.Conn) error { c.Signal(s...); return nil }
		}
		m := realtimetest.Script(
			signal(turn("1")),
			realtimetest.Say("First."), // the transcript comes later
			signal(heard("1", "One", false, nil), heard("1", "One.", true, nil)),
			signal(turn("2"), heard("2", "", true, errors.New("too loud"))),
			realtimetest.Say("Second."),
			signal(turn("3"), heard("3", " ", true, nil)), // a cough
			realtimetest.Say("Third."),
			signal(turn("4")), // the transcript never comes
			realtimetest.Say("Fourth."),
			realtimetest.Pause(time.Minute),
			signal(heard("4", "late", true, nil)),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		if got := kinds(s); !slices.Contains(got, "trouble too loud") {
			t.Errorf("%q", got)
		}
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: One.", "model: First.", "user: "+realtime.Spoken, "model: Second.", "model: Third.", "user: "+realtime.Spoken, "model: Fourth.")
	})
}

func TestFailedResponse(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := realtimetest.Script(
			realtimetest.Hear("Hello?"), realtimetest.Fail(errors.New("server error")),
			realtimetest.Hear("Hello?"), realtimetest.Fail(llm.ErrQuota))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		if got := kinds(s); !slices.Contains(got, "trouble server error") {
			t.Errorf("%q", got)
		}
		if _, err := s.Result(); !errors.Is(err, llm.ErrQuota) {
			t.Error(err)
		}
	})
}

func TestSlowConsumer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := realtimetest.Script(func(_ context.Context, c *realtimetest.Conn) error {
			c.Signal(&realtime.Signal{Kind: realtime.ResponseBegins})
			for range 8000 {
				c.Signal(&realtime.Signal{Kind: realtime.SpeechText, Item: "x", Text: "a "},
					&realtime.Signal{Kind: realtime.Speech, Item: "x", Audio: make([]byte, 4800)})
			}
			c.Signal(&realtime.Signal{Kind: realtime.ResponseEnds})
			return nil
		})
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		go s.Read(make([]byte, 1))
		time.Sleep(time.Second)
		must(t, s.Close())
		events, audio := 0, time.Duration(0)
		n := 0
		for ev := range s.Events() {
			n++
			if d, ok := ev.(*realtime.Dropped); ok {
				events += d.Events
				audio += d.Audio
			}
		}
		if events < 3000 || n > 4200 || audio == 0 {
			t.Errorf("%d events, lost %d and %v", n, events, audio)
		}
	})
}

func TestRefusedOutput(t *testing.T) {
	_, err := realtime.Connect(t.Context(), agent.Must(agent.New[struct{ X int }](nil, agent.OutputMode(llm.OutputNative))), realtimetest.Script())
	if !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	for _, o := range []realtime.Options{
		{Format: realtime.Format{Rate: 1}}, {Turns: realtime.Turns{Sensitivity: "very"}}, {Turns: realtime.Turns{Manual: true, Silence: 1}},
	} {
		if _, err := realtime.Connect(t.Context(), talker(), realtimetest.Script(), realtime.Configure(o)); err == nil {
			t.Errorf("%+v was accepted", o)
		}
	}
}

// distant is a model that takes a while to connect to.
type distant struct {
	*realtimetest.Model
	away time.Duration
}

func (d distant) Connect(ctx context.Context, c *realtime.Config) (realtime.Conn, error) {
	select {
	case <-time.After(d.away):
		return d.Model.Connect(ctx, c)
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// The person goes on talking and typing while the connection is restored.
func TestWhileReconnecting(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := distant{realtimetest.Script(
			realtimetest.Pause(time.Second),
			realtimetest.Drop(errors.New("broken")),
			realtimetest.Hear("What is on the picture?"), // waits for the end of the turn
			realtimetest.Say("A cat."),
			realtimetest.HangUp(),
		), 5 * time.Second}
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{Turns: realtime.Turns{Manual: true}}))
		must(t, err)
		time.Sleep(2 * time.Second)
		s.Write(make([]byte, 48000))
		must(t, s.Add(t.Context(), llm.Text("Be nice.")))
		must(t, s.Show(t.Context(), llm.Data([]byte("GIF89a"), "image/gif"))) // is lost, as the next one will be more recent
		must(t, s.Commit(t.Context()))
		if err := s.Switch(t.Context(), m); err == nil || !strings.Contains(err.Error(), "connecting already") {
			t.Errorf("Switch: %v", err)
		}
		if n := len(m.Audio()); n != 0 {
			t.Errorf("%d bytes were heard", n)
		}
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Be nice.", "user: What is on the picture?", "model: A cat.")
		if n := len(m.Audio()); n != 48000 {
			t.Errorf("%d bytes were heard", n)
		}
		if parts := m.Sent(); len(parts) != 1 {
			t.Errorf("sent %v", parts)
		}
	})
}

// A cough must not make the model forget what it was asked.
func TestQuestionDuringNoise(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := realtimetest.Script(
			realtimetest.Speak(),
			realtimetest.Pause(2*time.Second),
			func(_ context.Context, c *realtimetest.Conn) error {
				c.Signal(&realtime.Signal{Kind: realtime.SpeechEnds}) // and no turn
				return nil
			},
			realtimetest.Say("Four."),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		time.Sleep(time.Second)
		must(t, s.Send(t.Context(), llm.Text("What is 2 plus 2?")))
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: What is 2 plus 2?", "model: Four.")
	})
}

func TestSearchForTools(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		hidden := weather
		hidden.Deferred = true
		m := realtimetest.Script(
			realtimetest.Hear("What is the weather in Oslo?"),
			func(ctx context.Context, c *realtimetest.Conn) error {
				p := c.Config.Prompt
				if len(p.Tools) != 1 {
					t.Errorf("tools %v", p.Tools)
				}
				return realtimetest.Call(p.Tools[0].Name, `{"query":"weather","queries":["weather"],"names":["weather"]}`)(ctx, c)
			},
			realtimetest.Call("weather", `{"City":"Oslo"}`),
			realtimetest.Say("Rain."),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(hidden)), m)
		must(t, err)
		res, err := s.Result()
		must(t, err)
		if got := show(res.Conversation.Messages); !strings.HasSuffix(got, "call weather {\"City\":\"Oslo\"}\nresult call_weather:  Rain in Oslo\nmodel: Rain.\n") {
			t.Errorf("history:\n%s", got)
		}
	})
}

func TestExclusiveTools(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var order []string
		wait := func(name string) func(context.Context, struct{}) (string, error) {
			return func(ctx context.Context, _ struct{}) (string, error) {
				order = append(order, name+" begins")
				time.Sleep(time.Second)
				order = append(order, name+" ends")
				return "", nil
			}
		}
		move := tool.New("move", "Moves.", wait("move"), tool.Exclusive())
		look := tool.New("look", "Looks.", wait("look"))
		m := realtimetest.Script(
			realtimetest.Hear("Go."),
			realtimetest.Parts(agenttest.ToolCall("look", `{}`), agenttest.ToolCall("move", `{}`), agenttest.ToolCall("look", `{}`)),
			realtimetest.Say("Done."),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(move, look)), m)
		must(t, err)
		_, err = s.Result()
		must(t, err)
		if want := []string{"look begins", "look ends", "move begins", "move ends", "look begins", "look ends"}; !slices.Equal(order, want) {
			t.Errorf("order %q", order)
		}
	})
}

func TestState(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var cart atomic.Value
		cart.Store("empty")
		buy := tool.New("buy", "Buys.", func(context.Context, struct{}) (string, error) { cart.Store("one book"); return "Bought.", nil })
		m := realtimetest.Script(
			realtimetest.Hear("A book please."),
			realtimetest.Call("buy", `{}`),
			realtimetest.Say("Anything else?"),
			realtimetest.Pause(time.Minute),
			realtimetest.HangUp(),
		)
		a := talker(agent.Tools(buy), agent.State("cart", func(context.Context) (string, error) { return cart.Load().(string), nil }))
		s, err := realtime.Connect(t.Context(), a, m)
		must(t, err)
		time.Sleep(10 * time.Second)
		cart.Store("two books")
		must(t, s.Refresh(t.Context()))
		_, err = s.Result()
		must(t, err)
		told := func(parts []llm.RequestPart) (out []string) {
			for _, p := range parts {
				if c, ok := p.(*llm.ContextPart); ok {
					out = append(out, c.Text)
				}
			}
			return out
		}
		first := m.Configs()[0].Prompt.Messages
		if got := told(first[len(first)-1].(*llm.Request).Parts); !slices.Equal(got, []string{"empty"}) {
			t.Errorf("at the beginning it knew %q", got)
		}
		if got := told(m.Sent()); !slices.Equal(got, []string{"one book", "two books"}) {
			t.Errorf("later it was told %q", got)
		}
		want(t, s.Conversation().Messages, "*llm.ContextPart", "user: A book please.", "call buy {}", "result call_buy:  Bought.", "*llm.ContextPart", "*llm.ContextPart", "model: Anything else?")
	})
}

func TestForcedTool(t *testing.T) {
	a := talker(agent.Tools(weather), agent.ToolChoice(func(context.Context) llm.ToolChoice { return llm.ToolChoice{Mode: llm.ChooseRequired} }))
	if _, err := realtime.Connect(t.Context(), a, realtimetest.Script()); !errors.Is(err, llm.ErrUnsupported) {
		t.Errorf("error %v", err)
	}
}
