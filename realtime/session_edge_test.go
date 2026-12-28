package realtime_test

import (
	"context"
	"encoding/binary"
	"errors"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/kit/background"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/realtime/realtimetest"
	"github.com/ventrion/dachs/tool"
)

// signals is a step that sends signals, once the model has been asked if the
// first one begins a response.
func signals(all ...*realtime.Signal) realtimetest.Step {
	return func(ctx context.Context, c *realtimetest.Conn) error {
		if all[0].Kind == realtime.ResponseBegins {
			if err := c.Asked(ctx); err != nil {
				return err
			}
		}
		c.Signal(all...)
		return nil
	}
}

var begins = &realtime.Signal{Kind: realtime.ResponseBegins}

func ends() *realtime.Signal {
	return &realtime.Signal{Kind: realtime.ResponseEnds, Response: &llm.Response{}}
}

func calls(name, id, args string) *realtime.Signal {
	return &realtime.Signal{Kind: realtime.Part, Part: &llm.ToolCallPart{Tool: name, CallID: id, Args: args}}
}

func paying(ran *int, opts ...tool.Option) tool.Tool {
	return tool.New("pay", "Pays.", func(context.Context, struct{}) (string, error) { *ran++; return "Paid.", nil }, opts...)
}

// The agent has to prepare another step because of a result, while the model is
// in the middle of a response.
func TestStepDuringResponse(t *testing.T) {
	find := tool.New("find", "Finds.", func(ctx context.Context, _ struct{}) (tool.Result, error) {
		time.Sleep(3 * time.Second)
		return tool.Result{Value: "found", Meta: map[string]any{"k": 1}}, nil
	})
	script := func(last *realtime.Signal) *realtimetest.Model {
		return realtimetest.Script(
			realtimetest.Hear("Look it up."),
			realtimetest.Call("find", `{}`),
			realtimetest.Pause(time.Second),
			realtimetest.Hear("And pay meanwhile."),
			signals(begins, &realtime.Signal{Kind: realtime.Text, Item: "a", Text: "I am"}),
			realtimetest.Pause(5*time.Second),
			signals(&realtime.Signal{Kind: realtime.Text, Item: "a", Text: " on it."}, last, ends()),
			realtimetest.Pause(5*time.Second),
			realtimetest.HangUp(),
		)
	}
	synctest.Test(t, func(t *testing.T) {
		ran := 0
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(find, paying(&ran))), script(calls("pay", "p1", "{}")))
		must(t, err)
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Look it up.", "call find {}", "result call_find:  found",
			"user: And pay meanwhile.", "text: I am on it.", "call pay {}", "result p1:  Paid.")
		if ran != 1 {
			t.Errorf("pay ran %d times", ran)
		}
	})
	synctest.Test(t, func(t *testing.T) { // the same with the output of the agent
		type answer struct{ Text string }
		s, err := realtime.Connect(t.Context(), agent.Must(agent.New[answer](nil, agent.Tools(find))), script(calls("final_result", "o1", `{"Text":"bye"}`)))
		must(t, err)
		res, err := s.Result()
		must(t, err)
		if res.Output.Text != "bye" {
			t.Errorf("output %+v", res.Output)
		}
		want(t, res.Conversation.Messages[:5], "user: Look it up.", "call find {}", "result call_find:  found",
			"user: And pay meanwhile.", "text: I am on it.", `call final_result {"Text":"bye"}`)
	})
}

// Tools use their session while it ends.
func TestToolsWhileEnding(t *testing.T) {
	var s *realtime.Session[string]
	for name, use := range map[string]func(context.Context) error{
		"conversation": func(ctx context.Context) error {
			<-ctx.Done()
			if h := show(s.Conversation().Messages); !strings.Contains(h, "user: Go.") {
				t.Errorf("history %s", h)
			}
			return nil
		},
		"switch": func(ctx context.Context) error {
			return s.Switch(context.WithoutCancel(ctx), distant{realtimetest.Script(), time.Hour})
		},
		"send": func(ctx context.Context) error {
			<-ctx.Done()
			if err := s.Send(context.WithoutCancel(ctx), llm.Text("Too late.")); err == nil {
				t.Error("Send has worked")
			}
			return nil
		},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				connected := make(chan struct{})
				work := tool.New("work", "Works.", func(ctx context.Context, _ struct{}) (string, error) { <-connected; return "ok", use(ctx) })
				var err error
				s, err = realtime.Connect(t.Context(), talker(agent.Tools(work)), realtimetest.Script(realtimetest.Hear("Go."), realtimetest.Call("work", `{}`)))
				must(t, err)
				close(connected)
				time.Sleep(time.Second)
				start := time.Now()
				must(t, s.Close())
				if d := time.Since(start); d > time.Minute {
					t.Errorf("Close took %v", d)
				}
			})
		})
	}
}

// The agent has its output, but the run goes on until work in the background is
// done, which can use the session.
func TestBackgroundWorkUsesSession(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		type answer struct{ Text string }
		var s *realtime.Session[answer]
		connected := make(chan struct{})
		book := tool.New("book", "Books a table.", func(ctx context.Context, _ struct{}) (string, error) {
			<-connected
			time.Sleep(20 * time.Second)
			if h := show(s.Conversation().Messages); !strings.Contains(h, "user: Book a table.") {
				t.Errorf("history %s", h)
			}
			return "Table 7", s.Add(ctx, llm.Text("It has been booked."))
		})
		m := realtimetest.Script(
			realtimetest.Hear("Book a table."),
			realtimetest.Call("book", `{}`),
			realtimetest.Call("final_result", `{"Text":"bye"}`),
			realtimetest.Call("final_result", `{"Text":"goodbye"}`),
		)
		a := agent.Must(agent.New[answer](nil, agent.Tools(book), background.Tools(background.Config{Always: []string{"book"}})))
		var err error
		s, err = realtime.Connect(t.Context(), a, m)
		must(t, err)
		close(connected)
		time.Sleep(time.Hour)
		must(t, s.Close())
		if res, err := s.Result(); err != nil || !strings.Contains(res.Output.Text, "bye") {
			t.Errorf("result %+v, %v", res, err)
		}
	})
}

// Switch gives up when its context ends, and the session keeps its model.
func TestSwitchTakesTooLong(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := realtimetest.Script(realtimetest.Hear("Hello."), realtimetest.Say("Hi."))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		w := follow(t, s)
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		start := time.Now()
		if err := s.Switch(ctx, distant{realtimetest.Script(), time.Hour}); !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("error %v", err)
		}
		if d := time.Since(start); d != 2*time.Second {
			t.Errorf("took %v", d)
		}
		must(t, s.Send(t.Context(), llm.Text("Are you there?")))
		time.Sleep(time.Minute)
		must(t, s.Close())
		w.finish()
		if n := len(m.Configs()); n != 2 || len(w.all("trouble")) > 0 {
			t.Errorf("connected %d times, events %q", n, w.all(""))
		}
	})
}

// The connection is lost in the middle of a response.
func TestLossDuringResponse(t *testing.T) {
	broken := errors.New("connection reset")
	synctest.Test(t, func(t *testing.T) { // that has called a tool
		ran := 0
		m := realtimetest.Script(
			realtimetest.Hear("Pay."),
			signals(begins, calls("pay", "p1", "{}")),
			realtimetest.Drop(broken),
			realtimetest.Say("It is paid."),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(paying(&ran))), m)
		must(t, err)
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Pay.", "call pay {} (interrupted)", "result p1:  Paid.", "model: It is paid.")
		if ran != 1 {
			t.Errorf("pay ran %d times", ran)
		}
	})
	synctest.Test(t, func(t *testing.T) { // that nobody has heard
		m := realtimetest.Script(
			realtimetest.Hear("What is the capital of Norway?"),
			signals(begins),
			realtimetest.Pause(100*time.Millisecond),
			realtimetest.Drop(broken),
			realtimetest.Say("Oslo."),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: What is the capital of Norway?", "model: Oslo.")
	})
	synctest.Test(t, func(t *testing.T) { // of which some has been heard
		m := realtimetest.Script(
			realtimetest.Hear("Tell me a story."),
			signals(begins, &realtime.Signal{Kind: realtime.SpeechText, Item: "a", Text: "Once upon a time"},
				&realtime.Signal{Kind: realtime.Speech, Item: "a", Audio: seconds(10)}),
			realtimetest.Pause(2*time.Second),
			realtimetest.Drop(broken),
			realtimetest.Say("there was a badger."),
			realtimetest.Pause(20*time.Second),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		go play(s)
		res, err := s.Result()
		must(t, err)
		if h := show(res.Conversation.Messages); !strings.Contains(h, "model: Once") || !strings.Contains(h, "model: there was a badger.") {
			t.Errorf("history %s", h)
		}
	})
}

// A provider gives two calls the same ID.
func TestSameCallTwice(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ran := 0
		m := realtimetest.Script(
			realtimetest.Hear("Pay."), signals(begins, calls("pay", "p1", "{}"), ends()), realtimetest.Say("Done."), realtimetest.Pause(5*time.Second),
			realtimetest.Hear("Again."), signals(begins, calls("pay", "p1", "{}"), ends()), realtimetest.Say("Done again."), realtimetest.Pause(5*time.Second),
			realtimetest.HangUp(),
		)
		var asked []string
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(paying(&ran, tool.NeedsApproval()))), m)
		must(t, err)
		go play(s)
		for ev := range s.Events() {
			if p, ok := ev.(*agent.CallsPending); ok {
				asked = append(asked, p.Calls[0].CallID)
				must(t, s.Decide(agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
			}
		}
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Pay.", "call pay {}", "result p1:  Paid.", "model: Done.",
			"user: Again.", "call pay {}", "result p1-2:  Paid.", "model: Done again.")
		if !slices.Equal(asked, []string{"p1", "p1-2"}) || ran != 2 {
			t.Errorf("asked for %q, ran %d times", asked, ran)
		}
		for _, p := range m.Sent() { // who knows nothing about our name for it
			if r, ok := p.(*llm.ToolResultPart); ok && r.CallID != "p1" {
				t.Errorf("the model got the result of %s", r.CallID)
			}
		}
	})
}

// A message is queued with the run while somebody has to approve a call.
func TestMessageDuringApproval(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ran := 0
		m := realtimetest.Script(realtimetest.Hear("Pay."), realtimetest.Call("pay", `{}`), realtimetest.Say("We close in five minutes."), realtimetest.Say("Paid."))
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(paying(&ran, tool.NeedsApproval()))), m)
		must(t, err)
		w := follow(t, s)
		go play(s)
		time.Sleep(time.Second)
		_, err = s.Run().Steer(llm.Text("Tell them that we close in five minutes."))
		must(t, err)
		w.until(1, "said We close")
		w.until(1, "message_delivered")
		must(t, s.Decide(agent.Decisions{"call_pay": agent.Approve()}))
		w.until(1, "said Paid.")
		must(t, s.Close())
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: Pay.", "call pay {}", "result call_pay:  Paid.", "user: Tell them that we close in five minutes.",
			"model: We close in five minutes.", "model: Paid.")
	})
}

// However long a provider is away, there are pauses between the attempts.
func TestManyAttempts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tries := 0
		m := realtimetest.Script(realtimetest.Drop(errors.New("reset")))
		m.Refuse = func(method string) error {
			if method == "Connect" {
				if tries++; tries > 1 {
					return errors.New("no route to host")
				}
			}
			return nil
		}
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{Reconnects: 100000}))
		must(t, err)
		time.Sleep(time.Hour)
		must(t, s.Close())
		if tries < 700 || tries > 740 {
			t.Errorf("%d attempts in an hour", tries)
		}
	})
}

// steady is audio in which every sample is 100.
func steady(samples int) []byte {
	var b []byte
	for range samples {
		b = binary.LittleEndian.AppendUint16(b, 100)
	}
	return b
}

func noise(b []byte) (n int) {
	for ; len(b) >= 2; b = b[2:] {
		if v := binary.LittleEndian.Uint16(b); v != 100 && v != 0 {
			n++
		}
	}
	return n
}

// Audio is cut in the middle of samples.
func TestHalfSamples(t *testing.T) {
	synctest.Test(t, func(t *testing.T) { // from the person, while the connection is replaced
		m := distant{realtimetest.Script(realtimetest.Pause(time.Second), realtimetest.Drop(errors.New("reset"))), time.Second}
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		audio := steady(6000)
		for _, piece := range [][]byte{audio[:3001], audio[3001:6002], audio[6002:9001], audio[9001:]} {
			_, err := s.Write(piece)
			must(t, err)
			time.Sleep(900 * time.Millisecond)
		}
		if got := m.Audio(); len(got) != len(audio) || noise(got) > 0 {
			t.Errorf("%d of %d bytes were heard, %d samples of noise", len(got), len(audio), noise(got))
		}
		must(t, s.Close())
	})
	synctest.Test(t, func(t *testing.T) { // from the model, in a response that is interrupted
		speech := func(item string, audio []byte) *realtime.Signal {
			return &realtime.Signal{Kind: realtime.Speech, Item: item, Audio: audio}
		}
		m := realtimetest.Script(
			realtimetest.Hear("Hello."),
			signals(begins, speech("a", steady(48000)[:95999])),
			realtimetest.Pause(time.Second),
			realtimetest.Speak(),
			signals(ends()),
			realtimetest.Hear("Stop. Something else."),
			signals(begins, speech("b", steady(24000)), ends()),
			realtimetest.Pause(3*time.Second),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		var got []byte
		for b := make([]byte, 4801); ; { // the reader does not care about samples either
			n, err := s.Read(b)
			got = append(got, b[:n]...)
			if err != nil {
				break
			}
			time.Sleep(realtime.Format{}.Duration(n))
		}
		if len(got) < 2*24000 || noise(got) > 0 {
			t.Errorf("%d bytes were played, %d samples of noise", len(got), noise(got))
		}
	})
	synctest.Test(t, func(t *testing.T) { // one byte at a time
		s, err := realtime.Connect(t.Context(), talker(), realtimetest.Script(realtimetest.Hear("Hello."),
			signals(begins, &realtime.Signal{Kind: realtime.Speech, Item: "a", Audio: steady(100)}, ends()), realtimetest.Pause(time.Second), realtimetest.HangUp()))
		must(t, err)
		var got []byte
		for b := make([]byte, 1); ; {
			n, err := s.Read(b)
			got = append(got, b[:n]...)
			if err != nil {
				break
			}
		}
		if !slices.Equal(got, steady(100)) {
			t.Errorf("got %d bytes", len(got))
		}
	})
}

// stuck is a model whose network takes nothing.
type stuck struct{ *realtimetest.Model }

type stuckConn struct{ realtime.Conn }

func (m stuck) Connect(ctx context.Context, c *realtime.Config) (realtime.Conn, error) {
	conn, err := m.Model.Connect(ctx, c)
	return stuckConn{conn}, err
}

func (stuckConn) Audio(ctx context.Context, _ []byte) error { <-ctx.Done(); return ctx.Err() }

func (stuckConn) Add(ctx context.Context, _ []llm.RequestPart, _ bool) error {
	<-ctx.Done()
	return ctx.Err()
}

func TestStuckNetwork(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s, err := realtime.Connect(t.Context(), talker(), stuck{realtimetest.Script()})
		must(t, err)
		spoken := make(chan error)
		go func() { _, err := s.Write(seconds(1)); spoken <- err }()
		time.Sleep(time.Second)
		if h := s.Conversation().Messages; len(h) > 0 { // which does not wait for the network
			t.Errorf("history %s", show(h))
		}
		sent := make(chan error)
		go func() { sent <- s.Send(context.Background(), llm.Text("Hello?")) }()
		time.Sleep(time.Second)
		start := time.Now()
		must(t, s.Close())
		if d := time.Since(start); d > time.Minute {
			t.Errorf("Close took %v", d)
		}
		if err := <-spoken; err == nil {
			t.Error("Write has worked")
		}
		<-sent
	})
}
