package realtime_test

import (
	"context"
	"errors"
	"slices"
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

// The model speaks up when work in the background is done.
func TestBackgroundWork(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		book := tool.New("book", "Books a table.", func(ctx context.Context, in struct{}) (string, error) {
			time.Sleep(20 * time.Second)
			return "Table 7", nil
		})
		m := realtimetest.Script(
			realtimetest.Hear("Book a table."),
			realtimetest.Call("book", `{}`),
			realtimetest.Say("I am on it."),
			realtimetest.Hear("How is the soup?"),
			realtimetest.Say("Good."),
			realtimetest.Say("You have table 7."),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(book), background.Tools(background.Config{Always: []string{"book"}})), m)
		must(t, err)
		defer time.Sleep(time.Minute) // the player has something left
		go play(s)
		start := time.Now()
		events := kinds(s)
		_, err = s.Result()
		must(t, err)
		if d := time.Since(start); d < 20*time.Second || d > 25*time.Second {
			t.Errorf("took %v", d)
		}
		if n := len(m.Sent()); n != 2 || !slices.Contains(events, "message_delivered") {
			t.Errorf("%d parts were sent, events %q", n, events)
		}
	})
}

// Messages for the model are delivered at once, or when nobody speaks.
func TestQueuedMessages(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := realtimetest.Script(
			realtimetest.Hear("Tell me a story."),
			realtimetest.Say("Once upon a time there was a badger."), // 4 seconds
			realtimetest.Say("Shorter then."),
			realtimetest.Say("Goodbye."),
			realtimetest.HangUp(),
		)
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		defer time.Sleep(time.Minute) // the player has something left
		go play(s)
		start := time.Now()
		delivered := map[string]time.Duration{}
		go func() {
			time.Sleep(time.Second)
			if _, err := s.Run().FollowUp(llm.Text("Say goodbye.")); err != nil {
				t.Error(err)
			}
			if _, err := s.Run().Steer(llm.Text("Be brief.")); err != nil {
				t.Error(err)
			}
		}()
		for ev := range s.Events() {
			if d, ok := ev.(*agent.MessageDelivered); ok {
				delivered[d.Parts[0].(*llm.UserPart).Text()] = time.Since(start)
			}
		}
		_, err = s.Result()
		must(t, err)
		if d := delivered["Be brief."]; d != time.Second {
			t.Errorf("Steer was delivered after %v", d)
		}
		if d := delivered["Say goodbye."]; d < 5*time.Second || d > 6*time.Second { // when nobody speaks
			t.Errorf("FollowUp was delivered after %v", d)
		}
	})
}

// A model that keeps making the same mistake ends the session, as in any run.
func TestRetriesOfTools(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var attempts []int
		picky := tool.New("picky", "Is never content.", func(ctx context.Context, _ struct{}) (string, error) {
			attempts = append(attempts, tool.CallFrom(ctx).Attempt)
			return "", llm.Retryf("not like this")
		})
		again := realtimetest.Call("picky", `{}`)
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(picky)), realtimetest.Script(realtimetest.Hear("Go."), again, again, again, again))
		must(t, err)
		_, err = s.Result()
		if e, ok := errors.AsType[*agent.RetriesError](err); !ok || e.Tool != "picky" || !slices.Equal(attempts, []int{1, 2, 3}) {
			t.Errorf("%v after the attempts %v", err, attempts)
		}
	})
}
