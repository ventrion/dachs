package peers_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/peers"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func call(name, id, args string) *llm.ToolCallPart {
	return &llm.ToolCallPart{Tool: name, CallID: id, Args: args}
}

func last(p *llm.Prompt) string {
	var b strings.Builder
	for _, p := range p.Messages[len(p.Messages)-1].(*llm.Request).Parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			fmt.Fprintf(&b, "[%s%s] %s\n", p.CallID, p.Outcome, p.Text)
		case *llm.ContextPart:
			fmt.Fprintf(&b, "<%s> %s\n", p.Source, p.Text)
		case *llm.UserPart:
			fmt.Fprintf(&b, "%s\n", p.Text())
		}
	}
	return b.String()
}

func contains(t *testing.T, text string, parts ...string) {
	t.Helper()
	for _, p := range parts {
		if !strings.Contains(text, p) {
			t.Errorf("%q is missing in:\n%s", p, text)
		}
	}
}

func waiting(t *testing.T, n *peers.Network, id string) (texts []string) {
	t.Helper()
	list, err := n.Waiting(t.Context(), id)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range list {
		texts = append(texts, m.Text)
	}
	return texts
}

func TestPeers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		net := &peers.Network{}
		as := func(id string) agent.Option { return agent.Continue(agent.Conversation{ID: id}) }
		bob := at.Script(at.Text("hello"), at.Text("I have read it."))
		b := agent.Must(agent.New[string](bob, agent.Name("bob"), net.Join(peers.Peer{About: "Bakes."})))
		first, err := b.Run(t.Context(), "Hi.", as("b"))
		if err != nil {
			t.Fatal(err)
		}
		time.Sleep(time.Minute)
		ann := at.Script(
			at.Parts(call("list_peers", "1", `{}`), call("send_message", "2", `{"to":"b","text":"Bread?"}`), call("send_message", "3", `{"to":"c","text":"x"}`),
				call("send_message", "4", `{"to":"b","text":" "}`), call("send_message", "5", `{"to":"b","text":"`+strings.Repeat("x", 17<<10)+`"}`), call("send_message", "6", `{"to":"a","text":"me"}`)),
			func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				contains(t, last(p), `{"peers":[{"id":"b","name":"bob","about":"Bakes.","last_active":"1m0s ago"}]}`, "[2] Sent.", `[3retried] There is no peer "c"`, "[4retried] The message is empty", "[5retried] The message has 17408 characters", "[6retried]")
				// Something arrives while the model writes its answer.
				if err := net.Send(t.Context(), peers.Message{From: peers.Peer{ID: "b"}, To: "a", Text: "Yes, bread."}); err != nil {
					t.Error(err)
				}
				return at.Text("I have asked.")(nil, nil)
			},
			at.Text("There is bread."),
		)
		a := agent.Must(agent.New[string](ann, agent.Name("ann"), net.Join(peers.Peer{})))
		r, err := a.Run(t.Context(), "Is there bread?", as("a"))
		if err != nil || r.Output != "There is bread." {
			t.Fatal(err, r)
		}
		contains(t, last(ann.Prompts()[2]), "<message> From b:\n\nYes, bread.")
		if len(waiting(t, net, "a")) != 0 || !slices.Equal(waiting(t, net, "b"), []string{"Bread?"}) {
			t.Error(waiting(t, net, "a"), waiting(t, net, "b"))
		}
		if err := net.Wait(t.Context(), "b"); err != nil {
			t.Fatal(err)
		}
		if r, err = b.Run(t.Context(), "", agent.Continue(first.Conversation)); err != nil || r.Output != "I have read it." {
			t.Fatal(err, r)
		}
		contains(t, last(bob.Prompts()[1]), "<message> From ann (a):\n\nBread?")
		if len(waiting(t, net, "b")) != 0 {
			t.Error("not tidied up")
		}
	})
}

// A message is only gone when a conversation has it for good.
func TestNothingIsLost(t *testing.T) {
	net := &peers.Network{}
	broken := errors.New("broken")
	wipe := tool.New("wipe", "", func(context.Context, struct{}) (string, error) { return "", nil }, tool.NeedsApproval())
	m := at.Script(at.Fail(broken), at.Parts(call("wipe", "1", `{}`)), at.Text("done"))
	a := agent.Must(agent.New[string](m, net.Join(peers.Peer{ID: "a"}), agent.Tools(wipe)))
	if err := net.Announce(t.Context(), peers.Peer{ID: "a"}); err != nil {
		t.Fatal(err)
	}
	msg := peers.Message{ID: "m", From: peers.Peer{ID: "b"}, To: "a", Text: "News"}
	for range 2 { // the second time it changes nothing
		if err := net.Send(t.Context(), msg); err != nil {
			t.Fatal(err)
		}
	}
	_, err := a.Run(t.Context(), "Go.")
	e, ok := errors.AsType[*agent.RunError](err)
	if !ok || len(waiting(t, net, "a")) != 1 {
		t.Fatal(err)
	}
	// The conversation has it already, so it is not told again.
	_, err = a.Run(t.Context(), "Try again.", agent.Continue(e.Conversation))
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(waiting(t, net, "a")) != 0 {
		t.Fatal(err, waiting(t, net, "a"))
	}
	if _, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{"1": agent.Approve()})); err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, h := range m.Prompts()[2].Messages {
		if r, ok := h.(*llm.Request); ok {
			for _, p := range r.Parts {
				if c, ok := p.(*llm.ContextPart); ok && c.Key == "m" {
					n++
				}
			}
		}
	}
	if n != 1 {
		t.Errorf("told %d times", n)
	}
}

func TestLimits(t *testing.T) {
	net := &peers.Network{Allow: func(_ context.Context, from, to peers.Peer) bool { return from.Meta["team"] == to.Meta["team"] }}
	red := map[string]string{"team": "red"}
	for i := range 35 {
		if err := net.Announce(t.Context(), peers.Peer{ID: fmt.Sprintf("r%02d", i), Meta: red, Seen: time.Unix(int64(i), 0)}); err != nil {
			t.Fatal(err)
		}
	}
	if err := net.Announce(t.Context(), peers.Peer{ID: "blue"}); err != nil {
		t.Fatal(err)
	}
	if err := net.Announce(t.Context(), peers.Peer{}); err == nil {
		t.Error("a peer without an ID")
	}
	var calls []llm.ResponsePart
	for i := range 11 {
		calls = append(calls, call("send_message", fmt.Sprint(i), `{"to":"r01","text":"x"}`))
	}
	m := at.Script(at.Parts(call("list_peers", "1", `{}`), call("send_message", "2", `{"to":"blue","text":"x"}`)), at.Parts(calls...), at.Text("done"))
	a := agent.Must(agent.New[string](m, net.Join(peers.Peer{ID: "a", Meta: red}), agent.Sequential()))
	if _, err := a.Run(t.Context(), "Go."); err != nil {
		t.Fatal(err)
	}
	list := last(m.Prompts()[1])
	contains(t, list, `{"peers":[{"id":"r34"`, `"more":5`, `[2retried] There is no peer "blue"`)
	if strings.Contains(list, "red") || strings.Contains(list, "r01") {
		t.Error(list)
	}
	contains(t, last(m.Prompts()[2]), "[9] Sent.", "[10failed] You have sent 10 messages.")
	from := peers.Peer{ID: "a", Meta: red}
	for range 40 {
		if err := net.Send(t.Context(), peers.Message{From: from, To: "r01", Text: "y"}); err != nil {
			t.Fatal(err)
		}
	}
	if err := net.Send(t.Context(), peers.Message{From: from, To: "r01", Text: "y"}); !errors.Is(err, peers.ErrFull) {
		t.Error(err)
	}
	m = at.Script(at.Parts(call("send_message", "1", `{"to":"r01","text":"x"}`)), at.Text("done"))
	if _, err := a.Run(t.Context(), "Go.", agent.Model(m)); err != nil {
		t.Fatal(err)
	}
	contains(t, last(m.Prompts()[1]), "[1failed] Too many messages wait for r01")
	if err := net.Leave(t.Context(), "r01"); err != nil || len(waiting(t, net, "r01")) != 0 {
		t.Error(err)
	}
	if err := net.Send(t.Context(), peers.Message{From: from, To: "r01", Text: "y"}); !errors.Is(err, peers.ErrUnknown) {
		t.Error(err)
	}
}

func TestWait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		net := &peers.Network{Poll: time.Minute}
		ctx, cancel := context.WithTimeout(t.Context(), time.Hour)
		defer cancel()
		if err := net.Wait(ctx, "a"); !errors.Is(err, context.DeadlineExceeded) {
			t.Error(err)
		}
		if err := net.Announce(t.Context(), peers.Peer{ID: "a"}); err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		go func() {
			time.Sleep(90 * time.Second)
			if err := net.Send(t.Context(), peers.Message{To: "a", Text: "x"}); err != nil {
				t.Error(err)
			}
		}()
		if err := net.Wait(t.Context(), "a"); err != nil || time.Since(start) != 2*time.Minute {
			t.Error(err, time.Since(start))
		}
	})
}

// A workflow that is repeated does not send its messages twice.
func TestDurable(t *testing.T) {
	net := &peers.Network{Store: &store.Memory{}}
	if err := net.Announce(t.Context(), peers.Peer{ID: "b"}); err != nil {
		t.Fatal(err)
	}
	m := at.Script(at.Parts(call("send_message", "1", `{"to":"b","text":"x"}`)), at.Text("done"))
	a := agent.Must(agent.New[string](m, net.Join(peers.Peer{ID: "a"}), durable.Agent()))
	flow := (&durable.Engine{Store: &store.Memory{}}).Workflow("w", func(ctx context.Context, in string) (string, error) {
		if _, err := a.Run(ctx, in); err != nil {
			return "", err
		}
		return "ok", nil
	})
	for range 2 {
		if _, err := flow.Run(t.Context(), "1", "Go."); err != nil {
			t.Fatal(err)
		}
	}
	if got := waiting(t, net, "b"); len(got) != 1 {
		t.Error(got)
	}
}

func TestSpec(t *testing.T) {
	net := &peers.Network{}
	r := spec.New()
	peers.Register(r, net)
	s, err := spec.Parse([]byte(`{"name":"ann","use":[{"peers":{"id":"a","about":"Tests."}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	opts, err := r.Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := agent.Must(agent.New[string](at.Script(at.Text("ok")), opts...)).Run(t.Context(), "Go."); err != nil {
		t.Fatal(err)
	}
	list, err := net.Peers(t.Context(), peers.Peer{ID: "b"})
	if err != nil || len(list) != 1 || list[0].Name != "ann" || list[0].About != "Tests." || list[0].Seen.IsZero() {
		t.Error(err, list)
	}
}

// What arrives between two attempts of a workflow is not lost on a model that
// has answered before.
func TestMessageBetweenAttempts(t *testing.T) {
	net, db := &peers.Network{Store: &store.Memory{}}, &store.Memory{}
	ctx, kill := context.WithCancel(t.Context())
	m := at.Script(
		at.Parts(call("list_peers", "1", `{}`)),
		func(ctx context.Context, _ *llm.Prompt) (*llm.Response, error) {
			kill()
			<-ctx.Done()
			return nil, ctx.Err()
		},
		at.Text("Nothing new."), // what it is shown was decided in the first attempt
		func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			for i, h := range p.Messages {
				if r, ok := h.(*llm.Request); ok && i < len(p.Messages)-1 {
					for _, part := range r.Parts {
						if _, ok := part.(*llm.ContextPart); ok {
							t.Error("the message is in a request that was answered without it")
						}
					}
				}
			}
			return at.Text("I have read: "+last(p))(nil, nil)
		},
	)
	a := agent.Must(agent.New[string](m, net.Join(peers.Peer{ID: "a"}), durable.Agent()))
	work := func(ctx context.Context) (string, error) {
		return (&durable.Engine{Store: db}).Workflow("w", func(ctx context.Context, in string) (string, error) {
			r, err := a.Run(ctx, in)
			if err != nil {
				return "", err
			}
			return r.Output, nil
		}).Run(ctx, "1", "Go.")
	}
	if _, err := work(ctx); err == nil {
		t.Fatal("not interrupted")
	}
	if err := net.Send(t.Context(), peers.Message{From: peers.Peer{ID: "b"}, To: "a", Text: "News"}); err != nil {
		t.Fatal(err)
	}
	out, err := work(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	contains(t, out, "News")
	if len(waiting(t, net, "a")) != 0 {
		t.Error("not tidied up")
	}
}
