package chat_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func count(t *testing.T, s store.Store, prefix string) int {
	n := 0
	for _, err := range s.List(t.Context(), store.Query{Prefix: prefix}) {
		if err != nil {
			t.Fatal(err)
		}
		n++
	}
	return n
}

func TestSaveAndLoad(t *testing.T) {
	ctx := t.Context()
	data := &store.Memory{}
	s := &chat.Store{Data: data, FileSize: 100}
	big := bytes.Repeat([]byte("x"), 200)
	c := chat.New("ann", "one")
	c.Title, c.Meta = "First", map[string]any{"color": "red"}
	c.Conversation.Messages = llm.History{
		&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("hello"), llm.Data(big, "image/png"), llm.Data([]byte("small"), "image/png")}}}},
		&llm.Response{Parts: []llm.ResponsePart{&llm.SpeechPart{Transcript: "hi", Audio: llm.Data(big, "audio/wav"), InterruptedAt: 3 * time.Second}}},
		&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "t", CallID: "1", Text: "r", Files: []*llm.File{llm.Data(big, "image/png")}}}},
	}
	c.Conversation.Usage = llm.Usage{InputTokens: 7}
	c.Conversation.Pending = []agent.PendingCall{{CallID: "2", Tool: "x", Args: []byte("{}"), Kind: tool.ForApproval}}
	if err := s.Save(ctx, c); err != nil {
		t.Fatal(err)
	}
	if n := count(t, data, "file/"); n != 1 {
		t.Errorf("%d files for the same content", n)
	}
	if f := c.Conversation.Messages[1].(*llm.Response).Parts[0].(*llm.SpeechPart).Audio; len(f.Data) != 200 {
		t.Error("saving changed the chat")
	}
	got, err := s.Load(ctx, "ann", "one")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got.Conversation, c.Conversation) || got.Title != "First" || got.Meta["color"] != "red" || got.Length != 3 || got.Created.IsZero() {
		t.Errorf("got %+v\nwant %+v", got, c)
	}
	if _, err := s.Load(ctx, "bob", "one"); !errors.Is(err, chat.ErrNotFound) {
		t.Error("someone else's chat:", err)
	}

	// Two who loaded it want to save; a title in between does no harm.
	other, _ := s.Load(ctx, "ann", "one")
	if err := s.Update(ctx, "ann", "one", func(i *chat.Info) error { i.Title = "New"; return nil }); err != nil {
		t.Error(err)
	}
	got.Conversation.Messages = append(got.Conversation.Messages, llm.UserText("more"))
	if err := s.Save(ctx, got); err != nil {
		t.Error(err)
	}
	if err := s.Save(ctx, got); err != nil {
		t.Error("saving twice:", err)
	}
	if err := s.Save(ctx, other); !errors.Is(err, chat.ErrConflict) {
		t.Error(err)
	}
	if err := s.Save(ctx, chat.New("ann", "one")); !errors.Is(err, chat.ErrConflict) {
		t.Error("replaced a chat by a new one:", err)
	}
	if err := s.Update(ctx, "ann", "two", func(*chat.Info) error { return nil }); !errors.Is(err, chat.ErrNotFound) {
		t.Error(err)
	}
	if n := count(t, data, "message/"); n != 4 {
		t.Errorf("%d messages stored", n)
	}

	fork, err := s.Fork(ctx, "ann", "one", "two", 2)
	if err != nil || fork.Length != 2 || len(fork.Conversation.Pending) != 0 || fork.Title != "New" {
		t.Error(fork, err)
	}
	if n := count(t, data, "message/"); n != 4 {
		t.Errorf("%d messages stored after a fork", n)
	}
	list, err := s.List(ctx, "ann")
	if err != nil || len(list) != 2 || list[0].ID != "two" || list[1].Length != 4 || list[1].Title != "New" {
		t.Error(list, err)
	}

	if err := s.Delete(ctx, "ann", "one"); err != nil {
		t.Error(err)
	}
	if n, err := s.Sweep(ctx, time.Hour); n != 0 || err != nil {
		t.Error("swept what is young:", n, err)
	}
	if n, err := s.Sweep(ctx, -time.Second); n != 2 || err != nil {
		t.Error(n, err)
	}
	if got, err := s.Load(ctx, "ann", "two"); err != nil || got.Length != 2 {
		t.Error("sweeping damaged a fork:", err)
	}
	_ = s.Delete(ctx, "ann", "two")
	if n, err := s.Sweep(ctx, -time.Second); n != 3 || err != nil { // and the file
		t.Error(n, err)
	}
}

func TestSession(t *testing.T) {
	s := &chat.Store{Data: &store.Memory{}}
	fail := false
	model := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		if fail {
			return nil, errors.New("down")
		}
		if last, ok := p.Messages[len(p.Messages)-1].(*llm.Request); ok {
			if u, ok := last.Parts[0].(*llm.UserPart); ok && u.Content[0] == llm.Text("pay") {
				return &llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "pay", CallID: "1", Args: "{}"}}}, nil
			}
		}
		return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: fmt.Sprint(len(p.Messages))}}, Usage: llm.Usage{InputTokens: 10}}, nil
	})
	paid := 0
	a := agent.Must(agent.New[string](model, agent.Tools(tool.New("pay", "Pay.", func(context.Context, struct{}) (string, error) { paid++; return "paid", nil }, tool.NeedsApproval()))))
	run := func(prompt string, opts ...agent.Option) (string, error) {
		r, err := a.Run(t.Context(), prompt, append(opts, s.Session("ann", "c"))...)
		if err != nil {
			return "", err
		}
		return r.Output, nil
	}
	for i, want := range []string{"1", "3"} {
		if out, err := run("hi"); out != want || err != nil {
			t.Error(i, out, err)
		}
	}
	fail = true
	if _, err := run("hello?"); err == nil || !strings.Contains(err.Error(), "down") {
		t.Error(err)
	}
	fail = false
	if out, err := run(""); out != "5" || err != nil { // goes on with "hello?"
		t.Error(out, err)
	}
	_, err := run("pay")
	if _, ok := errors.AsType[*agent.Paused](err); !ok {
		t.Fatal(err)
	}
	c, err := s.Load(t.Context(), "ann", "c")
	if err != nil || len(c.Conversation.Pending) != 1 || c.Conversation.Usage.InputTokens != 30 {
		t.Fatal(c, err)
	}
	if out, err := run("", agent.Decide(agent.Decisions{c.Conversation.Pending[0].CallID: agent.Approve()})); err != nil || paid != 1 || out == "" {
		t.Error(out, err, paid)
	}
	if c, _ := s.Load(t.Context(), "ann", "c"); len(c.Conversation.Pending) != 0 || c.Length != 10 {
		t.Error(c.Conversation.Pending, c.Length)
	}
}

func TestSessionConflict(t *testing.T) {
	s := &chat.Store{Data: &store.Memory{}}
	var other func()
	a := agent.Must(agent.New[string](agenttest.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
		if o := other; o != nil {
			other = nil
			o()
		}
		return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "ok"}}}, nil
	})))
	other = func() {
		if _, err := a.Run(t.Context(), "second", s.Session("", "c")); !errors.Is(err, chat.ErrConflict) && err != nil {
			t.Error(err)
		}
	}
	if _, err := a.Run(t.Context(), "first", s.Session("", "c")); !errors.Is(err, chat.ErrConflict) {
		t.Error("overwrote the other run:", err)
	}
}

// TestSessionInWorkflow interrupts a run after it has saved its chat.
func TestSessionInWorkflow(t *testing.T) {
	data := &store.Memory{}
	s := &chat.Store{Data: data}
	calls := 0
	crash := true
	ctx, cancel := context.WithCancel(t.Context())
	a := agent.Must(agent.New[string](agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		calls++
		if len(p.Messages) == 3 && crash {
			crash = false
			cancel()
			return nil, ctx.Err()
		}
		if len(p.Messages) == 1 {
			return &llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "t", CallID: "1", Args: "{}"}}}, nil
		}
		return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: fmt.Sprint(len(p.Messages))}}}, nil
	}), durable.Agent(), agent.Tools(tool.New("t", "T.", func(context.Context, struct{}) (string, error) { return "x", nil }))))
	for range 2 {
		e := &durable.Engine{Store: data}
		w := e.Workflow("w", func(ctx context.Context, in string) (string, error) {
			r, err := a.Run(ctx, in, s.Session("ann", "c"))
			if err != nil {
				return "", err
			}
			return r.Output, nil
		})
		out, err := w.Run(ctx, "id", "hi")
		if ctx.Err() == nil && (err != nil || out != "3" || calls != 3) {
			t.Error(out, err, calls)
		}
		ctx = t.Context()
	}
	if c, err := s.Load(t.Context(), "ann", "c"); err != nil || c.Length != 4 {
		t.Error(c, err)
	}
}

func TestSearch(t *testing.T) {
	s := &chat.Store{Data: &store.Memory{}}
	for id, texts := range map[string][]string{"a": {"The wifi password is swordfish", "ok"}, "b": {strings.Repeat("Nothing to see. ", 100) + "My sister Zoë moved to Lisbon." + strings.Repeat(" Bla.", 100)}} {
		c := chat.New("ann", id)
		for _, x := range texts {
			c.Conversation.Messages = append(c.Conversation.Messages, llm.UserText(x))
		}
		if err := s.Save(t.Context(), c); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.Fork(t.Context(), "ann", "a", "a2", -1); err != nil {
		t.Fatal(err)
	}
	m, err := s.Search(t.Context(), "ann", "what was the wifi password?", 10)
	if err != nil || len(m) != 1 || m[0].Role != "user" {
		t.Error(m, err)
	}
	if m, err := s.Search(t.Context(), "bob", "password", 10); len(m) != 0 || err != nil {
		t.Error("found someone else's:", m, err)
	}
	r := s.Recall("ann")
	out, err := r.Handler(t.Context(), []byte(`{"query":"lisbon"}`))
	if text, _ := out.(string); err != nil || !strings.Contains(text, "Zoë moved to Lisbon") || len(text) > 800 {
		t.Error(out, err)
	}
}

// A chat that was loaded can be continued several times, but not from a state
// that somebody else has gone on from.
func TestContinue(t *testing.T) {
	s := &chat.Store{Data: &store.Memory{}}
	a := agent.Must(agent.New[string](agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: fmt.Sprint(len(p.Messages))}}, FinishReason: llm.FinishStop}, nil
	})))
	c := chat.New("ann", "one")
	for i, want := range []string{"1", "3", "5"} {
		r, err := a.Run(t.Context(), "Go on.", s.Continue(c))
		if err != nil || r.Output != want || len(c.Conversation.Messages) != 2*i+2 {
			t.Fatal(i, err, r)
		}
	}
	mine, err := s.Load(t.Context(), "ann", "one")
	if err != nil || mine.Length != 6 {
		t.Fatal(err, mine)
	}
	if _, err := a.Run(t.Context(), "I am faster.", s.Continue(c)); err != nil {
		t.Fatal(err)
	}
	if _, err := a.Run(t.Context(), "Go on.", s.Continue(mine)); !errors.Is(err, chat.ErrConflict) {
		t.Error(err)
	}
	got, err := s.Load(t.Context(), "ann", "one")
	if err != nil || got.Length != 8 || !strings.Contains(got.Conversation.Messages[6].(*llm.Request).Parts[0].(*llm.UserPart).Text(), "faster") {
		t.Error(err, got)
	}
}

// What a run was given but has not delivered is part of the chat.
func TestQueued(t *testing.T) {
	s := &chat.Store{Data: &store.Memory{}}
	wipe := tool.New("wipe", "", func(ctx context.Context, _ struct{}) (string, error) { return "wiped", nil }, tool.NeedsApproval())
	note := tool.New("note", "", func(ctx context.Context, _ struct{}) (string, error) {
		return "", agent.RunFrom(ctx).Go(ctx, func(ctx context.Context) error {
			time.Sleep(time.Millisecond)
			_, err := agent.RunFrom(ctx).Enqueue(&llm.ContextPart{Source: "note", Text: "by the way"})
			return err
		})
	})
	m := agenttest.Script(agenttest.Parts(&llm.ToolCallPart{Tool: "note", CallID: "1", Args: "{}"}, &llm.ToolCallPart{Tool: "wipe", CallID: "2", Args: "{}"}), agenttest.Text("done"))
	a := agent.Must(agent.New[string](m, agent.Tools(wipe, note)))
	_, err := a.Run(t.Context(), "Go.", s.Session("ann", "one"))
	if _, ok := errors.AsType[*agent.Paused](err); !ok {
		t.Fatal(err)
	}
	c, err := s.Load(t.Context(), "ann", "one")
	if err != nil || len(c.Conversation.Queued) != 1 || len(c.Conversation.Waiting()) != 1 {
		t.Fatal(err, c.Conversation)
	}
	if _, err := a.Run(t.Context(), "", agent.Resume(c.Conversation, agent.Decisions{"2": agent.Approve()}), s.Session("ann", "one")); err != nil {
		t.Fatal(err)
	}
	parts := m.Prompts()[1].Messages[2].(*llm.Request).Parts
	if p, ok := parts[len(parts)-1].(*llm.ContextPart); !ok || p.Text != "by the way" {
		t.Error(parts)
	}
	if c, err = s.Load(t.Context(), "ann", "one"); err != nil || len(c.Conversation.Queued) != 0 || len(c.Conversation.Pending) != 0 {
		t.Error(err, c.Conversation)
	}
}
