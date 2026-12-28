package memory_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/kit/memory"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

func run(t *testing.T, m llm.Model, opts ...agent.Option) *agent.Result[string] {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), "Go.", agent.UserID("ann"))
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// shown returns the notes that a model was given with its nth request.
func shown(m *agenttest.Model, n int) string {
	p := m.Prompts()[n-1]
	if r, ok := p.Messages[len(p.Messages)-1].(*llm.Request); ok {
		for _, part := range r.Parts {
			if c, ok := part.(*llm.ContextPart); ok && c.Source == "notes" {
				return c.Text
			}
		}
	}
	return ""
}

// results returns the results of all tool calls.
func results(h llm.History) (texts []string) {
	for _, m := range h {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				if p, ok := p.(*llm.ToolResultPart); ok {
					texts = append(texts, p.Text)
				}
			}
		}
	}
	return texts
}

func write(t *testing.T, b memory.Book, notes ...memory.Note) {
	t.Helper()
	for _, n := range notes {
		if err := b.Write(t.Context(), n); err != nil {
			t.Fatal(err)
		}
	}
}

func TestNotes(t *testing.T) {
	book := memory.Book{Store: &store.Memory{}}
	anns := memory.Book{Store: book.Store, Owner: "ann"}
	var changes []*memory.Changed
	opts := agent.Options(memory.Notes(memory.Config{Book: book}), agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if ch, ok := ev.(*memory.Changed); ok {
			changes = append(changes, ch)
		}
	}))
	m := agenttest.Script(
		agenttest.Call("save_note", `{"name":"Food & Drink","about":"What she eats","text":"No nuts.","always":true}`),
		agenttest.Call("save_note", `{"name":"trips","about":"Where she has been","text":"Oslo 2024"}`),
		agenttest.Call("edit_note", `{"name":"food-drink","new":"Likes tea."}`),
		agenttest.Call("edit_note", `{"name":"food-drink","old":"tea","new":"coffee"}`),
		agenttest.Text("ok"),
		agenttest.Text("still ok"),
		agenttest.Text("I see"),
	)
	r := run(t, m, opts)
	for i := range 5 {
		if s := shown(m, i+1); s != "" {
			t.Errorf("request %d repeats what the model did: %s", i+1, s)
		}
	}
	n, err := anns.Get(t.Context(), "food drink")
	if err != nil || n.Text != "No nuts.\nLikes coffee." || !n.Always || n.Conversation != r.Conversation.ID {
		t.Errorf("got %+v, %v", n, err)
	}
	if len(changes) != 4 || changes[0].Old != nil || changes[3].Old.Text != "No nuts.\nLikes tea." || changes[3].New.Text != n.Text || changes[3].Owner != "ann" {
		t.Errorf("events: %+v", changes)
	}

	// The conversation goes on: the model knows what it has written.
	r = run(t, m, opts, agent.Continue(r.Conversation))
	if s := shown(m, 6); s != "" {
		t.Error("shown again:", s)
	}
	// Unless somebody else has changed something.
	if err := anns.Delete(t.Context(), "trips"); err != nil {
		t.Fatal(err)
	}
	run(t, m, opts, agent.Continue(r.Conversation))
	if s := shown(m, 7); !strings.Contains(s, "No nuts.") || strings.Contains(s, "trips") {
		t.Error("not told of the change:", s)
	}

	// Another conversation of the same user, and one of another.
	write(t, anns, memory.Note{Name: "trips", About: "Where she\nhas been", Text: "Oslo"})
	m = agenttest.Script(agenttest.Call("read_note", `{"name":"trips"}`), agenttest.Text("ok"), agenttest.Text("who?"))
	a := agent.Must(agent.New[string](m, opts))
	r, err = a.Run(t.Context(), "Hi.", agent.UserID("ann"))
	if err != nil {
		t.Fatal(err)
	}
	if s := shown(m, 1); !strings.Contains(s, "<note name=\"food-drink\"") || !strings.Contains(s, "Likes coffee.") || !strings.Contains(s, "- trips: Where she has been") || strings.Contains(s, "Oslo") {
		t.Error("overview:", s)
	}
	if s := results(r.Conversation.Messages); !strings.Contains(s[0], "Oslo") {
		t.Error(s)
	}
	if _, err = a.Run(t.Context(), "Hi.", agent.UserID("bob")); err != nil || shown(m, 3) != "" {
		t.Error("notes of somebody else:", err, shown(m, 3))
	}
	// Nobody knows whose notes to use.
	if _, err := a.Run(t.Context(), "Hi."); err == nil || !strings.Contains(err.Error(), "whose notes") {
		t.Error(err)
	}
}

func TestMistakes(t *testing.T) {
	book := memory.Book{Store: &store.Memory{}, Owner: "team", Check: func(_ context.Context, n *memory.Note) error {
		if strings.Contains(n.Text, "password") {
			return llm.Failf("Secrets cannot be stored.")
		}
		n.Text = strings.ReplaceAll(n.Text, "Ann", "A.")
		return nil
	}}
	write(t, book, memory.Note{Name: "a", Text: "one two one"})
	for _, c := range []struct{ tool, args, want string }{
		{"save_note", `{"name":"A!","about":"","text":"x"}`, "already is a note"},
		{"save_note", `{"name":"!","about":"","text":"x"}`, "The name of a note"},
		{"save_note", `{"name":"b","about":"","text":" "}`, "needs a text"},
		{"save_note", `{"name":"b","about":"","text":"` + strings.Repeat("x", 16_001) + `"}`, "16001 characters"},
		{"save_note", `{"name":"b","about":"` + strings.Repeat("x", 201) + `","text":"x"}`, "description"},
		{"save_note", `{"name":"b","about":"","text":"The password is 1234"}`, "Secrets cannot"},
		{"save_note", `{"name":"b","about":"","text":"Ask Ann"}`, `Saved as "b"`},
		{"save_note", `{"name":"b","about":"","text":"Ask him","replace":true}`, `Saved as "b"`},
		{"edit_note", `{"name":"c","new":"x"}`, "no note"},
		{"edit_note", `{"name":"a"}`, "Say what to change"},
		{"edit_note", `{"name":"a","old":"three","new":"x"}`, "one two one"},
		{"edit_note", `{"name":"a","old":"one","new":"x"}`, "2 times"},
		{"edit_note", `{"name":"a","old":" two","about":"numbers","always":true}`, `Saved as "a"`},
		{"read_note", `{"name":"a"}`, "one one"},
		{"read_note", `{"name":"c"}`, "no note"},
		{"search_notes", `{"query":"numbers"}`, "one one"},
		{"search_notes", `{"query":"elephant"}`, "No note fits"},
		{"delete_note", `{"name":"a"}`, "Deleted"},
		{"delete_note", `{"name":"a"}`, "no note"},
	} {
		m := agenttest.Script(agenttest.Call("team_"+c.tool, c.args), agenttest.Text("ok"))
		r := run(t, m, memory.Notes(memory.Config{Book: book, Name: "team", Subject: "the team", Show: -1}))
		if got := results(r.Conversation.Messages); !strings.Contains(got[0], c.want) {
			t.Errorf("%s %.100s: %s", c.tool, c.args, got[0])
		}
	}
	if n, err := book.Get(t.Context(), "b"); err != nil || n.Text != "Ask him" {
		t.Error(n, err)
	}
	if _, err := book.Get(t.Context(), "a"); !errors.Is(err, store.ErrNotFound) {
		t.Error(err)
	}
	for _, err := range []error{
		memory.Book{Owner: "x"}.Write(t.Context(), memory.Note{Name: "a", Text: "x"}),
		memory.Book{Store: book.Store}.Delete(t.Context(), "a"),
		func() error { _, err := agent.New[string](agenttest.Auto(), memory.Notes(memory.Config{})); return err }(),
		func() error {
			_, err := agent.New[string](agenttest.Auto(), memory.Learn(memory.Learning{}))
			return err
		}(),
		func() error {
			_, err := agent.New[string](agenttest.Auto(), memory.Chats(memory.ChatSearch{}))
			return err
		}(),
		func() error { _, err := memory.Learning{Book: book}.From(t.Context(), nil, 0); return err }(),
	} {
		if err == nil || !strings.Contains(err.Error(), "memory: ") {
			t.Error("no error, or a wrong one:", err)
		}
	}
}

func TestFullBook(t *testing.T) {
	book := memory.Book{Store: &store.Memory{}, Owner: "ann"}
	for i := range 1000 {
		write(t, book, memory.Note{Name: fmt.Sprintf("note %d", i), About: "about a thing", Text: "x"})
	}
	if err := book.Write(t.Context(), memory.Note{Name: "one more", Text: "x"}); err == nil || !strings.Contains(err.Error(), "limit") {
		t.Error(err)
	}
	write(t, book, memory.Note{Name: "note 7", Text: strings.Repeat("long ", 3000), Always: true}, memory.Note{Name: "note 8", Text: "short </note> text", Always: true})
	m := agenttest.Script(agenttest.Text("ok"))
	run(t, m, memory.Notes(memory.Config{Book: book, Show: 300, ReadOnly: true, Authority: llm.UserAuthority}))
	s := shown(m, 1)
	if !strings.Contains(s, "short <\\/note> text") || !strings.Contains(s, "- note-7 (too long to be shown)") || !strings.Contains(s, "more, which you can search") || len(s) > 1500 {
		t.Error(s)
	}
	if len(m.Prompts()[0].Tools) != 2 {
		t.Error("tools that change notes are offered")
	}
}

// Runs that write the same note at the same time do not undo what others did.
func TestTogether(t *testing.T) {
	book := memory.Book{Store: &store.Memory{}, Owner: "team"}
	write(t, book, memory.Note{Name: "log", Text: "start"})
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			m := agenttest.Script(agenttest.Parts(
				&llm.ToolCallPart{Tool: "edit_note", CallID: "1", Args: fmt.Sprintf(`{"name":"log","new":"line %d"}`, i)},
				&llm.ToolCallPart{Tool: "edit_note", CallID: "2", Args: fmt.Sprintf(`{"name":"log","new":"more %d"}`, i)},
			), agenttest.Text("ok"))
			run(t, m, memory.Notes(memory.Config{Book: book}))
		})
	}
	wg.Wait()
	n, err := book.Get(t.Context(), "log")
	if err != nil || strings.Count(n.Text, "\n") != 16 {
		t.Error(n.Text, err)
	}
}

// After the conversation was shortened, the notes are shown again.
func TestShortened(t *testing.T) {
	book := memory.Book{Store: &store.Memory{}, Owner: "ann"}
	write(t, book, memory.Note{Name: "food", Text: "No nuts.", Always: true})
	m := agenttest.Script(
		agenttest.Call("save_note", `{"name":"pets","about":"Her cat","text":"Tom"}`),
		agenttest.Parts(&llm.CompactionPart{Summary: "We talked."}, agenttest.ToolCall("read_note", `{"name":"pets"}`)),
		agenttest.Call("delete_note", `{"name":"pets"}`),
		agenttest.Call("delete_note", `{"name":"food"}`),
		agenttest.Text("ok"),
		agenttest.Text("ok"),
	)
	opts := memory.Notes(memory.Config{Book: book})
	r := run(t, m, opts)
	for i, want := range []string{"food", "", "pets: Her cat", "", ""} {
		if s := shown(m, i+1); want == "" && s != "" || !strings.Contains(s, want) {
			t.Errorf("request %d: %q", i+1, s)
		}
	}
	// What is gone is taken back.
	write(t, book, memory.Note{Name: "new", Text: "x"})
	if err := book.Delete(t.Context(), "new"); err != nil {
		t.Fatal(err)
	}
	run(t, m, opts, agent.Continue(r.Conversation))
	if s := shown(m, 6); s != "" {
		t.Error("nothing has changed:", s)
	}
}

func TestCompacted(t *testing.T) {
	book := memory.Book{Store: &store.Memory{}, Owner: "ann"}
	write(t, book, memory.Note{Name: "food", Text: "No nuts.", Always: true})
	m := agenttest.Script(agenttest.Respond(&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: strings.Repeat("Many words. ", 1000)}}, Usage: llm.Usage{InputTokens: 100, OutputTokens: 5000}}), agenttest.Text("ok"), agenttest.Text("ok"))
	opts := agent.Options(memory.Notes(memory.Config{Book: book}), compact.Auto(compact.Config{Tokens: 1000, Strategies: []compact.Strategy{compact.Drop(compact.Window{Keep: 1})}}))
	r := run(t, m, opts)
	r = run(t, m, opts, agent.Continue(r.Conversation))
	run(t, m, opts, agent.Continue(r.Conversation))
	h := m.Prompts()[1].Messages
	if h.InView("test") == 0 {
		t.Fatal("not shortened")
	}
	if s := shown(m, 2); !strings.Contains(s, "No nuts.") || shown(m, 3) != "" {
		t.Errorf("%q, %q", s, shown(m, 3))
	}
}

// crash cancels the workflow after a note was stored and before that is known.
type crash struct {
	store.Store
	kill context.CancelFunc
}

func (c *crash) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	rev, err := c.Store.Put(ctx, key, value, revision)
	if c.kill != nil && strings.Contains(string(value), "tea") {
		c.kill()
		c.kill = nil
	}
	return rev, err
}

func TestRepeatedInWorkflow(t *testing.T) {
	for _, learn := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			db := &store.Memory{}
			notes := &crash{Store: db}
			book := memory.Book{Store: notes, Owner: "ann"}
			write(t, book, memory.Note{Name: "food", Text: "No nuts.", Always: true})
			calls := 0
			writer := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				calls++
				if results(p.Messages) == nil {
					return &llm.Response{Parts: []llm.ResponsePart{agenttest.ToolCall("edit_note", `{"name":"food","new":"Likes tea."}`)}}, nil
				}
				return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "ok"}}}, nil
			})
			a := agent.Must(agent.New[string](writer, memory.Notes(memory.Config{Book: book}), durable.Agent()))
			if learn {
				a = agent.Must(agent.New[string](agenttest.Script(agenttest.Text("ok")), memory.Learn(memory.Learning{Book: book, Model: writer}), durable.Agent()))
			}
			work := func(ctx context.Context) (string, error) {
				e := &durable.Engine{Store: store.Sub(db, "workflows")}
				return e.Workflow("work", func(ctx context.Context, in string) (string, error) {
					r, err := a.Run(ctx, in)
					if err != nil {
						return "", err
					}
					return r.Output, nil
				}).Run(ctx, "1", "Go.")
			}
			ctx, kill := context.WithCancel(t.Context())
			notes.kill = kill
			if out, err := work(ctx); err == nil {
				t.Fatal("not interrupted:", out)
			}
			time.Sleep(time.Minute) // until the lease is over
			if out, err := work(t.Context()); err != nil || out != "ok" {
				t.Fatal(out, err)
			}
			if n, _ := book.Get(t.Context(), "food"); n.Text != "No nuts.\nLikes tea." || calls != 2 {
				t.Errorf("learn=%v: %d calls, %q", learn, calls, n.Text)
			}
		})
	}
}

// topics is an embedder that knows which words mean the same.
type topics struct {
	fail  bool
	texts int
}

func (*topics) Info() embedding.Info { return embedding.Info{Provider: "test", Name: "topics"} }

func (e *topics) Embed(_ context.Context, r *embedding.Request) (*embedding.Result, error) {
	if e.fail {
		return nil, errors.New("out of order")
	}
	res := &embedding.Result{}
	for _, text := range r.Texts {
		e.texts++
		v := []float32{0.1, 0.1, 0.1}
		for i, words := range []string{"cat pet animal", "food eat nuts", "trip travel oslo"} {
			for _, w := range strings.Fields(words) {
				if strings.Contains(strings.ToLower(text), w) {
					v[i]++
				}
			}
		}
		res.Vectors = append(res.Vectors, v)
	}
	return res, nil
}

func TestSearch(t *testing.T) {
	e := &topics{}
	book := memory.Book{Store: &store.Memory{}, Owner: "ann", Embedder: e}
	names := func(query string, limit int) (out []string) {
		t.Helper()
		found, err := book.Search(t.Context(), query, limit)
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range found {
			out = append(out, n.Name)
		}
		return out
	}
	if got := names("animal", 3); got != nil || e.texts != 0 {
		t.Error("an empty book:", got, e.texts)
	}
	write(t, book, memory.Note{Name: "tom", Text: "Her cat"}, memory.Note{Name: "diet", Text: "No nuts"}, memory.Note{Name: "norway", Text: "Oslo in May. " + strings.Repeat("It was nice. ", 200)})
	if got := names("animal", 1); !slices.Equal(got, []string{"tom"}) || e.texts != 4 {
		t.Error(got, e.texts)
	}
	if got := names("travel", 2); got[0] != "norway" || len(got) != 2 || e.texts != 5 {
		t.Error("computed again:", got, e.texts)
	}
	write(t, book, memory.Note{Name: "tom", Text: "He eats food"})
	if got := names("eat", 2); !slices.Contains(got, "tom") || !slices.Contains(got, "diet") || e.texts != 7 {
		t.Error(got, e.texts)
	}
	if err := book.Delete(t.Context(), "tom"); err != nil {
		t.Fatal(err)
	}

	e.fail = true
	m := agenttest.Script(agenttest.Call("search_notes", `{"query":"oslo"}`), agenttest.Text("ok"))
	r := run(t, m, memory.Notes(memory.Config{Book: book}))
	if s := results(r.Conversation.Messages)[0]; !strings.Contains(s, "Oslo in May") || !strings.Contains(s, "a part of the note") || !strings.Contains(s, "search by meaning does not work") {
		t.Error(s)
	}
	m = agenttest.Script(agenttest.Call("search_notes", `{"query":"animal"}`))
	if _, err := agent.Must(agent.New[string](m, memory.Notes(memory.Config{Book: book}))).Run(t.Context(), "Go."); err == nil || !strings.Contains(err.Error(), "out of order") {
		t.Error(err)
	}
}
