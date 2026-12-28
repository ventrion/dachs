package compact_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/tokens"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

// sees returns what a model is given, as text, and complains about calls and
// results that do not belong together.
func sees(t *testing.T, p *llm.Prompt) string {
	t.Helper()
	var b strings.Builder
	open := map[string]bool{}
	_, turns := p.Turns(llm.TurnOptions{Provider: "test"})
	for i, turn := range turns {
		if turn.Response != nil {
			if len(open) > 0 {
				t.Errorf("calls without a result: %v", open)
			}
			for _, part := range turn.Response.Parts {
				switch part := part.(type) {
				case *llm.TextPart:
					b.WriteString("model: " + part.Text + "\n")
				case *llm.ToolCallPart:
					open[part.CallID] = true
					b.WriteString("call " + part.CallID + ": " + part.Args + "\n")
				case *llm.CompactionPart:
					b.WriteString("compaction " + part.Encrypted + "\n")
				}
			}
			continue
		}
		for _, part := range turn.Parts {
			switch part := part.(type) {
			case *llm.UserPart:
				b.WriteString("user: " + part.Text() + "\n")
			case *llm.ToolResultPart:
				if !open[part.CallID] {
					t.Errorf("turn %d has a result without its call: %s", i, part.CallID)
				}
				delete(open, part.CallID)
				b.WriteString("result " + part.CallID + ": " + part.Text + "\n")
			}
		}
	}
	if len(open) > 0 {
		t.Errorf("calls without a result: %v", open)
	}
	return b.String()
}

// limited returns a model with a context window that refuses longer prompts and
// counts tokens. It gets the text of the prompt.
func limited(t *testing.T, window int, respond func(p *llm.Prompt, text string) []llm.ResponsePart) *agenttest.Model {
	m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		text := sees(t, p)
		n := tokens.Text(p.SystemText() + text)
		if n > window {
			return nil, &llm.APIError{Kind: llm.ErrContextTooLong, Message: "too long"}
		}
		r := &llm.Response{Parts: respond(p, text), ID: "r", Usage: llm.Usage{Requests: 1, InputTokens: n}, FinishReason: llm.FinishStop}
		for _, part := range r.Parts {
			switch part := part.(type) {
			case *llm.TextPart:
				r.Usage.OutputTokens += tokens.Text(part.Text)
			case *llm.ToolCallPart:
				r.Usage.OutputTokens += tokens.Text(part.Args)
			}
		}
		return r, nil
	})
	m.ModelInfo.Profile.ContextWindow = window
	return m
}

type readArgs struct {
	Page int `json:"page"`
}

func page(n int) string {
	return fmt.Sprintf("Page %d begins. %sPage %d ends.", n, strings.Repeat("The quick brown fox jumps over the lazy dog. ", 80), n)
}

var pages = tool.New("read", "", func(_ context.Context, in readArgs) (string, error) { return page(in.Page), nil })

// worker reads the given number of pages, one after the other, then answers.
func worker(t *testing.T, window, pages int, seen *[]string) *agenttest.Model {
	n := 0
	return limited(t, window, func(p *llm.Prompt, text string) []llm.ResponsePart {
		if strings.Contains(p.SystemText(), "write the notes") {
			*seen = append(*seen, "SUMMARY "+text)
			return []llm.ResponsePart{&llm.TextPart{Text: fmt.Sprintf("Read up to page %d.", n)}}
		}
		*seen = append(*seen, text)
		if n++; n > pages {
			return []llm.ResponsePart{&llm.TextPart{Text: "Finished."}}
		}
		return []llm.ResponsePart{&llm.ToolCallPart{Tool: "read", CallID: fmt.Sprint("c", n), Args: fmt.Sprintf(`{"page":%d}`, n)}}
	})
}

type events struct {
	done  []*compact.Done
	sizes []*compact.Size
	other []agent.Event
}

func (e *events) option() agent.Option {
	return agent.OnEvent(func(_ context.Context, ev agent.Event) {
		switch ev := ev.(type) {
		case *compact.Done:
			e.done = append(e.done, ev)
		case *compact.Size:
			e.sizes = append(e.sizes, ev)
		case *compact.NotCut, *compact.Started:
			e.other = append(e.other, ev)
		}
	})
}

func start(t *testing.T, m llm.Model, opts ...agent.Option) (*agent.Result[string], error) {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a.Run(t.Context(), "Read everything.")
}

func TestAuto(t *testing.T) {
	for _, c := range []struct {
		name       string
		config     compact.Config
		strategies []string
	}{
		{"default", compact.Config{}, []string{"clear results"}},
		{"summaries", compact.Config{Strategies: []compact.Strategy{compact.Summarize(compact.Summary{})}}, []string{"summarize"}},
		{"drop", compact.Config{Strategies: []compact.Strategy{compact.Drop(compact.Window{Note: "Use the archive."})}}, []string{"drop"}},
		{"early", compact.Config{Tokens: 4000, Target: 0.1}, []string{"clear results", "summarize"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			var seen []string
			var ev events
			m := worker(t, 12_000, 40, &seen)
			r, err := start(t, m, agent.Tools(pages), compact.Auto(c.config), ev.option())
			if err != nil {
				t.Fatal(err)
			}
			if len(ev.done) < 2 || len(ev.done) > 20 {
				t.Errorf("%d attempts", len(ev.done))
			}
			for _, d := range ev.done {
				if d.Reason != compact.Full || d.Err != nil || d.After >= d.Before {
					t.Errorf("got %+v", d)
				}
			}
			if got := ev.done[0].Strategies; !slices.Equal(got, c.strategies) {
				t.Errorf("used %q", got)
			}
			// Nothing is lost, and the model still knows what to do.
			results := 0
			for _, m := range r.Messages() {
				if q, ok := m.(*llm.Request); ok {
					for _, p := range q.Parts {
						if res, ok := p.(*llm.ToolResultPart); ok {
							results++
							if res.Text != page(results) {
								t.Errorf("result %d is damaged", results)
							}
						}
					}
				}
			}
			if last := seen[len(seen)-1]; results != 40 || strings.Count(last, "Read everything.") != 1 || !strings.Contains(last, "Page 40 ends.") {
				t.Errorf("%d results, last prompt: %.500s", results, last)
			}
		})
	}
}

func TestSummariesContinue(t *testing.T) {
	var seen []string
	m := worker(t, 12_000, 40, &seen)
	if _, err := start(t, m, agent.Tools(pages), compact.Auto(compact.Config{Strategies: []compact.Strategy{compact.Summarize(compact.Summary{})}})); err != nil {
		t.Fatal(err)
	}
	var summaries []string
	for _, s := range seen {
		if text, ok := strings.CutPrefix(s, "SUMMARY "); ok {
			summaries = append(summaries, text)
		}
	}
	if len(summaries) < 2 || !strings.Contains(summaries[0], "Summarize this conversation") || !strings.Contains(summaries[0], "Read everything.") || !strings.Contains(summaries[0], page(1)) {
		t.Fatalf("got %d summaries, first: %.300s", len(summaries), summaries[0])
	}
	if s := summaries[1]; !strings.Contains(s, "<previous_summary>\nRead up to page") || strings.Contains(s, "Page 1 begins") {
		t.Errorf("got %.300s", s)
	}
}

func TestRefusedAsTooLong(t *testing.T) {
	// The model says that it takes more than it does.
	var seen []string
	var ev events
	m := worker(t, 9000, 20, &seen)
	m.ModelInfo.Profile.ContextWindow = 50_000
	r, err := start(t, m, agent.Tools(pages), compact.Auto(compact.Config{}), ev.option())
	if err != nil || r.Output != "Finished." {
		t.Fatal(err)
	}
	if len(ev.done) == 0 || ev.done[0].Reason != compact.TooLong {
		t.Errorf("got %+v", ev.done)
	}

	// Without a way to shorten it, the original error remains.
	m = worker(t, 9000, 20, &seen)
	if _, err := start(t, m, agent.Tools(pages)); !errors.Is(err, llm.ErrContextTooLong) {
		t.Error(err)
	}
	m = worker(t, 9000, 20, &seen)
	m.ModelInfo.Profile.ContextWindow = 50_000
	failing := compact.Strategy{Name: "mine", Do: func(context.Context, *compact.Job) (llm.History, error) { return nil, errors.New("no idea") }}
	if _, err := start(t, m, agent.Tools(pages), compact.Auto(compact.Config{Strategies: []compact.Strategy{failing}})); !errors.Is(err, llm.ErrContextTooLong) || !strings.Contains(err.Error(), "mine: no idea") {
		t.Error(err)
	}
}

func TestStrategyFails(t *testing.T) {
	var seen []string
	var ev events
	m := worker(t, 12_000, 20, &seen)
	bad := agenttest.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
		return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "half a"}}, FinishReason: llm.FinishLength}, nil
	})
	_, err := start(t, m, agent.Tools(pages), ev.option(), compact.Auto(compact.Config{Strategies: []compact.Strategy{
		compact.Summarize(compact.Summary{Model: bad}), compact.Drop(compact.Window{}),
	}}))
	if err != nil {
		t.Fatal(err)
	}
	if d := ev.done[0]; d.Err == nil || !strings.Contains(d.Err.Error(), "summarize: ") || !slices.Equal(d.Strategies, []string{"drop"}) {
		t.Errorf("got %+v", d)
	}
	if _, err := agent.New[string](m, compact.Auto(compact.Config{At: 85})); err == nil {
		t.Error("a share above 1 should be refused")
	}
}

// chat returns a conversation of the given turns.
func chat(turns ...string) agent.Conversation {
	var c agent.Conversation
	for i, text := range turns {
		if i%2 == 0 {
			c.Messages = append(c.Messages, llm.UserText(text))
		} else {
			c.Messages = append(c.Messages, &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: text}}, ID: "x"})
		}
	}
	return c
}

func TestShorten(t *testing.T) {
	long := strings.Repeat("word ", 3000)
	c := chat("First "+long, "Answer one "+long, "Second question", "Answer two "+long, "Third question", "Answer three")
	var prompts []string
	m := limited(t, 6000, func(p *llm.Prompt, text string) []llm.ResponsePart {
		prompts = append(prompts, text)
		return []llm.ResponsePart{&llm.TextPart{Text: fmt.Sprint("Notes ", len(prompts))}}
	})
	short, err := compact.Shorten(t.Context(), m, c, "the colours", compact.Summarize(compact.Summary{Keep: 50, KeepUser: 100}))
	if err != nil {
		t.Fatal(err)
	}
	// It does not fit into the window of the model at once.
	if len(prompts) < 3 || !strings.Contains(prompts[1], "Notes 1") || !strings.Contains(prompts[0], "Give particular weight to: the colours") {
		t.Errorf("%d prompts", len(prompts))
	}
	text := sees(t, &llm.Prompt{Messages: short.Messages})
	want := fmt.Sprintf("Notes %d\n", len(prompts))
	if !strings.Contains(text, want) || !strings.Contains(text, "user: Second question\nuser: Third question\nmodel: Answer three\n") || strings.Contains(text, "First") {
		t.Errorf("got %.600s", text)
	}
	if len(short.Messages) != len(c.Messages)+1 || len(c.Messages) != 6 {
		t.Error("messages are missing")
	}
	if r := short.Messages[len(short.Messages)-1].(*llm.Response); !r.IsUnlinked() {
		t.Error("the provider would continue from its own copy")
	}

	// There is nothing left to do now.
	again, err := compact.Shorten(t.Context(), m, short, "", compact.Summarize(compact.Summary{}))
	if err != nil || len(again.Messages) != len(short.Messages) {
		t.Error(err)
	}
	// Dropping later messages keeps the summary and the first question.
	short.Messages = append(short.Messages, llm.UserText("Fourth "+long), &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Four."}}}, llm.UserText("Fifth"))
	again, err = compact.Shorten(t.Context(), m, short, "", compact.Drop(compact.Window{Keep: 20, KeepUser: 1, Note: "Look into the archive."}))
	if err != nil {
		t.Fatal(err)
	}
	text = sees(t, &llm.Prompt{Messages: again.Messages})
	for _, want := range []string{want, "earlier messages (about ", "Look into the archive.", "user: Second question\nuser: Fourth word", "model: Four.\nuser: Fifth\n"} {
		if !strings.Contains(text, want) {
			t.Errorf("%q is missing in %.600s", want, text)
		}
	}
	// A failure is reported, and the conversation stays as it is.
	failing := agenttest.Script(agenttest.Fail(errors.New("offline")))
	if same, err := compact.Shorten(t.Context(), failing, c, ""); err == nil || len(same.Messages) != 6 {
		t.Error(err)
	}
}

func TestInPlace(t *testing.T) {
	n := 0
	var before, summary *llm.Prompt
	m := limited(t, 12_000, func(p *llm.Prompt, text string) []llm.ResponsePart {
		if strings.Contains(text, "Stop working on the task") {
			if summary == nil {
				summary = p
			}
			return []llm.ResponsePart{&llm.TextPart{Text: "My notes."}}
		}
		if summary == nil {
			before = p
		}
		if n++; n > 15 {
			return []llm.ResponsePart{&llm.TextPart{Text: "Finished."}}
		}
		return []llm.ResponsePart{&llm.ToolCallPart{Tool: "read", CallID: fmt.Sprint("c", n), Args: fmt.Sprintf(`{"page":%d}`, n)}}
	})
	_, err := start(t, m, agent.Tools(pages), agent.Instructions("Be quick."), compact.Auto(compact.Config{Strategies: []compact.Strategy{
		compact.Summarize(compact.Summary{InPlace: true}),
	}}))
	if err != nil {
		t.Fatal(err)
	}
	// The prompt begins like the one before, or else the cache would be of no use.
	k := len(summary.Messages) - 1
	if summary.SystemText() != before.SystemText() || len(summary.Tools) != len(before.Tools) || k < 5 || !slices.Equal(summary.Messages[:k], before.Messages[:k]) || summary.ToolChoice.Mode != llm.ChooseNone {
		t.Errorf("system %q, %d messages", summary.SystemText(), len(summary.Messages))
	}
}

type native struct {
	*agenttest.Model
	got *llm.Prompt
}

func (n *native) Compact(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
	n.got = p
	return &llm.Response{Provider: "test", Usage: llm.Usage{InputTokens: 7}, Parts: []llm.ResponsePart{&llm.CompactionPart{Encrypted: "xyz", Origin: llm.Origin{Provider: "test"}}}}, nil
}

func TestNative(t *testing.T) {
	var seen []string
	m := &native{Model: worker(t, 12_000, 12, &seen)}
	r, err := start(t, m, agent.Tools(pages), compact.Auto(compact.Config{Strategies: []compact.Strategy{compact.Native()}}))
	if err != nil {
		t.Fatal(err)
	}
	if last := seen[len(seen)-1]; !strings.HasPrefix(last, "compaction xyz\n") || m.got == nil || len(m.got.Tools) != 1 {
		t.Errorf("got %.200s", last)
	}
	// Another provider reads the original messages.
	_, turns := (&llm.Prompt{Messages: r.Messages()}).Turns(llm.TurnOptions{Provider: "other"})
	if len(turns) < 25 {
		t.Errorf("got %d turns", len(turns))
	}
}

func TestJudgeAndOutdated(t *testing.T) {
	c := chat("Fix the bug.")
	add := func(id, args, result string) {
		c.Messages = append(c.Messages,
			&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "read", CallID: id, Args: args}}},
			&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "read", CallID: id, Text: result}}})
	}
	for i, args := range []string{`{"page":1}`, `{"page":2}`, `{ "page": 1 }`, `{"page":3}`} {
		add(fmt.Sprint("c", i), args, page(i))
	}
	short, err := compact.Shorten(t.Context(), agenttest.Auto(), c, "", compact.Outdated(compact.SameArgs("read")))
	if err != nil {
		t.Fatal(err)
	}
	if text := sees(t, &llm.Prompt{Messages: short.Messages}); strings.Contains(text, "Page 0") || !strings.Contains(text, "newer result") || !strings.Contains(text, "Page 2 begins") {
		t.Errorf("got %.300s", text)
	}

	m := agenttest.Script(agenttest.Call("final_result", `{"results":[{"id":"c0","keep":false,"note":"It is about dogs."},{"id":"c1","keep":true,"note":""},{"id":"c3","keep":false,"note":"wrong"}]}`))
	short, err = compact.Shorten(t.Context(), m, c, "dogs", compact.Judge(compact.Relevance{Keep: 2}))
	if err != nil {
		t.Fatal(err)
	}
	text := sees(t, &llm.Prompt{Messages: short.Messages})
	if strings.Contains(text, "Page 0") || !strings.Contains(text, "It is about dogs.") || !strings.Contains(text, "Page 1") || !strings.Contains(text, "Page 3") {
		t.Errorf("got %.300s", text)
	}
	if ask := sees(t, m.Prompts()[0]); !strings.Contains(ask, "with these ids: c0, c1\n") || !strings.Contains(ask, "What matters most now: dogs") {
		t.Errorf("got %s", ask)
	}
	// A note of the judge is worth more than what ClearResults leaves.
	short, err = compact.Shorten(t.Context(), m, short, "", compact.ClearResults(compact.Results{Keep: 1, Args: true, Text: func(r *llm.ToolResultPart) string { return "gone: " + r.CallID }}))
	if err != nil {
		t.Fatal(err)
	}
	if text := sees(t, &llm.Prompt{Messages: short.Messages}); !strings.Contains(text, "It is about dogs.") || !strings.Contains(text, "gone: c1") || !strings.Contains(text, "Page 3") {
		t.Errorf("got %.300s", text)
	}
}

func TestArgsAreCleared(t *testing.T) {
	c := chat("Write it.")
	for i := range 3 {
		id := fmt.Sprint("c", i)
		c.Messages = append(c.Messages,
			&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "write", CallID: id, Args: fmt.Sprintf(`{"text":%q}`, page(i))}}},
			&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "write", CallID: id, Text: "ok"}}})
	}
	short, err := compact.Shorten(t.Context(), agenttest.Auto(), c, "", compact.ClearResults(compact.Results{Keep: 1, Args: true}))
	if err != nil {
		t.Fatal(err)
	}
	text := sees(t, &llm.Prompt{Messages: short.Messages})
	if strings.Count(text, "removed to save space") != 2 || strings.Contains(text, "Page 1") || !strings.Contains(text, "Page 2") || strings.Count(text, ": ok\n") != 3 {
		t.Errorf("got %s", text)
	}
}

func TestModelAsks(t *testing.T) {
	n := 0
	var texts []string
	m := limited(t, 50_000, func(p *llm.Prompt, text string) []llm.ResponsePart {
		if strings.Contains(p.SystemText(), "write the notes") {
			return []llm.ResponsePart{&llm.TextPart{Text: "Notes about " + text[strings.LastIndex(text, "weight to: ")+11:]}}
		}
		texts = append(texts, text)
		n++
		switch n {
		case 1, 3, 4, 5:
			return []llm.ResponsePart{&llm.ToolCallPart{Tool: "compact_conversation", CallID: fmt.Sprint("a", n), Args: `{"focus":"page two"}`}}
		case 2:
			return []llm.ResponsePart{&llm.ToolCallPart{Tool: "read", CallID: "c1", Args: `{"page":1}`}, &llm.ToolCallPart{Tool: "read", CallID: "c2", Args: `{"page":2}`}}
		}
		return []llm.ResponsePart{&llm.TextPart{Text: "Finished."}}
	})
	var ev events
	_, err := start(t, m, agent.Tools(pages), ev.option(), compact.Tool(compact.ToolConfig{Least: 500, PerRun: 1}),
		compact.Auto(compact.Config{Strategies: []compact.Strategy{compact.Summarize(compact.Summary{Keep: 100})}}))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(texts[1], "still short") || strings.Contains(texts[3], "Page 1") || !strings.Contains(texts[3], "Notes about page two") || !strings.Contains(texts[4], "still short") {
		t.Errorf("got %.900q", texts)
	}
	if len(ev.done) != 1 || ev.done[0].Reason != compact.Asked {
		t.Errorf("got %+v", ev.done)
	}
	if _, err := start(t, agenttest.Script(agenttest.Call("compact_conversation", `{}`)), compact.Tool(compact.ToolConfig{})); err == nil || !strings.Contains(err.Error(), "compact.Auto") {
		t.Error(err)
	}
}

func TestShortenResults(t *testing.T) {
	m := agenttest.Script(
		agenttest.Parts(&llm.ToolCallPart{Tool: "read", CallID: "c1", Args: `{"page":1}`}, &llm.ToolCallPart{Tool: "read", CallID: "c2", Args: `{"page":2}`}),
		agenttest.Parts(
			&llm.ToolCallPart{Tool: "shorten_result", CallID: "s1", Args: `{"number":2,"summary":"Foxes."}`},
			&llm.ToolCallPart{Tool: "shorten_result", CallID: "s2", Args: `{"number":3,"summary":"Foxes."}`},
			&llm.ToolCallPart{Tool: "shorten_result", CallID: "s3", Args: fmt.Sprintf(`{"number":1,"summary":%q}`, strings.Repeat("x", 9000))}),
		agenttest.Text("Finished."),
	)
	r, err := start(t, m, agent.Tools(pages), compact.ShortenResults())
	if err != nil {
		t.Fatal(err)
	}
	text := sees(t, m.Prompts()[2])
	if !strings.Contains(text, "Page 1 begins") || strings.Contains(text, "Page 2") || !strings.Contains(text, "your summary.]\nFoxes.") || !strings.Contains(text, "only 2 results") || !strings.Contains(text, "longer than the result") {
		t.Errorf("got %s", text)
	}
	if res := r.Messages()[2].(*llm.Request).Parts[1].(*llm.ToolResultPart); res.Text != page(2) {
		t.Error("the original is gone")
	}
}

func TestClampResponses(t *testing.T) {
	m := agenttest.Script(
		agenttest.Parts(&llm.TextPart{Text: "Begin " + strings.Repeat("\n- and so on", 20_000) + " end"},
			&llm.ToolCallPart{Tool: "read", CallID: "c1", Args: `{"page":1,"note":"` + strings.Repeat("blah ", 30_000) + `"}`}),
		agenttest.Text("Finished."),
	)
	r, err := start(t, m, agent.Tools(pages), compact.ClampResponses(compact.Clamp{Max: 1000, Keep: 300}))
	if err != nil {
		t.Fatal(err)
	}
	if text := sees(t, m.Prompts()[1]); len(text) > 6000 || !strings.Contains(text, "model: Begin") || !strings.Contains(text, " end\ncall c1: {\"shortened\":") {
		t.Errorf("got %d characters: %.900s", len(text), text)
	}
	if len(r.Messages()[1].(*llm.Response).ToolCalls()[0].Args) < 100_000 {
		t.Error("the original arguments are gone")
	}
}

func TestGauge(t *testing.T) {
	var seen []string
	var ev events
	m := worker(t, 12_000, 10, &seen)
	if _, err := start(t, m, agent.Tools(pages), compact.Gauge(compact.Warning{At: 0.5}), ev.option()); err != nil {
		t.Fatal(err)
	}
	if len(ev.sizes) != 11 || !ev.sizes[0].Known || ev.sizes[0].Window != 12_000 || ev.sizes[10].Share() < 0.7 {
		t.Errorf("got %d sizes, last %+v", len(ev.sizes), ev.sizes[len(ev.sizes)-1])
	}
	if strings.Contains(seen[2], "is used up") || !strings.Contains(seen[7], "Work towards the end") || !strings.Contains(seen[10], "Finish now") || strings.Count(seen[10], "is used up") != 1 {
		t.Error("wrong warnings")
	}
	unknown := agenttest.Script(agenttest.Text("Hi."))
	unknown.ModelInfo.Profile.ContextWindow = 0
	if _, err := start(t, unknown, compact.Gauge(compact.Warning{}), ev.option()); err != nil || ev.sizes[11].Known || ev.sizes[11].Window != 200_000 {
		t.Error(err)
	}
}

func TestLimitResults(t *testing.T) {
	var log strings.Builder
	for i := range 3000 {
		fmt.Fprintf(&log, "step %d done\n", i+1)
	}
	logs := tool.New("logs", "", func(context.Context, struct{}) (string, error) { return log.String(), nil })
	list := tool.New("list", "", func(context.Context, struct{}) (any, error) {
		var out []map[string]any
		for i := range 2000 {
			out = append(out, map[string]any{"id": i, "name": strings.Repeat("é", 1500*(i%1000/999))})
		}
		return out, nil
	})
	m := agenttest.Script(
		agenttest.Parts(agenttest.ToolCall("logs", `{}`), agenttest.ToolCall("list", `{}`), agenttest.ToolCall("read", `{"page":1}`)),
		agenttest.Parts(
			&llm.ToolCallPart{Tool: "read_result", CallID: "r1", Args: `{"id":"call_logs","line":1500,"lines":2}`},
			&llm.ToolCallPart{Tool: "read_result", CallID: "r2", Args: `{"id":"call_logs","find":"STEP 77 "}`},
			&llm.ToolCallPart{Tool: "read_result", CallID: "r3", Args: `{"id":"call_list","find":"\"id\": 1234,"}`},
			&llm.ToolCallPart{Tool: "read_result", CallID: "r4", Args: `{"id":"call_logs","find":"failed"}`},
			&llm.ToolCallPart{Tool: "read_result", CallID: "r5", Args: `{"id":"call_logs","line":9999}`},
			&llm.ToolCallPart{Tool: "read_result", CallID: "r6", Args: `{"id":"nope"}`},
			&llm.ToolCallPart{Tool: "read_result", CallID: "r7", Args: `{"id":"call_logs","lines":3000}`},
		),
		agenttest.Text("Finished."),
	)
	r, err := start(t, m, agent.Tools(logs, list, pages), compact.LimitResults())
	if err != nil {
		t.Fatal(err)
	}
	if n := len(m.Prompts()[0].Tools); n != 3 {
		t.Errorf("%d tools before anything was cut", n)
	}
	text := sees(t, m.Prompts()[1])
	for _, want := range []string{
		fmt.Sprintf("[This result is long: %d characters in 3000 lines.", log.Len()), `read_result(id="call_logs")`, "1: step 1 done\n", "3000: step 3000 done\n", "lines …]\n",
		page(1), `2:  {`, // JSON is laid out
	} {
		if !strings.Contains(text, want) {
			t.Errorf("%q is missing in %.900s", want, text)
		}
	}
	if len(text) > 12_000 {
		t.Errorf("the prompt has %d characters", len(text))
	}
	got := map[string]string{}
	for _, p := range r.Messages()[4].(*llm.Request).Parts {
		if res, ok := p.(*llm.ToolResultPart); ok {
			got[res.CallID] = res.Text
			if res.Stub != "" {
				t.Error("what was asked for must not be cut again")
			}
		}
	}
	for id, want := range map[string]string{
		"r1": "1500: step 1500 done\n1501: step 1501 done\n[1499 more lines]\n",
		"r2": "75: step 75 done\n76: step 76 done\n77: step 77 done\n78: step 78 done\n79: step 79 done\n",
		"r4": `No line from line 1 on contains "failed".`,
		"r5": "only 3000 lines",
		"r6": `no result with the ID \"nope\"`,
		"r7": "[Continue at line ",
	} {
		if !strings.Contains(got[id], want) && !strings.Contains(got[id], strings.ReplaceAll(want, `\"`, `"`)) {
			t.Errorf("%s: got %.300s", id, got[id])
		}
	}
	if !strings.Contains(got["r3"], `"id": 1234`) || strings.Contains(got["r3"], "1236") {
		t.Errorf("got %s", got["r3"])
	}

	// A later run can still read it.
	m = agenttest.Script(agenttest.Parts(&llm.ToolCallPart{Tool: "read_result", CallID: "x", Args: `{"id":"call_logs","line":3,"lines":1}`}), agenttest.Text("Finished."))
	if r, err = start(t, m, compact.LimitResults(), agent.Continue(r.Conversation)); err != nil || !strings.Contains(sees(t, m.Prompts()[1]), "3: step 3 done\n") {
		t.Error(err)
	}
}

func TestLimitRules(t *testing.T) {
	calls := agenttest.Parts(&llm.ToolCallPart{Tool: "read", CallID: "c1", Args: `{"page":1}`}, &llm.ToolCallPart{Tool: "raw", CallID: "c2", Args: `{}`})
	raw := tool.New("raw", "", func(context.Context, struct{}) (string, error) { return strings.Repeat("x", 5000), nil })
	run := func(small llm.Model, rules ...compact.Rule) (string, events) {
		t.Helper()
		var ev events
		m := agenttest.Script(calls, agenttest.Text("Finished."))
		if _, err := start(t, m, agent.Tools(pages, raw), compact.LimitResults(rules...), ev.option()); err != nil {
			t.Fatal(err)
		}
		return sees(t, m.Prompts()[1]), ev
	}
	small := agenttest.Script(agenttest.Text("It is about foxes."))
	text, _ := run(small, compact.Rule{Tools: []string{"raw"}}, compact.Rule{Over: 1000, Cut: compact.Digest(small)})
	if !strings.Contains(text, "summary of a result with ") || !strings.Contains(text, "It is about foxes.") || !strings.Contains(text, strings.Repeat("x", 5000)) {
		t.Errorf("got %s", text)
	}
	if ask := sees(t, small.Prompts()[0]); !strings.Contains(ask, `{"page":1}`) || !strings.Contains(ask, page(1)) {
		t.Errorf("got %s", ask)
	}
	// The model is out of answers now, so the next rule applies.
	text, ev := run(small, compact.Rule{Over: 1000, Cut: compact.Digest(small)}, compact.Rule{Over: 1000, Cut: compact.Tail(100)})
	if !strings.Contains(text, "its end") || strings.Contains(text, "Page 1 begins") || !strings.Contains(text, "Page 1 ends") || len(ev.other) != 2 {
		t.Errorf("got %s", text)
	}
	if text, _ = run(small, compact.Rule{Over: 1000, Cut: compact.Head(100)}); !strings.Contains(text, "Page 1 begins") || strings.Contains(text, "Page 1 ends") {
		t.Errorf("got %s", text)
	}
}

func TestClearedResultsCanBeRead(t *testing.T) {
	var seen []string
	m := worker(t, 12_000, 20, &seen)
	if _, err := start(t, m, agent.Tools(pages), compact.LimitResults(), compact.Auto(compact.Config{})); err != nil {
		t.Fatal(err)
	}
	if last := seen[len(seen)-1]; !strings.Contains(last, `If you need it, read it with read_result(id="c1")`) {
		t.Errorf("got %.500s", last)
	}
}

func TestStaysInformed(t *testing.T) {
	var seen []string
	m := worker(t, 12_000, 20, &seen)
	guide := agent.OnDemand("birds", "Everything about birds.", agent.Instructions("Birds can fly."))
	first := true
	loaded := agent.Use(agent.Hooks{Compose: func(ctx context.Context, r *llm.Request) error {
		if first {
			agent.RunFrom(ctx).Load("birds")
		}
		first = false
		return nil
	}})
	var states, guides []int
	watch := agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
		_, turns := p.Turns(llm.TurnOptions{Provider: "test"})
		n := 0
		for _, turn := range turns {
			for _, part := range turn.Parts {
				if u, ok := part.(*llm.UserPart); ok {
					n += strings.Count(u.Text(), "It is Monday.")
				}
			}
		}
		states, guides = append(states, n), append(guides, strings.Count(p.SystemText(), "Birds can fly."))
		return next(ctx, p)
	}})
	_, err := start(t, m, agent.Tools(pages), guide, loaded, watch, compact.Auto(compact.Config{Strategies: []compact.Strategy{compact.Drop(compact.Window{})}}),
		agent.State("day", func(context.Context) (string, error) { return "It is Monday.", nil }))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(seen[len(seen)-1], "were left out") {
		t.Fatal("nothing was dropped")
	}
	if len(states) != 21 || slices.Min(states) != 1 || slices.Max(states) != 1 || slices.Min(guides) != 1 || slices.Max(guides) != 1 {
		t.Errorf("states %v, guides %v", states, guides)
	}
}

func TestInWorkflow(t *testing.T) {
	var seen []string
	crash := true
	m := worker(t, 12_000, 20, &seen)
	a := agent.Must(agent.New[string](m, agent.Tools(pages), durable.Agent(), compact.Auto(compact.Config{Strategies: []compact.Strategy{compact.Summarize(compact.Summary{})}})))
	e := &durable.Engine{Store: &store.Memory{}}
	flow := e.Workflow("read", func(ctx context.Context, _ string) (string, error) {
		r, err := a.Run(ctx, "Read everything.")
		if err != nil {
			return "", err
		}
		if crash {
			crash = false
			return "", errors.New("crash")
		}
		return fmt.Sprint(r.Output, r.Usage.Requests, len(r.Messages())), nil
	})
	if _, err := flow.Run(t.Context(), "1", ""); err == nil {
		t.Fatal("expected a crash")
	}
	requests := len(seen)
	if err := e.Restart(t.Context(), "1"); err != nil {
		t.Fatal(err)
	}
	out, err := flow.Run(t.Context(), "1", "")
	if err != nil || len(seen) != requests || out != "Finished.23 43" {
		t.Errorf("%v, %q after %d requests, %d before", err, out, len(seen), requests)
	}
}
