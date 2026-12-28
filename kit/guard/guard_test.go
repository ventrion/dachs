package guard_test

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/kit/guard"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func run(t *testing.T, m llm.Model, opts ...agent.Option) (*agent.Result[string], error) {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a.Run(t.Context(), "Go.")
}

// bad refuses texts with the word "bad", changes "old" to "new", asks for
// another text if there is "again", and fails for "broken".
func bad(_ context.Context, text string) (string, error) {
	switch {
	case strings.Contains(text, "bad"):
		return "", guard.Refuse("That is not nice.")
	case strings.Contains(text, "again"):
		return "", llm.Retryf("Say it differently.")
	case strings.Contains(text, "broken"):
		return "", errors.New("out of order")
	case strings.Contains(text, "ask"):
		return "", tool.AskApproval(map[string]any{"reason": "It says ask."})
	}
	return strings.ReplaceAll(text, "old", "new"), nil
}

var ids = regexp.MustCompile(`"[0-9a-f-]{36}"`)

// everything returns all there is in a value, to look for what must not be
// there. IDs are left out, since "bad" is also a number.
func everything(v any) string { return ids.ReplaceAllString(string(jsonx.MustMarshal(v)), `""`) }

// log collects events.
type log struct {
	mu     sync.Mutex
	events []agent.Event
}

func (l *log) option() agent.Option {
	return agent.OnEvent(func(_ context.Context, ev agent.Event) {
		l.mu.Lock()
		defer l.mu.Unlock()
		l.events = append(l.events, ev)
	})
}

func (l *log) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	var b strings.Builder
	for _, ev := range l.events {
		if _, ok := ev.(*agent.RequestStarted); !ok { // it has the prompt with all that was said
			fmt.Fprintf(&b, "%s %s\n", ev.EventKind(), everything(ev))
		}
	}
	return b.String()
}

// acted returns what checks have done.
func (l *log) acted() string {
	var out []string
	for _, ev := range l.events {
		if a, ok := ev.(*guard.Acted); ok {
			out = append(out, strings.TrimSpace(fmt.Sprintf("%s %s %s", a.Place, a.Action, a.CallID)))
		}
	}
	return strings.Join(out, ", ")
}

func echo(name string, fn func(string) (any, error), opts ...tool.Option) agent.Option {
	return agent.Tools(tool.New(name, "", func(_ context.Context, in struct {
		Text string            `json:"text"`
		More map[string]string `json:"more,omitempty"`
	}) (any, error) {
		return fn(in.Text)
	}, opts...))
}

func TestInput(t *testing.T) {
	for _, option := range []func(...guard.Check) agent.Option{guard.Input, guard.InputParallel} {
		for prompt, want := range map[string]string{"hello": "hello", "my old car": "my new car"} {
			m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "You said: " + userText(p.Messages)}}}, nil
			})
			a := agent.Must(agent.New[string](m, option(bad)))
			s := a.Stream(t.Context(), prompt)
			seen := strings.Join(collect(s.Text()), "")
			r, err := s.Result()
			if err != nil || r.Output != "You said: "+want || seen != r.Output || userText(r.Conversation.Messages) != want {
				t.Errorf("%q %q %v", r.Output, seen, err)
			}
			if strings.Contains(everything(r.Conversation), "old") {
				t.Error("the text was not replaced")
			}
		}

		l := &log{}
		a := agent.Must(agent.New[string](agenttest.Script(agenttest.Text("answer")), l.option(), option(bad)))
		_, err := a.Run(t.Context(), "bad words")
		refusal, ok := errors.AsType[*guard.Refusal](err)
		if !ok || refusal.Place != guard.AtInput || refusal.Reason != "That is not nice." || l.acted() != "input refuse" {
			t.Fatal(err, l.acted())
		}
		failed, _ := errors.AsType[*agent.RunError](err)
		if got := everything(failed.Conversation); strings.Contains(got, "bad") || !strings.Contains(got, "withheld") || strings.Contains(got, "answer") {
			t.Error(got)
		}
		if strings.Contains(l.String(), "answer") {
			t.Error("the answer was seen:", l)
		}

		_, err = run(t, agenttest.Script(agenttest.Text("answer")), option(bad), agent.Attach(llm.Text("this is broken")))
		if err == nil || !strings.Contains(err.Error(), "out of order") {
			t.Error(err)
		}
	}
}

func collect[T any](seq func(func(T) bool)) []T {
	var all []T
	for v := range seq {
		all = append(all, v)
	}
	return all
}

func userText(h llm.History) string {
	var out []string
	for _, m := range h {
		if m, ok := m.(*llm.Request); ok {
			for _, p := range m.Parts {
				if p, ok := p.(*llm.UserPart); ok {
					out = append(out, p.Text())
				}
			}
		}
	}
	return strings.Join(out, " | ")
}

func TestInputLater(t *testing.T) {
	for _, option := range []func(...guard.Check) agent.Option{guard.Input, guard.InputParallel} {
		checked := map[string]int{}
		var mu sync.Mutex
		count := func(_ context.Context, text string) (string, error) {
			mu.Lock()
			defer mu.Unlock()
			checked[text]++
			return text, nil
		}
		say := agent.Tools(tool.New("say", "", func(ctx context.Context, in struct{ Text string }) (string, error) {
			_, err := agent.RunFrom(ctx).Steer(llm.Text(in.Text))
			return "result of the tool", err
		}))
		m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			switch said := userText(p.Messages); { // a request can be made twice
			case strings.HasSuffix(said, "Go."):
				return agenttest.Call("say", `{"Text":"old stuff"}`)(ctx, p)
			case strings.HasSuffix(said, "stuff"):
				return agenttest.Call("say", `{"Text":"bad stuff"}`)(ctx, p)
			}
			return agenttest.Text("done")(ctx, p)
		})
		_, err := run(t, m, option(count, bad), say, agent.History(llm.History{
			&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("bad past")}}}},
			&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "?"}}},
		}))
		if _, ok := errors.AsType[*guard.Refusal](err); !ok {
			t.Fatal(err)
		}
		for text, want := range map[string]int{"Go.": 1, "old stuff": 1, "bad stuff": 1, "bad past": 0} {
			if checked[text] != want {
				t.Errorf("%q was checked %d times", text, checked[text])
			}
		}
		failed, _ := errors.AsType[*agent.RunError](err)
		h := failed.Conversation.Messages
		if got := userText(h); got != "bad past | Go. | new stuff | [This message was withheld, because it was not accepted.]" {
			t.Error(got)
		}
		// Results of tools that came with the message are not lost.
		if got := results(h); len(got) != 2 || got[1] != "ok: result of the tool" {
			t.Errorf("%q", got)
		}
		// The conversation can go on.
		m2 := agenttest.Script(agenttest.Text("fine"))
		if _, err := run(t, m2, option(bad), agent.Continue(failed.Conversation)); err != nil {
			t.Error(err)
		}
		if got := m2.Prompts()[0].Messages; strings.Contains(everything(got), "interrupted") || !strings.HasSuffix(userText(got), "not accepted.] | Go.") {
			t.Error(everything(got))
		}
	}
}

func TestInputWithFiles(t *testing.T) {
	image := llm.Data([]byte{0, 1, 2}, "image/png")
	content := []llm.Content{llm.Text("a@b."), llm.Text("com or jane@example.com"), image, llm.Data([]byte("call old@x.org"), "text/plain"), llm.Text("end")}
	m := agenttest.Script(agenttest.Text("ok"))
	r, err := run(t, m, guard.Input(guard.Redact(guard.Emails)), agent.Attach(content...))
	if err != nil {
		t.Fatal(err)
	}
	var user *llm.UserPart
	for _, p := range r.Conversation.Messages[0].(*llm.Request).Parts {
		if p, ok := p.(*llm.UserPart); ok {
			user = p
		}
	}
	last := user.Content[len(user.Content)-3:]
	if got := user.Text(); !strings.Contains(got, "a@b.\ncom or [redacted:email]") || !strings.HasSuffix(got, "end") {
		t.Errorf("%q", got)
	}
	if last[0] != llm.Content(image) || string(last[1].(*llm.File).Data) != "call [redacted:email]" || string(content[3].(*llm.File).Data) != "call old@x.org" {
		t.Error(everything(last))
	}
	_, err = run(t, agenttest.Script(agenttest.Text("ok")), guard.Input(bad), agent.Attach(llm.Data([]byte("bad file"), "")))
	if _, ok := errors.AsType[*guard.Refusal](err); !ok {
		t.Error(err)
	}
}

// TestInputParallel has the check finish at different times.
func TestInputParallel(t *testing.T) {
	for _, verdict := range []string{"fine", "bad", "old"} {
		for _, late := range []bool{false, true} {
			ran, cancelled, prompts := 0, false, 0
			asked, checked := make(chan struct{}), make(chan struct{})
			m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
				prompts++
				if prompts == 1 {
					close(asked)
					if !late {
						<-checked
						if verdict != "fine" { // it is of no use any more
							<-ctx.Done()
							cancelled = true
							return nil, ctx.Err()
						}
					}
				}
				if len(p.Messages) > 1 {
					return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "done"}}}, nil
				}
				return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "first"}, agenttest.ToolCall("act", `{"text":"x"}`)}}, nil
			})
			m.Chunk = 1
			l := &log{}
			release := make(chan struct{})
			check := func(ctx context.Context, text string) (string, error) {
				<-asked
				if late {
					<-release
				} else {
					defer close(checked)
				}
				return bad(ctx, text)
			}
			a := agent.Must(agent.New[string](m, l.option(), guard.InputParallel(check), echo("act", func(string) (any, error) { ran++; return "ok", nil })))
			if late {
				go func() { <-asked; close(release) }()
			}
			r, err := a.Run(t.Context(), verdict+" text")
			name := fmt.Sprint(verdict, " late=", late)
			switch verdict {
			case "bad":
				failed, _ := errors.AsType[*agent.RunError](err)
				if _, ok := errors.AsType[*guard.Refusal](err); !ok || ran != 0 || strings.Contains(l.String(), "first") || strings.Contains(everything(failed.Conversation), "first") {
					t.Error(name, err, ran, l)
				}
			default:
				if err != nil || r.Output != "done" || ran != 1 {
					t.Error(name, err, ran)
				}
				if want := map[string]int{"fine": 2, "old": 3}[verdict]; prompts != want {
					t.Error(name, prompts, "requests")
				}
			}
			if !late && verdict != "fine" && !cancelled {
				t.Error(name, "the request was not cancelled")
			}
		}
	}
}

func TestText(t *testing.T) {
	for text, want := range map[string]string{"all fine": "all fine", "the old one": "the new one", "bad thing": "", "broken": ""} {
		for _, streamed := range []bool{false, true} {
			l := &log{}
			opts := []agent.Option{guard.Text(bad)}
			if streamed {
				opts = append([]agent.Option{l.option()}, opts...)
			}
			a := agent.Must(agent.New[string](agenttest.Script(agenttest.Parts(&llm.ThinkingPart{Text: "hm, " + text}, &llm.TextPart{Text: text})), opts...))
			r, err := a.Run(t.Context(), "Go.")
			if want == "" {
				failed, _ := errors.AsType[*agent.RunError](err)
				if failed == nil || strings.Contains(everything(failed.Conversation), text) || strings.Contains(l.String(), text[2:5]) {
					t.Fatalf("%q: %v\n%v", text, err, l)
				}
				continue
			}
			if err != nil || r.Output != want || !strings.Contains(everything(r.Conversation), "hm, "+want) {
				t.Fatalf("%q: %v", text, err)
			}
			if want != text && strings.Contains(everything(r.Conversation)+l.String(), "old") {
				t.Errorf("%q was not replaced: %v", text, l)
			}
			if streamed && !strings.Contains(l.String(), want) {
				t.Errorf("nobody has seen %q", want)
			}
		}
	}
	refused, _ := errors.AsType[*guard.Refusal](func() error { _, err := run(t, agenttest.Script(agenttest.Text("bad")), guard.Text(bad)); return err }())
	if refused == nil || refused.Error() != "text refused: That is not nice." {
		t.Error(refused)
	}
}

func TestTextIsWrittenAgain(t *testing.T) {
	l := &log{}
	m := agenttest.Script(agenttest.Text("say it again"), agenttest.Text("and again"), agenttest.Text("something else"))
	r, err := run(t, m, guard.Text(bad), l.option())
	if err != nil || r.Output != "something else" || strings.Contains(l.String()+everything(r.Conversation), "again") {
		t.Fatal(err, l)
	}
	if last := m.Prompts()[1].Messages; !strings.Contains(everything(last[len(last)-1]), "Say it differently.") {
		t.Error(everything(last))
	}
	if l.acted() != "text retry, text retry" || len(r.Conversation.Messages) != 2 {
		t.Error(l.acted(), everything(r.Conversation))
	}
	_, err = run(t, agenttest.Script(agenttest.Text("again 1"), agenttest.Text("again 2"), agenttest.Text("again 3"), agenttest.Text("4")), guard.Text(bad), l.option())
	if _, ok := errors.AsType[*agent.RetriesError](err); !ok || strings.Contains(l.String(), "again") {
		t.Error(err)
	}
}

func TestTextOfStructuredOutput(t *testing.T) {
	type report struct {
		Title string   `json:"title"`
		Old   []string `json:"old"`
	}
	for _, mode := range []llm.OutputMode{llm.OutputTool, llm.OutputNative} {
		answer := func(args string) agenttest.Step {
			if mode == llm.OutputTool {
				return agenttest.Call(agent.DefaultOutputName, args)
			}
			return agenttest.Text(args)
		}
		l := &log{}
		a := agent.Must(agent.New[report](agenttest.Script(answer(`{"title":"the old\nway","old":["x","old"]}`)), guard.Text(bad), agent.OutputMode(mode), l.option()))
		r, err := a.Run(t.Context(), "Go.")
		if err != nil || r.Output.Title != "the new\nway" || r.Output.Old[1] != "new" || strings.Contains(l.String(), "the old") || strings.Contains(everything(r.Conversation), "the old") {
			t.Error(mode, err, l)
		}
		a = agent.Must(agent.New[report](agenttest.Script(answer(`{"title":"bad","old":[]}`)), guard.Text(bad), agent.OutputMode(mode), l.option()))
		_, err = a.Run(t.Context(), "Go.")
		if _, ok := errors.AsType[*guard.Refusal](err); !ok || strings.Contains(l.String(), "bad") {
			t.Error(mode, err)
		}
	}
}

// TestTextOfRejectedResponses has every text checked once, also if the agent
// speaks of a response again because it does not accept it.
func TestTextOfRejectedResponses(t *testing.T) {
	l, n := &log{}, 0
	mark := func(_ context.Context, text string) (string, error) {
		n++
		return fmt.Sprintf("%s (%d)", text, n), nil
	}
	short := guard.Output(func(_ context.Context, text string) (string, error) {
		if strings.Contains(text, "long") {
			return "", llm.Retryf("Shorter.")
		}
		return text, nil
	})
	m := agenttest.Script(agenttest.Parts(&llm.SpeechPart{Transcript: "spoken"}, &llm.CompactionPart{Summary: "so far"}, &llm.TextPart{Text: "long"}), agenttest.Text("ok"))
	r, err := run(t, m, guard.Text(mark), short, l.option())
	if err != nil || r.Output != "ok (4)" || n != 4 {
		t.Fatal(err, n)
	}
	rejected := 0
	for _, ev := range l.events {
		if ev, ok := ev.(*agent.ResponseRejected); ok {
			rejected++
			if got := everything(ev.Response.Parts); !strings.Contains(got, "spoken (1)") || !strings.Contains(got, "so far (2)") || !strings.Contains(got, `"long (3)"`) {
				t.Error(got)
			}
		}
	}
	if rejected != 1 {
		t.Error(rejected, "responses were rejected")
	}
}

// TestTextOfUnfinishedResponses looks at responses that the agent keeps without
// asking hooks about them.
func TestTextOfUnfinishedResponses(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	l := &log{}
	stop := agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if ev, ok := ev.(*llm.PartEnd); ok && ev.Index == 1 {
			cancel()
		}
	})
	a := agent.Must(agent.New[string](agenttest.Script(agenttest.Parts(&llm.TextPart{Text: "the old start"}, &llm.TextPart{Text: "middle"}, &llm.TextPart{Text: "a bad end that goes on and on"})), guard.Text(bad), l.option(), stop))
	_, err := a.Run(ctx, "Go.")
	failed, ok := errors.AsType[*agent.RunError](err)
	if !ok {
		t.Fatal(err)
	}
	if got := everything(failed.Conversation); strings.Contains(got, "old") || strings.Contains(got, "bad") || !strings.Contains(got, "the new start") {
		t.Error(got)
	}

	limited := agenttest.Script(agenttest.Respond(&llm.Response{Usage: llm.Usage{OutputTokens: 1000}, Parts: []llm.ResponsePart{&llm.TextPart{Text: "the old text"}, &llm.TextPart{Text: "bad"}}}))
	_, err = run(t, limited, guard.Text(bad), agent.Limit(agent.Limits{OutputTokens: 10}))
	failed, ok = errors.AsType[*agent.RunError](err)
	if !ok {
		t.Fatal(err)
	}
	if got := everything(failed.Conversation); strings.Contains(got, "old") || strings.Contains(got, "bad") || !strings.Contains(got, "the new text") {
		t.Error(got)
	}
}

func TestReply(t *testing.T) {
	l := &log{}
	sorry := guard.Reply(func(r *guard.Refusal) string { return "Sorry: " + r.Reason })
	a := agent.Must(agent.New[string](agenttest.Script(agenttest.Text("bad"), agenttest.Text("more")), sorry, guard.Text(bad), guard.Input(bad), l.option()))
	for _, prompt := range []string{"bad", "Go."} {
		r, err := a.Run(t.Context(), prompt)
		if err != nil || r.Output != "Sorry: That is not nice." {
			t.Fatal(prompt, err)
		}
		if h := r.Conversation.Messages; len(h) != 2 || h[1].(*llm.Response).Text() != r.Output || !strings.Contains(l.String(), "Sorry") {
			t.Error(everything(h))
		}
		if _, err := a.Run(t.Context(), "bad", agent.Continue(r.Conversation)); err != nil {
			t.Error(err)
		}
	}
	if _, err := run(t, agenttest.Script(agenttest.Text("broken")), sorry, guard.Text(bad)); err == nil {
		t.Error("another error was swallowed")
	}
}

func TestOutput(t *testing.T) {
	type order struct{ Count int }
	check := guard.Output(func(_ context.Context, o order) (order, error) {
		switch {
		case o.Count > 100:
			return o, guard.Refuse("That is too much.")
		case o.Count > 10:
			return o, llm.Retryf("At most 10.")
		}
		o.Count++
		return o, nil
	})
	a := agent.Must(agent.New[order](agenttest.Script(agenttest.Call(agent.DefaultOutputName, `{"Count":20}`), agenttest.Call(agent.DefaultOutputName, `{"Count":5}`)), check))
	if r, err := a.Run(t.Context(), "Go."); err != nil || r.Output.Count != 6 {
		t.Error(err)
	}
	l := &log{}
	a = agent.Must(agent.New[order](agenttest.Script(agenttest.Call(agent.DefaultOutputName, `{"Count":200}`)), check, l.option()))
	_, err := a.Run(t.Context(), "Go.")
	if refusal, ok := errors.AsType[*guard.Refusal](err); !ok || refusal.Place != guard.AtOutput || l.acted() != "output refuse" {
		t.Error(err)
	}
	if r, err := run(t, agenttest.Script(agenttest.Text("text")), check); err != nil || r.Output != "text" {
		t.Error(err)
	}
}

func results(h llm.History) []string {
	var out []string
	for _, m := range h {
		if m, ok := m.(*llm.Request); ok {
			for _, p := range m.Parts {
				if p, ok := p.(*llm.ToolResultPart); ok {
					out = append(out, fmt.Sprintf("%s: %s", cmp.Or(string(p.Outcome), "ok"), p.Text))
				}
			}
		}
	}
	return out
}

func TestArgs(t *testing.T) {
	var got []string
	tools := echo("say", func(s string) (any, error) { got = append(got, s); return "ok", nil }, tool.Exclusive())
	call := func(id, args string) *llm.ToolCallPart { return &llm.ToolCallPart{Tool: "say", CallID: id, Args: args} }
	m := func() *agenttest.Model {
		return agenttest.Script(agenttest.Parts(call("1", `{"text":"fine"}`), call("2", `{"text":"x","more":{"old":"an old one"}}`), call("3", `{"text":"bad"}`), call("4", `{"text":"again"}`)), agenttest.Text("done"))
	}
	l := &log{}
	r, err := run(t, m(), guard.Args(bad), tools, l.option())
	if err != nil || strings.Join(got, ",") != "fine,x" {
		t.Fatal(got, err)
	}
	all := results(r.Conversation.Messages)
	if all[2] != "denied: The call of say was not made, because its arguments were refused: That is not nice." || !strings.HasPrefix(all[3], "retry") && !strings.Contains(all[3], "Say it differently.") {
		t.Errorf("%q", all)
	}
	if l.acted() != "arguments change 2, arguments refuse 3, arguments retry 4" {
		t.Error(l.acted())
	}

	// A person decides, but only if nothing else is wrong, and only once.
	got = nil
	m2 := agenttest.Script(agenttest.Parts(call("1", `{"text":"ask me"}`), call("2", `{"text":"ask","more":{"a":"bad"}}`), call("3", `{"text":"fine"}`)), agenttest.Text("done"))
	a := agent.Must(agent.New[string](m2, guard.Args(bad), tools))
	_, err = a.Run(t.Context(), "Go.")
	paused, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(paused.Calls) != 1 || paused.Calls[0].Meta["reason"] != "It says ask." || strings.Join(got, ",") != "fine" {
		t.Fatal(got, err)
	}
	r, err = a.Run(t.Context(), "", agent.Resume(paused.Conversation, agent.Decisions{"1": agent.Approve()}))
	if err != nil || strings.Join(got, ",") != "fine,ask me" {
		t.Error(got, err, results(r.Conversation.Messages))
	}

	// Arguments that are no JSON are checked as they are.
	r, err = run(t, agenttest.Script(agenttest.Call("say", `{"text":"bad`), agenttest.Text("done")), guard.Args(bad), tools)
	if err != nil || !strings.Contains(results(r.Conversation.Messages)[0], "refused") {
		t.Error(err)
	}
}

func TestAllAndForTools(t *testing.T) {
	var order []string
	note := func(name string, err error) guard.Check {
		return func(_ context.Context, text string) (string, error) {
			order = append(order, name)
			return text + name, err
		}
	}
	out, err := guard.All(note("a", nil), note("b", nil))(t.Context(), "x")
	if out != "xab" || err != nil {
		t.Error(out, err)
	}
	order = nil
	_, err = guard.All(note("a", tool.AskApproval(nil)), note("b", guard.Refuse("no")), note("c", nil))(t.Context(), "x")
	if err == nil || err.Error() != "refused: no" || strings.Join(order, "") != "ab" {
		t.Error(order, err)
	}

	var got []string
	r, err := run(t, agenttest.Script(agenttest.Parts(agenttest.ToolCall("web_get", `{"text":"bad"}`), agenttest.ToolCall("note", `{"text":"bad"}`)), agenttest.Text("done")),
		guard.Args(guard.ForTools([]string{"web_*", "["}, bad)),
		echo("web_get", func(string) (any, error) { got = append(got, "web"); return "", nil }),
		echo("note", func(string) (any, error) { got = append(got, "note"); return "", nil }))
	if err != nil || strings.Join(got, ",") != "note" {
		t.Error(got, err, r)
	}
}

func TestOptionsNeedChecks(t *testing.T) {
	for name, o := range map[string]agent.Option{
		"Text": guard.Text(), "Input": guard.Input(nil), "InputParallel": guard.InputParallel(), "Args": guard.Args(), "Results": guard.Results(), "Files": guard.Files(nil),
	} {
		if _, err := agent.New[string](agenttest.Auto(), o); err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestResults(t *testing.T) {
	file := func(s string) *llm.File { return llm.Data([]byte(s), "text/plain") }
	for name, c := range map[string]struct {
		value any
		err   error
		want  string
	}{
		"fine":      {"fine", nil, "ok: fine"},
		"changed":   {"the old", nil, "ok: the new"},
		"refused":   {"bad", nil, "failed: say was called, but its result is withheld from you: That is not nice."},
		"structure": {struct{ A string }{"old"}, nil, `ok: {"A":"new"}`},
		"failure":   {nil, llm.Failf("no old thing"), "failed: no new thing"},
		"bad fail":  {nil, llm.Failf("bad thing"), "failed: say was called, but its result is withheld from you: That is not nice."},
		"retry":     {nil, llm.Retryf("old"), "retried: new\n\nFix the problem and try again."},
		"file":      {tool.Result{Value: "x", Files: []*llm.File{file("old")}}, nil, "ok: x"},
		"bad file":  {tool.Result{Value: "x", Files: []*llm.File{file("bad")}}, nil, "failed: say was called, but its result is withheld from you: That is not nice."},
	} {
		l := &log{}
		checked := 0
		count := func(_ context.Context, s string) (string, error) { checked++; return s, nil }
		r, err := run(t, agenttest.Script(agenttest.Call("say", `{"text":"x"}`), agenttest.Text("done")), guard.Results(count, bad), l.option(), echo("say", func(string) (any, error) { return c.value, c.err }))
		if err != nil {
			t.Fatal(name, err)
		}
		if got := results(r.Conversation.Messages); len(got) != 1 || got[0] != c.want {
			t.Errorf("%s: %q", name, got)
		}
		if all := everything(r.Conversation) + l.String(); strings.Contains(all, "bad") || strings.Contains(all, "old") || strings.Contains(all, "b2xk") {
			t.Errorf("%s: %s", name, all)
		}
		if strings.Contains(name, "file") != (checked == 2) {
			t.Errorf("%s was checked %d times", name, checked)
		}
	}
	for text, want := range map[string]string{"broken": "out of order", "ask": "ask in guard.Args"} {
		_, err := run(t, agenttest.Script(agenttest.Call("say", `{"text":"x"}`)), guard.Results(bad), echo("say", func(string) (any, error) { return text, nil }))
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Error(err)
		}
	}
}

func TestResultsFromOutside(t *testing.T) {
	outside := agent.Use(agent.Hooks{Compose: func(_ context.Context, r *llm.Request) error {
		r.Parts = append(r.Parts,
			&llm.ContextPart{Source: "mail", Text: "bad mail"}, &llm.ContextPart{Source: "mail", Text: "old mail"},
			&llm.ContextPart{Source: "app", Text: "bad or old, the app may say it", Authority: llm.OperatorAuthority})
		return nil
	}})
	a := agent.Must(agent.New[string](agenttest.Script(
		agenttest.Parts(&llm.ToolCallPart{Tool: "browse", CallID: "1", Args: `{}`}, &llm.ToolCallPart{Tool: "browse", CallID: "2", Args: `{}`}, &llm.ToolCallPart{Tool: "browse", CallID: "3", Args: `{}`}),
		agenttest.Text("done")), guard.Results(bad), agent.Tools(tool.External[struct{}]("browse", ""))))
	_, err := a.Run(t.Context(), "Go.")
	paused, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatal(err)
	}
	if _, err := a.Run(t.Context(), "", agent.Resume(paused.Conversation, agent.Decisions{"1": agent.Answer("broken"), "2": agent.Answer(""), "3": agent.Answer("")})); err == nil || !strings.Contains(err.Error(), "out of order") {
		t.Error(err)
	}
	r, err := a.Run(t.Context(), "", agent.Resume(paused.Conversation, agent.Decisions{"1": agent.Answer("an old page"), "2": agent.Answer("a bad page"), "3": agent.Answer("again")}), outside)
	if err != nil {
		t.Fatal(err)
	}
	got := results(r.Conversation.Messages)
	if got[0] != "ok: an new page" || !strings.HasPrefix(got[1], "failed: browse was called, but") || !strings.HasPrefix(got[2], "retried: Say it") {
		t.Errorf("%q", got)
	}
	all := everything(r.Conversation)
	if !strings.Contains(all, "[This was withheld from you: That is not nice.]") || !strings.Contains(all, "new mail") || !strings.Contains(all, "bad or old") || strings.Contains(all, "bad mail") {
		t.Error(all)
	}
}

// TestParallelCalls is for the race detector as well.
func TestParallelCalls(t *testing.T) {
	var parts []llm.ResponsePart
	for i := range 20 {
		parts = append(parts, &llm.ToolCallPart{Tool: "say", CallID: fmt.Sprint(i), Args: fmt.Sprintf(`{"text":"old %d"}`, i)})
	}
	l := &log{}
	r, err := run(t, agenttest.Script(agenttest.Parts(parts...), agenttest.Text("done")), guard.Args(bad), guard.Results(bad), l.option(), echo("say", func(s string) (any, error) { return "old and " + s, nil }))
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range results(r.Conversation.Messages) {
		if got != fmt.Sprintf("ok: new and new %d", i) {
			t.Error(got)
		}
	}
	if n := strings.Count(l.acted(), "change"); n != 40 {
		t.Error(n, "events")
	}
}

// TestWorkflow repeats a run in which a check is not the same every time. The
// option that makes a run durable can be before or behind the checks.
func TestWorkflow(t *testing.T) {
	for _, first := range []bool{false, true} {
		checks, fail := 0, true
		check := func(ctx context.Context, text string) (string, error) {
			n, err := durable.Step(ctx, "service", func(context.Context) (int, error) { checks++; return checks, nil })
			return fmt.Sprintf("%s [%d]", strings.TrimSuffix(text, "."), n), err
		}
		l := &log{}
		opts := []agent.Option{
			guard.Text(check), guard.InputParallel(check), guard.Args(check), guard.Results(check), l.option(),
			echo("say", func(s string) (any, error) { return "said " + s, nil }), durable.Agent(),
		}
		if first {
			slices.Reverse(opts)
		}
		a := agent.Must(agent.New[string](agenttest.Script(agenttest.Call("say", `{"text":"a"}`), agenttest.Text("done")), opts...))
		engine := &durable.Engine{Store: &store.Memory{}}
		var outputs []string
		flow := engine.Workflow("w", func(ctx context.Context, _ string) (string, error) {
			r, err := a.Run(ctx, "Go.")
			if err != nil {
				return "", err
			}
			outputs = append(outputs, r.Output+"|"+userText(r.Conversation.Messages)+"|"+strings.Join(results(r.Conversation.Messages), ","))
			if fail {
				fail = false
				return "", errors.New("crash")
			}
			return r.Output, nil
		})
		if _, err := flow.Run(t.Context(), "1", ""); err == nil || len(outputs) != 1 {
			t.Fatal(err)
		}
		if err := engine.Restart(t.Context(), "1"); err != nil {
			t.Fatal(err)
		}
		if _, err := flow.Run(t.Context(), "1", ""); err != nil {
			t.Fatal(err)
		}
		if len(outputs) != 2 || outputs[0] != outputs[1] || checks != 4 || outputs[0] != "done [4]|Go [1]|ok: said a [2] [3]" {
			t.Errorf("first=%v: %d checks: %q", first, checks, outputs)
		}
		var ends []string
		for _, ev := range l.events {
			if ev, ok := ev.(*llm.PartEnd); ok {
				if p, ok := ev.Part.(*llm.TextPart); ok {
					ends = append(ends, p.Text)
				}
			}
		}
		if strings.Join(ends, ",") != "done [4],done [4]" {
			t.Errorf("first=%v: %q", first, ends)
		}
	}
}
