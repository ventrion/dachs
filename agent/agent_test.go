package agent_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

type City struct {
	Name    string `json:"name"`
	Country string `json:"country"`
}

type cityArgs struct {
	City string `json:"city"`
}

func weather(_ context.Context, in cityArgs) (string, error) { return "sunny in " + in.City, nil }

func mustNew[O any](t *testing.T, m llm.Model, opts ...agent.Option) *agent.Agent[O] {
	t.Helper()
	a, err := agent.New[O](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func run[O any](t *testing.T, a *agent.Agent[O], prompt string, opts ...agent.Option) *agent.Result[O] {
	t.Helper()
	r, err := a.Run(t.Context(), prompt, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// transcript renders a history compactly.
func transcript(h llm.History) string {
	var b strings.Builder
	for _, m := range h {
		switch m := m.(type) {
		case *llm.Request:
			b.WriteString(">")
			if m.State != "" {
				b.WriteString("(" + string(m.State) + ")")
			}
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.SystemPart:
					fmt.Fprintf(&b, " system[%s]", p.Text)
				case *llm.UserPart:
					fmt.Fprintf(&b, " user[%s]", p.Text())
				case *llm.ToolResultPart:
					fmt.Fprintf(&b, " %s=%s[%s]", p.CallID, p.Outcome, p.Text)
				case *llm.RetryPart:
					fmt.Fprintf(&b, " retry[%s]", p.Text)
				case *llm.ContextPart:
					fmt.Fprintf(&b, " %s/%s[%s]", p.Source, p.Key, p.Text)
				}
			}
		case *llm.Response:
			b.WriteString("<")
			if m.State != "" {
				b.WriteString("(" + string(m.State) + ")")
			}
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.TextPart:
					fmt.Fprintf(&b, " text[%s]", p.Text)
				case *llm.ToolCallPart:
					fmt.Fprintf(&b, " %s(%s)", p.CallID, p.Args)
				}
			}
		}
		b.WriteString("\n")
	}
	return b.String()
}

func wantTranscript(t *testing.T, h llm.History, want string) {
	t.Helper()
	want = strings.TrimSpace(strings.ReplaceAll(want, "\n\t\t", "\n"))
	if got := strings.TrimSpace(transcript(h)); got != want {
		t.Errorf("transcript\n%s\n\nwant\n%s", got, want)
	}
}

func TestText(t *testing.T) {
	m := at.Script(at.Text("Hello!"))
	a := mustNew[string](t, m, agent.Name("greeter"), agent.Instructions("Be nice.", ""), agent.SystemPrompt("You greet."))
	r := run(t, a, "Hi")
	if r.Output != "Hello!" || r.Usage.Requests != 1 || r.Usage.InputTokens != 10 || r.RunID == "" || r.Conversation.ID == "" {
		t.Errorf("%+v", r)
	}
	wantTranscript(t, r.Conversation.Messages, `
		> system[You greet.] user[Hi]
		< text[Hello!]`)
	p := m.Prompts()[0]
	if p.SystemText() != "Be nice." || p.NeedsTool || p.Output != nil {
		t.Errorf("%+v", p)
	}
}

func TestToolLoop(t *testing.T) {
	m := at.Script(at.Parts(&llm.TextPart{Text: "Let me see."}, at.ToolCall("weather", `{"city":"Oslo"}`)), at.Text("It is sunny."))
	a := mustNew[string](t, m, agent.Tools(tool.New("weather", "Weather in a city.", weather)))
	r := run(t, a, "Weather?")
	if r.Output != "It is sunny." || r.Usage.ToolCalls != 1 || r.Usage.Requests != 2 {
		t.Errorf("%+v", r)
	}
	wantTranscript(t, r.Messages(), `
		> user[Weather?]
		< text[Let me see.] call_weather({"city":"Oslo"})
		> call_weather=[sunny in Oslo]
		< text[It is sunny.]`)
}

func TestStructuredOutput(t *testing.T) {
	for _, mode := range []llm.OutputMode{llm.OutputAuto, llm.OutputTool, llm.OutputNative, llm.OutputPrompted} {
		t.Run("mode "+string(mode), func(t *testing.T) {
			good, bad := `{"name":"Oslo","country":"Norway"}`, `{"name":"Oslo"}`
			var m *at.Model
			tools := mode == llm.OutputAuto || mode == llm.OutputTool
			if tools {
				m = at.Script(at.Call("final_result", bad), at.Call("final_result", good))
			} else {
				m = at.Script(at.Text(bad), at.Text("```json\n"+good+"\n```"))
			}
			a := mustNew[City](t, m, agent.OutputMode(mode))
			r := run(t, a, "Capital of Norway?")
			if r.Output != (City{"Oslo", "Norway"}) {
				t.Errorf("%+v", r.Output)
			}
			p := m.Prompts()[1]
			if tools {
				if !p.NeedsTool || len(p.Tools) != 1 || !p.Tools[0].Output {
					t.Errorf("%+v", p)
				}
				if tr := transcript(r.Conversation.Messages); !strings.Contains(tr, "=retried[Invalid final_result") || !strings.Contains(tr, "=[Final result processed.]") {
					t.Error(tr)
				}
			} else {
				if p.Output == nil || p.Output.Mode != mode || strings.Contains(p.SystemText(), `"country"`) != (mode == llm.OutputPrompted) {
					t.Errorf("%+v", p)
				}
				if tr := transcript(r.Conversation.Messages); !strings.Contains(tr, "> retry[Invalid final_result") {
					t.Error(tr)
				}
			}
		})
	}
}

func TestNonObjectOutput(t *testing.T) {
	a := mustNew[[]int](t, at.Script(at.Call("final_result", `{"result":[1,2]}`)))
	if r := run(t, a, "Numbers"); !reflect.DeepEqual(r.Output, []int{1, 2}) {
		t.Error(r.Output)
	}
	b := mustNew[string](t, at.Script(at.Text(`{"result":"x"}`)), agent.OutputMode(llm.OutputNative))
	if r := run(t, b, "String"); r.Output != "x" {
		t.Error(r.Output)
	}
}

type reply interface{ isReply() }
type answer struct {
	Text string `json:"text"`
}
type clarify struct {
	Question string `json:"question"`
}

func (answer) isReply()  {}
func (clarify) isReply() {}

func TestVariants(t *testing.T) {
	kinds := agent.Output(agent.Variant[answer]("answer", "Answers."), agent.Variant[clarify]("clarify", "Asks."))
	a := mustNew[reply](t, at.Script(at.Call("clarify", `{"question":"Which?"}`)), kinds)
	if r := run(t, a, "?"); r.Output != (clarify{"Which?"}) {
		t.Errorf("%#v", r.Output)
	}
	m := at.Script(at.Text(`{"result":{"kind":"answer","data":{"text":"42"}}}`))
	b := mustNew[reply](t, m, kinds, agent.OutputMode(llm.OutputNative))
	if r := run(t, b, "?"); r.Output != (answer{"42"}) {
		t.Errorf("%#v", r.Output)
	}
	if _, err := agent.New[reply](m); err == nil || !strings.Contains(err.Error(), "list its variants") {
		t.Error(err)
	}
	if _, err := agent.New[reply](m, agent.Output(agent.Variant[City]("c", ""))); err == nil || !strings.Contains(err.Error(), "cannot be used as") {
		t.Error(err)
	}
	// Text or structure.
	c := mustNew[any](t, at.Script(at.Text("just text")), agent.Output(agent.Text(), agent.Variant[City]("city", "")))
	if r := run(t, c, "?"); r.Output != "just text" {
		t.Errorf("%#v", r.Output)
	}
}

func TestOutputFunctionsAndChecks(t *testing.T) {
	calls := 0
	save := func(_ context.Context, c City) (int, error) {
		calls++
		if c.Country == "" || c.Country == "?" {
			return 0, llm.Retryf("country is unknown")
		}
		return 7, nil
	}
	a := mustNew[int](t, at.Script(at.Call("save", `{"name":"A","country":"?"}`), at.Call("save", `{"name":"A","country":"B"}`)),
		agent.Output(agent.VariantFunc("save", "Saves a city.", save)))
	if r := run(t, a, "x"); r.Output != 7 || calls != 2 {
		t.Error(r.Output, calls)
	}
	b := mustNew[string](t, at.Script(at.Text("bad"), at.Text("good")),
		agent.Output(agent.TextFunc(func(_ context.Context, s string) (string, error) { return strings.ToUpper(s), nil })),
		agent.CheckOutput(func(_ context.Context, s string) error {
			if s == "BAD" {
				return llm.Retryf("not good")
			}
			return nil
		}))
	if r := run(t, b, "x"); r.Output != "GOOD" {
		t.Error(r.Output)
	}
	c := mustNew[string](t, at.Script(at.Call("sentiment", `{"result":"good"}`)), agent.Output(agent.Choice("sentiment", "", "good", "bad")))
	if r := run(t, c, "x"); r.Output != "good" {
		t.Error(r.Output)
	}
}

func TestOutputRetriesExhausted(t *testing.T) {
	a := mustNew[City](t, at.Script(at.Text("a"), at.Text("b")), agent.OutputRetries(1))
	_, err := a.Run(t.Context(), "x")
	var re *agent.RetriesError
	var run *agent.RunError
	if !errors.As(err, &re) || re.Tool != "" || !errors.As(err, &run) || len(run.Conversation.Messages) != 4 {
		t.Errorf("%v", err)
	}
	if !strings.Contains(err.Error(), "call the tool final_result") {
		t.Error(err)
	}
}

func TestToolErrors(t *testing.T) {
	boom := errors.New("boom")
	for _, c := range []struct {
		name string
		err  error
		opts []agent.Option
		want string
		fail bool
	}{
		{"retry", llm.Retryf("use a real city"), nil, "retried[use a real city\n\nFix the problem and try again.]", false},
		{"failure", llm.Failf("service down"), nil, "failed[service down]", false},
		{"refusal", llm.Denyf("not on Sundays"), nil, "denied[not on Sundays]", false},
		{"fatal", boom, nil, "", true},
		{"reported", boom, []agent.Option{agent.ReportToolErrors()}, "failed[boom]", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := tool.New("f", "", func(context.Context, struct{}) (string, error) { return "", c.err })
			a := mustNew[string](t, at.Script(at.Call("f", "{}"), at.Text("ok")), append(c.opts, agent.Tools(f))...)
			r, err := a.Run(t.Context(), "x")
			if c.fail {
				var te *agent.ToolError
				if !errors.Is(err, boom) || !errors.As(err, &te) || te.Tool != "f" {
					t.Error(err)
				}
				return
			}
			if err != nil || !strings.Contains(transcript(r.Conversation.Messages), c.want) {
				t.Error(err, transcript(r.Conversation.Messages))
			}
		})
	}
}

func TestToolRetries(t *testing.T) {
	var attempts []tool.Call
	f := tool.New("f", "", func(ctx context.Context, in struct{ N int }) (string, error) {
		attempts = append(attempts, tool.CallFrom(ctx))
		return "", llm.Retryf("no")
	}, tool.Retries(1))
	a := mustNew[string](t, at.Script(at.Call("f", `{"N":1}`), at.Call("f", `{"N":1}`), at.Text("x")), agent.Tools(f))
	_, err := a.Run(t.Context(), "x")
	var re *agent.RetriesError
	if !errors.As(err, &re) || re.Tool != "f" || re.Retries != 1 {
		t.Error(err)
	}
	if len(attempts) != 2 || attempts[0].Attempt != 1 || attempts[0].LastAttempt || attempts[1].Attempt != 2 || !attempts[1].LastAttempt {
		t.Errorf("%+v", attempts)
	}
	// Invalid arguments and unknown tools are the model's mistakes too.
	b := mustNew[string](t, at.Script(at.Call("weather", `{"town":1}`), at.Call("nope", `{}`), at.Text("done")), agent.Tools(tool.New("weather", "", weather)))
	tr := transcript(run(t, b, "x").Conversation.Messages)
	if !strings.Contains(tr, "Invalid arguments for weather") || !strings.Contains(tr, `There is no tool named "nope". Available tools: weather.`) {
		t.Error(tr)
	}
}

func TestParallelToolsAndExclusive(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var log []string
		var running, peak atomic.Int32
		slow := func(name string, opts ...tool.Option) tool.Tool {
			return tool.New(name, "", func(ctx context.Context, _ struct{}) (string, error) {
				peak.Store(max(peak.Load(), running.Add(1)))
				time.Sleep(time.Second)
				running.Add(-1)
				return name, nil
			}, opts...)
		}
		names := []string{"a", "b", "x", "c", "d"}
		var parts []llm.ResponsePart
		var tools []tool.Set
		for _, n := range names {
			parts = append(parts, at.ToolCall(n, "{}"))
			if n == "x" {
				tools = append(tools, slow(n, tool.Exclusive()))
			} else {
				tools = append(tools, slow(n))
			}
		}
		for _, c := range []struct {
			opts []agent.Option
			peak int32
			took time.Duration
		}{{nil, 2, 3 * time.Second}, {[]agent.Option{agent.Sequential()}, 1, 5 * time.Second}} {
			peak.Store(0)
			start := time.Now()
			a := mustNew[string](t, at.Script(at.Parts(parts...), at.Text("ok")), append(c.opts, agent.Tools(tools...))...)
			r := run(t, a, "x")
			if took := time.Since(start); took != c.took || peak.Load() != c.peak {
				t.Errorf("took %v with %d at a time", took, peak.Load())
			}
			log = append(log, transcript(r.Conversation.Messages))
		}
		if log[0] != log[1] || !strings.Contains(log[0], "> call_a=[a] call_b=[b] call_x=[x] call_c=[c] call_d=[d]") {
			t.Error(log)
		}
	})
}

func TestToolTimeoutAndPanic(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		hang := tool.New("hang", "", func(ctx context.Context, _ struct{}) (string, error) {
			<-ctx.Done()
			return "", ctx.Err()
		}, tool.Timeout(3*time.Second))
		a := mustNew[string](t, at.Script(at.Call("hang", "{}"), at.Text("ok")), agent.Tools(hang))
		if tr := transcript(run(t, a, "x").Conversation.Messages); !strings.Contains(tr, "retried[The call took longer than 3s") {
			t.Error(tr)
		}
	})
	b := mustNew[string](t, at.Script(at.Call("p", "{}")), agent.Tools(tool.New("p", "", func(context.Context, struct{}) (string, error) { panic("oh no") })))
	defer func() {
		if p := recover(); p == nil || !strings.Contains(fmt.Sprint(p), "oh no") {
			t.Error("panic did not reach the caller:", p)
		}
	}()
	b.Run(t.Context(), "x")
}

func TestFailingToolStopsOthers(t *testing.T) {
	boom := errors.New("boom")
	stopped := false
	a := mustNew[string](t, at.Script(at.Parts(at.ToolCall("wait", "{}"), at.ToolCall("fail", "{}"), at.ToolCall("quick", "{}"))),
		agent.Tools(
			tool.New("wait", "", func(ctx context.Context, _ struct{}) (string, error) {
				<-ctx.Done()
				stopped = true
				return "", ctx.Err()
			}),
			tool.New("fail", "", func(context.Context, struct{}) (string, error) { return "", boom }),
			tool.New("quick", "", func(context.Context, struct{}) (string, error) { return "fast", nil }),
		))
	_, err := a.Run(t.Context(), "x")
	if !errors.Is(err, boom) || !stopped {
		t.Fatal(err, stopped)
	}
	// The conversation can be continued: finished results are kept, the rest is marked.
	var re *agent.RunError
	errors.As(err, &re)
	m := at.Script(at.Text("fine"))
	b := mustNew[string](t, m)
	r := run(t, b, "never mind", agent.Continue(re.Conversation))
	tr := transcript(r.Conversation.Messages)
	if !strings.Contains(tr, "aborted[The tool call was interrupted") || !strings.Contains(tr, "user[never mind]") {
		t.Error(tr)
	}
}

func TestEndStrategies(t *testing.T) {
	both := func(first ...llm.ResponsePart) at.Step { return at.Parts(first...) }
	out := func(id, args string) *llm.ToolCallPart {
		return &llm.ToolCallPart{Tool: "final_result", CallID: id, Args: args}
	}
	good := `{"name":"A","country":"B"}`
	for _, c := range []struct {
		name  string
		end   agent.EndStrategy
		steps []at.Step
		ran   int
		want  string
	}{
		{"graceful runs tools", agent.EndGracefully, []at.Step{both(out("1", good), at.ToolCall("f", `{}`), out("2", good))}, 1,
			"> 1=[Final result processed.] call_f=[ran] 2=skipped[Not executed: the final result had already been delivered.]"},
		{"early skips tools", agent.EndEarly, []at.Step{both(at.ToolCall("f", `{}`), out("1", good))}, 0,
			"> call_f=skipped[Not executed: the final result had already been delivered.] 1=[Final result processed.]"},
		{"exhaustive runs all", agent.EndExhaustively, []at.Step{both(out("1", good), at.ToolCall("f", `{}`), out("2", good))}, 1,
			"> 1=[Final result processed.] call_f=[ran] 2=[Final result processed.]"},
		{"second output counts if the first is invalid", agent.EndGracefully, []at.Step{both(out("1", `{"name":"A"}`), out("2", good))}, 0,
			"2=[Final result processed.]"},
		{"correction first", agent.EndGracefully, []at.Step{both(out("1", good), at.ToolCall("f", `{"x":1}`)), at.Call("final_result", good)}, 0,
			"> 1=skipped[Not used, because another tool call"},
		{"early with invalid output runs tools", agent.EndEarly, []at.Step{both(out("1", `{}`), at.ToolCall("f", `{}`)), at.Call("final_result", good)}, 1,
			"call_f=[ran]"},
	} {
		t.Run(c.name, func(t *testing.T) {
			ran := 0
			f := tool.New("f", "", func(context.Context, struct{}) (string, error) { ran++; return "ran", nil })
			a := mustNew[City](t, at.Script(c.steps...), agent.Tools(f), agent.End(c.end))
			r := run(t, a, "x")
			if tr := transcript(r.Conversation.Messages); !strings.Contains(tr, c.want) || ran != c.ran || r.Output.Name != "A" {
				t.Errorf("ran %d times\n%s", ran, tr)
			}
		})
	}
	// Text beside tool calls is commentary, unless the run ends early.
	step := at.Parts(&llm.TextPart{Text: "Answer"}, at.ToolCall("weather", `{"city":"x"}`))
	w := agent.Tools(tool.New("weather", "", weather))
	if r := run(t, mustNew[string](t, at.Script(step, at.Text("Later")), w), "x"); r.Output != "Later" {
		t.Error(r.Output)
	}
	if r := run(t, mustNew[string](t, at.Script(step), w, agent.End(agent.EndEarly)), "x"); r.Output != "Answer" {
		t.Error(r.Output)
	}
}

func TestLimits(t *testing.T) {
	loop := at.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
		return at.Parts(at.ToolCall("weather", `{"city":"x"}`))(nil, nil)
	})
	w := agent.Tools(tool.New("weather", "", weather))
	for what, l := range map[string]agent.Limits{
		"requests":      {Requests: 3},
		"tool calls":    {ToolCalls: 2},
		"input tokens":  {InputTokens: 25},
		"output tokens": {OutputTokens: 12},
		"tokens":        {TotalTokens: 40},
	} {
		var seen llm.Usage
		account := agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
			resp, err := next(ctx, p)
			if resp != nil {
				seen = seen.Add(resp.Usage)
			}
			return resp, err
		}})
		_, err := mustNew[string](t, loop, w).Run(t.Context(), "x", agent.Limit(l), account)
		var le *agent.LimitError
		var re *agent.RunError
		if !errors.As(err, &le) || le.What != what || !errors.As(err, &re) || re.Usage.IsZero() {
			t.Errorf("%s: %v", what, err)
		} else if seen.InputTokens != re.Usage.InputTokens || seen.Requests != re.Usage.Requests {
			t.Errorf("%s: a hook has seen %+v of %+v", what, seen, re.Usage)
		}
	}
	_, err := mustNew[string](t, loop, w).Run(t.Context(), "x")
	if le, ok := errors.AsType[*agent.LimitError](err); !ok || le.Limit != 50 {
		t.Error(err)
	}
}

// Some providers and servers use call IDs again.
func TestApprovalIsForOneCall(t *testing.T) {
	ran := 0
	rm := tool.New("rm", "", func(context.Context, struct{}) (string, error) { ran++; return "ok", nil }, tool.NeedsApproval())
	m := at.Script(at.Call("rm", "{}"), at.Call("rm", "{}"), at.Text("ok"))
	a := mustNew[string](t, m, agent.Tools(rm))
	_, err := a.Run(t.Context(), "x")
	p, _ := errors.AsType[*agent.Paused](err)
	_, err = a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	next, ok := errors.AsType[*agent.Paused](err)
	if !ok || ran != 1 || len(next.Calls) != 1 || next.Calls[0].CallID == p.Calls[0].CallID {
		t.Fatalf("%v, ran %d times", err, ran)
	}
	// The same decision again is not about the new call, streamed or not.
	_, err = a.Run(t.Context(), "", agent.Resume(next.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err == nil || ran != 1 {
		t.Errorf("%v, ran %d times", err, ran)
	}
}

func TestStreamedCallIDs(t *testing.T) {
	again := at.Parts(&llm.TextPart{Text: "a"}, at.ToolCall("weather", `{"city":"Oslo"}`), &llm.TextPart{Text: "b"}, at.ToolCall("weather", `{"city":"Rome"}`))
	a := mustNew[string](t, at.Script(again, again, at.Text("ok")), agent.Tools(tool.New("weather", "", weather)))
	s := a.Stream(t.Context(), "x")
	var starts, ends, started, finished []string
	for ev := range s.Events() {
		switch ev := ev.(type) {
		case *llm.PartStart:
			if c, ok := ev.Part.(*llm.ToolCallPart); ok {
				starts = append(starts, c.CallID)
			}
		case *llm.PartEnd:
			if c, ok := ev.Part.(*llm.ToolCallPart); ok {
				ends = append(ends, c.CallID+" "+c.Args)
			}
		case *agent.ToolStarted:
			started = append(started, ev.CallID)
		case *agent.ToolFinished:
			finished = append(finished, ev.Result.CallID)
		}
	}
	if _, err := s.Result(); err != nil {
		t.Fatal(err)
	}
	slices.Sort(started) // calls run at the same time
	slices.Sort(finished)
	want := []string{"call_weather", "call_weather-2", "call_weather-3", "call_weather-4"}
	if !slices.Equal(starts, want) || !slices.Equal(started, want) || !slices.Equal(finished, want) ||
		!slices.Equal(ends, []string{want[0] + ` {"city":"Oslo"}`, want[1] + ` {"city":"Rome"}`, want[2] + ` {"city":"Oslo"}`, want[3] + ` {"city":"Rome"}`}) {
		t.Errorf("%q %q %q %q", starts, ends, started, finished)
	}
}

func TestApproval(t *testing.T) {
	type refund struct {
		Amount int `json:"amount"`
	}
	var got []tool.Call
	pay := tool.New("pay", "", func(ctx context.Context, in refund) (int, error) {
		got = append(got, tool.CallFrom(ctx))
		return in.Amount, nil
	}, tool.NeedsApproval())
	both := at.Parts(at.ToolCall("pay", `{"amount":5}`), at.ToolCall("weather", `{"city":"Oslo"}`), at.ToolCall("ext", `{"city":"Rome"}`))
	opts := []agent.Option{agent.Tools(pay, tool.New("weather", "", weather), tool.External[cityArgs]("ext", ""))}
	pause := func(t *testing.T, extra ...agent.Option) (*agent.Paused, *agent.Agent[string]) {
		a := mustNew[string](t, at.Script(both, at.Text("done"), at.Text("done")), append(opts, extra...)...)
		_, err := a.Run(t.Context(), "x")
		p, ok := errors.AsType[*agent.Paused](err)
		if !ok {
			t.Fatal(err)
		}
		// It survives storage.
		b, err := json.Marshal(p.Conversation)
		if err != nil {
			t.Fatal(err)
		}
		p.Conversation = agent.Conversation{}
		if err := json.Unmarshal(b, &p.Conversation); err != nil {
			t.Fatal(err)
		}
		return p, a
	}

	p, a := pause(t)
	if len(p.Calls) != 2 || p.Calls[0].Tool != "pay" || p.Calls[0].Kind != tool.ForApproval || p.Calls[1].Kind != tool.ForResult || string(p.Calls[0].Args) != `{"amount":5}` {
		t.Fatalf("%+v", p.Calls)
	}
	r := run(t, a, "", agent.Resume(p.Conversation, agent.Decisions{
		"call_pay": agent.Approve().WithArgs(refund{7}).WithMeta(map[string]any{"by": "Kim"}), "call_ext": agent.Answer(City{"Rome", "Italy"}),
	}))
	wantTranscript(t, r.Conversation.Messages, `
		> user[x]
		< call_pay({"amount":5}) call_weather({"city":"Oslo"}) call_ext({"city":"Rome"})
		> call_pay=[7] call_weather=[sunny in Oslo] call_ext=[{"name":"Rome","country":"Italy"}]
		< text[done]`)
	if len(got) != 1 || !got[0].Approved || got[0].Meta["by"] != "Kim" {
		t.Errorf("%+v", got)
	}
	if u := r.Conversation.Usage; u.Requests != 2 || u.ToolCalls < 2 {
		t.Errorf("%+v", u)
	}

	// Decisions can come one by one, and a prompt along with them.
	p, a = pause(t)
	_, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{"call_pay": agent.Deny("too much")}))
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Calls) != 1 || p.Calls[0].Tool != "ext" {
		t.Fatal(err)
	}
	r = run(t, a, "and hurry", agent.Resume(p.Conversation, agent.Decisions{"call_ext": agent.AnswerError("offline")}))
	if tr := transcript(r.Conversation.Messages); !strings.Contains(tr, "> call_pay=denied[too much] call_weather=[sunny in Oslo] call_ext=failed[offline] user[and hurry]") {
		t.Error(tr)
	}

	// A new prompt without decisions abandons the calls.
	p, a = pause(t)
	r = run(t, a, "forget it", agent.Continue(p.Conversation))
	if tr := transcript(r.Conversation.Messages); !strings.Contains(tr, "call_pay=aborted") || !strings.Contains(tr, "user[forget it]") {
		t.Error(tr)
	}

	// Hooks can decide during the run.
	a = mustNew[string](t, at.Script(both, at.Text("done")), append(opts, agent.OnPaused(func(_ context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
		d := agent.Decisions{}
		for _, c := range calls {
			if c.Kind == tool.ForApproval {
				d[c.CallID] = agent.Approve()
			} else {
				d[c.CallID] = agent.Answer("by hook")
			}
		}
		return d, nil
	}))...)
	if tr := transcript(run(t, a, "x").Conversation.Messages); !strings.Contains(tr, "call_pay=[5] call_weather=[sunny in Oslo] call_ext=[by hook]") {
		t.Error(tr)
	}
}

func TestDynamicApprovalDoesNotRepeatWork(t *testing.T) {
	starts := 0
	job := tool.New("job", "", func(ctx context.Context, _ struct{}) (string, error) {
		starts++
		return "", tool.AwaitResult(map[string]any{"job": 1})
	})
	a := mustNew[string](t, at.Script(at.Call("job", "{}"), at.Text("done")), agent.Tools(job))
	_, err := a.Run(t.Context(), "x")
	p, _ := errors.AsType[*agent.Paused](err)
	_, err = a.Run(t.Context(), "", agent.Resume(p.Conversation, nil))
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || starts != 1 || p.Calls[0].Meta["job"] == nil {
		t.Fatal(err, starts)
	}
	if r := run(t, a, "", agent.Resume(p.Conversation, agent.Decisions{"call_job": agent.Answer("ok")})); r.Output != "done" || starts != 1 {
		t.Error(r.Output, starts)
	}
}

func TestSubAgents(t *testing.T) {
	danger := tool.New("danger", "", func(context.Context, struct{}) (string, error) { return "did it", nil }, tool.NeedsApproval())
	inner := mustNew[string](t, at.Script(at.Call("danger", "{}"), at.Text("inner done")), agent.Name("inner"), agent.Tools(danger))
	outer := mustNew[string](t, at.Script(at.Call("ask", `{"prompt":"do"}`), at.Text("outer done")), agent.Tools(inner.Tool("ask", "Delegates.")))
	_, err := outer.Run(t.Context(), "x")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Calls) != 1 || p.Calls[0].CallID != "call_ask/call_danger" || p.Calls[0].Agent != "inner" || p.Calls[0].Tool != "danger" {
		t.Fatalf("%v %+v", err, p)
	}
	b, _ := json.Marshal(p.Conversation)
	var c agent.Conversation
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	r := run(t, outer, "", agent.Resume(c, agent.Decisions{"call_ask/call_danger": agent.Approve()}))
	wantTranscript(t, r.Conversation.Messages, `
		> user[x]
		< call_ask({"prompt":"do"})
		> call_ask=[inner done]
		< text[outer done]`)
	if u := r.Conversation.Usage; u.Requests != 4 {
		t.Errorf("usage of the inner agent is missing: %v", u)
	}

	// Events of the inner agent are passed on, and its usage counts.
	inner = mustNew[string](t, at.Script(at.Text("hi")), agent.Name("inner"))
	outer = mustNew[string](t, at.Script(at.Call("ask", `{"prompt":"do"}`), at.Text("outer done")), agent.Tools(inner.Tool("ask", "Delegates.")))
	s := outer.Stream(t.Context(), "x")
	nested := 0
	for ev := range s.Events() {
		if n, ok := ev.(*agent.Nested); ok && n.Agent == "inner" && n.CallID == "call_ask" {
			nested++
		}
	}
	if r, err := s.Result(); err != nil || nested < 5 || r.Usage.Requests != 3 {
		t.Error(err, nested, r)
	}
	inner = mustNew[string](t, at.Script(at.Text("hi")), agent.Name("inner"))
	outer = mustNew[string](t, at.Script(at.Call("ask", `{"prompt":"do"}`), at.Text("outer done")), agent.Tools(inner.Tool("ask", "Delegates.")))
	if _, err := outer.Run(t.Context(), "x", agent.Limit(agent.Limits{Requests: 1})); err == nil {
		t.Error("the inner agent escaped the limit of the outer one")
	}
}

func TestStream(t *testing.T) {
	m := at.Script(at.Parts(&llm.TextPart{Text: "Looking it up."}, at.ToolCall("weather", `{"city":"Oslo"}`)), at.Text("It is sunny in Oslo today."))
	a := mustNew[string](t, m, agent.Tools(tool.New("weather", "", weather)))
	var kinds []string
	s := a.Stream(t.Context(), "x")
	for ev := range s.Events() {
		k := ev.EventKind()
		if len(kinds) == 0 || kinds[len(kinds)-1] != k {
			kinds = append(kinds, k)
		}
	}
	r, err := s.Result()
	if err != nil || r.Output != "It is sunny in Oslo today." {
		t.Fatal(err)
	}
	want := "run_started request_started output_started part_start part_delta part_end part_start part_delta part_end response_received tool_started tool_finished " +
		"request_started output_started part_start part_delta part_end response_received run_finished"
	if got := strings.Join(kinds, " "); got != want {
		t.Errorf("events\n%s\nwant\n%s", got, want)
	}

	m = at.Script(at.Parts(&llm.TextPart{Text: "One."}, at.ToolCall("weather", `{"city":"Oslo"}`)), at.Text("Two."))
	a, _ = a.With(agent.Model(m))
	s = a.Stream(t.Context(), "x")
	var b strings.Builder
	for text := range s.Text() {
		b.WriteString(text)
	}
	if b.String() != "One.\n\nTwo." {
		t.Errorf("%q", b.String())
	}
}

func TestStreamPartial(t *testing.T) {
	for _, mode := range []llm.OutputMode{llm.OutputTool, llm.OutputNative} {
		args := `{"name":"Reykjavik","country":"Iceland"}`
		m := at.Script(at.Call("final_result", args))
		if mode == llm.OutputNative {
			m = at.Script(at.Text(args))
		}
		m.Chunk = 5
		s := mustNew[City](t, m, agent.OutputMode(mode)).Stream(t.Context(), "x")
		var seen []City
		for c := range s.Partial() {
			seen = append(seen, c)
		}
		if _, err := s.Result(); err != nil {
			t.Fatal(err)
		}
		if len(seen) < 5 || seen[len(seen)-1] != (City{"Reykjavik", "Iceland"}) || seen[1].Name == "" || seen[1].Name == "Reykjavik" {
			t.Errorf("%s: %v", mode, seen)
		}
	}
	s := mustNew[string](t, at.Script(at.Text("some longer text"))).Stream(t.Context(), "x")
	var seen []string
	for c := range s.Partial() {
		seen = append(seen, c)
	}
	if !slices.Equal(seen, []string{"some lon", "some longer text"}) {
		t.Errorf("%q", seen)
	}
}

func TestStreamBreakCancels(t *testing.T) {
	cleaned := make(chan bool, 1)
	hang := tool.New("hang", "", func(ctx context.Context, _ struct{}) (string, error) {
		agent.RunFrom(ctx).Emit(custom("working"))
		<-ctx.Done()
		cleaned <- true
		return "", ctx.Err()
	})
	s := mustNew[string](t, at.Script(at.Call("hang", "{}")), agent.Tools(hang)).Stream(t.Context(), "x")
	for ev := range s.Events() {
		if ev == custom("working") {
			break
		}
	}
	select {
	case <-cleaned:
	default:
		t.Error("the tool was left running")
	}
	if _, err := s.Result(); err == nil || !strings.Contains(err.Error(), "closed before the run ended") {
		t.Error(err)
	}
}

type custom string

func (custom) EventKind() string { return "custom" }

func TestInterruptedStreamKeepsText(t *testing.T) {
	m := at.Script(at.Text("a rather long answer"))
	s := mustNew[string](t, m).Stream(t.Context(), "x")
	for ev := range s.Events() {
		if _, ok := ev.(*llm.PartDelta); ok {
			s.Run().Cancel(errors.New("user pressed stop"))
		}
	}
	_, err := s.Result()
	re, ok := errors.AsType[*agent.RunError](err)
	if !ok || !strings.Contains(err.Error(), "user pressed stop") {
		t.Fatal(err)
	}
	if tr := transcript(re.Conversation.Messages); !strings.Contains(tr, "<(interrupted) text[a rather") {
		t.Error(tr)
	}
}

func TestSteering(t *testing.T) {
	// A message sent while a tool runs is delivered with its result; a follow-up
	// waits until the model is done.
	f := tool.New("f", "", func(ctx context.Context, _ struct{}) (string, error) {
		r := agent.RunFrom(ctx)
		r.FollowUp(llm.Text("later"))
		r.Steer(llm.Text("now"))
		id, _ := r.Steer(llm.Text("never"))
		if !r.Withdraw(id) || r.Withdraw(id) {
			t.Error("withdraw")
		}
		return "ok", nil
	})
	a := mustNew[string](t, at.Script(at.Call("f", "{}"), at.Text("first"), at.Text("second")), agent.Tools(f))
	r := run(t, a, "x")
	wantTranscript(t, r.Conversation.Messages, `
		> user[x]
		< call_f({})
		> call_f=[ok] user[now]
		< text[first]
		> user[later]
		< text[second]`)

	// Structured output is refused as well while there is news.
	b := mustNew[City](t, at.Script(at.Parts(at.ToolCall("f", "{}"), at.ToolCall("final_result", `{"name":"A","country":"B"}`)), at.Call("final_result", `{"name":"C","country":"D"}`), at.Call("final_result", `{"name":"E","country":"F"}`)), agent.Tools(f))
	if r := run(t, b, "x"); r.Output.Name != "C" && r.Output.Name != "E" {
		t.Error(r.Output, transcript(r.Conversation.Messages))
	}
	var handle *agent.Run
	c := mustNew[string](t, at.Script(at.Text("x")), agent.OnEvent(func(ctx context.Context, _ agent.Event) { handle = agent.RunFrom(ctx) }))
	run(t, c, "x")
	if _, err := handle.Steer(llm.Text("too late")); !errors.Is(err, agent.ErrRunEnded) {
		t.Error(err)
	}
}

func TestBackgroundTasks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		start := tool.New("start", "", func(ctx context.Context, _ struct{}) (string, error) {
			r := agent.RunFrom(ctx)
			return "started", r.Go(ctx, func(ctx context.Context) error {
				time.Sleep(time.Minute)
				if ctx.Err() != nil {
					return ctx.Err()
				}
				_, err := r.Enqueue(&llm.ContextPart{Source: "job", Text: "finished"})
				return err
			})
		})
		a := mustNew[string](t, at.Script(at.Call("start", "{}"), at.Text("waiting"), at.Text("all done")), agent.Tools(start))
		r := run(t, a, "x")
		wantTranscript(t, r.Conversation.Messages, `
		> user[x]
		< call_start({})
		> call_start=[started]
		< text[waiting]
		> job/[finished]
		< text[all done]`)
	})
	boom := errors.New("boom")
	bad := tool.New("start", "", func(ctx context.Context, _ struct{}) (string, error) {
		return "started", agent.RunFrom(ctx).Go(ctx, func(context.Context) error { return boom })
	})
	if _, err := mustNew[string](t, at.Script(at.Call("start", "{}"), at.Text("a"), at.Text("b")), agent.Tools(bad)).Run(t.Context(), "x"); !errors.Is(err, boom) {
		t.Error(err)
	}
}

func TestSubmitOutput(t *testing.T) {
	f := tool.New("fetch", "", func(ctx context.Context, _ struct{}) (string, error) {
		if err := agent.RunFrom(ctx).SubmitOutput(ctx, "wrong type"); err == nil {
			t.Error("accepted a string as a City")
		}
		return "submitted", agent.RunFrom(ctx).SubmitOutput(ctx, City{"Oslo", "Norway"})
	})
	a := mustNew[City](t, at.Script(at.Call("fetch", "{}")), agent.Tools(f))
	r := run(t, a, "x")
	if r.Output.Name != "Oslo" || !strings.HasSuffix(transcript(r.Conversation.Messages), "> call_fetch=[submitted]\n") {
		t.Error(r.Output, transcript(r.Conversation.Messages))
	}
}

func TestHooks(t *testing.T) {
	var log []string
	trace := func(name string) agent.Option {
		return agent.Use(agent.Hooks{
			Run: func(ctx context.Context, next func(context.Context) error) error {
				log = append(log, name+" run")
				defer func() { log = append(log, name+" end") }()
				return next(ctx)
			},
			Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
				log = append(log, name+" request")
				return next(ctx, p)
			},
			Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
				log = append(log, name+" "+c.Tool.Name)
				v, err := next(ctx, c)
				return fmt.Sprint(v, "+", name), err
			},
			Output: func(ctx context.Context, o *agent.OutputCall, next agent.OutputFunc) (any, error) {
				v, err := next(ctx, o)
				return fmt.Sprint(v, "+", name), err
			},
		})
	}
	a := mustNew[string](t, at.Script(at.Call("weather", `{"city":"Oslo"`), at.Text("done")), trace("a"), trace("b"),
		agent.Tools(tool.New("weather", "", weather)),
		agent.Use(agent.Hooks{Args: func(_ context.Context, c *agent.ToolCall) error { c.Args = append(c.Args, '}'); return nil }}))
	r := run(t, a, "x")
	if r.Output != "done+b+a" || !strings.Contains(transcript(r.Conversation.Messages), "[sunny in Oslo+b+a]") {
		t.Error(r.Output, transcript(r.Conversation.Messages))
	}
	if got := strings.Join(log, ", "); got != "a run, b run, a request, b request, a weather, b weather, a request, b request, b end, a end" {
		t.Error(got)
	}
}

func TestHistoryHookAndKeepGoing(t *testing.T) {
	refused := false
	m := at.Script(at.Text("one"), at.Text("two"))
	a := mustNew[string](t, m, agent.Use(agent.Hooks{
		History: func(_ context.Context, h llm.History) (llm.History, error) {
			if len(h) > 2 {
				return append(llm.History{llm.UserText("summary")}, h[len(h)-1]), nil
			}
			return h, nil
		},
		Output: func(ctx context.Context, o *agent.OutputCall, next agent.OutputFunc) (any, error) {
			if !refused {
				refused = true
				return nil, agent.KeepGoing("the plan has open steps")
			}
			return next(ctx, o)
		},
	}))
	r := run(t, a, "x")
	wantTranscript(t, r.Conversation.Messages, `
		> user[summary]
		> application/[the plan has open steps]
		< text[two]`)
}

func TestOptionsAreAppliedPerRun(t *testing.T) {
	var total atomic.Int32
	counter := func(s *agent.Setup) error {
		n := 0
		return s.Apply(agent.InstructionsFunc(func(context.Context) (string, error) {
			n++
			total.Add(1)
			return fmt.Sprint("step ", n), nil
		}))
	}
	m := at.Script(at.Text("a"), at.Text("b"))
	a := mustNew[string](t, m, counter)
	run(t, a, "x")
	run(t, a, "x")
	if p := m.Prompts(); p[0].SystemText() != "step 1" || p[1].SystemText() != "step 1" || total.Load() != 2 {
		t.Error("state leaked between runs")
	}
}

func TestDependencies(t *testing.T) {
	type DB struct{ name string }
	greet := tool.Inject("greet", "", func(_ context.Context, db *DB, _ struct{}) (string, error) { return db.name, nil })
	m := at.Script(at.Call("greet", "{}"), at.Text("ok"))
	a := mustNew[string](t, m, agent.Tools(greet),
		agent.When(func(ctx context.Context) bool { return deps.From[*DB](ctx).name == "prod" }, agent.Instructions("Careful!")))
	var missing *deps.MissingError
	if _, err := a.With(agent.Needs[*DB]()); err != nil {
		t.Error(err)
	}
	b := mustNew[string](t, m, agent.Tools(greet))
	if _, err := b.Run(t.Context(), "x"); !errors.As(err, &missing) || len(m.Prompts()) != 0 {
		t.Error(err)
	}
	r := run(t, a, "x", agent.Deps(&DB{"prod"}))
	if !strings.Contains(transcript(r.Conversation.Messages), "[prod]") || m.Prompts()[0].SystemText() != "Careful!" {
		t.Error(transcript(r.Conversation.Messages))
	}
}

func TestToolSearch(t *testing.T) {
	tools := agent.Tools(
		tool.New("weather", "", weather),
		tool.New("create_invoice", "Creates an invoice for a customer.", weather, tool.Deferred()),
		tool.New("list_invoices", "Lists all invoices.", weather, tool.Deferred()),
		tool.New("send_mail", "Sends an email.", weather, tool.Deferred()),
	)
	m := at.Script(at.Call("search_tools", `{"queries":["make a new invoice"]}`), at.Call("create_invoice", `{"city":"x"}`), at.Text("ok"))
	r := run(t, mustNew[string](t, m, tools), "x")
	names := func(i int) string {
		var s []string
		for _, t := range m.Prompts()[i].Tools {
			s = append(s, t.Name)
		}
		return strings.Join(s, " ")
	}
	if names(0) != "weather search_tools" || names(1) != "weather create_invoice list_invoices search_tools" {
		t.Errorf("%s | %s\n%s", names(0), names(1), transcript(r.Conversation.Messages))
	}
	// What was found stays available when the conversation goes on, even from storage.
	b, _ := json.Marshal(r.Conversation)
	var c agent.Conversation
	json.Unmarshal(b, &c)
	m = at.Script(at.Text("ok"))
	run(t, mustNew[string](t, m, tools), "more", agent.Continue(c))
	if names(0) != "weather create_invoice list_invoices search_tools" {
		t.Error(names(0))
	}
	// A provider with its own search gets all tools.
	m = at.Script(at.Text("ok"))
	m.ModelInfo.Profile.DeferredToolLoading = true
	run(t, mustNew[string](t, m, tools), "x")
	if p := m.Prompts()[0]; len(p.Tools) != 4 || !p.Tools[1].Deferred || len(p.NativeTools) != 1 {
		t.Errorf("%+v", p)
	}
}

// A hook that talks with the model by itself takes messages out of the queue.
func TestDeliver(t *testing.T) {
	var taken []agent.QueuedMessage
	hook := agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
		r := agent.RunFrom(ctx)
		if len(taken) == 0 {
			if _, err := r.FollowUp(llm.Text("Later.")); err != nil {
				return nil, err
			}
			if _, err := r.Steer(llm.Text("Now.")); err != nil {
				return nil, err
			}
			taken = r.Deliver()
			if again := r.Deliver(); len(again) != 0 {
				t.Errorf("delivered again: %v", again)
			}
			if rest := r.Queued(); len(rest) != 1 || !rest[0].Idle {
				t.Errorf("queue %v", rest)
			}
		}
		return next(ctx, p)
	}})
	m := at.Script(at.Text("one"), at.Text("two"))
	st := mustNew[string](t, m, hook).Stream(t.Context(), "x")
	var delivered []string
	for ev := range st.Events() {
		if d, ok := ev.(*agent.MessageDelivered); ok {
			delivered = append(delivered, d.Parts[0].(*llm.UserPart).Text())
		}
	}
	r, err := st.Result()
	if err != nil || r.Output != "two" {
		t.Fatal(r, err)
	}
	if len(taken) != 1 || taken[0].Request.Parts[0].(*llm.UserPart).Text() != "Now." || !slices.Equal(delivered, []string{"Now.", "Later."}) {
		t.Errorf("took %v, events %q", taken, delivered)
	}
}

// What the last run was told but could not pass on must not be forgotten.
func TestQueuedMessagesSurvive(t *testing.T) {
	rm := tool.New("rm", "", func(ctx context.Context, _ struct{}) (string, error) { return "removed", nil }, tool.NeedsApproval())
	note := tool.New("note", "", func(ctx context.Context, _ struct{}) (string, error) {
		if _, err := agent.RunFrom(ctx).Steer(llm.Text("From the note.")); err != nil {
			return "", err
		}
		_, err := agent.RunFrom(ctx).FollowUp(llm.Text("At the end."))
		return "", err
	})
	first, second := at.ToolCall("rm", `{}`), at.ToolCall("rm", `{}`)
	first.CallID, second.CallID = "1", "2"
	two := at.Parts(first, second, at.ToolCall("note", `{}`))
	m := at.Script(two, at.Text("one"), at.Text("two"))
	a := mustNew[string](t, m, agent.Tools(rm, note))
	_, err := a.Run(t.Context(), "x")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Conversation.Queued) != 2 || len(p.Conversation.Waiting()) != 2 || p.Conversation.Waiting()[0].CallID != p.Calls[0].CallID {
		t.Fatal(err)
	}
	// A prompt that comes with only one of the decisions.
	_, err = a.Run(t.Context(), "A new prompt.", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	q, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(q.Calls) != 1 {
		t.Fatal(err)
	}
	var stored agent.Conversation
	data, _ := json.Marshal(q.Conversation)
	if err := json.Unmarshal(data, &stored); err != nil {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), "", agent.Resume(stored, agent.Decisions{q.Calls[0].CallID: agent.Approve()}))
	if err != nil || r.Output != "two" || len(r.Conversation.Queued) != 0 {
		t.Fatal(r, err)
	}
	var said []string
	for _, msg := range r.Conversation.Messages {
		if req, ok := msg.(*llm.Request); ok {
			for _, part := range req.Parts {
				if u, ok := part.(*llm.UserPart); ok {
					said = append(said, u.Text())
				}
			}
		}
	}
	if got := strings.Join(said, "|"); got != "x|From the note.|A new prompt.|At the end." {
		t.Error(got)
	}

	// If the user moves on instead, the queue comes first.
	m = at.Script(at.Text("ok"))
	r = run(t, mustNew[string](t, m, agent.Tools(rm, note)), "Never mind.", agent.Continue(p.Conversation))
	last := r.Conversation.Messages[len(r.Conversation.Messages)-2].(*llm.Request).Parts
	if len(last) != 3 || last[0].(*llm.UserPart).Text() != "From the note." || last[2].(*llm.UserPart).Text() != "Never mind." {
		t.Error(last)
	}
}

func TestSystemPromptIsRestored(t *testing.T) {
	h := llm.History{llm.UserText("Hi"), &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Hello"}}}}
	for _, c := range []struct {
		h    llm.History
		want int
	}{{h, 3}, {h[1:], 3}, {nil, 1}} {
		m := at.Script(at.Text("a"), at.Text("b"))
		a := mustNew[string](t, m, agent.SystemPrompt("Be kind."))
		r := run(t, a, "x", agent.History(c.h))
		r = run(t, a, "y", agent.Continue(r.Conversation))
		n := 0
		for _, msg := range r.Conversation.Messages {
			if req, ok := msg.(*llm.Request); ok {
				for _, p := range req.Parts {
					if _, ok := p.(*llm.SystemPart); ok {
						n++
					}
				}
			}
		}
		first := m.Prompts()[0].Messages
		if s, ok := first[0].(*llm.Request).Parts[0].(*llm.SystemPart); !ok || s.Text != "Be kind." || len(first) != c.want || n != 1 {
			t.Errorf("%d messages, %d system prompts", len(first), n)
		}
	}
	if len(h[0].(*llm.Request).Parts) != 1 {
		t.Error("the messages of the caller were changed")
	}
}

func TestRepairArguments(t *testing.T) {
	m := at.Script(at.Call("weather", `{'city': "Oslo",}`), at.Call("weather", `{"city": "Os`), at.Call("weather", `{city: 5}`), at.Text("ok"))
	a := mustNew[string](t, m, agent.Tools(tool.New("weather", "", weather)), agent.RepairArguments(), agent.ToolRetries(5))
	r := run(t, a, "x")
	h := r.Conversation.Messages
	call := h[1].(*llm.Response).ToolCalls()[0]
	if call.Args != `{'city': "Oslo",}` || call.Stub != `{"city":"Oslo"}` {
		t.Errorf("%+v", call)
	}
	for i, want := range []string{"sunny in Oslo", "", "city"} {
		res := h[2*i+2].(*llm.Request).Parts[0].(*llm.ToolResultPart)
		if !strings.Contains(res.Text, want) || (i == 0) != (res.Outcome == llm.Succeeded) {
			t.Errorf("%d: %+v", i, res)
		}
	}
	if h[3].(*llm.Response).ToolCalls()[0].Stub != "" {
		t.Error("a string that was cut off is not repaired")
	}
}

func TestHiddenTools(t *testing.T) {
	both := tool.New("both", "", func(ctx context.Context, _ struct{}) (string, error) {
		run := agent.RunFrom(ctx)
		if n := len(run.Tools()); n != 2 {
			t.Error(n)
		}
		v, err := run.Call(ctx, "weather", `{"city":"Oslo"}`)
		return fmt.Sprint("It is ", v), err
	})
	m := at.Script(at.Call("weather", `{"city":"Oslo"}`), at.Call("both", `{}`), at.Text("ok"))
	a := mustNew[string](t, m, agent.Tools(tool.New("weather", "", weather), both), agent.Use(agent.Hooks{Tools: func(_ context.Context, tools []tool.Tool) ([]tool.Tool, error) {
		for i := range tools {
			tools[i].Hidden = tools[i].Name == "weather"
		}
		return tools, nil
	}}))
	h := run(t, a, "x").Conversation.Messages
	for i, want := range []string{`no tool named "weather". Available tools: both.`, "It is sunny in Oslo"} {
		if s := h[2*i+2].(*llm.Request).Parts[0].(*llm.ToolResultPart).Text; !strings.Contains(s, want) {
			t.Error(s)
		}
	}
	if p := m.Prompts()[0]; len(p.Tools) != 1 || p.Tools[0].Name != "both" {
		t.Error(p.Tools)
	}
}

func TestFixedTools(t *testing.T) {
	ran := 0
	rm := tool.New("rm", "Removes a file.", func(_ context.Context, in struct {
		Path string `json:"path"`
	}) (string, error) {
		ran++
		return "removed " + in.Path, nil
	}, tool.NeedsApproval())
	call := func(name, args string) at.Step {
		data, _ := json.Marshal(map[string]string{"name": name, "args": args})
		return at.Call("call_tool", string(data))
	}
	m := at.Script(
		at.Call("search_tools", `{"queries":["weather", "remove"]}`),
		call("weather", `{"city":"Oslo"}`), call("weather", `{"town":"Oslo"}`), call("sunrise", ""),
		call("rm", `{"path":"a"}`), at.Text("ok"),
	)
	a := mustNew[string](t, m, agent.Tools(tool.New("weather", "Weather in a city.", weather), rm), agent.MapTools(tool.Defer), agent.ToolRetries(5), agent.ToolSearch(agent.SearchConfig{Fixed: true}))
	_, err := a.Run(t.Context(), "x")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || ran != 0 || !strings.Contains(string(p.Calls[0].Args), "rm") {
		t.Fatal(err, ran)
	}
	r, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err != nil || ran != 1 {
		t.Fatal(err, ran)
	}
	for i, p := range m.Prompts() {
		if len(p.Tools) != 2 || p.Tools[0].Name != "search_tools" || p.Tools[1].Name != "call_tool" {
			t.Errorf("%d: %v", i, p.Tools)
		}
	}
	for i, want := range []string{`"parameters":{`, "sunny in Oslo", "town", `no tool \"sunrise\"`, "removed a"} {
		if data, _ := json.Marshal(r.Conversation.Messages[2*i+2]); !strings.Contains(strings.ReplaceAll(string(data), `\\\"`, `\\"`), want) && !strings.Contains(string(data), strings.ReplaceAll(want, `"`, `\"`)) {
			t.Errorf("%d: %s", i, data)
		}
	}
}

func TestOnDemand(t *testing.T) {
	hooked := 0
	m := at.Script(at.Call("load_capability", `{"id":"billing"}`), at.Call("bill", `{"city":"x"}`), at.Text("ok"))
	a := mustNew[string](t, m, agent.OnDemand("billing", "Everything about invoices.",
		agent.Instructions("Invoices need a VAT number."),
		agent.Tools(tool.New("bill", "", weather)),
		agent.Settings(llm.Settings{MaxTokens: 7}),
		agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
			hooked++
			return next(ctx, p)
		}}),
	))
	r := run(t, a, "x")
	p := m.Prompts()
	if len(p[0].Tools) != 1 || p[0].Settings.MaxTokens != 0 || !strings.Contains(p[0].SystemText(), "- billing: Everything about invoices.") {
		t.Errorf("%+v", p[0])
	}
	if len(p[1].Tools) != 2 || p[1].Settings.MaxTokens != 7 || hooked != 2 || !strings.Contains(transcript(r.Conversation.Messages), "[Invoices need a VAT number.]") {
		t.Errorf("%+v %d", p[1], hooked)
	}
	if strings.Contains(p[1].SystemText(), "VAT") {
		t.Error("the model has read the instructions already")
	}
	// It forgets them when the conversation is shortened, but not what is loaded.
	h := append(r.Conversation.Messages, &llm.Response{Parts: []llm.ResponsePart{&llm.CompactionPart{Summary: "Billing."}}})
	m2 := at.Script(at.Text("ok"))
	run(t, a, "again", agent.Model(m2), agent.History(h))
	if p := m2.Prompts()[0]; len(p.Tools) != 2 || !strings.Contains(p.SystemText(), "VAT") {
		t.Errorf("%+v", p)
	}
}

func TestState(t *testing.T) {
	cart := "empty"
	add := tool.New("add", "", func(context.Context, struct{}) (string, error) { cart = "1 apple"; return "ok", nil })
	m := at.Script(at.Call("add", "{}"), at.Call("weather", `{"city":"x"}`), at.Text("ok"))
	a := mustNew[string](t, m, agent.Tools(add, tool.New("weather", "", weather)), agent.State("cart", func(context.Context) (string, error) { return cart, nil }))
	wantTranscript(t, run(t, a, "x").Conversation.Messages, `
		> user[x] state/cart[empty]
		< call_add({})
		> call_add=[ok] state/cart[1 apple]
		< call_weather({"city":"x"})
		> call_weather=[sunny in x]
		< text[ok]`)
}

func TestContinue(t *testing.T) {
	m := at.Script(at.Text("one"), at.Text("two"))
	a := mustNew[string](t, m, agent.SystemPrompt("sys"))
	r1 := run(t, a, "a")
	r2 := run(t, a, "b", agent.Continue(r1.Conversation))
	if r2.Conversation.ID != r1.Conversation.ID || r2.RunID == r1.RunID || r2.Conversation.Usage.Requests != 2 || r2.Usage.Requests != 1 || len(r2.Messages()) != 2 {
		t.Errorf("%+v", r2)
	}
	wantTranscript(t, r2.Conversation.Messages, `
		> system[sys] user[a]
		< text[one]
		> user[b]
		< text[two]`)
	// A history that ends with a response is already answered.
	if r := run(t, a, "", agent.Continue(r2.Conversation)); r.Output != "two" || r.Usage.Requests != 0 {
		t.Errorf("%+v", r)
	}
	// A crash after the tool results were stored: just go on.
	m = at.Script(at.Text("resumed"))
	h := llm.History{llm.UserText("x"), &llm.Response{Parts: []llm.ResponsePart{at.ToolCall("weather", `{"city":"Oslo"}`)}}}
	b := mustNew[string](t, m, agent.Tools(tool.New("weather", "", weather)))
	if r := run(t, b, "", agent.History(h)); r.Output != "resumed" || !strings.Contains(transcript(r.Conversation.Messages), "sunny in Oslo") {
		t.Errorf("%+v", r)
	}
	if _, err := b.Run(t.Context(), ""); err == nil || !strings.Contains(err.Error(), "nothing to respond to") {
		t.Error(err)
	}
}

func TestSuspendedResponseIsContinued(t *testing.T) {
	m := at.Script(at.Respond(&llm.Response{State: llm.Suspended, Parts: []llm.ResponsePart{&llm.TextPart{Text: "searching"}}}), at.Text("found"))
	r := run(t, mustNew[string](t, m), "x")
	wantTranscript(t, r.Conversation.Messages, `
		> user[x]
		<(suspended) text[searching]
		< text[found]`)
}

func TestTruncatedAndFiltered(t *testing.T) {
	cut := func(parts ...llm.ResponsePart) at.Step {
		return at.Respond(&llm.Response{Parts: parts, FinishReason: llm.FinishLength})
	}
	for name, m := range map[string]*at.Model{
		"call":     at.Script(cut(at.ToolCall("final_result", `{"name":"Os`))),
		"thinking": at.Script(cut(&llm.ThinkingPart{Text: "hm"})),
	} {
		if _, err := mustNew[City](t, m).Run(t.Context(), "x"); !errors.Is(err, agent.ErrTruncated) {
			t.Error(name, err)
		}
	}
	m := at.Script(at.Text(`{"name":"Os`))
	m = at.Script(cut(&llm.TextPart{Text: `{"name":"Os`}))
	if _, err := mustNew[City](t, m, agent.OutputMode(llm.OutputNative)).Run(t.Context(), "x"); !errors.Is(err, agent.ErrTruncated) {
		t.Error(err)
	}
	m = at.Script(at.Respond(&llm.Response{FinishReason: llm.FinishContentFilter}))
	if _, err := mustNew[string](t, m).Run(t.Context(), "x"); !errors.Is(err, llm.ErrContentFiltered) {
		t.Error(err)
	}
	m = at.Script(at.Respond(&llm.Response{}))
	if r := run(t, mustNew[string](t, m, agent.AllowEmpty()), "x"); r.Output != "" {
		t.Error(r.Output)
	}
}

func TestTimeoutAndCancel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := at.Func(func(ctx context.Context, _ *llm.Prompt) (*llm.Response, error) {
			<-ctx.Done()
			return nil, fmt.Errorf("sending request: %w", ctx.Err())
		})
		_, err := mustNew[string](t, m, agent.Timeout(time.Minute)).Run(t.Context(), "x")
		if !errors.Is(err, context.DeadlineExceeded) || !strings.Contains(err.Error(), "run timed out after 1m0s") {
			t.Error(err)
		}
		cause := errors.New("server shutting down")
		ctx, cancel := context.WithCancelCause(t.Context())
		time.AfterFunc(time.Second, func() { cancel(cause) })
		if _, err := mustNew[string](t, m).Run(ctx, "x"); !errors.Is(err, cause) {
			t.Error(err)
		}
	})
}

func TestMistakesAreFoundEarly(t *testing.T) {
	m := at.Script()
	for want, opt := range map[string]agent.Option{
		"name must consist of": agent.Tools(tool.New("bad name", "", weather)),
		"must be a struct":     agent.Tools(tool.New("x", "", func(context.Context, int) (int, error) { return 0, nil })),
		"nil dependency":       agent.Deps(nil),
		"nil tool set":         agent.Tools(nil),
		"cannot be used as":    agent.Output(agent.Variant[City]("", "")),
		"no kinds of output":   agent.Output(),
	} {
		if _, err := agent.New[string](m, opt); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("want %q, got %v", want, err)
		}
	}
	w := tool.New("weather", "", weather)
	if _, err := mustNew[string](t, m, agent.Tools(w, w)).Run(t.Context(), "x"); err == nil || !strings.Contains(err.Error(), "two tools are named weather") {
		t.Error(err)
	}
	if _, err := mustNew[string](t, nil).Run(t.Context(), "x"); err == nil || !strings.Contains(err.Error(), "no model") {
		t.Error(err)
	}
}

func TestAuto(t *testing.T) {
	type args struct {
		Count int    `json:"count" minimum:"3"`
		Unit  string `json:"unit" enum:"kg,lb"`
	}
	var got args
	f := tool.New("weigh", "", func(_ context.Context, in args) (string, error) { got = in; return "ok", nil })
	a := mustNew[City](t, at.Auto(), agent.Tools(f))
	run(t, a, "x")
	if got != (args{3, "kg"}) {
		t.Errorf("%+v", got)
	}
	if r := run(t, mustNew[string](t, at.Auto(), agent.Tools(f)), "x"); r.Output != "weigh: ok" {
		t.Error(r.Output)
	}
}

func TestConversions(t *testing.T) {
	a := mustNew[City](t, at.Auto(), agent.Name("cities"))
	if r := run(t, a.Any(), "x"); r.Output != (City{"a", "a"}) {
		t.Errorf("%#v", r.Output)
	}
	b, err := a.As[string]()
	if err != nil {
		t.Fatal(err)
	}
	if r := run(t, b, "x"); r.Output != "success (no tool calls)" || b.Name() != "cities" {
		t.Error(r.Output)
	}
}

func TestCallFromTool(t *testing.T) {
	outer := tool.New("outer", "", func(ctx context.Context, _ struct{}) (any, error) {
		if _, err := agent.RunFrom(ctx).Call(ctx, "weather", `{}`); err == nil {
			t.Error("invalid arguments accepted")
		}
		return agent.RunFrom(ctx).Call(ctx, "weather", `{"city":"Bergen"}`)
	})
	a := mustNew[string](t, at.Script(at.Call("outer", "{}"), at.Text("ok")), agent.Tools(outer, tool.New("weather", "", weather)))
	r := run(t, a, "x")
	if !strings.Contains(transcript(r.Conversation.Messages), "call_outer=[sunny in Bergen]") || r.Usage.ToolCalls != 3 {
		t.Error(transcript(r.Conversation.Messages), r.Usage)
	}
}

// A tool that calls two agents goes on with the one that has paused, and the
// second one starts anew.
func TestNestedTwice(t *testing.T) {
	ran := 0
	wipe := tool.New("wipe", "", func(context.Context, struct{}) (string, error) { ran++; return "wiped", nil }, tool.NeedsApproval())
	first := mustNew[string](t, at.Script(at.Call("wipe", `{}`), at.Text("first done")), agent.Name("first"), agent.Tools(wipe))
	model := at.Script(at.Text("second done"))
	second := mustNew[string](t, model, agent.Name("second"))
	both := tool.New("both", "", func(ctx context.Context, _ struct{}) (string, error) {
		a, err := first.Nested(ctx, "Go first.")
		if err != nil {
			return "", err
		}
		b, err := second.Nested(ctx, "Go second.")
		if err != nil {
			return "", err
		}
		return a.Output + ", " + b.Output, nil
	})
	outerModel := at.Script(at.Call("both", `{}`), at.Text("all done"))
	outer := mustNew[string](t, outerModel, agent.Name("outer"), agent.Tools(both))
	_, err := outer.Run(t.Context(), "Do both.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Calls) != 1 || p.Calls[0].Agent != "first" {
		t.Fatal(err)
	}
	r, err := outer.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	if err != nil || r.Output != "all done" || ran != 1 {
		t.Fatal(err, r, ran)
	}
	results := r.Conversation.Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart)
	if results.Text != "first done, second done" {
		t.Error(results.Text)
	}
	if u := model.Prompts()[0].Messages[0].(*llm.Request).Parts[0].(*llm.UserPart); u.Author != "agent outer" || u.Text() != "Go second." {
		t.Errorf("%+v", u)
	}
	if u := outerModel.Prompts()[0].Messages[0].(*llm.Request).Parts[0].(*llm.UserPart); u.Author != "" {
		t.Errorf("%+v", u)
	}
}

// Work in the background is finished when the run pauses, and its result waits
// for the next run.
func TestPauseWithBackgroundWork(t *testing.T) {
	start := tool.New("start", "", func(ctx context.Context, _ struct{}) (string, error) {
		run := agent.RunFrom(ctx)
		return "started", run.Go(ctx, func(ctx context.Context) error {
			select {
			case <-time.After(20 * time.Millisecond):
			case <-ctx.Done():
				return ctx.Err()
			}
			_, err := run.Enqueue(&llm.ContextPart{Source: "work", Text: "the result"})
			return err
		})
	})
	wipe := tool.New("wipe", "", func(context.Context, struct{}) (string, error) { return "wiped", nil }, tool.NeedsApproval())
	model := at.Script(at.Parts(at.ToolCall("start", `{}`), at.ToolCall("wipe", `{}`)), at.Text("done"))
	a := mustNew[string](t, model, agent.Tools(start, wipe))
	_, err := a.Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Conversation.Queued) != 1 {
		t.Fatalf("%v %+v", err, p)
	}
	if _, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()})); err != nil {
		t.Fatal(err)
	}
	last := model.Prompts()[1].Messages
	if !slices.ContainsFunc(last[len(last)-1].(*llm.Request).Parts, func(p llm.RequestPart) bool {
		c, ok := p.(*llm.ContextPart)
		return ok && c.Text == "the result"
	}) {
		t.Error("the model has not seen the result")
	}
}

// A run that is cancelled while it waits for background work has not succeeded,
// even if the work ends without an error.
func TestCancelWhileWaiting(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	start := tool.New("start", "", func(ctx context.Context, _ struct{}) (string, error) {
		return "started", agent.RunFrom(ctx).Go(ctx, func(ctx context.Context) error { cancel(); <-ctx.Done(); return nil })
	})
	_, err := mustNew[string](t, at.Script(at.Call("start", `{}`), at.Text("done")), agent.Tools(start)).Run(ctx, "Go.")
	if !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
}

type late struct{}

func (late) EventKind() string { return "late" }

func TestEventsAfterTheOutput(t *testing.T) {
	a := mustNew[string](t, at.Script(at.Text("done")), agent.Use(agent.Hooks{Run: func(ctx context.Context, next func(context.Context) error) error {
		err := next(ctx)
		agent.RunFrom(ctx).Emit(late{})
		return err
	}}))
	var kinds []string
	for ev := range a.Stream(t.Context(), "Go.").Events() {
		kinds = append(kinds, ev.EventKind())
	}
	if n := len(kinds); n < 2 || kinds[n-2] != "late" || kinds[n-1] != "run_finished" {
		t.Error(kinds)
	}
}

func TestLoaded(t *testing.T) {
	r, err := mustNew[string](t, at.Script(at.Parts(at.ToolCall("load_capability", `{"id":"b"}`), &llm.ToolCallPart{Tool: "load_capability", CallID: "2", Args: `{"id":"a"}`}), at.Text("ok")),
		agent.OnDemand("a", "", agent.Instructions("A.")), agent.OnDemand("b", "", agent.Instructions("B.")), agent.OnDemand("c", "", agent.Instructions("C."))).Run(t.Context(), "Go.")
	if err != nil || !slices.Equal(agent.Loaded(r.Conversation.Messages), []string{"a", "b"}) {
		t.Error(err, agent.Loaded(r.Conversation.Messages))
	}
}

func TestTooLong(t *testing.T) {
	tooLong := at.Fail(&llm.APIError{Kind: llm.ErrContextTooLong, Message: "too long"})
	var asked []string
	hook := func(name string, shorten bool) agent.Option {
		return agent.Use(agent.Hooks{TooLong: func(_ context.Context, h llm.History) (llm.History, error) {
			asked = append(asked, fmt.Sprint(name, len(h)))
			if !shorten || len(h) < 2 {
				return nil, nil
			}
			return h[1:], nil
		}})
	}
	h := llm.History{llm.User(llm.Text("one")), llm.User(llm.Text("two"))}
	m := at.Script(tooLong, tooLong, at.Text("ok"))
	r, err := agent.Must(agent.New[string](m, hook("a", false), hook("b", true))).Run(t.Context(), "three", agent.History(h))
	if err != nil || r.Output != "ok" {
		t.Fatal(err)
	}
	if want := []string{"a3", "b3", "a2", "b2"}; !slices.Equal(asked, want) {
		t.Errorf("asked %v, want %v", asked, want)
	}
	if n := len(r.Messages()); n != 2 {
		t.Errorf("the conversation has %d messages", n) // the change is permanent
	}
	// When nobody knows how to shorten it any more, the error stays.
	m = at.Script(tooLong, tooLong, tooLong)
	if _, err := agent.Must(agent.New[string](m, hook("a", true))).Run(t.Context(), "two", agent.History(h[:1])); !errors.Is(err, llm.ErrContextTooLong) || len(m.Prompts()) != 2 {
		t.Error(err, len(m.Prompts()))
	}
}

func TestWaitingBehindTools(t *testing.T) {
	wipe := tool.New("wipe", "", func(context.Context, struct{}) (string, error) { return "wiped", nil }, tool.NeedsApproval())
	call := func(name, id, args string) at.Step {
		return at.Parts(&llm.ToolCallPart{Tool: name, CallID: id, Args: args})
	}
	inner := agent.Must(agent.New[string](at.Script(call("wipe", "w", `{}`), at.Text("inner done")), agent.Tools(wipe)))
	middle := agent.Must(agent.New[string](at.Script(call("inner", "i", `{"prompt":"x"}`), at.Text("middle done")), agent.Tools(inner.Tool("inner", ""))))
	outer := agent.Must(agent.New[string](at.Script(call("middle", "m", `{"prompt":"x"}`), at.Text("done")), agent.Tools(middle.Tool("middle", ""))))
	_, err := outer.Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatal(err)
	}
	waiting := p.Conversation.Waiting()
	if len(waiting) != 1 || waiting[0].CallID != "m/i/w" || waiting[0].Tool != "wipe" || p.Calls[0].CallID != "m/i/w" {
		t.Fatalf("%+v", waiting)
	}
	if r, err := outer.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{"m/i/w": agent.Approve()})); err != nil || r.Output != "done" || len(r.Conversation.Waiting()) != 0 {
		t.Error(err)
	}
}

// What is hidden by shortening the conversation is told again at once.
func TestStateAfterShortening(t *testing.T) {
	compact := func(h llm.History) llm.History {
		last := len(h) - 1
		return slices.Concat(h[:last:last], llm.History{&llm.Response{Parts: []llm.ResponsePart{&llm.CompactionPart{Summary: "short"}}}, h[last]})
	}
	step := func(id string) at.Step { return at.Parts(&llm.ToolCallPart{Tool: "step", CallID: id, Args: `{}`}) }
	m := at.Script(step("1"), step("2"), at.Fail(&llm.APIError{Kind: llm.ErrContextTooLong}), step("3"), at.Text("done"))
	a := mustNew[string](t, m, agent.Tools(tool.New("step", "", func(context.Context, struct{}) (string, error) { return "ok", nil })),
		agent.State("mood", func(context.Context) (string, error) { return "good", nil }),
		agent.Use(agent.Hooks{
			History: func(_ context.Context, h llm.History) (llm.History, error) {
				if len(h) == 3 {
					return compact(h), nil
				}
				return h, nil
			},
			TooLong: func(_ context.Context, h llm.History) (llm.History, error) { return compact(h), nil },
		}))
	r := run(t, a, "Go.")
	var told []string
	for i, p := range m.Prompts() {
		for _, part := range p.Messages[len(p.Messages)-1].(*llm.Request).Parts {
			if c, ok := part.(*llm.ContextPart); ok {
				told = append(told, fmt.Sprint(i, " ", c.Text))
			}
		}
	}
	// First, after compacting, not in the request that is refused, but in the
	// shorter one after it; and not again.
	if want := []string{"0 good", "1 good", "3 good"}; !slices.Equal(told, want) {
		t.Errorf("told %q, want %q\n%s", told, want, transcript(r.Messages()))
	}
}

func TestCleanup(t *testing.T) {
	var log []string
	note := func(s string) func() { return func() { log = append(log, s) } }
	clean := func(s *agent.Setup) error {
		if run := s.Run(); run != nil {
			run.Cleanup(note("first added"))
		}
		return nil
	}
	work := tool.New("work", "", func(ctx context.Context, _ struct{}) (string, error) {
		r := agent.RunFrom(ctx)
		r.Cleanup(note("last added"))
		return "", r.Go(ctx, func(context.Context) error { time.Sleep(time.Millisecond); note("task")(); return nil })
	})
	run(t, mustNew[string](t, at.Script(at.Call("work", `{}`), at.Text("done")), clean, agent.Tools(work)), "Go.")
	if want := []string{"task", "last added", "first added"}; !slices.Equal(log, want) {
		t.Errorf("%q, want %q", log, want)
	}
	log = nil
	a := mustNew[string](t, at.Script(at.Text("done")), clean)
	if _, err := a.Run(t.Context(), "Go.", func(*agent.Setup) error { return errors.New("no") }); err == nil || len(log) != 1 {
		t.Error("nothing is cleaned up when the run cannot begin:", err, log)
	}
}
