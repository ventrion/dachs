package ui_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// broken is a model whose stream fails after some events.
type broken struct {
	*agenttest.Model
	events []llm.StreamEvent
}

func (b broken) Stream(context.Context, *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		for _, ev := range b.events {
			if !yield(ev, nil) {
				return
			}
		}
		yield(nil, errors.New("connection lost"))
	}
}

// trace writes the events that matter for a client, one per line.
func trace(events iter.Seq[agent.Event]) string {
	var b strings.Builder
	part := func(p llm.ResponsePart) string {
		switch p := p.(type) {
		case *llm.TextPart:
			return "text " + p.Text
		case *llm.ThinkingPart:
			return "thinking " + p.Text
		case *llm.ToolCallPart:
			return p.CallID + " " + p.Tool + p.Args
		case *llm.NativeCallPart:
			return p.CallID + " " + p.Tool + p.Args
		}
		return fmt.Sprintf("%T", p)
	}
	for ev := range events {
		switch ev := ev.(type) {
		case *llm.PartEnd:
			fmt.Fprintf(&b, "end %s\n", part(ev.Part))
		case *agent.ToolStarted:
			fmt.Fprintf(&b, "started %s %s%s\n", ev.CallID, ev.Tool, ev.Args)
		case *agent.ToolFinished:
			fmt.Fprintf(&b, "finished %s %s: %s\n", ev.Result.CallID, ev.Result.Outcome, ev.Result.Text)
		case *ui.End:
			var ids []string
			for _, c := range ev.Waiting {
				ids = append(ids, c.CallID)
			}
			fmt.Fprintf(&b, "done %v %v\n", ids, ev.Err)
		}
	}
	return b.String()
}

func TestEventsAfterFailure(t *testing.T) {
	m := broken{agenttest.Script(), []llm.StreamEvent{
		&llm.PartStart{Index: 0, Part: &llm.ThinkingPart{Text: "H"}}, &llm.PartDelta{Index: 0, Thinking: "m"},
		&llm.PartStart{Index: 1, Part: &llm.TextPart{Text: "Let"}}, &llm.PartDelta{Index: 1, Text: " me"},
		&llm.PartStart{Index: 2, Part: &llm.ToolCallPart{Tool: "look", CallID: "1", Args: "{"}}, &llm.PartDelta{Index: 2, Args: `"a`},
		&llm.PartStart{Index: 3, Part: &llm.NativeCallPart{Tool: "web_search", CallID: "2"}}, &llm.PartDelta{Index: 3, Args: `{}`},
		&llm.PartStart{Index: 4, Part: &llm.ToolCallPart{Tool: "hidden", CallID: "3"}}, &llm.PartDelta{Index: 4, Args: `secret`},
	}}
	o := &ui.Options{Visibility: func(name string) ui.Visibility {
		if name == "hidden" {
			return ui.Private
		}
		return ui.Public
	}}
	got := trace(o.Events(&ui.Turn{}, build(t, m).Stream(t.Context(), "Hi")))
	want := `end thinking Hm
end text Let me
end 1 look{"a
end 2 web_search{}
finished 1 aborted: The tool call was interrupted before it returned a result.
done [] `
	if !strings.HasPrefix(got, want) || !strings.Contains(got, "connection lost") {
		t.Errorf("\n got %s\nwant %s", got, want)
	}
}

func TestEventsOfEveryCall(t *testing.T) {
	type answer struct {
		Text string `json:"text"`
	}
	look := tool.New("look", "Looks.", func(context.Context, struct{}) (string, error) { return "seen", nil })
	m := agenttest.Script(
		agenttest.Call("unknown", "{}"),
		agenttest.Parts(agenttest.ToolCall("look", "{}"), agenttest.ToolCall("final_result", `{"text":"ok"}`)))
	a, err := agent.New[answer](m, agent.Tools(look), agent.End(agent.EndEarly))
	if err != nil {
		t.Fatal(err)
	}
	got := trace((&ui.Options{Visibility: func(string) ui.Visibility { return ui.Redacted }}).Events(&ui.Turn{}, a.Stream(t.Context(), "Hi")))
	want := `end call_unknown unknown{}
finished call_unknown retried: [REDACTED]
end call_look look{}
end call_final_result final_result{"text":"ok"}
finished call_look skipped: [REDACTED]
started call_final_result final_result{"text":"ok"}
finished call_final_result : Final result processed.
done [] <nil>
`
	if got != want {
		t.Errorf("\n got %s\nwant %s", got, want)
	}
}

func TestEventsOfNestedApproval(t *testing.T) {
	del := tool.New("delete", "Deletes.", func(context.Context, struct{}) (string, error) { return "deleted", nil }, tool.NeedsApproval())
	inner := build(t, agenttest.Script(agenttest.Call("delete", "{}"), agenttest.Text("gone")), agent.Name("clerk"), agent.Tools(del))
	middle := build(t, agenttest.Script(agenttest.Call("clerk", `{"prompt":"x"}`), agenttest.Text("told")), agent.Tools(inner.Tool("clerk", "Asks.")))
	a := build(t, agenttest.Script(agenttest.Call("boss", `{"prompt":"x"}`), agenttest.Text("Done")), agent.Tools(middle.Tool("boss", "Asks.")))
	for _, v := range []ui.Visibility{ui.Public, ui.Private} {
		o := &ui.Options{Chats: &chat.Store{Data: &store.Memory{}}, Visibility: func(string) ui.Visibility { return v }}
		run := func(turn *ui.Turn) string {
			opt, err := o.Start(httptest.NewRequest("POST", "/", nil), turn)
			if err != nil {
				t.Fatal(err)
			}
			return trace(o.Events(turn, a.Stream(t.Context(), "", opt)))
		}
		got := run(&ui.Turn{Chat: "c", Messages: llm.History{llm.UserText("Go")}})
		const id = "call_boss/call_clerk/call_delete"
		if want := "end " + id + " delete{}\ndone [" + id + "] <nil>\n"; !strings.HasSuffix(got, want) {
			t.Errorf("\n got %s\nwant %s", got, want)
		}
		got = run(&ui.Turn{Chat: "c", Answers: map[string]ui.Answer{id: {Decision: agent.Approve()}}})
		result := "deleted"
		if v == ui.Private {
			result = ui.RedactedText
		}
		if want := "started " + id + " delete{}\nfinished " + id + " : " + result + "\n"; !strings.Contains(got, want) || !strings.HasSuffix(got, "end text Done\ndone [] <nil>\n") {
			t.Errorf("\n got %s\nwant %s", got, want)
		}
		// Script models are used up after one round, so build new ones.
		inner = build(t, agenttest.Script(agenttest.Call("delete", "{}"), agenttest.Text("gone")), agent.Name("clerk"), agent.Tools(del))
		middle = build(t, agenttest.Script(agenttest.Call("clerk", `{"prompt":"x"}`), agenttest.Text("told")), agent.Tools(inner.Tool("clerk", "Asks.")))
		a = build(t, agenttest.Script(agenttest.Call("boss", `{"prompt":"x"}`), agenttest.Text("Done")), agent.Tools(middle.Tool("boss", "Asks.")))
	}
}

func TestReadLimits(t *testing.T) {
	o := &ui.Options{MaxBytes: 10}
	for body, want := range map[string]int{`{"a":1}`: 0, `{"a":1234567}`: 413, `{"a":1,`: 400, `{"a":1,"a":2}`: 413, `{"a":"b"}`: 400} {
		r := httptest.NewRequest("POST", "/", strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		var v struct {
			A int `json:"a"`
		}
		if got := status(o.Read(httptest.NewRecorder(), r, &v)); got != want {
			t.Errorf("%s: status %d, want %d", body, got, want)
		}
	}
	if got := status(o.Read(httptest.NewRecorder(), httptest.NewRequest("GET", "/", nil), nil)); got != 405 {
		t.Errorf("GET: %d", got)
	}
}
