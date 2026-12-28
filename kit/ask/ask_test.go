package ask_test

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/llm"
)

const two = `{"questions":[
	{"header":"Database","question":"Which one?","options":[{"label":"Postgres","description":"Known."},{"label":"SQLite"}]},
	{"header":"Regions","question":"Where?","several":true,"options":[{"label":"Oslo"},{"label":"Rome"},{"label":"Lima"}]}]}`

func result(h llm.History, n int) *llm.ToolResultPart {
	return h[n].(*llm.Request).Parts[0].(*llm.ToolResultPart)
}

func TestAnswer(t *testing.T) {
	full := ask.Reply{Answers: []ask.Answer{
		{Header: "Regions", Chosen: []string{"Rome", "Oslo"}, Files: []*llm.File{llm.Data([]byte("x"), "image/png")}},
		{Header: "Database", Text: "MariaDB", Note: "Version 11."},
	}}
	other := ask.Reply{From: "The planner", Answers: []ask.Answer{{Header: "Database", Chosen: []string{"SQLite"}}, {Header: "Regions", Chosen: []string{"Lima"}}}}
	for want, reply := range map[string]ask.Reply{
		`{"answers":[{"header":"Database","text":"MariaDB","note":"Version 11."},{"header":"Regions","chosen":["Rome","Oslo"],"attached_files":1}]}`: full,
		`{"answered_by":"The planner, not the user","answers":[{"header":"Database","chosen":["SQLite"]},{"header":"Regions","chosen":["Lima"]}]}`:   other,
		`The user has declined to answer. Go on without an answer, or ask differently if it is essential.`:                                           {Declined: true},
		`The planner has declined to answer. Go on without an answer, or ask differently if it is essential.`:                                        {Declined: true, From: "The planner"},
	} {
		// Answered while the run waits.
		m := at.Script(at.Call(ask.ToolName, two), at.Text("ok"))
		var events []string
		var got ask.Questions
		a := agent.Must(agent.New[string](m, ask.User(ask.Config{Answer: func(ctx context.Context, q ask.Questions) (ask.Reply, error) {
			got = q
			return reply, nil
		}}), agent.OnEvent(func(_ context.Context, ev agent.Event) {
			switch ev := ev.(type) {
			case *ask.Asked, *ask.Answered:
				events = append(events, ev.EventKind())
			}
		})))
		r, err := a.Run(t.Context(), "x")
		if err != nil {
			t.Fatal(err)
		}
		if res := result(r.Conversation.Messages, 2); res.Text != want || len(res.Files) != len(reply.Answers)-1 && len(reply.Answers) > 0 && reply.From == "" {
			t.Errorf("%s %v", res.Text, res.Files)
		}
		if got.ID == "" || len(got.List) != 2 || !got.List[1].Several || fmt.Sprint(events) != "[asked answered]" {
			t.Errorf("%+v %v", got, events)
		}

		// Answered later.
		m = at.Script(at.Call(ask.ToolName, two), at.Text("ok"))
		a = agent.Must(agent.New[string](m, ask.User(ask.Config{Guide: "Ask."})))
		_, err = a.Run(t.Context(), "x")
		p, ok := errors.AsType[*agent.Paused](err)
		if !ok {
			t.Fatal(err)
		}
		q, err := ask.From(p.Calls[0])
		if err != nil || q.ID != got.ID && len(q.List) != 2 {
			t.Fatal(err)
		}
		d, err := q.Decide(reply)
		if err != nil {
			t.Fatal(err)
		}
		r, err = a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{q.ID: d}))
		if err != nil {
			t.Fatal(err)
		}
		if res := result(r.Conversation.Messages, 2); res.Text != want {
			t.Error(res.Text)
		}
		if s := m.Prompts()[0].SystemText(); s != "Ask." {
			t.Error(s)
		}
	}
	if _, err := ask.From(agent.PendingCall{Tool: "rm"}); err == nil {
		t.Error("a call of another tool")
	}
}

func TestNoAnswer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := at.Script(at.Call(ask.ToolName, two), at.Text("ok"))
		a := agent.Must(agent.New[string](m, ask.User(ask.Config{Timeout: time.Minute, Answer: func(ctx context.Context, q ask.Questions) (ask.Reply, error) {
			<-ctx.Done()
			return ask.Reply{}, ctx.Err()
		}})))
		r, err := a.Run(t.Context(), "x")
		if err != nil {
			t.Fatal(err)
		}
		if res := result(r.Conversation.Messages, 2); !strings.Contains(res.Text, "in time") {
			t.Error(res.Text)
		}
	})
	for _, answer := range []func(context.Context, ask.Questions) (ask.Reply, error){
		func(context.Context, ask.Questions) (ask.Reply, error) { return ask.Reply{}, errors.New("no terminal") },
		func(context.Context, ask.Questions) (ask.Reply, error) { return ask.Reply{}, nil }, // answers nothing
	} {
		a := agent.Must(agent.New[string](at.Script(at.Call(ask.ToolName, two)), ask.User(ask.Config{Answer: answer})))
		if _, err := a.Run(t.Context(), "x"); err == nil {
			t.Error("no error")
		}
	}
	if _, err := agent.New[string](at.Script(), ask.User(ask.Config{Timeout: 1})); err == nil {
		t.Error("a timeout without Answer")
	}
}

func quote(s string) string {
	data, _ := jsontext.AppendQuote(nil, s)
	return string(data)
}

func TestBadQuestions(t *testing.T) {
	q := func(header, text, label, description string) string {
		return fmt.Sprintf(`{"questions":[{"header":"A","question":"?","options":[{"label":"x"},{"label":"y"}]},{"header":%s,"question":%s,"options":[{"label":"x"},{"label":%s,"description":%s}]}]}`, quote(header), quote(text), quote(label), quote(description))
	}
	for want, args := range map[string]string{
		"two questions have":  q("a", "?", "y", ""),
		"twice":               q("B", "?", "X", ""),
		"must be plain text":  q("B\nC", "?", "y", ""),
		"must be plain":       q("B", "\u001b[2J", "y", ""),
		"options of":          q("B", "?", "y\u202e", ""),
		"the labels a single": q("B", "?", " ", ""),
		"25":                  q(strings.Repeat("B", 26), "?", "y", ""),
		"questions":           `{"questions":[]}`,
	} {
		m := at.Script(at.Call(ask.ToolName, args), at.Text("ok"))
		r, err := agent.Must(agent.New[string](m, ask.User(ask.Config{}))).Run(t.Context(), "x")
		if err != nil {
			t.Error(want, err)
			continue
		}
		if res := result(r.Conversation.Messages, 2); res.Outcome != llm.Retried || !strings.Contains(strings.ToLower(res.Text), want) {
			t.Errorf("%s: %s", want, res.Text)
		}
	}
}

func TestBadReplies(t *testing.T) {
	q := ask.Questions{List: []ask.Question{{Header: "A", Text: "?", Options: []ask.Option{{Label: "x"}, {Label: "y"}}}, {Header: "B", Several: true, Options: []ask.Option{{Label: "x"}, {Label: "y"}}}}}
	fine := ask.Answer{Header: "B", Chosen: []string{"x", "y"}}
	for want, r := range map[string]ask.Reply{
		"":                   {Answers: []ask.Answer{fine, {Header: "A", Text: "two\nlines"}}},
		"no answer to \"A\"": {Answers: []ask.Answer{fine}},
		"no question":        {Answers: []ask.Answer{{Header: "C", Text: "x"}}},
		"two answers":        {Answers: []ask.Answer{fine, fine}},
		"control":            {Answers: []ask.Answer{{Header: "A", Text: "\x1b[2J"}}},
		"needs either":       {Answers: []ask.Answer{{Header: "A", Text: " "}}},
		"either options":     {Answers: []ask.Answer{{Header: "A", Text: "z", Chosen: []string{"x"}}}},
		"only one":           {Answers: []ask.Answer{{Header: "A", Chosen: []string{"x", "y"}}}},
		"not among":          {Answers: []ask.Answer{{Header: "A", Chosen: []string{"z"}}}},
		"chosen twice":       {Answers: []ask.Answer{{Header: "B", Chosen: []string{"x", "x"}}}},
		"neither data":       {Answers: []ask.Answer{{Header: "A", Text: "z", Files: []*llm.File{{URL: "http://10.0.0.1/", Download: true}}}}},
		"nor a web address":  {Answers: []ask.Answer{{Header: "A", Text: "z", Files: []*llm.File{{URL: "file:///etc/passwd"}}}}},
		"or asks":            {Answers: []ask.Answer{{Header: "A", Text: "z", Files: []*llm.File{llm.Upload("openai", "file-1")}}}},
		"declines":           {Declined: true, Answers: []ask.Answer{fine}},
		"not a name":         {Declined: true, From: "x\n"},
	} {
		err := q.Check(r)
		if (err == nil) != (want == "") || err != nil && !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", want, err)
		}
		if _, derr := q.Decide(r); (derr == nil) != (err == nil) {
			t.Error(derr)
		}
	}
}
