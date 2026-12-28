package team_test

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
	"github.com/ventrion/dachs/kit/team"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func delegate(who, task, more string) *llm.ToolCallPart {
	p := at.ToolCall("delegate_task", fmt.Sprintf(`{"agent":%q,"task":%q%s}`, who, task, more))
	p.CallID = "call_" + who + "_" + task
	return p
}

func call(name, id, args string) *llm.ToolCallPart {
	return &llm.ToolCallPart{Tool: name, CallID: id, Args: args}
}

func member(name string, m llm.Model, opts ...agent.Option) *agent.Agent[any] {
	return agent.Must(agent.New[any](m, append([]agent.Option{agent.Name(name), agent.Description("Is good at " + name + ".")}, opts...)...))
}

func lead(t *testing.T, m llm.Model, c team.Config, opts ...agent.Option) *agent.Agent[string] {
	t.Helper()
	a, err := agent.New[string](m, append([]agent.Option{agent.Name("lead"), team.Delegate(c)}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// slowly is a script whose answers take a second, so that the order in which
// things happen is certain in a synctest bubble.
func slowly(steps ...at.Step) *at.Model {
	for i, step := range steps {
		steps[i] = func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			time.Sleep(time.Second)
			return step(ctx, p)
		}
	}
	return at.Script(steps...)
}

// last returns what the model was told last, as text.
func last(p *llm.Prompt) string {
	var b strings.Builder
	for _, p := range p.Messages[len(p.Messages)-1].(*llm.Request).Parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			fmt.Fprintf(&b, "[%s%s] %s\n", p.CallID, p.Outcome, p.Text)
		case *llm.ContextPart:
			fmt.Fprintf(&b, "<%s> %s\n", p.Source, p.Text)
		case *llm.UserPart:
			fmt.Fprintf(&b, "%s: %s\n", p.Author, p.Text())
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

func TestDelegate(t *testing.T) {
	worker, fast := at.Script(at.Text("42")), at.Script(at.Text("43"))
	m := at.Script(
		at.Parts(delegate("math", "Compute.", ""), delegate("math", "Again.", `,"model":"fast"`)),
		at.Parts(delegate("math", "Once more.", "")),
		at.Text("done"),
	)
	a := lead(t, m, team.Config{
		Members: []team.Member{{Agent: member("math", worker), MaxTasks: 2, Options: []agent.Option{agent.Instructions("Be exact.")}}, {Agent: member("other", worker), Name: "poet", Description: "Writes\npoems."}},
		Models:  []team.Choice{{Name: "fast", Model: fast, Use: "simple things"}},
		Guide:   "Delegate a lot.",
	})
	var nested int
	s := a.Stream(t.Context(), "Go.")
	for ev := range s.Events() {
		if _, ok := ev.(*agent.Nested); ok {
			nested++
		}
	}
	r, err := s.Result()
	if err != nil || r.Output != "done" || nested == 0 || r.Usage.Requests != 5 {
		t.Fatal(err, r, nested)
	}
	first := m.Prompts()[0]
	var text string
	for _, i := range first.Instructions {
		text += i.Text
	}
	contains(t, text, "- math: Is good at math.\n", "- poet: Writes poems.\n", "- fast: simple things\n", "Delegate a lot.")
	if strings.Contains(text, "background") || len(first.Tools) != 1 {
		t.Error("tasks cannot be managed here:", text)
	}
	if s := first.Tools[0].Parameters.String(); !strings.Contains(s, `["math","poet"]`) || strings.Contains(s, "background") {
		t.Error(s)
	}
	contains(t, last(m.Prompts()[1]), "42", "43")
	contains(t, last(m.Prompts()[2]), "failed] math takes no more than 2 tasks")
	p := worker.Prompts()[0]
	contains(t, last(p), "agent lead: Compute.")
	contains(t, p.Instructions[0].Text+p.Instructions[1].Text, "comes from another agent", "Be exact.")
}

func TestConfig(t *testing.T) {
	m := at.Script()
	ok := team.Member{Agent: member("a", m)}
	for want, c := range map[string]team.Config{
		"nobody":             {},
		"has no agent":       {Members: []team.Member{{}}},
		"has no name":        {Members: []team.Member{{Agent: agent.Must(agent.New[any](m))}}},
		"has no description": {Members: []team.Member{{Agent: agent.Must(agent.New[any](m, agent.Name("x")))}}},
		"two members":        {Members: []team.Member{ok, ok}},
		"a name and a model": {Members: []team.Member{ok}, Models: []team.Choice{{Name: "x"}}},
		"if there is a Desk": {Members: []team.Member{ok}, Manage: &team.Manage{Detach: true}},
	} {
		if _, err := agent.New[string](m, team.Delegate(c)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", want, err)
		}
	}
}

func TestFailures(t *testing.T) {
	broken := errors.New("broken")
	hang := at.Func(func(ctx context.Context, _ *llm.Prompt) (*llm.Response, error) { <-ctx.Done(); return nil, ctx.Err() })
	busy := func() llm.Model {
		return at.Func(func(context.Context, *llm.Prompt) (*llm.Response, error) {
			return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Halfway."}, at.ToolCall("noop", `{}`)}}, nil
		})
	}
	noop := agent.Tools(tool.New("noop", "", func(context.Context, struct{}) (string, error) { return "", nil }))
	for _, managed := range []bool{false, true} {
		for name, c := range map[string]struct {
			m       llm.Model
			opts    []agent.Option
			contain bool
			tells   string // the model
			fails   any    // the run
			lead    []agent.Option
		}{
			"limit":           {m: busy(), opts: []agent.Option{noop, agent.Limit(agent.Limits{Requests: 2})}, tells: "limit of 2 requests. The last it has said:\n\nHalfway."},
			"limit of caller": {m: busy(), opts: []agent.Option{noop}, fails: new(*agent.LimitError), lead: []agent.Option{agent.Limit(agent.Limits{Requests: 3})}},
			"time":            {m: hang, opts: []agent.Option{agent.Timeout(time.Second)}, tells: "run out of time"},
			"time of caller":  {m: hang, fails: context.DeadlineExceeded, lead: []agent.Option{agent.Timeout(time.Second)}},
			"error":           {m: at.Script(at.Fail(broken)), fails: broken},
			"contained":       {m: at.Script(at.Fail(broken)), contain: true, tells: "technical reason"},
		} {
			t.Run(fmt.Sprint(name, " managed=", managed), func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) {
					m := at.Script(at.Parts(delegate("w", "Work.", "")), at.Text("done"))
					conf := team.Config{Members: []team.Member{{Agent: member("w", c.m, c.opts...)}}, Contain: c.contain}
					if managed {
						conf.Manage = &team.Manage{}
					}
					_, err := lead(t, m, conf, c.lead...).Run(t.Context(), "Go.")
					switch want := c.fails.(type) {
					case nil:
						if err != nil {
							t.Fatal(err)
						}
						contains(t, last(m.Prompts()[1]), "failed]", c.tells)
					case error:
						if !errors.Is(err, want) {
							t.Error(err)
						}
					default:
						if !errors.As(err, want) {
							t.Error(err)
						}
					}
				})
			})
		}
	}
}

func TestApproval(t *testing.T) {
	wipe := func(n *int) agent.Option {
		return agent.Tools(tool.New("wipe", "", func(context.Context, struct{}) (string, error) { *n++; return "wiped", nil }, tool.NeedsApproval()))
	}
	for name, manage := range map[string]*team.Manage{"plain": nil, "managed": {}, "detached": {Detach: true, Desk: &team.Desk{}}} {
		t.Run(name, func(t *testing.T) {
			ran := 0
			w := member("w", at.Script(at.Call("wipe", `{}`), at.Text("it is wiped")), wipe(&ran))
			m := at.Script(at.Parts(delegate("w", "Wipe.", "")), at.Text("done"))
			a := lead(t, m, team.Config{Members: []team.Member{{Agent: w}}, Manage: manage})
			_, err := a.Run(t.Context(), "Go.")
			p, ok := errors.AsType[*agent.Paused](err)
			if !ok || len(p.Calls) != 1 || p.Calls[0].Tool != "wipe" || p.Calls[0].Agent != "w" || ran != 0 {
				t.Fatal(err, p)
			}
			r, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
			if err != nil || ran != 1 || r.Output != "done" {
				t.Fatal(err, ran)
			}
			contains(t, last(m.Prompts()[1]), "it is wiped")
		})
	}
	// In another process, nothing is known about the task, but the agent goes on
	// where it was.
	ran := 0
	model, m := at.Script(at.Call("wipe", `{}`), at.Text("it is wiped")), at.Script(at.Parts(delegate("w", "Wipe.", "")), at.Text("done"))
	build := func() *agent.Agent[string] {
		return lead(t, m, team.Config{Members: []team.Member{{Agent: member("w", model, wipe(&ran))}}, Manage: &team.Manage{}})
	}
	_, err := build().Run(t.Context(), "Go.")
	p, _ := errors.AsType[*agent.Paused](err)
	if _, err := build().Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()})); err != nil || ran != 1 {
		t.Error(err, ran)
	}
}

// idOf finds the ID of a task in what the model was told.
func idOf(text string) string {
	_, after, _ := strings.Cut(text, "ID of the task is ")
	id, _, _ := strings.Cut(after, ".")
	return id
}

func TestBackground(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		look := tool.New("look", "", func(context.Context, struct{}) (string, error) { time.Sleep(time.Minute); return "seen", nil })
		worker := at.Script(at.Parts(&llm.TextPart{Text: "I am looking."}, at.ToolCall("look", `{}`)), at.Text("found it"))
		var id string
		m := at.Script(
			at.Parts(delegate("w", "Search.", `,"background":true`)),
			func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				id = idOf(last(p))
				time.Sleep(30 * time.Second)
				return &llm.Response{Parts: []llm.ResponsePart{call("check_tasks", "1", `{}`), call("message_task", "2", `{"task_id":"`+id+`","message":"Hurry."}`), call("check_tasks", "3", `{"task_id":"`+id+`"}`)}}, nil
			},
			at.Text("I am waiting."),
			at.Text("done"),
		)
		var changes []string
		a := lead(t, m, team.Config{Members: []team.Member{{Agent: member("w", worker, agent.Tools(look))}}, Manage: &team.Manage{}})
		s := a.Stream(t.Context(), "Go.")
		for ev := range s.Events() {
			if c, ok := ev.(*team.TaskChanged); ok {
				changes = append(changes, c.Task.Agent+" "+string(c.Task.Status))
			}
		}
		r, err := s.Result()
		if err != nil || r.Output != "done" || r.Usage.Requests != 6 {
			t.Fatal(err, r)
		}
		if !slices.Equal(changes, []string{"w running", "w done"}) {
			t.Error(changes)
		}
		contains(t, last(m.Prompts()[2]), `"status":"running"`, `"time":"30s"`, `"steps":1`, `"said":"I am looking."`, `"doing":["look {}"]`, "reads it before its next step")
		contains(t, last(m.Prompts()[3]), "<task> Task "+id+` (w, "Search.") is done. The answer:`, "found it")
		contains(t, last(worker.Prompts()[1]), "seen", "agent lead: Hurry.")
	})
}

func TestQuestions(t *testing.T) { synctest.Test(t, testQuestions) }

func testQuestions(t *testing.T) {
	worker := slowly(at.Call("ask_back", `{"question":"Which one?"}`), at.Text("took the red one"), at.Text("and painted it"))
	var id string
	m := at.Script(
		at.Parts(delegate("w", "Take one.", "")),
		func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			contains(t, last(p), "the agent asks:\n\nWhich one?")
			_, id, _ = strings.Cut(last(p), "In task ")
			id, _, _ = strings.Cut(id, " ")
			return at.Parts(call("message_task", "1", `{"task_id":"`+id+`","message":"The red one."}`))(nil, nil)
		},
		at.Text("waiting"),
		func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			contains(t, last(p), "is done. The answer:\n\ntook the red one")
			return at.Parts(call("message_task", "2", `{"task_id":"`+id+`","message":"Paint it."}`), call("message_task", "3", `{"task_id":"`+id+`"}`), call("message_task", "4", `{"task_id":"nope","message":"x"}`))(nil, nil)
		},
		at.Text("waiting"),
		at.Text("done"),
	)
	a := lead(t, m, team.Config{Members: []team.Member{{Agent: member("w", worker)}}, Manage: &team.Manage{}})
	if r, err := a.Run(t.Context(), "Go."); err != nil || r.Output != "done" {
		t.Fatal(err)
	}
	contains(t, last(m.Prompts()[4]), "3retried] There is no message.", "4failed] There is no task")
	contains(t, last(m.Prompts()[5]), "and painted it")
	contains(t, last(worker.Prompts()[1]), "The red one.")
	contains(t, last(worker.Prompts()[2]), "agent lead: Paint it.")
	if n := len(worker.Prompts()[2].Messages); n != 5 {
		t.Error("the agent does not know what it has done:", n)
	}
}

func TestBlockedInBackground(t *testing.T) { synctest.Test(t, testBlockedInBackground) }

func testBlockedInBackground(t *testing.T) {
	ran := 0
	wipe := tool.New("wipe", "", func(context.Context, struct{}) (string, error) { ran++; return "wiped", nil }, tool.NeedsApproval())
	worker := slowly(at.Call("wipe", `{}`), at.Text("it is wiped"))
	m := at.Script(
		at.Parts(delegate("w", "Wipe.", `,"background":true`)),
		at.Text("waiting"),
		func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			contains(t, last(p), "cannot go on. The user has to decide about: wipe {}.")
			_, id, _ := strings.Cut(last(p), "Task ")
			return at.Parts(call("message_task", "1", `{"task_id":"`+id[:8]+`"}`))(nil, nil)
		},
		at.Text("done"),
	)
	a := lead(t, m, team.Config{Members: []team.Member{{Agent: member("w", worker, agent.Tools(wipe))}}, Manage: &team.Manage{}})
	_, err := a.Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Calls) != 1 || p.Calls[0].Tool != "wipe" {
		t.Fatal(err)
	}
	if r, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()})); err != nil || r.Output != "done" || ran != 1 {
		t.Fatal(err, ran)
	}
	contains(t, last(m.Prompts()[3]), "it is wiped")
}

func TestAfterAndStop(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		hang := at.Func(func(ctx context.Context, _ *llm.Prompt) (*llm.Response, error) { <-ctx.Done(); return nil, ctx.Err() })
		var id string
		m := at.Script(
			at.Parts(delegate("w", "Wait.", "")),
			func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				contains(t, last(p), "This takes longer.")
				id = idOf(last(p))
				return at.Parts(delegate("w", "Second.", ""))(nil, nil)
			},
			func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				contains(t, last(p), "failed] 1 tasks are being worked on")
				return at.Parts(call("stop_task", "1", `{"task_id":"`+id+`"}`))(nil, nil)
			},
			at.Text("done"),
		)
		a := lead(t, m, team.Config{Members: []team.Member{{Agent: member("w", hang, agent.Timeout(time.Hour))}}, Manage: &team.Manage{After: time.Minute, Max: 1}})
		start := time.Now()
		if _, err := a.Run(t.Context(), "Go."); err != nil {
			t.Fatal(err)
		}
		contains(t, last(m.Prompts()[3]), "[1] Stopped.")
		if d := time.Since(start); d != time.Minute {
			t.Error(d)
		}
	})
}

func TestCreate(t *testing.T) {
	m := at.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		if a := p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart); a.Author != "" {
			return at.Text("I read: "+a.Text())(nil, nil)
		}
		switch len(p.Messages) {
		case 1:
			return at.Parts(delegate("critic", "Too early.", ""), call("create_agent", "1", `{"name":"critic","instructions":"You find flaws."}`), delegate("critic", "Read this.", ""),
				call("create_agent", "2", `{"name":"critic","instructions":"x"}`), call("create_agent", "3", `{"name":"second","instructions":"x"}`), call("create_agent", "4", `{"name":"","instructions":"x"}`))(nil, nil)
		case 3:
			return at.Text(last(p))(nil, nil)
		}
		return at.Parts(delegate("critic", "Later.", ""))(nil, nil)
	})
	a := lead(t, m, team.Config{Create: &team.Create{Max: 1}})
	r, err := a.Run(t.Context(), "Go.")
	if err != nil {
		t.Fatal(err)
	}
	contains(t, r.Output, `retried] There is no agent "critic". There are: none yet.`, "I read: You find flaws.\n\nRead this.", "There is an agent critic already", "more than 1 agents", "needs a name and instructions")
	// It is still there in the next run.
	m2 := at.Script(at.Parts(delegate("critic", "Later.", "")), at.Text("too long"), at.Text("done"))
	if r, err = a.Run(t.Context(), "Go on.", agent.Continue(r.Conversation), agent.Model(m2)); err != nil || r.Output != "done" {
		t.Fatal(err)
	}
	contains(t, last(m2.Prompts()[2]), "too long")
}

func TestDetach(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		db := &store.Memory{}
		news := make(chan team.Task, 10)
		desk := &team.Desk{Store: db, Changed: func(_ context.Context, tk team.Task) {
			if tk.Unread {
				news <- tk
			}
		}}
		slow := at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			select {
			case <-time.After(time.Hour):
				return at.Text("found: "+last(p))(nil, nil)
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		})
		m := at.Script(at.Parts(delegate("w", "Search.", `,"background":true`)), at.Text("I will tell you."), at.Text("It is there."),
			at.Parts(delegate("w", "More.", `,"background":true`)), at.Text("bye"))
		conf := team.Config{Members: []team.Member{{Agent: member("w", slow)}}, Manage: &team.Manage{Detach: true, Desk: desk}}
		a := lead(t, m, conf)
		start := time.Now()
		r, err := a.Run(t.Context(), "Go.")
		if err != nil || r.Output != "I will tell you." || time.Since(start) != 0 {
			t.Fatal(err, r, time.Since(start))
		}
		tasks, err := desk.Tasks(t.Context(), r.Conversation.ID)
		if err != nil || len(tasks) != 1 || tasks[0].Status != team.Running {
			t.Fatal(err, tasks)
		}
		time.Sleep(time.Second)
		if !desk.Send(tasks[0], llm.Text("The user says hello.")) {
			t.Error("not sent")
		}
		if desk.Background(tasks[0]) {
			t.Error("nobody waits for it")
		}
		done := <-news // two requests, since the message came after the first
		if done.Status != team.Done || done.Output != "found: : The user says hello.\n" || r.Usage.Requests != 2 {
			t.Error(done.Status, done.Output)
		}
		r, err = a.Run(t.Context(), "", agent.Continue(r.Conversation))
		if err != nil || r.Output != "It is there." {
			t.Fatal(err, r)
		}
		contains(t, last(m.Prompts()[2]), "is done. The answer:")
		if r, err = a.Run(t.Context(), "More.", agent.Continue(r.Conversation)); err != nil {
			t.Fatal(err)
		}
		if n := strings.Count(fmt.Sprint(last(m.Prompts()[3])), "is done"); n != 0 {
			t.Error("told twice")
		}
		// Another process finds the work interrupted.
		other := &team.Desk{Store: db}
		tasks, err = other.Tasks(t.Context(), r.Conversation.ID)
		if err != nil || len(tasks) != 2 || tasks[0].Status != team.Done || tasks[1].Status != team.Stopped || other.Stop(tasks[1]) {
			t.Error(err, tasks)
		}
		desk.Close()
		tasks, _ = desk.Tasks(t.Context(), r.Conversation.ID)
		if tasks[1].Status != team.Stopped || time.Since(start) != 2*time.Hour {
			t.Error(tasks[1].Status, time.Since(start))
		}
		if err := desk.Forget(t.Context(), r.Conversation.ID); err != nil {
			t.Error(err)
		}
		if tasks, _ = desk.Tasks(t.Context(), r.Conversation.ID); len(tasks) != 0 {
			t.Error(tasks)
		}
	})
}

// A crash of the process does not lose tasks in the background.
func TestDurable(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		db := &store.Memory{}
		ctx, kill := context.WithCancel(t.Context())
		asked := 0
		worker := at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			asked++
			if len(p.Messages) == 1 {
				return at.Parts(at.ToolCall("step", `{}`))(nil, nil)
			}
			if asked == 2 {
				kill()
				<-ctx.Done()
				return nil, ctx.Err()
			}
			return at.Text("found it")(nil, nil)
		})
		steps := 0
		step := tool.New("step", "", func(context.Context, struct{}) (string, error) { steps++; return "ok", nil })
		// The result can be there before the next request, or after it.
		m := at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			switch {
			case len(p.Messages) == 1:
				return at.Parts(delegate("w", "Search.", `,"background":true`))(ctx, p)
			case strings.Contains(last(p), "found it"):
				return at.Text("done")(ctx, p)
			}
			return at.Text("waiting")(ctx, p)
		})
		a := lead(t, m, team.Config{Members: []team.Member{{Agent: member("w", worker, agent.Tools(step), durable.Agent())}}, Manage: &team.Manage{}}, durable.Agent())
		work := func(ctx context.Context) (string, error) {
			return (&durable.Engine{Store: db}).Workflow("work", func(ctx context.Context, in string) (string, error) {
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
		time.Sleep(time.Minute)
		if out, err := work(t.Context()); err != nil || out != "done" {
			t.Fatal(out, err)
		}
		if asked != 3 || steps != 1 {
			t.Errorf("%d requests, %d steps", asked, steps)
		}
	})
}

func TestDesk(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		desk := &team.Desk{}
		slow := at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			if p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Text() == "Ask." && len(p.Messages) == 1 {
				return at.Parts(call("ask_back", "1", `{"question":"?"}`))(nil, nil)
			}
			<-ctx.Done()
			return nil, ctx.Err()
		})
		var ids []string
		m := at.Script(
			at.Parts(delegate("w", "Ask.", "")),
			func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				_, id, _ := strings.Cut(last(p), "In task ")
				ids = append(ids, id[:8])
				return at.Parts(call("stop_task", "1", `{"task_id":"`+id[:8]+`"}`), delegate("w", "Wait.", ""))(nil, nil)
			},
			func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
				contains(t, last(p), "[1] Stopped.", "This takes longer.")
				return at.Parts(call("stop_task", "2", `{"task_id":"`+ids[0]+`"}`), delegate("w", "Wait.", `,"background":true`))(nil, nil)
			},
			at.Text("bye"),
		)
		conf := team.Config{Members: []team.Member{{Agent: member("w", slow)}}, Manage: &team.Manage{Detach: true, Desk: desk}}
		a := lead(t, m, conf)
		go func() {
			time.Sleep(time.Minute)
			for _, tk := range must(desk.Tasks(t.Context(), "c")) {
				if tk.Status == team.Running && !desk.Background(tk) {
					t.Error("nobody waits for", tk.ID)
				}
			}
		}()
		r, err := a.Run(t.Context(), "Go.", agent.Continue(agent.Conversation{ID: "c"}))
		if err != nil || r.Output != "bye" {
			t.Fatal(err, r)
		}
		contains(t, last(m.Prompts()[3]), "[2] Nobody is working on it", "in the background")
		tasks := must(desk.Tasks(t.Context(), "c"))
		if len(tasks) != 3 {
			t.Fatal(tasks) // the two with the same call ID are different
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if err := desk.Forget(ctx, "c"); !errors.Is(err, context.Canceled) {
			t.Error(err)
		}
		if err := desk.Forget(t.Context(), "c"); err != nil || len(must(desk.Tasks(t.Context(), "c"))) != 0 {
			t.Error(err)
		}
		desk.Close()
		_, err = lead(t, at.Script(at.Parts(delegate("w", "Wait.", "")), at.Text("bye")), conf).Run(t.Context(), "Go.")
		if err != nil {
			t.Error(err)
		}
	})
}

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

func TestSpec(t *testing.T) {
	m := at.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		req := p.Messages[len(p.Messages)-1].(*llm.Request)
		if u, ok := req.Parts[0].(*llm.UserPart); ok && u.Author != "" {
			var text string
			for _, i := range p.Instructions {
				text += i.Text + " "
			}
			return at.Text(text)(nil, nil)
		} else if ok {
			return at.Parts(call("create_agent", "1", `{"name":"b","instructions":"I am b."}`), delegate("a", "x", `,"background":true`), delegate("b", "x", ""), delegate("a", "y", `,"model":"small"`))(nil, nil)
		}
		return at.Text(last(p))(nil, nil)
	})
	r := spec.New()
	r.Open = func(_ context.Context, m spec.Model) (llm.Model, error) {
		return at.Script(at.Text("by " + m.Name)), nil
	}
	team.Register(r, nil)
	s, err := spec.Parse([]byte(`{"name":"lead","use":[{"team":{
		"members":[{"name":"a","description":"Is a.","instructions":"You are a.","max_tasks":2}],
		"models":[{"name":"small","model":"test:tiny","for":"little things"}],
		"create":{"max":1,"instructions":"You are new."},
		"manage":{"max":3,"after":"1m"}}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	res, err := agent.Must(agent.New[string](m, must(r.Options(t.Context(), s))...)).Run(t.Context(), "Go.")
	if err != nil {
		t.Fatal(err)
	}
	var results string
	for _, h := range res.Messages() {
		if r, ok := h.(*llm.Response); ok {
			results += r.Text()
		}
	}
	contains(t, results, "You are a.", "You are new.", "by test:tiny")
	for _, bad := range []string{
		`{"members":[{"description":"no name"}]}`, `{"members":[{"name":"a","description":"x","use":["nonsense"]}]}`,
		`{"members":[{"name":"a","description":"x"}],"manage":{"detach":true}}`, `{"create":{"use":["nonsense"]}}`,
	} {
		s := must(spec.Parse([]byte(`{"use":[{"team":` + bad + `}]}`)))
		if opts, err := r.Options(t.Context(), s); err == nil {
			if _, err := agent.New[string](m, opts...); err == nil {
				t.Error("accepted:", bad)
			}
		}
	}
	if _, err := r.Schema(); err != nil {
		t.Error(err)
	}
}
