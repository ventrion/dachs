package runlog_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/runlog"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

type in struct {
	N int `json:"n"`
}

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func calls(names ...string) at.Step {
	var parts []llm.ResponsePart
	for _, n := range names {
		c := at.ToolCall(n, `{"n":1}`)
		c.CallID = "call-" + n
		parts = append(parts, c)
	}
	return at.Parts(parts...)
}

func TestRecord(t *testing.T) {
	log := &runlog.Log{Store: &store.Memory{}}
	inner := agent.Must(agent.New[string](at.Script(at.Text("inner")), agent.Name("helper"), log.Record()))
	var id string
	a := agent.Must(agent.New[string](
		at.Script(calls("ok", "retry"), calls("helper", "failed"), calls("rm"), at.Text("done")),
		agent.Name("main"), agent.UserID("ada"), agent.ToolRetries(3), log.Record(),
		agent.Tools(
			tool.New("ok", "", func(ctx context.Context, _ in) (string, error) {
				id = agent.RunFrom(ctx).ID()
				return "fine", runlog.Note(ctx, "halfway")
			}, tool.OfKind(tool.Reads)),
			tool.New("retry", "", func(context.Context, in) (string, error) { return "", llm.Retryf("again") }),
			tool.New("failed", "", func(context.Context, in) (tool.Result, error) {
				return tool.Result{Value: "bad", Failed: true}, nil
			}),
			tool.New("helper", "", func(ctx context.Context, _ in) (string, error) {
				r, err := inner.Run(ctx, "help")
				if err != nil {
					return "", err
				}
				return r.Output, nil
			}),
			tool.New("rm", "", func(context.Context, in) (string, error) { return "removed", nil }, tool.NeedsApproval()),
		)))
	_, err := a.Run(t.Context(), "x", agent.ConversationID("conv"))
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatal(err)
	}
	ctx := t.Context()
	r, err := log.Run(ctx, id)
	check(t, err)
	if r.Status != runlog.Paused || r.Agent != "main" || r.UserID != "ada" || r.ConversationID != "conv" || r.Usage.Requests != 4 || r.Ended.Before(r.Started) {
		t.Errorf("%+v", r)
	}
	cs, err := log.Calls(ctx, id)
	check(t, err)
	var got []string
	for _, c := range cs {
		s := fmt.Sprintf("%d %s %s", c.Step, c.Tool, c.Status)
		if c.Result != nil {
			s += " " + c.Result.Text
		}
		got = append(got, s+c.Error+strings.Join(c.Notes, ","))
	}
	for _, want := range []string{"1 ok done finehalfway", "1 retry failedagain", "2 failed failed badbad", "2 helper done inner"} {
		if !strings.Contains(strings.Join(got, "\n"), want) {
			t.Error("missing", want)
		}
	}
	if len(got) != 4 {
		t.Error(got) // the call that waits for approval has not begun
	}
	if steps, err := log.Steps(ctx, id); err != nil || len(steps) != 3 || steps[2].Status != runlog.Done || steps[0].Model == "" || steps[0].Usage.Requests != 1 {
		t.Error(steps, err)
	}

	res, err := a.Run(ctx, "", agent.Resume(p.Conversation, agent.Decisions{"call-rm": agent.Approve()}))
	check(t, err)
	runs, err := log.Runs(ctx, runlog.Filter{ConversationID: "conv"})
	check(t, err)
	if len(runs) != 2 || runs[0].ID != id || runs[1].ID != res.RunID || runs[1].Status != runlog.Done {
		t.Errorf("%+v", runs)
	}
	if c, _, err := log.Recover(ctx, res.RunID); err != nil || len(c.Messages) != len(res.Conversation.Messages) || c.ID != "conv" {
		t.Error(len(c.Messages), err)
	}
	children, err := log.Runs(ctx, runlog.Filter{Parent: id})
	if err != nil || len(children) != 1 || children[0].Agent != "helper" {
		t.Error(children, err)
	}
	for want, f := range map[int]runlog.Filter{3: {}, 1: {Agent: "helper"}, 2: {UserID: "ada"}, 0: {Status: runlog.Failed}} {
		if runs, err := log.Runs(ctx, f); err != nil || len(runs) != want {
			t.Error(want, runs, err)
		}
	}

	// Only what has ended is pruned.
	if n, err := log.Prune(ctx, time.Hour); n != 0 || err != nil {
		t.Error(n, err)
	}
	if n, err := log.Prune(ctx, 0); n != 2 || err != nil {
		t.Error(n, err)
	}
	check(t, log.Delete(ctx, id))
	if _, err := log.Run(ctx, id); !errors.Is(err, runlog.ErrNotFound) {
		t.Error(err)
	}
	for it := range log.Store.List(ctx, store.Query{Prefix: "runlog/"}) {
		t.Error("left:", it.Key)
	}
}

func TestFailure(t *testing.T) {
	log := &runlog.Log{Store: &store.Memory{}}
	a := agent.Must(agent.New[string](at.Script(at.Fail(errors.New("down"))), log.Record()))
	_, err := a.Run(t.Context(), "x")
	e, ok := errors.AsType[*agent.RunError](err)
	if !ok {
		t.Fatal(err)
	}
	r, err := log.Run(t.Context(), e.RunID)
	if err != nil || r.Status != runlog.Failed || !strings.Contains(r.Error, "down") {
		t.Errorf("%+v %v", r, err)
	}
	if s, err := log.Steps(t.Context(), e.RunID); err != nil || len(s) != 1 || s[0].Status != runlog.Failed {
		t.Error(s, err)
	}
	for _, err := range []error{
		func() error { _, _, err := log.Recover(t.Context(), "x"); return err }(),
		log.Delete(t.Context(), "x"), log.Settle(t.Context(), "x", "y", "z"),
	} {
		if !errors.Is(err, runlog.ErrNotFound) {
			t.Error(err)
		}
	}
	if err := runlog.Note(t.Context(), "nobody listens"); err != nil {
		t.Error(err)
	}
}

// crashing is a store that can no longer be written at some point, as if the
// process had ended.
type crashing struct {
	store.Store
	dead *bool
}

var errDead = errors.New("dead")

func (c crashing) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	if *c.dead {
		return "", errDead
	}
	return c.Store.Put(ctx, key, value, revision)
}

func TestRecover(t *testing.T) {
	data, dead := &store.Memory{}, false
	ran := map[string]int{}
	build := func(m *at.Model, s store.Store, kill bool) *agent.Agent[string] {
		do := func(name string, kill bool) func(context.Context, in) (string, error) {
			return func(ctx context.Context, _ in) (string, error) {
				ran[name]++
				if kill {
					check(t, runlog.Note(ctx, "sent to 5 people"))
					dead = true
				}
				return name + " result", nil
			}
		}
		return agent.Must(agent.New[string](m, agent.Sequential(), (&runlog.Log{Store: s}).Record(), agent.Tools(
			tool.New("first", "", do("first", false)),
			tool.New("look", "", do("look", false), tool.OfKind(tool.Reads)),
			tool.New("mail", "", do("mail", kill)),
			tool.New("last", "", do("last", false)),
		)))
	}
	_, err := build(at.Script(calls("first"), calls("look", "mail", "last")), crashing{data, &dead}, true).Run(t.Context(), "x", agent.ConversationID("c"))
	if !errors.Is(err, errDead) {
		t.Fatal(err)
	}

	log := &runlog.Log{Store: data}
	runs, err := log.Runs(t.Context(), runlog.Filter{Status: runlog.Running})
	check(t, err)
	if len(runs) != 1 {
		t.Fatal(runs)
	}
	c, unknown, err := log.Recover(t.Context(), runs[0].ID)
	check(t, err)
	if len(unknown) != 1 || unknown[0].Tool != "mail" || unknown[0].Notes[0] != "sent to 5 people" || c.ID != "c" {
		t.Fatalf("%+v", unknown)
	}
	m := at.Script(at.Text("ok"))
	r, err := build(m, data, false).Run(t.Context(), "", agent.Continue(c))
	check(t, err)
	if fmt.Sprint(ran) != "map[first:1 last:1 look:1 mail:1]" {
		t.Error(ran)
	}
	h := r.Conversation.Messages
	var texts []string
	for _, p := range h[len(h)-2].(*llm.Request).Parts {
		texts = append(texts, p.(*llm.ToolResultPart).Text)
	}
	if len(texts) != 3 || texts[0] != "look result" || !strings.Contains(texts[1], "unknown whether") || !strings.Contains(texts[1], "5 people") || texts[2] != "last result" {
		t.Error(texts)
	}

	// Somebody finds out what has become of it.
	check(t, log.Settle(t.Context(), runs[0].ID, unknown[0].ID, "It was sent."))
	c, unknown, err = log.Recover(t.Context(), runs[0].ID)
	check(t, err)
	last := c.Messages[len(c.Messages)-1].(*llm.Request)
	if len(unknown) != 0 || last.Parts[1].(*llm.ToolResultPart).Text != "It was sent." {
		t.Error(unknown, last)
	}
}

func TestInWorkflow(t *testing.T) {
	data, dead := &store.Memory{}, false
	log := &runlog.Log{Store: data}
	ran := 0
	start := func() (string, error) {
		e := &durable.Engine{Store: crashing{data, &dead}, Lease: 100 * time.Millisecond, Poll: 20 * time.Millisecond}
		a := agent.Must(agent.New[string](at.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			if len(p.Messages) == 1 {
				return calls("work")(t.Context(), p)
			}
			return at.Text("ok")(t.Context(), p)
		}), durable.Agent(), (&runlog.Log{Store: crashing{data, &dead}}).Record(), agent.Tools(tool.New("work", "", func(context.Context, in) (string, error) {
			ran++
			dead = ran == 1
			return "", nil
		}))))
		return e.Workflow("w", func(ctx context.Context, in string) (string, error) {
			r, err := a.Run(ctx, in)
			if err != nil {
				return "", err
			}
			return r.RunID, nil
		}).Run(t.Context(), "1", "x")
	}
	if _, err := start(); err == nil {
		t.Fatal("no crash")
	}
	dead = false
	id, err := start()
	check(t, err)
	runs, err := log.Runs(t.Context(), runlog.Filter{})
	if err != nil || len(runs) != 1 || runs[0].ID != id || runs[0].Status != runlog.Done {
		t.Errorf("%+v %v", runs, err)
	}
	cs, err := log.Calls(t.Context(), id)
	if err != nil || len(cs) != 1 || cs[0].Status != runlog.Done || ran != 2 {
		t.Errorf("%+v %d %v", cs, ran, err)
	}
	if s, err := log.Steps(t.Context(), id); err != nil || len(s) != 2 || s[0].Status != runlog.Done {
		t.Errorf("%+v %v", s, err)
	}
}

// die has what another process would find in the log if this one ended while
// the tool was running.
func die(name string, log *runlog.Log, at int, c *agent.Conversation, unknown *[]runlog.Call, opts ...tool.Option) tool.Tool {
	n := 0
	return tool.New(name, "", func(ctx context.Context, _ in) (_ string, err error) {
		if n++; n == at {
			*c, *unknown, err = log.Recover(ctx, agent.RunFrom(ctx).ID())
		}
		return fmt.Sprint(name, " ", n), err
	}, opts...)
}

// The ID of a call can be used again, but not the result.
func TestRecoverSameID(t *testing.T) {
	log := &runlog.Log{Store: &store.Memory{}}
	var c agent.Conversation
	var unknown []runlog.Call
	a := agent.Must(agent.New[string](at.Script(calls("pay"), calls("pay"), at.Text("x")), agent.Tools(die("pay", log, 2, &c, &unknown)), log.Record()))
	_, err := a.Run(t.Context(), "x")
	check(t, err)
	if len(unknown) != 1 {
		t.Error(unknown)
	}
}

func TestRecoverResumed(t *testing.T) {
	log := &runlog.Log{Store: &store.Memory{}}
	var c agent.Conversation
	var unknown []runlog.Call
	charged := 0
	charge := tool.New("charge", "", func(context.Context, in) (string, error) { charged++; return "charged", nil })
	m := at.Script(calls("charge", "refund"), at.Text("done"), at.Text("done"))
	a := agent.Must(agent.New[string](m, log.Record(), agent.Tools(charge, die("refund", log, 1, &c, &unknown, tool.NeedsApproval()))))
	_, err := a.Run(t.Context(), "x")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatal(err)
	}
	_, err = a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{"call-refund": agent.Approve()}))
	check(t, err)
	if len(unknown) != 1 || unknown[0].Tool != "refund" || len(c.Pending) != 0 {
		t.Error(unknown, c.Pending)
	}
	_, err = a.Run(t.Context(), "", agent.Continue(c))
	check(t, err)
	if charged != 1 {
		t.Error("charged", charged, "times")
	}
	prompt := m.Prompts()[2].Messages
	if r := prompt[len(prompt)-1].(*llm.Request).Parts; len(r) != 2 || r[0].(*llm.ToolResultPart).Text != "charged" || r[1].(*llm.ToolResultPart).Outcome != llm.Failed {
		t.Error(r)
	}
}
