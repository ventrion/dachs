package bridge_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"testing/synctest"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/bridge"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

type numbered struct {
	N int `json:"n"`
}

// changing is a set of tools that grows with each request.
type changing struct{ asked int }

func (c *changing) Tools(context.Context) (list []tool.Tool, err error) {
	c.asked++
	for i := range c.asked {
		list = append(list, tool.New(fmt.Sprint("tool_", i), fmt.Sprint("Does thing ", i, "."), func(_ context.Context, in numbered) (string, error) {
			return fmt.Sprint("did ", i, " with ", in.N), nil
		}))
	}
	return list, nil
}

func call(name, args string) at.Step {
	b, err := json.Marshal(map[string]string{"name": name, "args": args})
	if err != nil {
		panic(err)
	}
	return at.Call("call_tool", string(b))
}

func names(p *llm.Prompt) string {
	var list []string
	for _, t := range p.Tools {
		list = append(list, t.Name)
	}
	slices.Sort(list)
	return strings.Join(list, " ")
}

func answers(h llm.History) (list []string) {
	for _, m := range h {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				if res, ok := p.(*llm.ToolResultPart); ok {
					list = append(list, res.Text)
				}
			}
		}
	}
	return list
}

func run(t *testing.T, m llm.Model, opts ...agent.Option) (*agent.Result[string], error) {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a.Run(t.Context(), "Go.")
}

func TestPromptStaysTheSame(t *testing.T) {
	var seen []string
	hooks := agent.Use(agent.Hooks{Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
		seen = append(seen, c.Tool.Name)
		return next(ctx, c)
	}})
	m := at.Script(at.Call("search_tools", `{"queries":["thing 1"]}`), call("tool_1", `{"n":7}`), call("tool_2", `{"n":8}`), at.Text("ok"))
	res, err := run(t, m, agent.Tools(&changing{}), hooks, bridge.Tools(bridge.Config{About: "things"}))
	if err != nil {
		t.Fatal(err)
	}
	prompts := m.Prompts()
	first, _ := json.Marshal(prompts[0].Tools)
	for i, p := range prompts {
		if got, _ := json.Marshal(p.Tools); names(p) != "call_tool search_tools" || string(got) != string(first) || p.SystemText() != prompts[0].SystemText() {
			t.Errorf("request %d: %s", i, got)
		}
	}
	if !strings.Contains(string(first), "There are tools for: things.") {
		t.Error(string(first))
	}
	if got := answers(res.Messages()); !slices.Equal(got[1:], []string{"did 1 with 7", "did 2 with 8"}) {
		t.Error(got)
	}
	if got := strings.Join(seen, " "); got != "search_tools call_tool tool_1 call_tool tool_2" {
		t.Error(got)
	}
}

func TestSelection(t *testing.T) {
	none := func(context.Context, struct{}) (string, error) { return "", nil }
	tools := agent.Tools(
		tool.New("a", "", none), tool.New("b", "", none, tool.Deferred()), tool.New("pay", "", none, tool.NeedsApproval()),
		tool.New("plan", "", none, tool.OfKind(tool.Thinks)), tool.External[struct{}]("office", ""),
	)
	for _, c := range []struct {
		config bridge.Config
		want   string
	}{
		{bridge.Config{}, "call_tool office pay plan search_tools"},
		{bridge.Config{Tools: []string{"pay"}}, "a call_tool office plan search_tools"},
		{bridge.Config{Select: func(t tool.Tool) bool { return t.Name != "a" }}, "a call_tool search_tools"},
	} {
		m := at.Script(at.Text("ok"))
		if _, err := run(t, m, tools, bridge.Tools(c.config)); err != nil {
			t.Fatal(err)
		}
		if got := names(m.Prompts()[0]); got != c.want {
			t.Errorf("%+v: %s", c.config, got)
		}
	}
	for _, c := range []bridge.Config{{Max: -1}, {Tools: []string{"a"}, Select: func(tool.Tool) bool { return true }}} {
		if _, err := agent.New[string](at.Auto(), bridge.Tools(c)); err == nil || !strings.HasPrefix(err.Error(), "bridge: ") {
			t.Error(err)
		}
	}
}

// Those who are asked about a call see the tool, or its name in the arguments if
// it was put behind the bridge on purpose.
func TestApproval(t *testing.T) {
	paid := 0
	pay := tool.New("pay", "", func(_ context.Context, in numbered) (string, error) { paid += in.N; return "paid", nil }, tool.NeedsApproval())
	for _, c := range []struct {
		config bridge.Config
		step   at.Step
		tool   string
	}{
		{bridge.Config{}, at.Call("pay", `{"n":1}`), "pay"},
		{bridge.Config{Tools: []string{"pay"}}, call("pay", `{"n":1}`), "call_tool"},
	} {
		paid = 0
		a, err := agent.New[string](at.Script(c.step, at.Text("ok")), agent.Tools(pay), bridge.Tools(c.config))
		if err != nil {
			t.Fatal(err)
		}
		_, err = a.Run(t.Context(), "Go.")
		p, ok := errors.AsType[*agent.Paused](err)
		if !ok || paid != 0 || p.Calls[0].Tool != c.tool || c.tool == "call_tool" && !strings.Contains(string(p.Calls[0].Args), `"name":"pay"`) {
			t.Fatal(err, paid)
		}
		if _, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()})); err != nil || paid != 1 {
			t.Error(err, paid)
		}
	}
}

func TestStream(t *testing.T) {
	a, err := agent.New[string](at.Script(call("tool_0", `{"n":1}`), at.Text("ok")), agent.Tools(&changing{}), bridge.Tools(bridge.Config{}))
	if err != nil {
		t.Fatal(err)
	}
	s := a.Stream(t.Context(), "Go.")
	var events []string
	for ev := range s.Events() {
		if ev, ok := ev.(*agent.ToolStarted); ok {
			events = append(events, ev.Tool)
		}
	}
	if r, err := s.Result(); err != nil || r.Output != "ok" || strings.Join(events, " ") != "call_tool tool_0" {
		t.Error(err, events)
	}
}

// crashing is a store that stops working after some changes, together with the
// process that uses it.
type crashing struct {
	store.Store
	left int
	kill context.CancelCauseFunc
}

var errCrash = errors.New("crash")

func (c *crashing) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	if c.left--; c.left < 0 {
		c.kill(errCrash)
		return "", errCrash
	}
	return c.Store.Put(ctx, key, value, revision)
}

func TestDurable(t *testing.T) {
	crashes := 0
	for n, crashed := 1, true; crashed; n++ {
		synctest.Test(t, func(t *testing.T) {
			good, did := &store.Memory{}, map[int]int{}
			flow := func(s store.Store) *durable.Workflow[string, string] {
				do := tool.New("do", "", func(_ context.Context, in numbered) (string, error) {
					did[in.N]++
					return fmt.Sprint("did ", in.N), nil
				})
				model := at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
					got := answers(p.Messages)
					return []at.Step{at.Call("search_tools", `{"queries":["do"]}`), call("do", `{"n":1}`), call("do", `{"n":2}`), at.Text(strings.Join(got[min(1, len(got)):], ", "))}[len(got)](ctx, p)
				})
				a := agent.Must(agent.New[string](model, agent.Tools(do), bridge.Tools(bridge.Config{}), durable.Agent()))
				return (&durable.Engine{Store: s}).Workflow("flow", func(ctx context.Context, in string) (string, error) {
					r, err := a.Run(ctx, in)
					if err != nil {
						return "", err
					}
					return r.Output, nil
				})
			}
			ctx, kill := context.WithCancelCause(t.Context())
			_, err := flow(&crashing{Store: good, left: n, kill: kill}).Run(ctx, "id", "Go.")
			if crashed = err != nil; crashed {
				crashes++
			}
			kill(nil)
			synctest.Wait()
			got, err := flow(good).Run(t.Context(), "id", "Go.")
			if err != nil || got != "did 1, did 2" || did[1]+did[2] > 3 {
				t.Error(n, got, err, did)
			}
		})
	}
	if crashes < 5 {
		t.Error("there were only", crashes, "crashes")
	}
}

func TestSpec(t *testing.T) {
	r := spec.New()
	bridge.Register(r)
	s, err := spec.Parse([]byte(`{"use":[{"bridge":{"tools":["tool_0"],"about":"things","max":3}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	opts, err := r.Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	m := at.Script(at.Text("ok"))
	if _, err := run(t, m, append(opts, agent.Tools(&changing{}))...); err != nil || names(m.Prompts()[0]) != "call_tool search_tools" {
		t.Error(err, names(m.Prompts()[0]))
	}
}
