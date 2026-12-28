package prompts_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/prompts"
	"github.com/ventrion/dachs/store"
)

func must[T any](v T, err error) func(*testing.T) T {
	return func(t *testing.T) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
}

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func TestLibrary(t *testing.T) {
	ctx, lib := t.Context(), &prompts.Library{Store: &store.Memory{}}
	find := func(q prompts.Query) string {
		q.Name = "a/b"
		p, err := lib.Find(ctx, q)
		if err != nil {
			return err.Error()
		}
		return fmt.Sprint(p.Version, p.Label, p.Text)
	}
	if s := find(prompts.Query{}); s != "prompts: not found: a/b" {
		t.Error(s)
	}
	for n, text := range []string{"one", "two", "three"} {
		if v := must(lib.Save(ctx, "a/b", text, "note"))(t); v != n+1 {
			t.Error(v)
		}
	}
	if s := find(prompts.Query{}); s != "1productionone" {
		t.Error(s)
	}
	check(t, lib.Point(ctx, "a/b", "new", 3))
	check(t, lib.Point(ctx, "a/b", prompts.Production, 2))
	check(t, lib.Split(ctx, "a/b", prompts.Share{Label: "new", Percent: 20}))
	if a, b, c := find(prompts.Query{}), find(prompts.Query{Label: "new"}), find(prompts.Query{Label: "old"}); a != "2productiontwo" || b != "3newthree" || !strings.Contains(c, `label "old"`) {
		t.Error(a, b, c)
	}

	// A larger share keeps those who are in it.
	in := func() (users []int) {
		for i := range 5000 {
			if find(prompts.Query{Key: fmt.Sprint("user", i)}) == "3newthree" {
				users = append(users, i)
			}
		}
		return users
	}
	few := in()
	check(t, lib.Split(ctx, "a/b", prompts.Share{Label: "new", Percent: 50}))
	many := in()
	if len(few) < 900 || len(few) > 1100 || len(many) < 2350 || len(many) > 2650 {
		t.Error(len(few), len(many))
	}
	for _, u := range few {
		if _, ok := slices.BinarySearch(many, u); !ok {
			t.Fatal("no longer in it:", u)
		}
	}

	o := must(lib.Overview(ctx, "a/b"))(t)
	if len(o.Versions) != 3 || o.Versions[1].Text != "two" || o.Versions[1].Note != "note" || o.Labels["new"] != 3 || o.Shares[0].Percent != 50 {
		t.Errorf("%+v", o)
	}
	must(lib.Save(ctx, "c", "x", ""))(t)
	if names := must(lib.Names(ctx))(t); fmt.Sprint(names) != "[a/b c]" {
		t.Error(names)
	}

	for want, err := range map[string]error{
		"version 4":           lib.Point(ctx, "a/b", "new", 4),
		"not found: d":        lib.Point(ctx, "d", "new", 1),
		"needs a name":        lib.Point(ctx, "a/b", "", 1),
		`label "x"`:           lib.Split(ctx, "a/b", prompts.Share{Label: "x", Percent: 1}),
		"a share of -1%":      lib.Split(ctx, "a/b", prompts.Share{Label: "new", Percent: -1}),
		"add up to 101%":      lib.Split(ctx, "a/b", prompts.Share{Label: "new", Percent: 50}, prompts.Share{Label: "new", Percent: 51}),
		"a name and a text":   func() error { _, err := lib.Save(ctx, "x", " ", ""); return err }(),
		"version 9 of a/b":    func() error { _, err := lib.Version(ctx, "a/b", 9); return err }(),
		"not found: nothing.": func() error { _, err := lib.Overview(ctx, "nothing."); return err }(),
	} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", want, err)
		}
	}
}

func TestSaveAtOnce(t *testing.T) {
	lib := &prompts.Library{Store: &store.Memory{}}
	var wg sync.WaitGroup
	for i := range 20 {
		wg.Go(func() {
			if _, err := lib.Save(t.Context(), "a", fmt.Sprint(i), ""); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	o, texts := must(lib.Overview(t.Context(), "a"))(t), map[string]bool{}
	for _, v := range o.Versions {
		texts[v.Text] = true
	}
	if len(texts) != 20 {
		t.Error(len(texts))
	}
}

type broken struct{ error }

func (b broken) Find(context.Context, prompts.Query) (prompts.Prompt, error) {
	return prompts.Prompt{}, b.error
}

func TestManaged(t *testing.T) {
	lib := &prompts.Library{Store: &store.Memory{}}
	must(lib.Save(t.Context(), "p", "First for {{.Name}}.", ""))(t)
	must(lib.Save(t.Context(), "p", "Second for {{.Nobody}}.", ""))(t)
	must(lib.Save(t.Context(), "p", "Third for {{.Name}}.", ""))(t)
	check(t, lib.Point(t.Context(), "p", "bad", 2))
	check(t, lib.Point(t.Context(), "p", "new", 3))
	check(t, lib.Split(t.Context(), "p", prompts.Share{Label: "new", Percent: 100}))
	data := func(context.Context) any { return map[string]string{"Name": "Ada"} }

	for name, c := range map[string]struct {
		config  prompts.Config
		user    string
		want    string
		version int
		why     string
	}{
		"labelled":  {config: prompts.Config{From: lib, Label: "production", Data: data}, user: "u", want: "First for Ada.", version: 1},
		"by user":   {config: prompts.Config{From: lib, Data: data}, user: "u", want: "Third for Ada.", version: 3},
		"no user":   {config: prompts.Config{From: lib, Data: data}, want: "First for Ada.", version: 1},
		"by key":    {config: prompts.Config{From: lib, Data: data, Key: func(context.Context) string { return "k" }}, want: "Third for Ada.", version: 3},
		"no data":   {config: prompts.Config{From: lib}, want: "First for {{.Name}}.", version: 1},
		"bad":       {config: prompts.Config{From: lib, Label: "bad", Data: data}, want: "Default for Ada.", why: "version 2 of p"},
		"not there": {config: prompts.Config{From: lib, Label: "x", Data: data}, want: "Default for Ada.", why: `label "x"`},
		"down":      {config: prompts.Config{From: broken{errors.New("down")}, Data: data}, want: "Default for Ada.", why: "down"},
	} {
		t.Run(name, func(t *testing.T) {
			c.config.Name, c.config.Default = "p", "Default for {{.Name}}."
			m := at.Script(at.Text("ok"))
			var used *prompts.Used
			a := agent.Must(agent.New[string](m, agent.Instructions("Be kind."), prompts.Managed(c.config), agent.OnEvent(func(_ context.Context, ev agent.Event) {
				if u, ok := ev.(*prompts.Used); ok {
					used = u
				}
			})))
			r := must(a.Run(t.Context(), "x", agent.UserID(c.user)))(t)
			if s := m.Prompts()[0].SystemText(); !strings.Contains(s, "Be kind.") || !strings.Contains(s, c.want) {
				t.Error(s)
			}
			if used.Prompt.Version != c.version || (used.Err == nil) != (c.why == "") || used.Err != nil && !strings.Contains(used.Err.Error(), c.why) {
				t.Errorf("%+v", used)
			}
			if meta := r.Meta["prompt:p"].(map[string]any); fmt.Sprint(meta["version"]) != fmt.Sprint(c.version) {
				t.Error(meta)
			}
		})
	}

	for want, c := range map[string]prompts.Config{
		"needs From":       {},
		"the default of p": {From: lib, Name: "p", Default: "{{", Data: data},
	} {
		if _, err := agent.New[string](at.Script(), prompts.Managed(c)); err == nil || !strings.Contains(err.Error(), want) {
			t.Error(err)
		}
	}
	a := agent.Must(agent.New[string](at.Script(), prompts.Managed(prompts.Config{From: lib, Name: "q", Default: "{{.Missing}}", Data: data})))
	if _, err := a.Run(t.Context(), "x"); err == nil || !strings.Contains(err.Error(), "Missing") {
		t.Error(err)
	}
}

func TestInWorkflow(t *testing.T) {
	lib, data := &prompts.Library{Store: &store.Memory{}}, &store.Memory{}
	must(lib.Save(t.Context(), "p", "First.", ""))(t)
	must(lib.Save(t.Context(), "p", "Second.", ""))(t)

	var seen []string
	fail := true
	start := func() (string, error) {
		e := &durable.Engine{Store: data}
		m := at.Script(at.Text("ok"))
		a := agent.Must(agent.New[string](m, durable.Agent(), prompts.Managed(prompts.Config{From: lib, Name: "p", Default: "Default."})))
		flow := e.Workflow("w", func(ctx context.Context, in string) (string, error) {
			_, err := durable.Step(ctx, "wait", func(context.Context) (int, error) { return 0, nil })
			if err != nil {
				return "", err
			}
			r, err := a.Run(ctx, in)
			for _, p := range m.Prompts() {
				seen = append(seen, p.SystemText())
			}
			if err != nil {
				return "", err
			}
			if fail {
				return "", errors.New("crash")
			}
			return fmt.Sprint(r.Meta["prompt:p"].(map[string]any)["version"]), nil
		})
		if fail {
			return flow.Run(t.Context(), "1", "x")
		}
		check(t, e.Restart(t.Context(), "1"))
		return flow.Run(t.Context(), "1", "x")
	}
	if _, err := start(); err == nil {
		t.Fatal("no crash")
	}
	check(t, lib.Point(t.Context(), "p", prompts.Production, 2))
	fail = false
	if got := must(start())(t); got != "1" || fmt.Sprint(seen) != "[First.]" {
		t.Error(got, seen)
	}
}
