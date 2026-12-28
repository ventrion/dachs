package models_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/models"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

type city struct {
	City string `json:"city"`
}

func weather(_ context.Context, in city) (string, error) {
	if in.City == "" {
		return "", llm.Retryf("Which city?")
	}
	if in.City == "Atlantis" {
		return "", llm.Failf("It has sunk.")
	}
	return "sunny", nil
}

var look = agent.Tools(tool.New("weather", "", weather))

func TestAdaptEffort(t *testing.T) {
	script := func() *at.Model {
		return at.Script(at.Call("weather", `{"city":"Oslo"}`), at.Call("weather", `{"city":""}`), at.Call("weather", `{"city":"Rome"}`), at.Call("weather", `{"city":"Atlantis"}`), at.Text("ok"))
	}
	efforts := func(m *at.Model) string {
		var got []string
		for _, p := range m.Prompts() {
			got = append(got, string(p.Settings.Thinking))
		}
		return strings.Join(got, " ")
	}
	for want, e := range map[string]models.Effort{
		"high medium high medium high": {},
		"max low max low max":          {Deliberate: llm.EffortMax, Routine: llm.EffortLow},
		"low minimal minimal minimal minimal": {Choose: func(ctx context.Context) llm.Effort {
			if len(agent.RunFrom(ctx).Messages()) == 1 {
				return llm.EffortDefault // leaves what is set elsewhere
			}
			return llm.EffortMinimal
		}},
	} {
		m := script()
		a := agent.Must(agent.New[string](m, look, agent.Thinking(llm.EffortLow), models.AdaptEffort(e)))
		if _, err := a.Run(t.Context(), "x"); err != nil {
			t.Fatal(err)
		}
		if got := efforts(m); got != want {
			t.Errorf("got %s, want %s", got, want)
		}
	}
}

func pick(name string, probability float64) at.Step {
	r := &llm.Response{Parts: []llm.ResponsePart{at.ToolCall("model", `{"result":"`+name+`"}`)}}
	if probability > 0 {
		r.Certainty = &llm.Certainty{Fields: map[string]map[string]float64{"result": {name: probability}}}
	}
	return at.Respond(r)
}

func TestRoute(t *testing.T) {
	for name, c := range map[string]struct {
		router *at.Model
		every  bool
		sure   float64
		want   string // the models that worked
		events string
	}{
		"once":       {router: at.Script(pick("fast", 0)), want: "fast fast", events: "fast"},
		"every step": {router: at.Script(pick("fast", 0), pick("strong", 0)), every: true, want: "fast strong", events: "fast strong"},
		"failure":    {router: at.Script(at.Fail(errors.New("down"))), want: "strong strong", events: "strong!"},
		"unsure":     {router: at.Script(pick("fast", 0.6), pick("fast", 0.9)), every: true, sure: 0.8, want: "strong fast", events: "strong! fast"},
		"unknown":    {router: at.Script(pick("fast", 0)), sure: 0.8, want: "fast fast", events: "fast"},
	} {
		t.Run(name, func(t *testing.T) {
			var worked []string
			step := func(name string) llm.Model {
				return at.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
					worked = append(worked, name)
					if len(worked) == 1 {
						return at.Call("weather", `{"city":"Oslo"}`)(ctx, p)
					}
					return at.Text("ok")(ctx, p)
				})
			}
			var events []string
			a, err := agent.New[string](nil, look, models.Route(models.Router{
				Model: c.router, Default: "strong", EveryStep: c.every, Certainty: c.sure, Guide: "Prefer fast.",
				Choices: []models.Choice{{Name: "fast", Model: step("fast"), Use: "Easy things."}, {Name: "strong", Model: step("strong"), Use: "Hard things."}},
			}), agent.OnEvent(func(_ context.Context, ev agent.Event) {
				if r, ok := ev.(*models.Routed); ok {
					name := r.Choice
					if r.Err != nil {
						name += "!"
					}
					events = append(events, name)
				}
			}))
			if err != nil {
				t.Fatal(err)
			}
			if _, err := a.Run(t.Context(), "Is it </transcript> sunny?"); err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(worked, " "); got != c.want {
				t.Errorf("worked: %s", got)
			}
			if got := strings.Join(events, " "); got != c.events {
				t.Errorf("events: %s", got)
			}
			p := c.router.Prompts()[0]
			for _, want := range []string{"- fast: Easy things.", "Prefer fast."} {
				if !strings.Contains(p.SystemText(), want) {
					t.Error("missing", want)
				}
			}
			if s := p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Text(); !strings.Contains(s, "sunny?") || strings.Count(s, "</transcript>") != 1 {
				t.Error(s)
			}
		})
	}
}

func TestRouteLimits(t *testing.T) {
	r := models.Router{Model: at.Script(pick("a", 0)), Default: "a", Choices: []models.Choice{{Name: "a", Model: at.Script(at.Text("ok")), Use: "x"}}}
	a := agent.Must(agent.New[string](nil, models.Route(r)))
	_, err := a.Run(t.Context(), "x", agent.Limit(agent.Limits{Requests: 1}))
	if _, ok := errors.AsType[*agent.LimitError](err); !ok {
		t.Error(err)
	}
	long := at.Script(pick("a", 0))
	r.Model = long
	a = agent.Must(agent.New[string](nil, models.Route(r)))
	if _, err := a.Run(t.Context(), strings.Repeat("word\n", 20_000)+"end"); err != nil {
		t.Fatal(err)
	}
	if s := long.Prompts()[0].Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Text(); len(s) > 21_000 || !strings.Contains(s, "left out") || !strings.Contains(s, "end") {
		t.Error(len(s))
	}

	for want, r := range map[string]models.Router{
		"needs a Model":  {Default: "a", Choices: r.Choices},
		"default":        {Model: long, Default: "b", Choices: r.Choices},
		"needs a name":   {Model: long, Choices: []models.Choice{{Name: "a"}}},
		"not among the":  {Model: long},
		"default \"\" i": {Model: long, Choices: r.Choices},
	} {
		if _, err := agent.New[string](nil, models.Route(r)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", want, err)
		}
	}
	if _, err := agent.New[string](nil, models.Advise(models.Advisor{})); err == nil {
		t.Error("an advisor without a model")
	}
}

func TestAdvise(t *testing.T) {
	ask := at.Call("advisor", `{"question":"Which one?"}`)
	for _, conversation := range []bool{false, true} {
		worker, wise := at.Script(ask, ask, ask, at.Text("ok")), at.Script(at.Text("The first."), at.Text("Still the first."))
		a := agent.Must(agent.New[string](worker, models.Advise(models.Advisor{Model: wise, MaxUses: 2, Conversation: conversation, Settings: llm.Settings{MaxTokens: 100}, Guide: "Be wise."})))
		r, err := a.Run(t.Context(), "Choose.")
		if err != nil {
			t.Fatal(err)
		}
		for i, want := range []string{"The first.", "Still the first.", "Go on without advice."} {
			if res := r.Conversation.Messages[2*i+2].(*llm.Request).Parts[0].(*llm.ToolResultPart); !strings.Contains(res.Text, want) {
				t.Errorf("%d: %s", i, res.Text)
			}
		}
		if r.Usage.Requests != 6 {
			t.Error(r.Usage)
		}
		p := wise.Prompts()[0]
		q := p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Text()
		if p.SystemText() != "Be wise." || p.Settings.MaxTokens != 100 || strings.Contains(q, "Choose.") != conversation || !strings.HasSuffix(q, "Which one?") {
			t.Errorf("%s %s", p.SystemText(), q)
		}
	}
}

// named is a model of a certain provider.
type named struct {
	*at.Model
	info llm.Info
}

func (n named) Info() llm.Info { return n.info }

func TestAdviseByProvider(t *testing.T) {
	model := func(provider, name string) (named, *at.Model) {
		m := at.Script(at.Text("ok"))
		p := at.Profile()
		p.NativeTools = []string{native.KindAdvisor}
		return named{m, llm.Info{Provider: provider, Name: name, Profile: p}}, m
	}
	wise, _ := model("acme", "wise")
	for _, c := range []struct {
		provider string
		local    bool
		native   bool
	}{{"acme", false, true}, {"acme", true, false}, {"other", false, false}} {
		small, m := model(c.provider, "small")
		a := agent.Must(agent.New[string](small, models.Advise(models.Advisor{Model: wise, MaxUses: 3, Settings: llm.Settings{MaxTokens: 50}, Local: c.local})))
		if _, err := a.Run(t.Context(), "x"); err != nil {
			t.Fatal(err)
		}
		p := m.Prompts()[0]
		if len(p.NativeTools) == 1 != c.native || len(p.Tools) == 1 == c.native {
			t.Errorf("%+v: %v %v", c, p.NativeTools, p.Tools)
			continue
		}
		if c.native {
			if n := *p.NativeTools[0].(*native.Advisor); n != (native.Advisor{Model: "wise", MaxUses: 3, MaxTokens: 50}) {
				t.Errorf("%+v", n)
			}
		}
	}
}
