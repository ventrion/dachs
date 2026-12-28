package limits

import (
	"context"
	"errors"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
)

// Register adds the options of this package to a registry, for agents that are
// described by a spec: budget, call_limits, stop_loops, show_remaining and
// wrap_up. What was spent of budgets is kept in s; if it is nil, every agent
// starts anew.
func Register(r *spec.Registry, s store.Store) {
	r.Add("budget", "Limits what all runs may spend together in a period.", func(_ context.Context, c budgetSpec) (agent.Option, error) {
		b := Budget{Name: c.Name, Per: c.Per, Cost: c.Cost, Tokens: c.Tokens}
		if c.PerUser {
			b.Of = func(ctx context.Context) (string, error) {
				id := agent.RunFrom(ctx).UserID()
				if id == "" {
					return "", errors.New("a budget for each user needs the option agent.UserID")
				}
				return "user/" + id, nil
			}
		}
		return (&Budgets{Store: s, List: []Budget{b}, NeedPrices: c.NeedPrices}).Agent(), nil
	})
	r.Add("call_limits", "Limits how often tools can be called in a run.", func(_ context.Context, c PerRun) (agent.Option, error) {
		return Calls(c), nil
	})
	r.Add("stop_loops", "Notices when the model goes round in circles.", func(_ context.Context, c struct {
		Loops
		EndRun bool `json:"end_run,omitzero" description:"End the run instead of telling the model"`
	}) (agent.Option, error) {
		if c.EndRun {
			c.Found = EndRun
		}
		return StopLoops(c.Loops), nil
	})
	r.Add("show_remaining", "Tells the model how much of its limits is left.", func(_ context.Context, c Remaining) (agent.Option, error) {
		return ShowRemaining(c), nil
	})
	r.Add("wrap_up", "Has the model finish with what it has before a limit ends the run.", func(_ context.Context, c WrapUpConfig) (agent.Option, error) {
		return WrapUp(c), nil
	})
}

type budgetSpec struct {
	Name       string  `json:"name,omitzero" description:"Tells budgets for the same period apart"`
	Per        Period  `json:"per,omitzero" description:"The period. The default is a day" enum:"day,month,conversation,total"`
	Cost       float64 `json:"cost,omitzero" description:"US dollars that can be spent in it"`
	Tokens     int     `json:"tokens,omitzero" description:"Tokens that can be used in it"`
	PerUser    bool    `json:"per_user,omitzero" description:"Every user has a budget of their own"`
	NeedPrices bool    `json:"need_prices,omitzero" description:"End runs with models whose price is not known"`
}
