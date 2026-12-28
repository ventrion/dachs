package models

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
)

type choiceSpec struct {
	Name  string     `json:"name"`
	Model spec.Model `json:"model"`
	Use   string     `json:"use" description:"What the model is good for"`
}

type routerSpec struct {
	Model     spec.Model   `json:"model" description:"Small model that makes the choice"`
	Choices   []choiceSpec `json:"choices" minItems:"1"`
	Default   string       `json:"default" description:"Name of the choice to use if the choice fails"`
	EveryStep bool         `json:"every_step,omitzero" description:"Choose before every request instead of once in a run"`
	Certainty float64      `json:"certainty,omitzero" description:"How certain a choice has to be, for models that say so" minimum:"0" maximum:"1"`
	Guide     string       `json:"guide,omitzero" description:"More about how to choose"`
}

type advisorSpec struct {
	Model        spec.Model   `json:"model" description:"Model that gives advice"`
	MaxUses      int          `json:"max_uses,omitzero" description:"How often it can be asked in a run"`
	Settings     llm.Settings `json:"settings,omitzero"`
	Conversation bool         `json:"conversation,omitzero" description:"Whether it sees the conversation"`
	Guide        string       `json:"guide,omitzero" description:"Replaces the instructions of the advisor"`
	Local        bool         `json:"local,omitzero" description:"Do not use a tool of the provider for it"`
}

// Register adds the options of this package to a registry, for agents that are
// described by a spec: adapt_effort, model_router and advisor.
func Register(r *spec.Registry) {
	r.Add("adapt_effort", "Has the model think more about the steps that need it.", func(_ context.Context, c struct {
		Deliberate llm.Effort `json:"deliberate,omitzero" description:"Effort for steps that need thought"`
		Routine    llm.Effort `json:"routine,omitzero" description:"Effort for those that do not"`
	}) (agent.Option, error) {
		return AdaptEffort(Effort{Deliberate: c.Deliberate, Routine: c.Routine}), nil
	})
	r.Add("model_router", "Has a small model choose the one that does the work.", func(ctx context.Context, c routerSpec) (agent.Option, error) {
		m, err := r.Model(ctx, c.Model)
		if err != nil {
			return nil, err
		}
		router := Router{Model: m, Default: c.Default, EveryStep: c.EveryStep, Certainty: c.Certainty, Guide: c.Guide}
		for _, choice := range c.Choices {
			m, err := r.Model(ctx, choice.Model)
			if err != nil {
				return nil, err
			}
			router.Choices = append(router.Choices, Choice{Name: choice.Name, Model: m, Use: choice.Use})
		}
		return Route(router), nil
	})
	r.Add("advisor", "Lets the model ask a stronger one for advice.", func(ctx context.Context, c advisorSpec) (agent.Option, error) {
		m, err := r.Model(ctx, c.Model)
		return Advise(Advisor{Model: m, MaxUses: c.MaxUses, Settings: c.Settings, Conversation: c.Conversation, Guide: c.Guide, Local: c.Local}), err
	})
}
