package team

import (
	"context"
	"fmt"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability team to a registry, for agents that are described by
// a spec. The members are described the same way, as part of it. d keeps the
// tasks; if it is nil, they are forgotten after a run.
func Register(r *spec.Registry, d *Desk) {
	r.Add("team", "Lets the model hand tasks to other agents.", func(ctx context.Context, c teamSpec) (agent.Option, error) {
		conf := Config{Contain: c.Contain, Guide: c.Guide}
		for i, m := range c.Members {
			opts, err := r.Options(ctx, &m.Spec)
			if err != nil {
				return nil, fmt.Errorf("member %d: %w", i+1, err)
			}
			a, err := agent.New[any](nil, opts...)
			if err != nil {
				return nil, fmt.Errorf("member %d: %w", i+1, err)
			}
			conf.Members = append(conf.Members, Member{Agent: a, MaxTasks: m.MaxTasks})
		}
		for i, m := range c.Models {
			model, err := r.Model(ctx, m.Model)
			if err != nil {
				return nil, fmt.Errorf("model %d: %w", i+1, err)
			}
			conf.Models = append(conf.Models, Choice{Name: m.Name, Model: model, Use: m.Use})
		}
		if c.Create != nil {
			opts, err := r.Options(ctx, &c.Create.Spec)
			if err != nil {
				return nil, fmt.Errorf("created agents: %w", err)
			}
			conf.Create = &Create{Max: c.Create.Max, Options: opts}
		}
		if m := c.Manage; m != nil {
			conf.Manage = &Manage{Max: m.Max, After: time.Duration(m.After), Detach: m.Detach, Desk: d}
		}
		return Delegate(conf), nil
	})
}

type teamSpec struct {
	Members []memberSpec `json:"members,omitempty" description:"The other agents. One without a model works with that of this agent"`
	Models  []modelSpec  `json:"models,omitempty" description:"Models that can be chosen for a task"`
	Create  *createSpec  `json:"create,omitempty" description:"Lets the model create agents. These are described like members, except for their names and instructions, which the model writes"`
	Manage  *manageSpec  `json:"manage,omitempty" description:"Lets the model have tasks done in the background, and go on with them"`
	Contain bool         `json:"contain,omitzero" description:"Tell the model about technical failures of an agent instead of ending the run"`
	Guide   string       `json:"guide,omitzero" description:"When to hand over a task"`
}

type memberSpec struct {
	spec.Spec
	MaxTasks int `json:"max_tasks,omitzero" description:"How many tasks the agent can get in a run"`
}

type modelSpec struct {
	Name  string     `json:"name"`
	Model spec.Model `json:"model"`
	Use   string     `json:"for,omitzero" description:"What the model is good for"`
}

type createSpec struct {
	spec.Spec
	Max int `json:"max,omitzero" description:"How many agents can be created. The default is 5"`
}

type manageSpec struct {
	Max    int           `json:"max,omitzero" description:"How many tasks can be worked on at the same time. The default is 8"`
	After  spec.Duration `json:"after,omitzero" description:"How long to wait for a task before it goes on in the background"`
	Detach bool          `json:"detach,omitzero" description:"Let tasks go on when the run has ended"`
}
