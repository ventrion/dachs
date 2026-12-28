package plan

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
)

type guideSpec struct {
	Guide string `json:"guide,omitzero" description:"Replaces the instructions"`
}

// Register adds the options of this package to a registry, for agents that are
// described by a spec: plan and plan_first.
func Register(r *spec.Registry) {
	r.Add("plan", "Lets the model keep a plan of its work.", func(_ context.Context, c guideSpec) (agent.Option, error) {
		return Tasks(Config{Guide: c.Guide}), nil
	})
	r.Add("plan_first", "Has the model present a plan, which must be approved before it can change anything.", func(_ context.Context, c guideSpec) (agent.Option, error) {
		return First(Approval{Guide: c.Guide}), nil
	})
}
