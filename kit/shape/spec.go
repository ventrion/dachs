package shape

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
)

// Register adds the ability designed_output to a registry, for agents that are
// described by a spec. The shapes are kept in s, which can be nil. The agent has
// to be an Agent[any].
func Register(r *spec.Registry, s store.Store) {
	r.Add("designed_output", "Has the model design the structure of its output.", func(_ context.Context, c struct {
		Space string `json:"space,omitzero" description:"Tells stored shapes apart"`
		Guide string `json:"guide,omitzero" description:"Replaces the instructions"`
	}) (agent.Option, error) {
		return Designed(Config{Store: s, Space: c.Space, Guide: c.Guide}), nil
	})
}
