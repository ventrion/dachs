package prompts

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability managed_prompt to a registry, for agents that are
// described by a spec.
func Register(r *spec.Registry, from Source) {
	r.Add("managed_prompt", "Adds instructions that are looked after outside of the spec.", func(_ context.Context, c struct {
		Name    string `json:"name" description:"Name of the prompt"`
		Default string `json:"default" description:"What to use if it cannot be found"`
		Label   string `json:"label,omitzero" description:"Label of the version to use"`
	}) (agent.Option, error) {
		return Managed(Config{From: from, Name: c.Name, Default: c.Default, Label: c.Label}), nil
	})
}
