package skills

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability "skills" to a registry, with the skills of the given
// libraries. A spec can choose among them, but not name other folders.
func Register(r *spec.Registry, libraries ...Library) {
	r.Add("skills", "Lets the model load instructions for particular kinds of work.", func(_ context.Context, c struct {
		Only     []string `json:"only,omitempty" description:"The names of the skills to offer. Default: all"`
		Without  []string `json:"without,omitempty" description:"The names of skills to leave out"`
		Restrict bool     `json:"restrict,omitzero" description:"Limit the agent to the tools that a skill allows while it is used"`
		Always   []string `json:"always,omitempty" description:"Tools that can be used in spite of restrict"`
	}) (agent.Option, error) {
		return Offer(Config{Libraries: libraries, Only: c.Only, Without: c.Without, Restrict: c.Restrict, Always: c.Always}), nil
	})
}
