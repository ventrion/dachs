package permit

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability "permissions" to a registry, for agents that are
// described by a spec:
//
//	{"permissions": {"mode": "edits", "rules": [
//	  {"action": "allow", "commands": ["go test *", "git status"]},
//	  {"action": "deny", "paths": [".env"], "reason": "Ask me for what you need."}
//	]}}
//
// Grants can be nil.
func Register(r *spec.Registry, grants *Grants) {
	r.Add("permissions", "Decides which tool calls are made, which a person is asked about, and which are denied.", func(_ context.Context, c struct {
		Mode  Mode   `json:"mode,omitzero" description:"What happens to calls that no rule is about: careful asks about all that can change something, edits lets the agent write files, free asks about nothing, read_only denies all changes, unattended denies what careful asks about" enum:"careful,edits,free,read_only,unattended"`
		Rules []Rule `json:"rules,omitempty" description:"In any order: deny counts more than ask, and ask more than allow"`
		Dir   string `json:"dir,omitzero" description:"The working directory of the tools"`
	}) (agent.Option, error) {
		return Calls(Config{Mode: c.Mode, Rules: c.Rules, Dir: c.Dir, Grants: grants}), nil
	})
}
