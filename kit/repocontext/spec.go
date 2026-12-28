package repocontext

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/workspace"
)

// Register adds the ability repository to a registry, for agents that are
// described by a spec. They all work in ws.
func Register(r *spec.Registry, ws workspace.Workspace) {
	r.Add("repository", "Tells the model about the repository it works in: AGENTS.md files, contents, git status.", func(_ context.Context, c Config) (agent.Option, error) {
		return New(ws, c.Options()), nil
	})
}

// Config is what [Options] look like in a spec.
type Config struct {
	Names      []string `json:"names,omitzero" description:"The files with instructions. In each directory the first that exists counts. The default is AGENTS.md, CLAUDE.md"`
	Also       []string `json:"also,omitzero" description:"Further files with instructions"`
	Skip       []string `json:"skip,omitzero" description:"Patterns of directories whose instructions are for somebody else. The default covers node_modules, vendor and the like"`
	MaxBytes   int      `json:"max_bytes,omitzero" description:"The most bytes of instructions in a conversation. The default is 64000"`
	Untrusted  bool     `json:"untrusted,omitzero" description:"Take what the files say as information and not as instructions"`
	NoOverview bool     `json:"no_overview,omitzero" description:"Leave out the list of files and the git status"`
}

// Options returns the options that a config stands for.
func (c Config) Options() Options { return Options(c) }
