package coder

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/kit/repocontext"
	"github.com/ventrion/dachs/kit/shell"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/workspace"
)

// Register adds the ability coder to a registry, for agents that are described
// by a spec. They all work in ws, which decides how far a spec can go.
func Register(r *spec.Registry, ws workspace.Workspace) {
	r.Add("coder", "Makes the agent a software engineer: files, commands, knowledge of the repository.", func(_ context.Context, c Config) (agent.Option, error) {
		return New(ws, c.Options()), nil
	})
}

// Config is what [Options] look like in a spec.
type Config struct {
	Files        files.Config       `json:"files,omitzero" description:"The tools for files"`
	Shell        shell.Config       `json:"shell,omitzero" description:"The tools for commands"`
	Repository   repocontext.Config `json:"repository,omitzero" description:"What the model is told about the repository"`
	NoShell      bool               `json:"no_shell,omitzero" description:"No commands"`
	Unattended   bool               `json:"unattended,omitzero" description:"Nobody answers questions while the agent works"`
	Instructions string             `json:"instructions,omitzero" description:"Replaces the text about how to work"`
}

// Options returns the options that a config stands for.
func (c Config) Options() Options {
	return Options{
		Files: c.Files.Options(), Shell: c.Shell.Options(), Repository: c.Repository.Options(),
		NoShell: c.NoShell, Unattended: c.Unattended, Instructions: c.Instructions,
	}
}
