package files

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/workspace"
)

// Register adds the ability files to a registry, for agents that are described
// by a spec. They all work in ws, which decides how far a spec can go.
func Register(r *spec.Registry, ws workspace.Workspace) {
	r.Add("files", "Reads, finds, writes and edits files.", func(_ context.Context, c Config) (agent.Option, error) {
		return New(ws, c.Options()), nil
	})
}

// Config is the part of [Options] that a spec can contain.
type Config struct {
	ReadOnly       bool     `json:"read_only,omitzero" description:"Leave out the tools that change files"`
	Protected      []string `json:"protected,omitzero" description:"Patterns of files that cannot be changed, as in a .gitignore file. The default covers the data of git and files with secrets"`
	Hidden         []string `json:"hidden,omitzero" description:"Patterns of files that the model cannot see"`
	ApproveChanges bool     `json:"approve_changes,omitzero" description:"Have a person agree to every change"`
	NoReminders    bool     `json:"no_reminders,omitzero" description:"Do not tell the model when files it has read are changed by somebody else"`
	MaxLines       int      `json:"max_lines,omitzero" description:"The most lines of a file that a call returns. The default is 2000"`
	MaxBytes       int      `json:"max_bytes,omitzero" description:"The most bytes that a call returns. The default is 50000"`
}

// Options returns the options that a config stands for.
func (c Config) Options() Options {
	o := Options{ReadOnly: c.ReadOnly, Protected: c.Protected, Hidden: c.Hidden, NoReminders: c.NoReminders, MaxLines: c.MaxLines, MaxBytes: c.MaxBytes}
	if c.ApproveChanges {
		o.Approve = Changes
	}
	return o
}
