package shell

import (
	"context"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/workspace"
)

// Register adds the ability shell to a registry, for agents that are described
// by a spec. They all work in ws, which decides how far a spec can go.
func Register(r *spec.Registry, ws workspace.Workspace) {
	r.Add("shell", "Runs commands.", func(_ context.Context, c Config) (agent.Option, error) {
		return New(ws, c.Options()), nil
	})
}

// Config is the part of [Options] that a spec can contain.
type Config struct {
	Allow      []string          `json:"allow,omitzero" description:"The commands that can be run, such as: git status, go test *. Without any, all can"`
	Deny       []string          `json:"deny,omitzero" description:"Commands that are refused, such as: git push"`
	Approve    bool              `json:"approve,omitzero" description:"Have a person agree to every command, except those in no_approval"`
	NoApproval []string          `json:"no_approval,omitzero" description:"Commands nobody has to agree to, written like those in allow"`
	Timeout    spec.Duration     `json:"timeout,omitzero" description:"For commands for which the model does not choose one. The default is 2m"`
	MaxTimeout spec.Duration     `json:"max_timeout,omitzero" description:"The longest the model can choose. The default is 10m"`
	MaxBytes   int               `json:"max_bytes,omitzero" description:"The most output of a call that the model gets. The default is 30000"`
	Env        map[string]string `json:"env,omitzero" description:"Environment variables for the commands"`
	Foreground bool              `json:"foreground_only,omitzero" description:"No commands in the background"`
}

// Options returns the options that a config stands for.
func (c Config) Options() Options {
	o := Options{
		Allow: c.Allow, Deny: c.Deny, Timeout: time.Duration(c.Timeout), MaxTimeout: time.Duration(c.MaxTimeout),
		MaxBytes: c.MaxBytes, Env: c.Env, NoBackground: c.Foreground,
	}
	if c.Approve || len(c.NoApproval) > 0 {
		o.Approve = func(_ context.Context, command string) bool { return !Covered(command, c.NoApproval...) }
	}
	return o
}
