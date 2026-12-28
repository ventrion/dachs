package computer

import (
	"context"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/workspace"
)

// Register adds the ability computer to a registry, for agents that are
// described by a spec. They all use the given display of ws, which a spec
// cannot change.
func Register(r *spec.Registry, ws workspace.Workspace, display string) {
	r.Add("computer", "Uses a desktop with mouse and keyboard.", func(_ context.Context, c Config) (agent.Option, error) {
		o := c.Options()
		o.Display = display
		return New(ws, o), nil
	})
}

// Config is the part of [Options] that a spec can contain.
type Config struct {
	Approve bool          `json:"approve,omitzero" description:"Have a person agree to everything that is done with mouse and keyboard"`
	MaxSize int           `json:"max_size,omitzero" minimum:"200" description:"The longest side of the pictures of the screen, in pixels. The default is 1280"`
	Pause   spec.Duration `json:"pause,omitzero" description:"How long programs have to react before the picture is taken. The default is 1s"`
}

// Options returns the options that a config stands for, without a display.
func (c Config) Options() Options {
	o := Options{MaxSize: c.MaxSize, Pause: time.Duration(c.Pause)}
	if c.Approve {
		o.Approve = func(context.Context, []Action) bool { return true }
	}
	return o
}
