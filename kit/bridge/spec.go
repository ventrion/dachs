package bridge

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability "bridge" to a registry, for agents that are
// described by a spec.
func Register(r *spec.Registry) {
	r.Add("bridge", "Puts two fixed tools, for searching and for calling, in front of many others.", func(_ context.Context, c struct {
		Tools []string `json:"tools,omitempty" description:"The tools to put behind them. Default: all but those for planning and asking and those that need approval"`
		About string   `json:"about,omitzero" description:"What the tools are for, in a few words"`
		Max   int      `json:"max,omitzero" description:"How many tools a search returns. The default is 5"`
	}) (agent.Option, error) {
		return Tools(Config{Tools: c.Tools, About: c.About, Max: c.Max}), nil
	})
}
