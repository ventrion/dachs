package research

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/kit/web"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability research to a registry, for agents that are
// described by a spec.
func Register(r *spec.Registry) {
	r.Add("research", "Makes the agent a researcher: it searches the web and writes reports with sources.", func(_ context.Context, c Config) (agent.Option, error) {
		o, err := c.Options()
		return New(o), err
	})
}

// Config is the part of [Options] that a spec can contain.
type Config struct {
	Web          web.Config `json:"web" description:"How to search and read"`
	Requests     int        `json:"requests,omitzero" description:"The most requests to the model for one part of a question. The default is 25"`
	Alone        bool       `json:"alone,omitzero" description:"Work without the help of other agents"`
	Instructions string     `json:"instructions,omitzero" description:"Replaces the text about how to work"`
}

// Options returns the options that a config stands for.
func (c Config) Options() (Options, error) {
	w, err := c.Web.Options()
	return Options{Web: w, Requests: c.Requests, Alone: c.Alone, Instructions: c.Instructions}, err
}
