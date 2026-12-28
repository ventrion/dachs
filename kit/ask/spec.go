package ask

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability ask_user to a registry, for agents that are described
// by a spec. If answer is nil, the run pauses for the reply; see [Config].
func Register(r *spec.Registry, answer func(ctx context.Context, q Questions) (Reply, error)) {
	r.Add("ask_user", "Lets the model ask the user questions.", func(_ context.Context, c struct {
		Guide string `json:"guide,omitzero" description:"When to ask"`
	}) (agent.Option, error) {
		return User(Config{Answer: answer, Guide: c.Guide}), nil
	})
}
