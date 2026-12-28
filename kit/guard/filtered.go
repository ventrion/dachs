package guard

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
)

// Unfiltered ends the run with [llm.ErrContentFiltered] if a content filter of
// the provider has cut a response short. Without it, the text that came before
// can be the answer. To ask another model instead, use [llm.Unfiltered] in an
// [llm.Fallback].
func Unfiltered() agent.Option {
	return agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
		r, err := next(ctx, p)
		if err != nil {
			return nil, err
		}
		return r, llm.Unfiltered(r)
	}})
}
