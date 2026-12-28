package limits

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// PerRun configures [Calls].
type PerRun struct {
	// Tools says how often the model may call each of these tools.
	Tools map[string]int `json:"tools,omitzero" description:"How often each of these tools can be called in a run"`
	// Total is how many calls it may make altogether.
	Total int `json:"total,omitzero" description:"How many calls are possible altogether"`
	// Once are tools that need not be called again with the same arguments.
	Once []string `json:"once,omitzero" description:"Tools that need not be called again with the same arguments"`
}

// Calls limits how often a run may use its tools. The model is told when it
// has used up its calls and goes on without them, unlike with
// [agent.Limits.ToolCalls], which ends the run.
//
// Calls that wait for approval, and those that another option does not let
// through, are not counted.
func Calls(c PerRun) agent.Option {
	return func(s *agent.Setup) error {
		for _, name := range slices.Sorted(maps.Keys(c.Tools)) {
			if c.Tools[name] < 1 {
				return fmt.Errorf("limits: %d calls of %s; use agent.MapTools to remove a tool", c.Tools[name], name)
			}
		}
		var mu sync.Mutex
		used, total, made := map[string]int{}, 0, map[string]bool{}
		check := func(tool, key string) error {
			switch n, limited := c.Tools[tool]; {
			case limited && used[tool] >= n:
				return llm.Failf("You have used all %d calls of %s. Go on without it.", n, tool)
			case c.Total > 0 && total >= c.Total:
				return llm.Failf("You have used all %d tool calls. Go on without tools.", c.Total)
			case made[key]:
				return llm.Failf("You have already made this call of %s with the same arguments. Its result, or a summary of it, is further up.", tool)
			}
			return nil
		}
		// As the last one it sees only the calls that are really made.
		s.Last(func(s *agent.Setup) error {
			return s.Apply(agent.Use(agent.Hooks{Tool: func(ctx context.Context, call *agent.ToolCall, next agent.ToolFunc) (any, error) {
				name, key := call.Tool.Name, ""
				if slices.Contains(c.Once, name) {
					args := slices.Clone(call.Args)
					if err := args.Canonicalize(); err != nil {
						return nil, err
					}
					key = name + string(args)
				}
				mu.Lock()
				if err := check(name, key); err != nil {
					mu.Unlock()
					return nil, err
				}
				used[name]++
				total++
				if key != "" {
					made[key] = true
				}
				mu.Unlock()

				v, err := next(ctx, call)
				if err != nil {
					mu.Lock()
					defer mu.Unlock()
					delete(made, key) // it may be tried again
					if _, paused := errors.AsType[*tool.PauseError](err); paused {
						used[name]--
						total--
					}
				}
				return v, err
			}}))
		})
		return nil
	}
}
