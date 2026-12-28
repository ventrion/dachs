// Package bridge puts two fixed tools in front of many others.
//
//	a, err := agent.New[string](model,
//		agent.Tools(github, calendar, mail), // some hundred tools
//		bridge.Tools(bridge.Config{About: "GitHub, the calendar and mail"}),
//	)
//
// The model finds tools with search_tools, which also returns their parameters,
// and calls them with call_tool. What it is sent about tools stays the same
// however many there are, and when some are added or change during a
// conversation, for example those of an MCP server. So the provider's prompt
// cache stays valid.
//
// Behind the two is the search of package agent, with
// [agent.SearchConfig.Fixed]. Calls pass the checks and hooks of the agent under
// the name of the tool that is meant. The price is that the provider cannot make
// sure that arguments have the right form, and that the model has to search
// first. For a few dozen tools that do not change, an [agent.ToolSearch] alone or
// no search at all is better.
package bridge

import (
	"context"
	"errors"
	"slices"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/tool"
)

// Config configures [Tools].
type Config struct {
	// Tools are the names of the tools that are moved behind the bridge. By
	// default these are all, apart from those of the kind tool.Thinks, with which
	// the model plans or asks questions, and those that are marked as needing
	// approval or as external: whoever is asked about a call sees the name of
	// the tool that way, and not call_tool.
	Tools []string
	// Select chooses the tools in place of Tools.
	Select func(t tool.Tool) bool
	// About says in a few words what the tools are for, so that the model knows
	// what to search for.
	About string
	// Max is the number of tools a search returns. The default is 5.
	Max int
	// Find replaces the search by keywords. See [agent.SearchConfig].
	Find func(ctx context.Context, queries []string, tools []tool.Tool) ([]string, error)
}

// Tools moves the tools of the agent behind search_tools and call_tool. It takes
// the place of [agent.ToolSearch].
func Tools(c Config) agent.Option {
	return func(s *agent.Setup) error {
		if c.Select != nil && len(c.Tools) > 0 {
			return errors.New("bridge: use either Tools or Select")
		}
		if c.Max < 0 {
			return errors.New("bridge: Max cannot be negative")
		}
		search := agent.SearchConfig{Max: c.Max, Find: c.Find, Fixed: true}
		if c.About != "" {
			search.Description = "Finds tools that are not listed, and returns their parameters. There are tools for: " + c.About +
				". Call what you find with call_tool. Search before you conclude that something cannot be done."
		}
		return s.Apply(agent.ToolSearch(search), agent.MapTools(func(set tool.Set) tool.Set {
			return tool.Map(set, func(_ context.Context, t *tool.Tool) (bool, error) {
				t.Deferred = t.Deferred || c.takes(*t)
				return true, nil
			})
		}))
	}
}

func (c Config) takes(t tool.Tool) bool {
	switch {
	case c.Select != nil:
		return c.Select(t)
	case len(c.Tools) > 0:
		return slices.Contains(c.Tools, t.Name)
	}
	return t.Kind != tool.Thinks && !t.Approval && !t.External
}
