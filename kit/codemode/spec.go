package codemode

import (
	"context"
	"errors"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
)

// Register adds the abilities "code" and "workflow" to a registry, for agents
// that are described by a spec. The store is for tools the model saves. Without
// one, specs cannot ask for that.
func Register(r *spec.Registry, saved store.Store) {
	r.Add("code", "Lets the model run programs that call the other tools.", func(_ context.Context, c struct {
		Tools    []string `json:"tools,omitempty" description:"The tools programs can call, which the model no longer sees itself. Default: all but those for planning and asking"`
		Describe int      `json:"describe,omitzero" description:"How many bytes the descriptions of functions may take. The default is 20000"`
		Calls    int      `json:"calls,omitzero" description:"How many calls a program may make. The default is 100"`
		Parallel int      `json:"parallel,omitzero" description:"How many of them are made at the same time. The default is 8"`
		Steps    int      `json:"steps,omitzero" description:"How much a program may calculate. The default is 3000000, which is a second or two"`
		Output   int      `json:"output,omitzero" description:"How many bytes of output the model reads. The default is 30000"`
		Keep     int      `json:"keep,omitzero" description:"How many bytes of variables are kept for the next program. The default is none"`
		Save     string   `json:"save,omitzero" enum:"approved,all" description:"Lets the model save programs as tools for later: only those a person has approved, or all"`
	}) (agent.Option, error) {
		conf := Config{Tools: c.Tools, Describe: c.Describe, Calls: c.Calls, Parallel: c.Parallel, Steps: c.Steps, Output: c.Output, Keep: c.Keep}
		if c.Save != "" {
			if saved == nil {
				return nil, errors.New("codemode: there is no store for saved tools")
			}
			conf.Library = &Library{Store: saved, Approval: c.Save != "all"}
		}
		return Tools(conf), nil
	})
	r.Add("workflow", "Lets the model run programs that divide work among other agents. Needs an ability such as team that provides these.", func(_ context.Context, c struct {
		Agents   []string `json:"agents,omitempty" description:"The tools that stand for agents. The default is delegate_task"`
		Tasks    int      `json:"tasks,omitzero" description:"How many tasks can be given in a run. The default is 50"`
		Parallel int      `json:"parallel,omitzero" description:"How many agents work at the same time. The default is 8"`
		Guide    string   `json:"guide,omitzero" description:"When to write such a program"`
	}) (agent.Option, error) {
		return Orchestrate(Workflow{Agents: c.Agents, Tasks: c.Tasks, Parallel: c.Parallel, Guide: c.Guide}), nil
	})
}
