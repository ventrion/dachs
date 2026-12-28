package codemode

import (
	"cmp"
	"errors"
	"slices"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/tool"
)

// Workflow configures [Orchestrate].
type Workflow struct {
	// Agents are the names of the tools that stand for agents, as made with the
	// method Tool of [agent.Agent]. The default is delegate_task, the tool of
	// package team.
	Agents []string
	// Tasks is how many tasks can be given in a run, by all of its programs
	// together. The default is 50.
	Tasks int
	// Parallel is how many agents work at the same time. The default is 8.
	Parallel int
	// Guide says when to write a program instead of doing the work itself.
	Guide string
}

const workflowTool = "run_workflow"

// Orchestrate lets the model write programs that divide work among other
// agents: that split a task, have many agents work at the same time, pass on
// what one has found out to the next, and compare or summarize the results.
//
//	lead, err := agent.New[string](model,
//		team.Delegate(team.Config{Members: []team.Member{{Agent: researcher.Any()}, {Agent: critic.Any()}}}),
//		codemode.Orchestrate(codemode.Workflow{}),
//	)
//
// What the agents consume counts towards the limits of the run, so set
// [agent.Limits] that fit: a program of ten lines can keep fifty agents busy.
// The option can be combined with [Tools].
func Orchestrate(c Workflow) agent.Option {
	return func(s *agent.Setup) error {
		if c.Tasks < 0 || c.Parallel < 0 {
			return errors.New("codemode: limits cannot be negative")
		}
		agents := c.Agents
		if len(agents) == 0 {
			agents = []string{"delegate_task"}
		}
		tasks, given := cmp.Or(c.Tasks, 50), 0
		about := workflowIntro
		if c.Guide != "" {
			about += "\n\n" + c.Guide
		}
		k := &coder{
			name: workflowTool, intro: about + "\n\n" + language, room: 20_000, claims: agents,
			takes: func(t tool.Tool) bool { return slices.Contains(agents, t.Name) },
			runner: runner{
				budget: budget{steps: defaultSteps, calls: tasks, output: defaultOutput},
				gate:   gate{free: cmp.Or(c.Parallel, defaultParallel)},
				allowed: func(calls []*call) error {
					if given += len(calls); given > tasks {
						return &stopped{"It gives more tasks than are left of the " + plural(tasks, "task") + " for this conversation. Finish the work with what you have."}
					}
					return nil
				},
			},
		}
		return k.install(s)
	}
}

const workflowIntro = `Runs a program that gives tasks to other agents and works with their answers. Use it if a task consists of several parts that can be worked on at the same time or build on each other; for a single task it is not needed.

An agent sees nothing but the task it is given, so the task has to contain everything it must know, such as the results of other agents. Ask for a short answer in a certain form if the program is to work with it. Have doubtful results checked by another agent.`
