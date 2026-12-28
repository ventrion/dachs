package finish

import (
	"context"
	"errors"
	"fmt"
	"regexp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
)

type goalSpec struct {
	Text        string      `json:"text" description:"What has to be achieved"`
	Judge       *spec.Model `json:"judge" description:"Model that decides whether it was achieved"`
	Rounds      int         `json:"rounds,omitzero" description:"How often the agent may be sent back"`
	Interactive bool        `json:"interactive,omitzero" description:"Whether there is somebody who answers questions"`
}

type checksSpec struct {
	Commands []string `json:"commands,omitempty" description:"Regular expressions for the commands that check the work"`
	Edits    []string `json:"edits,omitempty" description:"Regular expressions for commands that change files"`
	Exempt   []string `json:"exempt,omitempty" description:"Patterns for names of files that need no check"`
	Attempts int      `json:"attempts,omitzero" description:"How often the agent is sent back"`
	Prompt   string   `json:"prompt,omitzero" description:"What it is told then"`
}

// Register adds the options of this package to a registry, for agents that are
// described by a spec: goal, refine and check_work.
func Register(r *spec.Registry) {
	r.Add("goal", "Lets the agent only finish when a goal was reached.", func(ctx context.Context, c goalSpec) (agent.Option, error) {
		if c.Judge == nil {
			return nil, errors.New("a judge is needed")
		}
		m, err := r.Model(ctx, *c.Judge)
		return WhenReached(Goal{Text: c.Text, Judge: m, Rounds: c.Rounds, Interactive: c.Interactive}), err
	})
	r.Add("refine", "Has the model review its answer before it is accepted.", func(_ context.Context, c Refine) (agent.Option, error) {
		return WhenRefined(c), nil
	})
	r.Add("check_work", "Lets the agent only finish when its last changes were checked, for example by running the tests.", func(_ context.Context, c checksSpec) (agent.Option, error) {
		commands, err := compile(c.Commands)
		if err != nil {
			return nil, err
		}
		edits, err := compile(c.Edits)
		return WhenChecked(Checks{Commands: commands, Edits: edits, Exempt: c.Exempt, Attempts: c.Attempts, Prompt: c.Prompt}), err
	})
}

func compile(list []string) ([]*regexp.Regexp, error) {
	var all []*regexp.Regexp
	for _, s := range list {
		re, err := regexp.Compile(s)
		if err != nil {
			return nil, fmt.Errorf("the pattern %q: %w", s, err)
		}
		all = append(all, re)
	}
	return all, nil
}
