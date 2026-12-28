package guard

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"regexp"
	"slices"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
)

// Register adds the options of this package to a registry, for agents that are
// described by a spec: check_text, judge_text, judge_calls, review_approvals,
// supervise and deny_unanswered.
//
//	{"check_text": {"in": ["text", "results"], "find": ["secrets", "cards"]}}
//	{"check_text": {"in": ["results"], "find": ["injections"], "then": "warn"}}
func Register(r *spec.Registry) {
	open := func(ctx context.Context, m *spec.Model) (llm.Model, error) {
		if m == nil {
			return nil, nil
		}
		return r.Model(ctx, *m)
	}
	r.Add("check_text", "Looks for secrets, personal data, words or attacks in what goes into the agent and what comes out of it.", func(_ context.Context, c findSpec) (agent.Option, error) {
		check, err := c.check()
		if err != nil {
			return nil, err
		}
		return c.option(check)
	})
	r.Add("judge_text", "Has a model decide whether what goes into the agent and what comes out of it follows rules.", func(ctx context.Context, c struct {
		placeSpec
		Policy
		Model *spec.Model `json:"model,omitempty" description:"Model that decides. The default is that of the agent"`
	}) (agent.Option, error) {
		m, err := open(ctx, c.Model)
		if err != nil {
			return nil, err
		}
		c.Policy.Model = m
		return c.option(Judge(c.Policy))
	})
	r.Add("judge_calls", "Has a model decide about tool calls before they are made.", func(ctx context.Context, c reviewerSpec) (agent.Option, error) {
		m, err := open(ctx, c.Model)
		c.Reviewer.Model = m
		return JudgeCalls(c.Reviewer), err
	})
	r.Add("review_approvals", "Has a model decide about calls that need approval, and ask a person only if it is unsure.", func(ctx context.Context, c reviewerSpec) (agent.Option, error) {
		m, err := open(ctx, c.Model)
		c.Reviewer.Model = m
		return ReviewApprovals(c.Reviewer), err
	})
	r.Add("supervise", "Has a model watch the agent and tell it if it has lost its way.", func(ctx context.Context, c struct {
		Supervisor
		Model *spec.Model `json:"model,omitempty" description:"Model that watches. The default is that of the agent"`
	}) (agent.Option, error) {
		m, err := open(ctx, c.Model)
		c.Supervisor.Model = m
		return Supervise(c.Supervisor), err
	})
	r.Add("unfiltered", "Ends the run with an error if a content filter of the provider has cut a response short, even if there is a part of an answer.", func(context.Context, struct{}) (agent.Option, error) {
		return Unfiltered(), nil
	})
	r.Add("deny_unanswered", "Denies calls that need approval, and goes on without answers, for agents that run while nobody is there.", func(_ context.Context, c struct {
		Reason string `json:"reason,omitzero" description:"What the model is told about a call that was not approved"`
	}) (agent.Option, error) {
		return DenyUnanswered(Unanswered{Reason: c.Reason}), nil
	})
}

type reviewerSpec struct {
	Reviewer
	Model *spec.Model `json:"model,omitempty" description:"Model that decides. The default is that of the agent"`
}

// placeSpec says where to look.
type placeSpec struct {
	In    []string `json:"in" description:"Where to look: input is what the user says, text what the model writes, arguments and results those of tools" minItems:"1" enum:"input,text,arguments,results"`
	Tools []string `json:"tools,omitempty" description:"Tools whose arguments and results are checked, if not all. Names can be patterns such as web_*"`
}

// option applies a check in the places.
func (p placeSpec) option(check Check) (agent.Option, error) {
	forTools := check
	if p.Tools != nil {
		forTools = ForTools(p.Tools, check)
	}
	var opts []agent.Option
	for _, place := range []struct {
		name   string
		option agent.Option
	}{{"text", Text(check)}, {"input", Input(check)}, {"arguments", Args(forTools)}, {"results", Results(forTools)}} {
		if slices.Contains(p.In, place.name) {
			opts = append(opts, place.option)
		}
	}
	return agent.Options(opts...), nil
}

type findSpec struct {
	placeSpec
	Find     []string          `json:"find,omitempty" description:"What to look for" enum:"secrets,personal_data,emails,cards,ibans,ssns,injections,exfiltration,comments,invisible"`
	Words    []string          `json:"words,omitempty" description:"Words and phrases to look for"`
	Patterns map[string]string `json:"patterns,omitempty" description:"Regular expressions to look for, by a name that says what they find"`
	Then     string            `json:"then,omitzero" description:"What happens if something is found: redact replaces it, which is the default, warn puts a warning in front of the text, refuse blocks it, retry has the model write it again" enum:"redact,warn,refuse,retry"`
}

var detectors = map[string]Detector{
	"secrets": Secrets, "personal_data": PersonalData, "emails": Emails, "cards": Cards, "ibans": IBANs, "ssns": SSNs,
	"injections": Injections, "exfiltration": Exfiltration, "comments": Comments, "invisible": Invisible,
}

func (c findSpec) check() (Check, error) {
	var list []Detector
	for _, name := range c.Find {
		list = append(list, detectors[name])
	}
	if len(c.Words) > 0 {
		list = append(list, Words(c.Words...))
	}
	for _, name := range slices.Sorted(maps.Keys(c.Patterns)) {
		re, err := regexp.Compile(c.Patterns[name])
		if err != nil {
			return nil, fmt.Errorf("the pattern %s: %w", name, err)
		}
		list = append(list, Pattern(name, re))
	}
	if len(list) == 0 {
		return nil, errors.New("there is nothing to look for; set find, words or patterns")
	}
	switch c.Then {
	case "warn":
		return Warn(list...), nil
	case "refuse":
		return Forbid(list...), nil
	case "retry":
		return Retry(list...), nil
	}
	return Redact(list...), nil
}
