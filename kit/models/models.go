// Package models has agents use models with care: more effort for the steps that
// need it, the right model for a task, and a second opinion.
//
//	a, err := agent.New[string](nil,
//		models.Route(models.Router{
//			Model: small,
//			Choices: []models.Choice{
//				{Name: "fast", Model: small, Use: "Lookups and changes confined to one place."},
//				{Name: "strong", Model: large, Use: "Architecture, security, whatever is expensive to get wrong."},
//			},
//			Default: "strong",
//		}),
//		models.AdaptEffort(models.Effort{}),
//	)
package models

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/transcript"
	"github.com/ventrion/dachs/llm"
)

// Effort configures [AdaptEffort].
type Effort struct {
	// Deliberate is used for steps that need thought. The default is high.
	Deliberate llm.Effort
	// Routine is used for steps that only go on after successful tool calls,
	// such as reading the next file. The default is medium.
	Routine llm.Effort
	// Choose replaces the rule. The conversation, including the request that is
	// about to be sent, is in [agent.Run.Messages]. [llm.EffortDefault] leaves
	// the setting alone.
	Choose func(ctx context.Context) llm.Effort
}

// AdaptEffort has the model think more about the steps that need it than about
// those that do not. A step needs thought if the user has said something, if a
// tool call was not successful, or if the model has to correct itself.
//
// With some providers a change of the effort makes the prompt cache useless. If
// that costs more than the thinking it saves, use [agent.Thinking] instead.
func AdaptEffort(e Effort) agent.Option {
	choose := e.Choose
	if choose == nil {
		choose = func(ctx context.Context) llm.Effort {
			if routine(agent.RunFrom(ctx).Messages()) {
				return cmp.Or(e.Routine, llm.EffortMedium)
			}
			return cmp.Or(e.Deliberate, llm.EffortHigh)
		}
	}
	return agent.SettingsFunc(func(ctx context.Context) (llm.Settings, error) {
		return llm.Settings{Thinking: choose(ctx)}, nil
	})
}

// routine reports whether the model only has to go on.
func routine(h llm.History) bool {
	if len(h) == 0 {
		return false
	}
	r, ok := h[len(h)-1].(*llm.Request)
	if !ok {
		return false
	}
	results := 0
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			if p.Outcome != llm.Succeeded && p.Outcome != llm.Skipped {
				return false
			}
			results++
		case *llm.ContextPart: // a remark, such as the time
		default:
			return false
		}
	}
	return results > 0
}

// Choice is a model a [Router] can choose.
type Choice struct {
	Name  string
	Model llm.Model
	// Use says what the model is good for.
	Use string
}

// Router configures [Route].
type Router struct {
	// Model makes the choice. It should be small and fast.
	Model   llm.Model
	Choices []Choice
	// Default is the name of the choice that is used if Model fails.
	Default string
	// EveryStep makes a new choice before every request instead of only once.
	EveryStep bool
	// Certainty is the probability, up to 1, that Model has to give its choice;
	// otherwise the default is used. Only models that make decisions rather
	// than text report one. The choice of others is always taken.
	Certainty float64
	// Guide tells Model more about how to choose.
	Guide string
}

// Routed says which model was chosen.
type Routed struct {
	Choice string
	// Probability is how certain the choice is, if that is known.
	Probability float64
	// Err is why the default was used instead of a choice.
	Err error
}

// EventKind implements [agent.Event].
func (*Routed) EventKind() string { return "routed" }

const routing = `Choose the model that should handle the next step of a conversation between a user and an assistant. Choose the least capable one that will do it well. Judge by what has to be done now, not by the length of the conversation.

` + transcript.Note

// Route has a model choose the one that does the work, from a list with what
// each is good for. It sees the end of the conversation. The provider of that
// model gets to see it too, before any check of the prompt by other options.
//
// The choice counts towards the limits of the run. A conversation that changes
// between models cannot use the prompt cache of either to the full.
func Route(r Router) agent.Option {
	return func(s *agent.Setup) error {
		var names []string
		var menu strings.Builder
		for _, c := range r.Choices {
			if c.Name == "" || c.Use == "" || c.Model == nil {
				return fmt.Errorf("models: the choice %q needs a name, a model and what to use it for", c.Name)
			}
			names = append(names, c.Name)
			fmt.Fprintf(&menu, "\n- %s: %s", c.Name, c.Use)
		}
		byDefault := slices.Index(names, r.Default)
		switch {
		case r.Model == nil:
			return errors.New("models: a Router needs a Model")
		case byDefault < 0:
			return fmt.Errorf("models: the default %q is not among the choices", r.Default)
		}
		a, err := agent.New[string](r.Model, agent.Name("router"), durable.Agent(),
			agent.Instructions(routing, "The models:"+menu.String(), r.Guide),
			agent.Output(agent.Choice("model", "The model for the next step.", names...)))
		if err != nil {
			return fmt.Errorf("models: %w", err)
		}
		var chosen llm.Model
		return s.Apply(agent.ModelFunc(func(ctx context.Context) (llm.Model, error) {
			if chosen != nil && !r.EveryStep {
				return chosen, nil
			}
			run := agent.RunFrom(ctx)
			ev := &Routed{Choice: r.Default}
			chosen = r.Choices[byDefault].Model
			material := transcript.Render(run.Messages(), transcript.Options{ResultChars: 2000})
			res, err := a.Run(ctx, transcript.Element("transcript", "", tail(material, 20_000)))
			switch {
			case ctx.Err() != nil:
				return nil, context.Cause(ctx)
			case err != nil:
				// A limit of this run is not a failure of the router.
				if l, ok := errors.AsType[*agent.LimitError](err); ok {
					return nil, l
				}
				ev.Err = err
			default:
				ev.Choice, ev.Probability = res.Output, probability(res.Response(), res.Output)
				if ev.Probability > 0 && ev.Probability < r.Certainty {
					ev.Choice, ev.Err = r.Default, fmt.Errorf("models: %s was only chosen with a probability of %.2f", res.Output, ev.Probability)
				}
				chosen = r.Choices[slices.Index(names, ev.Choice)].Model
			}
			run.Emit(ev)
			return chosen, nil
		}))
	}
}

// tail returns the last n bytes or so of a transcript, from the start of a line.
func tail(s string, n int) string {
	if len(s) <= n {
		return s
	}
	s = s[len(s)-n:]
	if _, rest, ok := strings.Cut(s, "\n"); ok {
		s = rest
	}
	return "[The beginning was left out.]\n" + strings.ToValidUTF8(s, "")
}

// probability returns how certain a choice is, or 0 if that is not known.
func probability(r *llm.Response, choice string) float64 {
	if r != nil && r.Certainty != nil {
		for _, answers := range r.Certainty.Fields { // there is only one field
			return answers[choice]
		}
	}
	return 0
}
