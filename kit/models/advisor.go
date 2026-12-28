package models

import (
	"cmp"
	"context"
	"errors"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/transcript"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

// Advisor configures [Advise].
type Advisor struct {
	// Model gives the advice. It is usually stronger than the one that does the
	// work.
	Model llm.Model
	// MaxUses limits how often it can be asked in a run.
	MaxUses int
	// Settings are those for the advice. MaxTokens limits its length.
	Settings llm.Settings
	// Conversation shows the conversation to the advisor. Otherwise it only
	// knows what the question says.
	Conversation bool
	// Guide replaces the instructions of the advisor.
	Guide string
	// Local asks the advisor always from here. Otherwise the provider does if
	// it can, which is the case if both models are of the same provider and it
	// has such a tool. It then sees the whole conversation; Settings other than
	// MaxTokens, Conversation and Guide have no effect, and MaxUses limits the
	// uses in one request.
	Local bool
}

const advising = `You advise another model that is working on a task. It asks you before it commits to something, or when it is stuck. Answer the question directly: say what you recommend and why, point out what it has overlooked, and name the next steps if that helps. If the question lacks something you would have to know, say what, and give the best advice you can without it. Be brief.`

// Advise lets the model consult another one, with the tool advisor. It decides
// for itself when to do so. If advice is required in certain situations, say so
// in the instructions of the agent.
func Advise(a Advisor) agent.Option {
	return func(s *agent.Setup) error {
		if a.Model == nil {
			return errors.New("models: an Advisor needs a Model")
		}
		adviser, err := agent.New[string](a.Model, agent.Name("advisor"), agent.Instructions(cmp.Or(a.Guide, advising)), agent.Settings(a.Settings), durable.Agent())
		if err != nil {
			return err
		}
		mu, uses := sync.Mutex{}, 0
		ask := tool.New("advisor", "Asks a stronger model for advice. Use it before decisions that are expensive to correct, and when you are stuck.",
			func(ctx context.Context, in question) (string, error) {
				mu.Lock()
				uses++
				n := uses
				mu.Unlock()
				if a.MaxUses > 0 && n > a.MaxUses {
					return "", llm.Failf("You have used all %d consultations. Go on without advice.", a.MaxUses)
				}
				prompt := in.Question
				if a.Conversation {
					record := transcript.Render(agent.RunFrom(ctx).Messages(), transcript.Options{ResultChars: 4000})
					prompt = transcript.Note + "\n\n" + transcript.Element("transcript", "", transcript.Cut(record, 200_000)) + "\nThe question:\n" + in.Question
				}
				r, err := adviser.Run(ctx, prompt)
				if err != nil {
					return "", err
				}
				return r.Output, nil
			}, tool.OfKind(tool.Thinks))
		remote := func(ctx context.Context) bool {
			m := agent.RunFrom(ctx).Model()
			return !a.Local && m != nil && m.Info().Provider == a.Model.Info().Provider && m.Info().Profile.Supports(native.KindAdvisor)
		}
		return s.Apply(
			agent.Tools(ask.With(tool.PreparedBy(func(ctx context.Context, _ *tool.Tool) (bool, error) { return !remote(ctx), nil }))),
			agent.NativeFunc(func(ctx context.Context) ([]llm.NativeTool, error) {
				if !remote(ctx) {
					return nil, nil
				}
				return []llm.NativeTool{&native.Advisor{Model: a.Model.Info().Name, MaxUses: a.MaxUses, MaxTokens: a.Settings.MaxTokens}}, nil
			}),
		)
	}
}

type question struct {
	Question string `json:"question" description:"The question with everything needed to answer it: the goal, what you know, the options, and what you intend to do"`
}
