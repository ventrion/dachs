package compact

import (
	"context"
	"fmt"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
)

type autoSpec struct {
	At         float64        `json:"at,omitzero" description:"Share of the context window in use from which on the conversation is shortened" maximum:"1"`
	Tokens     int            `json:"tokens,omitzero" description:"Number of tokens to use instead"`
	Target     float64        `json:"target,omitzero" description:"Share of the window that should be in use afterwards" maximum:"1"`
	Window     int            `json:"window,omitzero" description:"Size of the context window in tokens"`
	Strategies []spec.Ability `json:"strategies,omitempty" description:"What to do, in this order: clear_results, outdated, judge, summarize, drop, native. Each is a name or an object with its configuration"`
}

type clearSpec struct {
	Keep   int      `json:"keep,omitzero"`
	Tools  []string `json:"tools,omitempty"`
	Except []string `json:"except,omitempty"`
	Args   bool     `json:"args,omitzero"`
	Least  float64  `json:"least,omitzero"`
}

type summarySpec struct {
	Model       *spec.Model `json:"model,omitempty"`
	Keep        int         `json:"keep,omitzero"`
	KeepUser    int         `json:"keep_user,omitzero"`
	Length      int         `json:"length,omitzero"`
	Prompt      string      `json:"prompt,omitzero"`
	InPlace     bool        `json:"in_place,omitzero"`
	ResultChars int         `json:"result_chars,omitzero"`
}

type judgeSpec struct {
	Model       *spec.Model `json:"model,omitempty"`
	Keep        int         `json:"keep,omitzero"`
	ResultChars int         `json:"result_chars,omitzero"`
}

type limitSpec struct {
	Tools []string `json:"tools,omitempty" description:"Tools this is for. The default is all"`
	Over  int      `json:"over" description:"Number of characters from which on a result is cut" minimum:"1"`
	Keep  int      `json:"keep,omitzero" description:"How many characters stay. The default is as many as possible"`
	Part  string   `json:"part,omitzero" description:"Which part stays" enum:"head,tail,ends" default:"ends"`
	// Digest has a model write down what matters.
	Digest *spec.Model `json:"digest,omitempty" description:"Model that writes a summary instead"`
}

// Register adds the options of this package to a registry, for agents that are
// described by a spec: compaction, context_gauge, clamp_responses,
// compact_tool, shorten_results and limit_results.
func Register(r *spec.Registry) {
	r.Add("compaction", "Shortens the conversation when the context window is nearly full.", func(ctx context.Context, c autoSpec) (agent.Option, error) {
		conf := Config{At: c.At, Tokens: c.Tokens, Target: c.Target, Window: c.Window}
		for _, a := range c.Strategies {
			s, err := strategyOf(ctx, r, a)
			if err != nil {
				return nil, fmt.Errorf("strategy %s: %w", a.Name, err)
			}
			conf.Strategies = append(conf.Strategies, s)
		}
		return Auto(conf), nil
	})
	r.Add("context_gauge", "Reports how full the context window is, to the model as well if at is set.", func(_ context.Context, c Warning) (agent.Option, error) {
		return Gauge(c), nil
	})
	r.Add("clamp_responses", "Shortens very long texts of the model in later requests.", func(_ context.Context, c Clamp) (agent.Option, error) {
		return ClampResponses(c), nil
	})
	r.Add("compact_tool", "Lets the model shorten the conversation itself. It needs compaction.", func(_ context.Context, c ToolConfig) (agent.Option, error) {
		return Tool(c), nil
	})
	r.Add("shorten_results", "Lets the model replace long results of tools with a summary.", func(context.Context, struct{}) (agent.Option, error) {
		return ShortenResults(), nil
	})
	r.Add("limit_results", "Cuts long results of tools. The model can read the rest with another tool.", func(ctx context.Context, c limitSpec) (agent.Option, error) {
		rule, keep := Rule{Tools: c.Tools, Over: c.Over}, c.Keep
		if keep <= 0 {
			keep = c.Over
		}
		switch {
		case c.Digest != nil:
			m, err := r.Model(ctx, *c.Digest)
			if err != nil {
				return nil, err
			}
			rule.Cut = Digest(m)
		case c.Part == "head":
			rule.Cut = Head(keep)
		case c.Part == "tail":
			rule.Cut = Tail(keep)
		default:
			rule.Cut = Ends(keep)
		}
		return LimitResults(rule), nil
	})
}

func strategyOf(ctx context.Context, r *spec.Registry, a spec.Ability) (Strategy, error) {
	read := func(v any) error {
		if len(a.Config) == 0 {
			return nil
		}
		return jsonx.Unmarshal(a.Config, v, jsonx.Strict)
	}
	model := func(m *spec.Model) (llm.Model, error) {
		if m == nil {
			return nil, nil
		}
		return r.Model(ctx, *m)
	}
	switch a.Name {
	case "clear_results":
		var c clearSpec
		err := read(&c)
		return ClearResults(Results{Keep: c.Keep, Tools: c.Tools, Except: c.Except, Args: c.Args, Least: c.Least}), err
	case "outdated":
		var c struct {
			Tools []string `json:"tools"`
		}
		err := read(&c)
		return Outdated(SameArgs(c.Tools...)), err
	case "judge":
		var c judgeSpec
		if err := read(&c); err != nil {
			return Strategy{}, err
		}
		m, err := model(c.Model)
		return Judge(Relevance{Model: m, Keep: c.Keep, ResultChars: c.ResultChars}), err
	case "summarize":
		var c summarySpec
		if err := read(&c); err != nil {
			return Strategy{}, err
		}
		m, err := model(c.Model)
		return Summarize(Summary{Model: m, Keep: c.Keep, KeepUser: c.KeepUser, Length: c.Length, Prompt: c.Prompt, InPlace: c.InPlace, ResultChars: c.ResultChars}), err
	case "drop":
		var c struct {
			Keep     int    `json:"keep,omitzero"`
			KeepUser int    `json:"keep_user,omitzero"`
			Note     string `json:"note,omitzero"`
		}
		err := read(&c)
		return Drop(Window{Keep: c.Keep, KeepUser: c.KeepUser, Note: c.Note}), err
	case "native":
		return Native(), read(&struct{}{})
	}
	return Strategy{}, fmt.Errorf("there is no such strategy")
}
