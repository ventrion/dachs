package limits

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/tokens"
	"github.com/ventrion/dachs/llm"
)

// WrappedUp is the key under which [agent.Result.Meta] says which limit made
// [WrapUp] end a run early, such as "requests" or "time".
const WrappedUp = "wrapped_up"

// WrapUpConfig configures [WrapUp].
type WrapUpConfig struct {
	// Prompt replaces what the model is told with its last request.
	Prompt string `json:"prompt,omitzero" description:"What the model is told with its last request"`
	// Reserve is time to keep free before the run's time is over, in addition
	// to what the answer probably takes.
	Reserve time.Duration `json:"reserve,omitzero" description:"Time to keep free before the time is over"`
}

// WrapUp has the model answer with what it has found out so far when the run is
// about to reach one of its [agent.Limits] or the end of its time, instead of
// failing with an error.
//
// It estimates what further requests consume from those made so far. A run can
// still exceed a limit if a response is much longer than the ones before.
func WrapUp(c WrapUpConfig) agent.Option {
	prompt := cmp.Or(c.Prompt, "This is the last response you can give, because the run is about to reach a limit. You cannot call tools any more. Give your final answer now, based on what you have. Say briefly what is missing or was not checked.")
	return func(s *agent.Setup) error {
		w := &wrapUp{reserve: c.Reserve}
		// Other options may send requests of their own, which count too.
		s.Last(func(s *agent.Setup) error {
			return s.Apply(agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
				run := agent.RunFrom(ctx)
				start := run.Runtime().Now()
				if !w.last.IsZero() {
					w.longestStep = max(w.longestStep, start.Sub(w.last))
				}
				w.last = start
				if limit := w.reached(ctx, run, tokens.Text(prompt)); limit != "" {
					run.SetMeta(WrappedUp, limit)
					p.ToolChoice = finalChoice(p)
					p.Append(remark(ctx, "limits", prompt))
				}
				resp, err := next(ctx, p)
				if err == nil {
					w.record(resp, run.Runtime().Now().Sub(start))
				}
				return resp, err
			}}))
		})
		return nil
	}
}

// finalChoice leaves only those tools that deliver the output.
func finalChoice(p *llm.Prompt) llm.ToolChoice {
	c := llm.ToolChoice{Mode: llm.ChooseNone}
	for _, t := range p.Tools {
		if t.Output {
			c.Mode, c.Names = llm.ChooseAuto, append(c.Names, t.Name)
		}
	}
	if len(c.Names) > 0 && p.NeedsTool {
		c.Mode = llm.ChooseRequired
	}
	return c
}

type wrapUp struct {
	reserve                      time.Duration
	last                         time.Time // when the last request was sent
	longestStep, slowestResponse time.Duration
	before, latest               *llm.Usage // of the last two responses
	mostOutput, mostCalls        int
}

func (w *wrapUp) record(r *llm.Response, took time.Duration) {
	w.slowestResponse = max(w.slowestResponse, took)
	w.before, w.latest = w.latest, new(r.Usage)
	w.mostOutput = max(w.mostOutput, r.Usage.OutputTokens)
	w.mostCalls = max(w.mostCalls, len(r.ToolCalls()))
}

// reached returns the limit that leaves room for a single request, if any.
func (w *wrapUp) reached(ctx context.Context, run *agent.Run, promptTokens int) string {
	l, u := run.Limits(), run.Usage()
	if l.Requests > 0 && u.Requests+2 > l.Requests {
		return "requests"
	}
	if l.ToolCalls > 0 && u.ToolCalls+max(w.mostCalls, 1) > l.ToolCalls {
		return "tool_calls"
	}
	if w.latest != nil {
		// Each request is longer than the one before by the same amount.
		two := func(of func(*llm.Usage) float64) float64 {
			growth := 0.0
			if w.before != nil {
				growth = max(0, of(w.latest)-of(w.before))
			}
			return 2*of(w.latest) + 3*growth
		}
		input := two(func(u *llm.Usage) float64 { return float64(u.InputTokens) }) + float64(promptTokens)
		output := float64(2 * w.mostOutput)
		for _, c := range []struct {
			name               string
			limit, used, needs float64
		}{
			{"input_tokens", float64(l.InputTokens), float64(u.InputTokens), input},
			{"output_tokens", float64(l.OutputTokens), float64(u.OutputTokens), output},
			{"total_tokens", float64(l.TotalTokens), float64(u.TotalTokens()), input + output},
			{"cost", l.Cost, u.Cost, two(func(u *llm.Usage) float64 { return u.Cost })},
		} {
			if c.limit > 0 && c.used+c.needs > c.limit {
				return c.name
			}
		}
	}
	if end, ok := ctx.Deadline(); ok && end.Sub(w.last) <= w.longestStep+w.slowestResponse+w.reserve {
		return "time"
	}
	return ""
}

// Remaining configures [ShowRemaining].
type Remaining struct {
	// From is the share of a limit that must have been used before the model is
	// told about it, such as 0.7. By default it is always told.
	From float64 `json:"from,omitzero" description:"Share of a limit from which on the model is told"`
	// Budgets are shown as well.
	Budgets *Budgets `json:"-"`
}

// ShowRemaining tells the model with every request how much of the run's
// [agent.Limits], its time and its budgets is left, so that it can plan. What
// it is told does not stay in the conversation.
func ShowRemaining(c Remaining) agent.Option {
	return agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
		run := agent.RunFrom(ctx)
		l, u := run.Limits(), run.Usage()
		var lines []string
		low := false
		add := func(format string, limit, used float64, show func(float64) string) {
			if limit <= 0 || used < c.From*limit {
				return
			}
			low = low || used >= 0.9*limit
			lines = append(lines, "- "+fmt.Sprintf(format, show(max(0, limit-used))))
		}
		exact := func(n float64) string { return fmt.Sprintf("%.0f", n) }
		add("%s requests, including this one", float64(l.Requests), float64(u.Requests), exact)
		add("%s tool calls", float64(l.ToolCalls), float64(u.ToolCalls), exact)
		add("%s input tokens", float64(l.InputTokens), float64(u.InputTokens), roughly)
		add("%s output tokens", float64(l.OutputTokens), float64(u.OutputTokens), roughly)
		add("%s tokens", float64(l.TotalTokens), float64(u.TotalTokens()), roughly)
		add("%s", l.Cost, u.Cost, dollars)
		if end, ok := ctx.Deadline(); ok {
			now := run.Runtime().Now()
			start, _ := run.Value(startKey{}, func() any { return now }).(time.Time)
			add("%s", end.Sub(start).Seconds(), now.Sub(start).Seconds(), func(s float64) string {
				return time.Duration(s * float64(time.Second)).Truncate(time.Second).String()
			})
		}
		if c.Budgets != nil {
			list, err := c.Budgets.status(ctx)
			if err != nil {
				return nil, err
			}
			for _, b := range list {
				add("%s "+b.where(), b.MaxCost, b.Cost, dollars)
				add("%s tokens "+b.where(), float64(b.MaxTokens), float64(b.Tokens), roughly)
			}
		}
		if len(lines) > 0 {
			text := "What is left for this task:\n" + strings.Join(lines, "\n")
			if low {
				text += "\nCome to an end now."
			}
			p.Append(remark(ctx, "limits", text))
		}
		return next(ctx, p)
	}})
}

type startKey struct{}

// roughly rounds down, to two digits.
func roughly(n float64) string {
	unit := ""
	switch {
	case n >= 1e6:
		n, unit = n/1e6, "M"
	case n >= 1e3:
		n, unit = n/1e3, "k"
	default:
		return fmt.Sprintf("%.0f", n)
	}
	if n < 10 {
		return fmt.Sprintf("about %.1f%s", math.Floor(n*10)/10, unit)
	}
	return fmt.Sprintf("about %.0f%s", math.Floor(n), unit)
}

func dollars(n float64) string { return fmt.Sprintf("$%.2f", math.Floor(n*100+1e-6)/100) }
