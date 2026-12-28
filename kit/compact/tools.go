package compact

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/tokens"
	"github.com/ventrion/dachs/internal/transcript"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// ToolConfig configures [Tool].
type ToolConfig struct {
	// Least is how many tokens must be in use for it to be worthwhile. The
	// default is a tenth of the context window.
	Least int `json:"least,omitzero" description:"How many tokens must be in use"`
	// PerRun is how often it can be used in a run. The default is 3.
	PerRun int `json:"per_run,omitzero" description:"How often it can be used in a run"`
}

// Tool lets the model decide when the conversation is shortened, since it knows
// best when a part of its work is finished. The agent needs [Auto], too.
func Tool(c ToolConfig) agent.Option {
	type args struct {
		Focus string `json:"focus,omitzero" description:"What you will need most for the rest of your work"`
	}
	return func(s *agent.Setup) error {
		used := 0
		return s.Apply(agent.Tools(tool.New("compact_conversation",
			"Replaces the older part of this conversation with a summary, to make room. Use it when you have finished a part of your work and do not need its details any more.",
			func(ctx context.Context, in args) (string, error) {
				run := agent.RunFrom(ctx)
				st := stateOf(run)
				if !st.active {
					return "", errors.New("the agent has the option compact.Tool, but not compact.Auto")
				}
				win, _ := window(run.Model(), 0)
				if n := size(run.Messages(), run.Model(), st.prompt(), tokens.Text); n < cmp.Or(c.Least, win/10) {
					return "", llm.Failf("The conversation is still short (about %d tokens). There is no need for this now.", n)
				}
				if used >= cmp.Or(c.PerRun, 3) {
					return "", llm.Failf("You cannot do this any more in this task.")
				}
				used++
				Request(ctx, in.Focus)
				return "The conversation will be shortened before your next message.", nil
			}, tool.Exclusive(), tool.OfKind(tool.Thinks))))
	}
}

// ShortenResults gives the model a tool with which it can replace the result of
// a tool it has just read with its own summary, for example if a search has
// found far too much.
func ShortenResults() agent.Option {
	type args struct {
		Number  int    `json:"number" description:"Which of the results you have just received, counted from 1" minimum:"1"`
		Summary string `json:"summary" description:"Everything in it that you still need. You will not see the result again"`
	}
	return agent.Options(
		agent.Tools(tool.New("shorten_result",
			"Replaces a long result of a tool that you have just received with your summary of it, to keep this conversation short. Use it when most of a long result is of no use to you.",
			func(ctx context.Context, in args) (string, error) {
				run := agent.RunFrom(ctx)
				results := latestResults(run.Messages())
				if in.Number < 1 || in.Number > len(results) {
					return "", llm.Retryf("There are only %d results that you have just received.", len(results))
				}
				r := results[in.Number-1]
				if len(in.Summary) >= max(len(r.Text), len(r.Stub)) {
					return "", llm.Retryf("The summary is longer than the result.")
				}
				stateOf(run).note(r.CallID, in.Summary)
				return "Done.", nil
			}, tool.OfKind(tool.Thinks))),
		agent.Use(agent.Hooks{History: func(ctx context.Context, h llm.History) (llm.History, error) {
			run := agent.RunFrom(ctx)
			notes := stateOf(run).takeNotes()
			if len(notes) == 0 {
				return h, nil
			}
			e := edit((&Config{}).job(run, h))
			for i, m := range h {
				if r, ok := m.(*llm.Request); ok {
					for k, p := range r.Parts {
						if res, ok := p.(*llm.ToolResultPart); ok && notes[res.CallID] != "" {
							e.stub(i, k, "[You have replaced this result with your summary.]\n"+notes[res.CallID])
						}
					}
				}
			}
			if short := e.done(); short != nil {
				return short, nil
			}
			return h, nil
		}}),
	)
}

// latestResults returns what the last response before the current calls was given.
func latestResults(h llm.History) (results []*llm.ToolResultPart) {
	for _, m := range slices.Backward(h) {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				if res, ok := p.(*llm.ToolResultPart); ok {
					results = append(results, res)
				}
			}
			return results
		}
	}
	return results
}

// Clamp configures [ClampResponses].
type Clamp struct {
	// Max is how many tokens a text or the arguments of a call can have. The
	// default is a quarter of the context window.
	Max int `json:"max,omitzero" description:"How many tokens a text can have"`
	// Keep is how many characters stay of a longer one. The default is 4000.
	Keep int `json:"keep,omitzero" description:"How many characters stay of a longer one"`
}

// ClampResponses cuts what a model has written if it has got out of hand, such
// as thousands of repeated lines. Otherwise the next request could be too long,
// and nothing else would help, since it is the newest message.
func ClampResponses(c Clamp) agent.Option {
	keep := cmp.Or(c.Keep, 4000)
	return agent.Use(agent.Hooks{History: func(ctx context.Context, h llm.History) (llm.History, error) {
		i := len(h) - 1
		for ; i >= 0; i-- {
			if _, ok := h[i].(*llm.Response); ok {
				break
			}
		}
		if i < 0 {
			return h, nil
		}
		win, _ := window(agent.RunFrom(ctx).Model(), 0)
		limit := cmp.Or(c.Max, win/4)
		r := h[i].(*llm.Response)
		parts := slices.Clone(r.Parts)
		changed := false
		for k, p := range parts {
			switch p := p.(type) {
			case *llm.TextPart:
				if len(p.Text) > keep && tokens.Text(p.Text) > limit {
					p = new(*p)
					p.Text, p.Origin.ID, p.Citations = transcript.Cut(p.Text, keep), "", nil
					parts[k], changed = p, true
				}
			case *llm.ToolCallPart:
				if p.Stub == "" && len(p.Args) > keep && tokens.Text(p.Args) > limit {
					p = new(*p)
					p.Stub = string(jsonx.MustMarshal(map[string]string{"shortened": transcript.Cut(p.Args, keep)}))
					parts[k], changed = p, true
				}
			}
		}
		if !changed {
			return h, nil
		}
		r = r.Unlinked()
		r.Parts = parts
		h = slices.Clone(h)
		h[i] = r
		return h, nil
	}})
}

// Size is the event with which [Gauge] says how full the context window is.
type Size struct {
	Tokens, Window int
	// Known is false if the size of the window is a guess.
	Known bool
}

// Share returns how much of the window is in use, from 0 to 1.
func (s *Size) Share() float64 { return float64(s.Tokens) / float64(s.Window) }

func (*Size) EventKind() string { return "context_size" }

// Warning configures [Gauge].
type Warning struct {
	// At is the share of the window from which on the model is told, such as
	// 0.7. By default it is not.
	At float64 `json:"at,omitzero" description:"Share of the context window from which on the model is told"`
	// Window is the size of the window, if the model does not say it.
	Window int `json:"window,omitzero" description:"Size of the context window in tokens"`
}

// Gauge emits a [Size] before each request, for example to show it to the user,
// and can tell the model to come to an end when the window is nearly full.
func Gauge(c Warning) agent.Option {
	return agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
		run := agent.RunFrom(ctx)
		win, known := window(run.Model(), c.Window)
		ev := &Size{size(p.Messages, run.Model(), p, tokens.Text), win, known}
		run.Emit(ev)
		if c.At > 0 && ev.Share() >= c.At {
			text := fmt.Sprintf("%.0f%% of the space for this conversation is used up.", 100*ev.Share())
			if ev.Share() > (1+c.At)/2 {
				text += " Finish now: give the best answer you can with what you have, and say what is missing."
			} else {
				text += " Work towards the end: avoid long results and do only what is still necessary."
			}
			p.Append(&llm.ContextPart{Source: "context window", Text: text, Authority: llm.OperatorAuthority, Time: run.Runtime().Now()})
		}
		return next(ctx, p)
	}})
}

// lines splits a text into lines that can be counted and read one by one.
func lines(text string) []string {
	const longest = 1000
	var out []string
	for line := range strings.Lines(text) {
		line = strings.TrimRight(line, "\r\n")
		for len(line) > longest {
			cut := longest
			for cut > longest-4 && line[cut]&0xc0 == 0x80 { // not in the middle of a character
				cut--
			}
			out = append(out, line[:cut])
			line = line[cut:]
		}
		out = append(out, line)
	}
	return out
}
