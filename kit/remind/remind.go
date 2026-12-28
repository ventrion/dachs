// Package remind tells a model at the right moment what it would otherwise
// forget or cannot know.
//
//	a, err := agent.New[string](model,
//		remind.That(
//			remind.Reminder{Text: "Run the tests before you say that you are done.", When: remind.After("edit_file"), Once: true},
//			remind.Reminder{Write: remind.Task, When: remind.Every(20)},
//		),
//		remind.Time(remind.Clock{}),
//		remind.Timers(remind.TimerConfig{}),
//	)
//
// Instructions at the start of a long conversation lose their effect. [That]
// repeats them when it matters, and package kit/guard can have another model
// watch whether the agent has lost its way. With [Timers] the model can set reminders for
// itself. [Time], [Directory] and [OtherModels] keep it informed about its
// surroundings.
//
// [WatchCache] reminds the developer instead: it reports with events when the
// provider's prompt cache is not used as it should be.
package remind

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/transcript"
	"github.com/ventrion/dachs/llm"
)

// Reminder is something to tell the model under a condition.
type Reminder struct {
	// Text is what the model is told, in the name of the operator.
	Text string
	// Write makes up the text at that moment, instead of Text. It can return
	// nil if there is nothing to say. The part has the Authority that Write
	// gives it, which is none by default. See [Task].
	Write func(ctx context.Context) (*llm.ContextPart, error)
	// When is the condition. Without one, the reminder is part of every request.
	When Condition
	// Once leaves the reminder out as long as the model can still see the same
	// text from the last time.
	Once bool
	// Passing reminders are only part of the current request. By default a
	// reminder stays in the conversation, which is kinder to prompt caches.
	Passing bool
}

// Condition says whether it is time for a reminder. It is asked once before
// each request to the model. h is the conversation, and its last message is the
// request about to be sent. A condition should look at nothing but h and the
// time, so that it holds in the same way when a run is continued elsewhere.
type Condition func(ctx context.Context, h llm.History) bool

// Every is met whenever the model has given n more responses in the
// conversation.
func Every(n int) Condition {
	return func(_ context.Context, h llm.History) bool {
		responses := 0
		for _, m := range h {
			if _, ok := m.(*llm.Response); ok {
				responses++
			}
		}
		return n > 0 && responses > 0 && responses%n == 0
	}
}

// After is met when one of the tools has just been used.
func After(tools ...string) Condition {
	return func(_ context.Context, h llm.History) bool {
		r, ok := h[len(h)-1].(*llm.Request)
		return ok && slices.ContainsFunc(r.Parts, func(p llm.RequestPart) bool {
			res, ok := p.(*llm.ToolResultPart)
			return ok && slices.Contains(tools, res.Tool) && (res.Outcome == llm.Succeeded || res.Outcome == llm.Failed)
		})
	}
}

// Without is met when the model has given n responses without calling any of the
// tools, and again after n more. The count begins anew when the user says
// something.
func Without(n int, tools ...string) Condition {
	return func(_ context.Context, h llm.History) bool {
		idle := 0
		for _, m := range slices.Backward(h) {
			switch m := m.(type) {
			case *llm.Response:
				if slices.ContainsFunc(m.ToolCalls(), func(c *llm.ToolCallPart) bool { return slices.Contains(tools, c.Tool) }) {
					return n > 0 && idle > 0 && idle%n == 0
				}
				idle++
			case *llm.Request:
				if userSaid(m) != "" {
					return n > 0 && idle > 0 && idle%n == 0
				}
			}
		}
		return n > 0 && idle > 0 && idle%n == 0
	}
}

// At is met once, with the first request after a time.
func At(t time.Time) Condition {
	return func(ctx context.Context, h llm.History) bool {
		for _, m := range slices.Backward(h) {
			if r, ok := m.(*llm.Response); ok {
				if !r.Time.Before(t) {
					return false // it has been met before that response
				}
				break
			}
		}
		now, err := now(ctx)
		return err == nil && !now.Before(t)
	}
}

// now returns the time, which stays the same when a workflow is repeated.
func now(ctx context.Context) (time.Time, error) {
	if durable.In(ctx) {
		return durable.Now(ctx)
	}
	return agent.RunFrom(ctx).Runtime().Now(), nil
}

// Reminded is the event for something the model is told by [That] or [Timers].
type Reminded struct{ Part *llm.ContextPart }

// EventKind implements [agent.Event].
func (*Reminded) EventKind() string { return "reminded" }

const source = "reminder"

// That reminds the model of something when a condition is met.
func That(reminders ...Reminder) agent.Option {
	return func(s *agent.Setup) error {
		for _, r := range reminders {
			if (r.Text == "") == (r.Write == nil) {
				return errors.New("remind: a Reminder needs either a Text or Write")
			}
		}
		var passing []llm.RequestPart // for the next request
		return s.Apply(agent.Use(agent.Hooks{
			Compose: func(ctx context.Context, r *llm.Request) error {
				passing = nil
				run := agent.RunFrom(ctx)
				h := append(run.Messages(), r)
				for _, rem := range reminders {
					if rem.When != nil && !rem.When(ctx, h) {
						continue
					}
					part := &llm.ContextPart{Text: rem.Text, Authority: llm.OperatorAuthority}
					if rem.Write != nil {
						var err error
						if part, err = rem.Write(ctx); err != nil {
							return fmt.Errorf("remind: %w", err)
						}
						if part == nil || part.Text == "" {
							continue
						}
						part = new(*part)
					}
					part.Source = cmp.Or(part.Source, source)
					if rem.Once && sees(run, h, part) {
						continue
					}
					part.Time = run.Runtime().Now()
					if rem.Passing {
						passing = append(passing, part)
					} else {
						r.Parts = append(r.Parts, part)
					}
					run.Emit(&Reminded{part})
				}
				return nil
			},
			Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
				if len(passing) > 0 {
					p.Append(passing...)
				}
				return next(ctx, p)
			},
		}))
	}
}

// sees reports whether the model still sees the same text from before.
func sees(run *agent.Run, h llm.History, part *llm.ContextPart) bool {
	for _, m := range h[h.InView(provider(run)):] {
		r, ok := m.(*llm.Request)
		if ok && slices.ContainsFunc(r.Parts, func(p llm.RequestPart) bool {
			c, ok := p.(*llm.ContextPart)
			return ok && c.Source == part.Source && c.Text == part.Text
		}) {
			return true
		}
	}
	return false
}

func provider(run *agent.Run) string {
	if m := run.Model(); m != nil {
		return m.Info().Provider
	}
	return ""
}

// userSaid returns what the user has said with a request, or "" if they have
// not. What they say while tools are at work does not count.
func userSaid(r *llm.Request) string {
	var said []string
	for _, p := range r.Parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			return ""
		case *llm.UserPart:
			said = append(said, transcript.User(p))
		}
	}
	return strings.TrimSpace(strings.Join(said, "\n"))
}

// Task writes a reminder of what the user has asked for last, for agents that
// lose sight of it while they work.
func Task(ctx context.Context) (*llm.ContextPart, error) {
	for _, m := range slices.Backward(agent.RunFrom(ctx).Messages()) {
		if r, ok := m.(*llm.Request); ok {
			if said := userSaid(r); said != "" {
				return &llm.ContextPart{Text: "You are still working on this request of the user:\n" + transcript.Cut(said, 4000), Authority: llm.UserAuthority}, nil
			}
		}
	}
	return nil, nil
}
