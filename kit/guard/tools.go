package guard

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Args checks the arguments of tools before a call is made, and before anybody
// is asked for approval: every text in them, one by one, but not the names of
// members. The model learns about a refusal, the run goes on. The conversation
// keeps the arguments as the model has written them.
//
// With [tool.AskApproval] a check has a person decide. Once a call is approved
// it can still be refused, but not asked about again.
func Args(checks ...Check) agent.Option {
	return option("Args", checks, func(s *agent.Setup, check Check) error {
		s.Last(func(s *agent.Setup) error { // after others have repaired the arguments
			return s.Apply(agent.Use(agent.Hooks{Args: func(ctx context.Context, c *agent.ToolCall) error {
				ctx = tool.WithCall(ctx, tool.Call{ID: c.ID, Tool: c.Tool.Name, Attempt: c.Attempt, Approved: c.Approved, Meta: c.Meta})
				args, err := check.inJSON(ctx, AtArgs, string(c.Args))
				if refusal, ok := errors.AsType[*Refusal](err); ok {
					return llm.Denyf("The call of %s was not made, because its arguments were refused: %s", c.Tool.Name, refusal.Reason)
				}
				if err != nil {
					return err
				}
				c.Args = jsontext.Value(args)
				return nil
			}}))
		})
		return nil
	})
}

// Results checks what tools return, including messages about errors and text
// files, before the model or anybody else gets to see it. If a check refuses a
// result, the model is told so instead. Structured results are checked as the
// JSON the model reads.
//
// It also checks what other options add to the conversation without vouching
// for it, which are parts with [llm.NoAuthority]: the results of work in the
// background, for example, and the contents of files.
func Results(checks ...Check) agent.Option {
	return option("Results", checks, func(s *agent.Setup, check Check) error {
		g := &resultGuard{check: check, seen: map[string]string{}}
		s.Last(func(s *agent.Setup) error { // others get to see only what was checked
			return s.Apply(agent.Use(agent.Hooks{Tool: g.tool, Compose: g.compose}))
		})
		return nil
	})
}

type resultGuard struct {
	check Check

	mu   sync.Mutex
	seen map[string]string // results that were checked, by call
}

func (g *resultGuard) remember(id, text string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.seen[id] = text
}

// checked returns the calls whose results were checked when the tool returned
// them. In a workflow that is a step: when it is repeated, tools do not run.
func (g *resultGuard) checked(ctx context.Context, parts []llm.RequestPart) ([]string, error) {
	return durable.Step(ctx, "guard results", func(context.Context) ([]string, error) {
		g.mu.Lock()
		defer g.mu.Unlock()
		var ids []string
		for _, p := range parts {
			if p, ok := p.(*llm.ToolResultPart); ok {
				seen, ok := g.seen[p.CallID]
				// The agent adds something to a request to try again.
				if ok && (seen == p.Text || p.Outcome == llm.Retried && strings.HasPrefix(p.Text, seen)) {
					ids = append(ids, p.CallID)
				}
			}
		}
		return ids, nil
	})
}

func (g *resultGuard) tool(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	v, err := g.result(ctx, c, next)
	if retry, ok := errors.AsType[*llm.RetryError](err); ok {
		g.remember(c.ID, retry.Message)
	} else if failure, ok := errors.AsType[*llm.FailureError](err); ok {
		g.remember(c.ID, failure.Message)
	}
	return v, err
}

func (g *resultGuard) result(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	v, err := next(ctx, c)
	if retry, ok := errors.AsType[*llm.RetryError](err); ok {
		text, err := g.text(ctx, retry.Message)
		if err != nil {
			return nil, err
		}
		return nil, llm.Retryf("%s", text)
	}
	if failure, ok := errors.AsType[*llm.FailureError](err); ok {
		text, err := g.text(ctx, failure.Message)
		if err != nil {
			return nil, err
		}
		return nil, &llm.FailureError{Message: text, Denied: failure.Denied}
	}
	if err != nil {
		return v, err
	}
	res, before, err := tool.Render(v)
	if err != nil {
		return v, nil // The agent reports it.
	}
	text, err := g.text(ctx, before)
	if err != nil {
		return nil, err
	}
	files, err := eachFile(res.Files, func(f *llm.File) (*llm.File, error) {
		f, err := contents(ctx, g.check, AtResult, f)
		return f, withheld(ctx, err)
	})
	if err != nil {
		return nil, err
	}
	g.remember(c.ID, text)
	if text == before && slices.Equal(files, res.Files) {
		return v, nil
	}
	return &tool.Result{Value: text, Files: files, Meta: res.Meta, Failed: res.Failed}, nil
}

func (g *resultGuard) text(ctx context.Context, text string) (string, error) {
	text, err := g.check.at(ctx, AtResult, text)
	return text, withheld(ctx, err)
}

// withheld turns the error of a check into what the model is told about a
// result.
func withheld(ctx context.Context, err error) error {
	if refusal, ok := errors.AsType[*Refusal](err); ok {
		return llm.Failf("%s was called, but its result is withheld from you: %s", tool.CallFrom(ctx).Tool, refusal.Reason)
	}
	if _, ok := errors.AsType[*tool.PauseError](err); ok {
		return errors.New("guard: a check wants a person to approve a call that was already made; ask in guard.Args")
	}
	return err
}

// compose checks results that have not come from a tool of this run, such as
// answers from outside and those of calls that were made before a pause.
func (g *resultGuard) compose(ctx context.Context, r *llm.Request) error {
	if len(r.Parts) == 0 {
		return nil
	}
	checked, err := g.checked(ctx, r.Parts)
	if err != nil {
		return err
	}
	parts := slices.Clone(r.Parts)
	for i, p := range parts {
		switch p := p.(type) {
		case *llm.ToolResultPart:
			if slices.Contains(checked, p.CallID) {
				continue
			}
			ctx := tool.WithCall(ctx, tool.Call{ID: p.CallID, Tool: p.Tool})
			text, err := g.text(ctx, p.Text)
			files := p.Files
			if err == nil {
				files, err = eachFile(p.Files, func(f *llm.File) (*llm.File, error) {
					f, err := contents(ctx, g.check, AtResult, f)
					return f, withheld(ctx, err)
				})
			}
			failure, failed := errors.AsType[*llm.FailureError](err)
			retry, again := errors.AsType[*llm.RetryError](err)
			if err == nil && text == p.Text && slices.Equal(files, p.Files) {
				continue
			}
			p = new(*p)
			switch {
			case failed:
				p.Outcome, p.Text, p.Files = failure.Outcome(), failure.Message, nil
			case again:
				p.Outcome, p.Text, p.Files = llm.Retried, retry.Message, nil
			case err != nil:
				return err
			default:
				p.Text, p.Files = text, files
			}
			parts[i] = p
		case *llm.ContextPart:
			if p.Authority != llm.NoAuthority {
				continue
			}
			text, err := g.check.at(ctx, AtResult, p.Text)
			if refusal, ok := errors.AsType[*Refusal](err); ok {
				text = fmt.Sprintf("[This was withheld from you: %s]", refusal.Reason)
			} else if err != nil {
				return withheld(ctx, err)
			}
			if text != p.Text {
				p = new(*p)
				p.Text = text
				parts[i] = p
			}
		}
	}
	r.Parts = parts
	return nil
}
