package plan

import (
	"cmp"
	"context"
	"errors"
	"slices"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

const (
	presentName  = "present_plan"
	approvedMeta = "plan_approved"
)

// Approval configures [First].
type Approval struct {
	// Active says whether the agent has to plan first. By default it does until
	// a plan has been approved in the conversation. With Active the application
	// decides, for example by a switch in its user interface, and Approved is
	// needed too.
	Active func(ctx context.Context) bool
	// Approved is called when a plan has been approved. If there is a function
	// Active, it should return false from then on.
	Approved func(ctx context.Context) error
	// Allow says whether a call is harmless. By default the [tool.Kind] of the
	// tool decides; tools without one are not allowed.
	Allow func(ctx context.Context, c *agent.ToolCall) bool
	// Guide replaces the instructions for planning.
	Guide string
}

const planning = `Plan first. For now, only look around: read, search, and ask if something important is unclear, but change nothing. Calls of tools that change something are refused. When you know what to do, present your plan with present_plan. Describe what you will change and how you will check it, so that somebody who has not seen your research can judge it. After the plan was approved you can carry it out.`

const approved = `The plan was approved. Carry it out now. You can use all tools.`

// First has the agent plan before it acts. Until a person has approved its
// plan, it can only use tools that change nothing. It presents the plan with
// the tool present_plan, a call that waits for approval like any other: see
// [agent.Paused] and [agent.OnPaused]. If it is denied, the reason is the
// feedback with which the agent goes on planning.
//
// The restriction is about tools the model calls, also by way of other tools of
// the agent. An agent behind a tool is only restricted if it has this option
// too. To protect files from commands, use a workspace that is read-only.
func First(c Approval) agent.Option {
	return func(s *agent.Setup) error {
		if c.Active != nil && c.Approved == nil {
			return errors.New("plan: Approval with Active needs Approved")
		}
		active := c.Active
		if active == nil {
			active = func(ctx context.Context) bool { return !isApproved(ctx) }
		}
		return s.Apply(
			agent.State("planning", func(ctx context.Context) (string, error) {
				if active(ctx) {
					return cmp.Or(c.Guide, planning), nil
				}
				if isApproved(ctx) {
					return approved, nil
				}
				return "", nil
			}),
			agent.Tools(tool.New(presentName, "Presents your plan to the user, who approves it or says what to change.",
				func(ctx context.Context, in presentArgs) (tool.Result, error) {
					if !active(ctx) {
						return tool.Result{}, llm.Failf("There is no need to present a plan. Go on with the work.")
					}
					if !tool.CallFrom(ctx).Approved {
						meta := map[string]any{"summary": in.Plan}
						if p, ok := fromMeta(agent.RunFrom(ctx).Meta()); ok {
							meta[metaKey] = p
						}
						return tool.Result{}, tool.AskApproval(meta)
					}
					if c.Approved != nil {
						if err := c.Approved(ctx); err != nil {
							return tool.Result{}, err
						}
					}
					agent.RunFrom(ctx).SetMeta(approvedMeta, true)
					return tool.Result{Value: "Approved.", Meta: map[string]any{approvedMeta: true}}, nil
				}, tool.OfKind(tool.Thinks), tool.Exclusive())),
			agent.Use(agent.Hooks{Tool: func(ctx context.Context, call *agent.ToolCall, next agent.ToolFunc) (any, error) {
				allowed := call.Tool.Kind.Harmless()
				if c.Allow != nil && call.Tool.Name != presentName {
					allowed = c.Allow(ctx, call)
				}
				if !allowed && active(ctx) {
					return nil, llm.Failf("%s was not run, because you are still planning. Present your plan with %s first.", call.Tool.Name, presentName)
				}
				return next(ctx, call)
			}}),
		)
	}
}

type presentArgs struct {
	Plan string `json:"plan" description:"The plan, in Markdown"`
}

// isApproved reports whether a plan was approved in this conversation.
func isApproved(ctx context.Context) bool {
	run := agent.RunFrom(ctx)
	if run.Meta()[approvedMeta] == true {
		return true
	}
	return slices.ContainsFunc(run.Messages(), func(m llm.Message) bool {
		r, ok := m.(*llm.Request)
		return ok && slices.ContainsFunc(r.Parts, func(p llm.RequestPart) bool {
			res, ok := p.(*llm.ToolResultPart)
			return ok && res.Tool == presentName && res.Meta[approvedMeta] == true
		})
	})
}
