// Package permit decides which tool calls an agent may make, by rules that can
// come from a file:
//
//	a, err := agent.New[string](model,
//		agent.Tools(tools...),
//		permit.Calls(permit.Config{
//			Mode: permit.Edits,
//			Rules: []permit.Rule{
//				{Action: permit.Allow, Commands: []string{"go test *", "git status", "git diff *"}},
//				{Action: permit.Ask, Commands: []string{"git push"}},
//				{Action: permit.Deny, Paths: []string{"secrets/**", ".env"}, Reason: "Ask me for what you need."},
//			},
//			Grants: &permit.Grants{Store: files, Owner: "me"},
//		}),
//		agent.OnPaused(askInTerminal),
//	)
//
// If several rules fit a call the strictest counts, wherever it is in the list:
// deny, then ask, then allow. If none fits the [Mode] decides. What a tool does
// is known from its [tool.Kind].
//
// A person who is asked can answer with [ApproveAlways], and is not asked about
// the same call again.
//
// Rules spare people questions, and stop what a model does by mistake. They do
// not hold back a program that has been started: for that, run commands in a
// sandbox, see package workspace. What an allowed program can do in turn is
// allowed too, so think twice before allowing something like "find *" or
// "python *".
//
// The rules are for the tools of the agent that has the option, and not for
// those of other agents that its tools run. Give it to them as well.
package permit

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Mode says what happens to calls that no rule is about. Calls of tools that
// are harmless according to their kind are always made without asking.
type Mode string

// The modes.
const (
	// Careful asks about everything that is not harmless. It is the default.
	Careful Mode = "careful"
	// Edits also lets the agent write files without asking.
	Edits Mode = "edits"
	// Free asks about nothing but what rules ask about.
	Free Mode = "free"
	// ReadOnly denies everything that is not harmless, whatever rules allow and
	// whoever has approved it.
	ReadOnly Mode = "read_only"
	// Unattended is for when nobody is there. It denies what would have been
	// asked in Careful.
	Unattended Mode = "unattended"
)

func (m Mode) check() error {
	switch m {
	case "", Careful, Edits, Free, ReadOnly, Unattended:
		return nil
	}
	return fmt.Errorf("permit: there is no mode %q", m)
}

// Config configures [Calls].
type Config struct {
	// Rules can be in any order.
	Rules []Rule
	// Mode is for calls that no rule is about.
	Mode Mode
	// ModeOf, if set, is asked for the mode before every call, so that it can
	// change during a run. In a durable workflow its answer has to be the same
	// when the workflow is repeated.
	ModeOf func(ctx context.Context) Mode
	// Grants keeps what people have allowed for good. Without it they are asked
	// anew each time.
	Grants *Grants
	// Dir is the working directory of the tools. If it is set, a rule about a
	// relative path is also about the same path written as an absolute one, and
	// the reverse.
	Dir string
}

// Decided is the event that it was decided about a call.
type Decided struct {
	CallID, Tool string
	Action       Action
	// Rule is the rule that decided. It is nil if it was the mode.
	Rule *Rule
	// Reason is what the model or the person was told.
	Reason string
}

// EventKind implements [agent.Event].
func (*Decided) EventKind() string { return "permit_decided" }

// Calls decides about every tool call before it is made: it is made, a person is
// asked, or it is denied and the model is told so.
//
// To ask somebody the run pauses, see [agent.OnPaused]; PendingCall.Meta["reason"]
// says why. A tool that asks for approval by itself, see [tool.Tool.Approval],
// does not do so for calls that a rule or a grant allows.
//
// Calls that somebody else carries out, see [tool.Tool.External], can be denied by
// a rule but not asked about.
//
// With several such options a call has to pass each of them, in their order. The
// same is true together with guard.JudgeCalls.
func Calls(c Config) agent.Option {
	rules, err := compile(c.Rules)
	return func(s *agent.Setup) error {
		if err := cmp.Or(err, c.Mode.check()); err != nil {
			return err
		}
		g := &gate{Config: c, rules: rules}
		s.Last(func(s *agent.Setup) error { // after others have changed the arguments
			if c.Grants != nil && s.Run() != nil && cmp.Or(c.Grants.Owner, s.Run().UserID()) == "" {
				return errOwner
			}
			return s.Apply(agent.Use(agent.Hooks{Tool: g.tool, Paused: g.paused}))
		})
		return nil
	}
}

type gate struct {
	Config
	rules []*rule
}

// verdict is what was decided about a call.
type verdict struct {
	action Action
	rule   *Rule
	reason string
	mode   Mode
}

func (g *gate) mode(ctx context.Context) (Mode, error) {
	m := g.Mode
	if g.ModeOf != nil {
		m = g.ModeOf(ctx)
	}
	return cmp.Or(m, Careful), m.check()
}

// decide applies rules, grants and the mode. An approved call only has to pass
// what cannot be approved. If the tool itself wants to be asked about, the mode
// alone does not allow the call.
func (g *gate) decide(ctx context.Context, c *call, approved, asks bool) (verdict, error) {
	mode, err := g.mode(ctx)
	if err != nil {
		return verdict{}, err
	}
	var ask, unclear *rule
	for _, r := range g.rules {
		if r.Action == Allow {
			continue
		}
		switch f := r.stops(c); {
		case f == no:
		case r.Action == Ask:
			ask = cmp.Or(ask, r)
		case f == yes:
			return verdict{Deny, &r.Rule, r.Reason, mode}, nil
		default:
			unclear = cmp.Or(unclear, r)
		}
	}
	harmless := c.kind.Harmless()
	if mode == ReadOnly && !harmless {
		return verdict{action: Deny, reason: "Nothing may be changed at the moment.", mode: mode}, nil
	}
	if approved {
		return verdict{action: Allow}, nil
	}
	v := verdict{action: Ask, mode: mode}
	switch {
	case unclear != nil:
		v.rule, v.reason = &unclear.Rule, strings.TrimSpace("This may be something that is not allowed. "+unclear.Reason)
	case ask != nil:
		v.rule, v.reason = &ask.Rule, ask.Reason
	case !asks && (harmless || mode == Free || mode == Edits && c.kind == tool.Edits), allowed(g.rules, c):
		return verdict{action: Allow}, nil
	}
	if g.Grants != nil {
		grants, err := g.grants(ctx)
		if err != nil {
			return verdict{}, err
		}
		switch {
		case unclear != nil:
			// Only for exactly this call somebody has seen what it is.
			grants = slices.DeleteFunc(grants, func(r *rule) bool { return len(r.Exact) == 0 })
		case ask == nil:
			grants = append(grants, g.rules...)
		}
		if allowed(grants, c) {
			return verdict{action: Allow}, nil
		}
	}
	if mode == Unattended {
		v.action, v.reason = Deny, strings.TrimSpace("A person would have to approve it, and nobody is there. "+v.reason)
	}
	return v, nil
}

func (g *gate) tool(ctx context.Context, t *agent.ToolCall, next agent.ToolFunc) (any, error) {
	ctx2 := durable.Scope(ctx, "permit "+t.ID)
	c := newCall(t.Tool, t.Args, g.Dir)
	v, err := g.decide(ctx2, c, t.Approved, false)
	if err != nil {
		return nil, err
	}
	agent.RunFrom(ctx).Emit(&Decided{CallID: t.ID, Tool: t.Tool.Name, Action: v.action, Rule: v.rule, Reason: v.reason})
	switch v.action {
	case Deny:
		return nil, llm.Denyf("%s", denial(t.Tool.Name, v.reason))
	case Ask:
		return nil, tool.AskApproval(map[string]any{"reason": cmp.Or(v.reason, "Calls of "+t.Tool.Name+" need approval.")})
	}
	if err := g.remember(ctx2, t, c); err != nil {
		return nil, err
	}
	return next(ctx, t)
}

func denial(name, reason string) string {
	return strings.TrimSpace("The call of "+name+" was not made, because it is not permitted. "+reason) + " Do not try to reach the same in another way. If it is necessary, tell the user."
}

// paused answers for tools that ask by themselves, and refuses calls that others
// are to carry out.
func (g *gate) paused(ctx context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
	run := agent.RunFrom(ctx)
	decisions := agent.Decisions{}
	for _, p := range calls {
		if p.Agent != "" || strings.Contains(p.CallID, "/") {
			continue // The call of another agent.
		}
		i := slices.IndexFunc(run.Tools(), func(t tool.Tool) bool { return t.Name == p.Tool })
		if i < 0 {
			continue
		}
		t := run.Tools()[i]
		asks := t.Approval && p.Kind == tool.ForApproval && len(p.Meta) == 0
		external := t.External && p.Kind == tool.ForResult
		if !asks && !external {
			continue
		}
		v, err := g.decide(durable.Scope(ctx, "permit "+p.CallID), newCall(t, p.Args, g.Dir), false, asks)
		if err != nil {
			return nil, err
		}
		switch {
		case v.action == Deny && (asks || v.rule != nil || v.mode == ReadOnly):
			decisions[p.CallID] = agent.Deny(denial(p.Tool, v.reason))
			run.Emit(&Decided{CallID: p.CallID, Tool: p.Tool, Action: v.action, Rule: v.rule, Reason: v.reason})
		case v.action == Allow && asks:
			decisions[p.CallID] = agent.Approve()
		}
	}
	return decisions, nil
}

const metaAlways = "permit_always"

// ApproveAlways approves a call for good: calls to which one of the rules applies
// are allowed from now on, if there are [Config.Grants]. Their Action does not
// matter.
//
// Without rules it is the same call that is allowed. For tools that edit files
// it is all calls of the tool for the same files.
func ApproveAlways(rules ...Rule) agent.Decision {
	return agent.Approve().WithMeta(map[string]any{metaAlways: slices.Concat([]Rule{}, rules)})
}

// remember keeps what came with the approval.
func (g *gate) remember(ctx context.Context, t *agent.ToolCall, c *call) error {
	given, ok := t.Meta[metaAlways]
	if !ok || !t.Approved || g.Grants == nil || c.odd {
		return nil
	}
	var rules []Rule
	if err := jsonx.Convert(given, &rules); err != nil {
		return fmt.Errorf("permit: the rules of an approval: %w", err)
	}
	if len(rules) == 0 {
		rules = []Rule{c.rule(t)}
	}
	grants := Grants{Store: g.Grants.Store, Owner: g.Grants.owner(ctx)}
	_, err := durable.Step(ctx, "remember", func(ctx context.Context) (struct{}, error) {
		return struct{}{}, grants.Add(ctx, rules...)
	})
	return err
}

// rule returns one that allows the same call.
func (c *call) rule(t *agent.ToolCall) Rule {
	r := Rule{Action: Allow, Tools: []string{quoteGlob(c.name)}}
	if c.kind == tool.Edits && len(c.paths) > 0 {
		for _, p := range c.paths {
			r.Paths = append(r.Paths, quoteGlob(p))
		}
		if files, err := r.compile(); err == nil && allowed([]*rule{files}, c) {
			return r
		}
		r.Paths = nil
	}
	r.Exact = t.Args
	return r
}
