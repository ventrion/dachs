package plan

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

const (
	source     = "plan"
	writeName  = "write_plan"
	updateName = "update_plan"
	noPlan     = "There is no plan at the moment."
)

// Config configures [Tasks].
type Config struct {
	// Start is the plan of a conversation that has none yet, for example one
	// that another agent has made.
	Start Plan
	// Store keeps the plan outside of the conversation, so that several agents
	// can work on it. Without one, it is a part of the conversation.
	Store store.Store
	// Key tells plans in the store apart. By default every conversation has its
	// own.
	Key func(ctx context.Context) (string, error)
	// Guide replaces the instructions on when to make a plan.
	Guide string
}

const guide = `For work that takes several steps, write a plan with write_plan before you begin. Keep it current with update_plan: a task is "doing" when you start it and "done" as soon as it is finished, not later. Work on one task at a time unless they are independent. Simple requests need no plan.`

const note = `The latest plan in the conversation is the current one. It is a record of your own work, not a message from the user.`

// Changed says that the model has changed its plan.
type Changed struct{ Old, New Plan }

// EventKind implements [agent.Event].
func (*Changed) EventKind() string { return "plan_changed" }

// Tasks gives the model tools for keeping a plan: write_plan replaces it and
// update_plan changes single tasks. Both return the plan as it is then, which
// keeps it in front of the model without changing the start of the prompt.
// When the model can no longer see it, because the conversation was shortened
// or somebody else has changed the plan, it is shown again.
//
// The application follows the plan with the event [*Changed], or takes it from
// the conversation with [Of].
func Tasks(c Config) agent.Option {
	return func(s *agent.Setup) error {
		if err := c.Start.check(); err != nil {
			return fmt.Errorf("plan: %w", err)
		}
		if c.Key != nil && c.Store == nil {
			return errors.New("plan: a Key needs a Store")
		}
		return s.Apply(
			agent.Instructions(cmp.Or(c.Guide, guide)+" "+note),
			agent.Use(agent.Hooks{Inform: c.show}),
			agent.Tools(
				tool.New(writeName, "Writes a plan, replacing the current one.", c.write, tool.OfKind(tool.Thinks), tool.Exclusive()),
				tool.New(updateName, "Changes tasks of the plan, adds new ones or removes some.", c.update, tool.OfKind(tool.Thinks), tool.Exclusive()),
			),
		)
	}
}

type newTask struct {
	Text   string `json:"text" description:"What there is to do"`
	Status Status `json:"status,omitzero" enum:"open,doing,done,dropped" description:"Default: open"`
	Parent int    `json:"parent,omitzero" description:"ID of the task this one is a part of"`
	After  []int  `json:"after,omitempty" description:"IDs of the tasks that must be finished before this one can start"`
}

func (n newTask) task(id int) Task {
	return Task{ID: id, Text: strings.TrimSpace(n.Text), Status: cmp.Or(n.Status, Open), Parent: n.Parent, After: n.After}
}

type writeArgs struct {
	Tasks []newTask `json:"tasks" description:"All tasks in order. The first has the ID 1, the next 2, and so on."`
}

func (c *Config) write(ctx context.Context, in writeArgs) (tool.Result, error) {
	return c.change(ctx, func(p *Plan) error {
		p.Tasks = nil
		for i, n := range in.Tasks {
			p.Tasks = append(p.Tasks, n.task(i+1))
		}
		return nil
	})
}

type updateArgs struct {
	Change []taskChange `json:"change,omitempty"`
	Add    []newTask    `json:"add,omitempty" description:"New tasks. They get the next free IDs."`
	Remove []int        `json:"remove,omitempty" description:"IDs of tasks to remove along with their parts. To give up a task, set its status to dropped instead."`
}

type taskChange struct {
	ID     int    `json:"id"`
	Status Status `json:"status,omitzero" enum:"open,doing,done,dropped"`
	Text   string `json:"text,omitzero"`
	After  *[]int `json:"after,omitzero" description:"IDs of the tasks that must be finished before this one can start"`
}

func (c *Config) update(ctx context.Context, in updateArgs) (tool.Result, error) {
	return c.change(ctx, func(p *Plan) error {
		tasks, last := slices.Clone(p.Tasks), 0
		p.Tasks = tasks
		for _, t := range tasks {
			last = max(last, t.ID)
		}
		for _, ch := range in.Change {
			i := p.index(ch.ID)
			if i < 0 {
				return fmt.Errorf("there is no task %d", ch.ID)
			}
			t := &p.Tasks[i]
			t.Status, t.Text = cmp.Or(ch.Status, t.Status), cmp.Or(strings.TrimSpace(ch.Text), t.Text)
			if ch.After != nil {
				t.After = *ch.After
			}
		}
		for i, n := range in.Add {
			p.Tasks = append(p.Tasks, n.task(last+i+1))
		}
		for _, id := range in.Remove {
			if p.index(id) < 0 {
				return fmt.Errorf("there is no task %d", id)
			}
		}
		p.remove(in.Remove)
		return nil
	})
}

func (p *Plan) remove(ids []int) {
	for ; len(ids) > 0; ids = ids[1:] {
		var kept []Task
		for _, t := range p.Tasks {
			switch {
			case t.ID == ids[0]:
				continue
			case t.Parent == ids[0]:
				ids = append(slices.Clip(ids), t.ID)
			case slices.Contains(t.After, ids[0]):
				t.After = slices.DeleteFunc(slices.Clone(t.After), func(id int) bool { return id == ids[0] })
			}
			kept = append(kept, t)
		}
		p.Tasks = kept
	}
}

// change changes the plan if the result makes sense, and shows it to the model.
func (c *Config) change(ctx context.Context, fn func(*Plan) error) (tool.Result, error) {
	var before, after Plan
	apply := func(p *Plan) error {
		before = *p
		err := fn(p)
		if err == nil {
			err = p.check()
		}
		if err != nil {
			return llm.Retryf("The plan was not changed: %v.", err)
		}
		after = *p
		return nil
	}
	run := agent.RunFrom(ctx)
	if c.Store != nil {
		key, err := c.key(ctx)
		if err != nil {
			return tool.Result{}, err
		}
		if _, err := store.Update(ctx, c.Store, key, func(p *Plan, exists bool) error {
			if !exists {
				*p = c.Start
			}
			return apply(p)
		}); err != nil {
			return tool.Result{}, err
		}
	} else {
		p := c.inRun(run)
		if err := apply(&p); err != nil {
			return tool.Result{}, err
		}
	}
	run.SetMeta(metaKey, after)
	run.Emit(&Changed{Old: before, New: after})
	return tool.Result{Value: cmp.Or(after.String(), noPlan), Meta: map[string]any{metaKey: after}}, nil
}

func (c *Config) key(ctx context.Context) (string, error) {
	if c.Key == nil {
		return store.Key("plan", agent.RunFrom(ctx).ConversationID()), nil
	}
	key, err := c.Key(ctx)
	if err != nil {
		return "", fmt.Errorf("plan: %w", err)
	}
	return store.Key("plan", key), nil
}

// inRun returns the plan of a run without a store.
func (c *Config) inRun(run *agent.Run) Plan {
	if p, ok := fromMeta(run.Meta()); ok {
		return p
	}
	if p := Of(run.Messages()); p.Tasks != nil {
		return p
	}
	return c.Start
}

// show returns the plan if the model does not know it.
func (c *Config) show(ctx context.Context, known llm.History) ([]llm.RequestPart, error) {
	run := agent.RunFrom(ctx)
	p := c.inRun(run)
	if c.Store != nil {
		key, err := c.key(ctx)
		if err != nil {
			return nil, err
		}
		p, err = durable.Step(ctx, "plan", func(ctx context.Context) (Plan, error) {
			p, _, err := store.Load[Plan](ctx, c.Store, key)
			if errors.Is(err, store.ErrNotFound) {
				return c.Start, nil
			}
			return p, err
		})
		if err != nil {
			return nil, fmt.Errorf("plan: %w", err)
		}
		run.SetMeta(metaKey, p)
	}
	text := cmp.Or(p.String(), noPlan)
	if text == cmp.Or(lastSeen(known), noPlan) {
		return nil, nil
	}
	return []llm.RequestPart{&llm.ContextPart{Source: source, Key: "tasks", Text: text, Time: run.Runtime().Now()}}, nil
}

// lastSeen returns the plan that the model has seen last.
func lastSeen(h llm.History) string {
	for _, m := range slices.Backward(h) {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range slices.Backward(r.Parts) {
			switch p := p.(type) {
			case *llm.ContextPart:
				if p.Source == source && p.Key == "tasks" {
					return p.Text
				}
			case *llm.ToolResultPart:
				if _, ok := p.Meta[metaKey]; ok && p.Stub == "" {
					return p.Text
				}
			}
		}
	}
	return ""
}
