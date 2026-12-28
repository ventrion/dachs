// Package plan has agents work by a plan: a list of tasks that the model keeps
// up to date, and that a person can approve before anything is changed.
//
//	a, err := agent.New[string](model,
//		agent.Tools(files, shell),
//		plan.Tasks(plan.Config{}),
//		plan.First(plan.Approval{}),
//	)
//
// [Tasks] keeps long work on course. [First] lets the agent only look around
// until its plan has been approved.
package plan

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// Status is how far a task is.
type Status string

// The states of a task.
const (
	Open    Status = "open"
	Doing   Status = "doing"
	Done    Status = "done"
	Dropped Status = "dropped" // no longer needed
)

func (s Status) over() bool { return s == Done || s == Dropped }

// Task is a step of a [Plan].
type Task struct {
	ID     int    `json:"id"`
	Text   string `json:"text"`
	Status Status `json:"status"`
	// Parent is the ID of the task this one is a part of.
	Parent int `json:"parent,omitzero"`
	// After has the IDs of the tasks that have to be over before this one starts.
	After []int `json:"after,omitempty"`
}

// Plan is a list of tasks. As text it is the checklist that the model sees.
type Plan struct {
	Tasks []Task `json:"tasks"`
}

// metaKey is where a plan is kept, in the meta data of a run and of the results
// of the tools that change it.
const metaKey = "plan"

// Of returns the plan of a conversation, as the tools of [Tasks] left it. It
// is empty if there is none.
func Of(h llm.History) Plan {
	for _, m := range slices.Backward(h) {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range slices.Backward(r.Parts) {
				if res, ok := p.(*llm.ToolResultPart); ok {
					if p, ok := fromMeta(res.Meta); ok {
						return p
					}
				}
			}
		}
	}
	return Plan{}
}

func fromMeta(meta map[string]any) (Plan, bool) {
	switch v := meta[metaKey].(type) {
	case nil:
		return Plan{}, false
	case Plan:
		return v, true
	default: // it has been stored in the meantime
		var p Plan
		err := jsonx.Convert(v, &p)
		return p, err == nil
	}
}

// Finished reports whether all tasks are done or dropped.
func (p Plan) Finished() bool {
	return !slices.ContainsFunc(p.Tasks, func(t Task) bool { return !t.Status.over() })
}

// Ready returns the open tasks that can be started now.
func (p Plan) Ready() []Task {
	var ready []Task
	for _, t := range p.Tasks {
		if t.Status == Open && len(p.waitsFor(t)) == 0 {
			ready = append(ready, t)
		}
	}
	return ready
}

func (p Plan) waitsFor(t Task) (ids []int) {
	for _, id := range t.After {
		if i := p.index(id); i >= 0 && !p.Tasks[i].Status.over() {
			ids = append(ids, id)
		}
	}
	return ids
}

func (p Plan) index(id int) int {
	return slices.IndexFunc(p.Tasks, func(t Task) bool { return t.ID == id })
}

// String returns the plan as a checklist.
func (p Plan) String() string {
	var b strings.Builder
	var write func(parent int, indent string)
	write = func(parent int, indent string) {
		for _, t := range p.Tasks {
			if t.Parent != parent {
				continue
			}
			mark := map[Status]string{Doing: ">", Done: "x", Dropped: "-"}[t.Status]
			fmt.Fprintf(&b, "%s%d. [%s] %s", indent, t.ID, orSpace(mark), strings.Join(strings.Fields(t.Text), " "))
			if t.Status == Dropped {
				b.WriteString(" (dropped)")
			} else if ids := p.waitsFor(t); len(ids) > 0 {
				b.WriteString(" (after " + list(ids) + ")")
			}
			b.WriteByte('\n')
			write(t.ID, indent+"   ")
		}
	}
	write(0, "")
	return strings.TrimSuffix(b.String(), "\n")
}

func orSpace(s string) string {
	if s == "" {
		return " "
	}
	return s
}

func list(ids []int) string {
	return strings.Trim(strings.ReplaceAll(fmt.Sprint(ids), " ", ", "), "[]")
}

// check returns what is wrong with a plan, in words for the model.
func (p Plan) check() error {
	for i, t := range p.Tasks {
		switch {
		case strings.TrimSpace(t.Text) == "":
			return fmt.Errorf("task %d has no text", t.ID)
		case t.Parent != 0 && p.index(t.Parent) < 0:
			return fmt.Errorf("task %d is part of task %d, which does not exist", t.ID, t.Parent)
		case p.index(t.ID) != i:
			return fmt.Errorf("there are two tasks with the ID %d", t.ID)
		}
		for _, id := range t.After {
			if p.index(id) < 0 {
				return fmt.Errorf("task %d comes after task %d, which does not exist", t.ID, id)
			}
		}
		if ids := p.waitsFor(t); len(ids) > 0 && (t.Status == Doing || t.Status == Done) {
			return fmt.Errorf("task %d has to wait for task %s", t.ID, list(ids))
		}
	}
	if p.circular(func(t Task) []int { return []int{t.Parent} }) {
		return errors.New("a task cannot be a part of itself")
	}
	if p.circular(func(t Task) []int { return t.After }) {
		return errors.New("some tasks wait for each other")
	}
	return nil
}

// circular reports whether following next from some task leads back to it.
func (p Plan) circular(next func(Task) []int) bool {
	const visiting, visited = 1, 2
	state := map[int]int{}
	var visit func(id int) bool
	visit = func(id int) bool {
		i := p.index(id)
		if i < 0 || state[id] == visited {
			return false
		}
		if state[id] == visiting {
			return true
		}
		state[id] = visiting
		found := slices.ContainsFunc(next(p.Tasks[i]), visit)
		state[id] = visited
		return found
	}
	return slices.ContainsFunc(p.Tasks, func(t Task) bool { return visit(t.ID) })
}
