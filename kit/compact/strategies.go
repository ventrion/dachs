package compact

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/tokens"
	"github.com/ventrion/dachs/internal/transcript"
	"github.com/ventrion/dachs/llm"
)

// Results configures [ClearResults].
type Results struct {
	// Keep is the number of newest results that stay. The default is 3; a
	// negative number keeps none.
	Keep int
	// Tools are those whose results can go. By default all can, but those in Except.
	Tools, Except []string
	// Args removes the arguments of the calls, too, such as the contents of
	// files that were written.
	Args bool
	// Least is the share of the conversation that must be gained at least, unless
	// it is urgent. Otherwise the prompt cache would be lost again and again for
	// little. The default is 0.1.
	Least float64
	// Text returns what the model reads instead of a result, for example its
	// first line. It must return the same each time.
	Text func(r *llm.ToolResultPart) string
}

// ClearResults takes old results of tools out of the model's sight. This costs
// nothing, and often gains the most.
func ClearResults(c Results) Strategy {
	keep := max(0, cmp.Or(c.Keep, 3))
	return Strategy{"clear results", func(ctx context.Context, j *Job) (llm.History, error) {
		e := edit(j)
		seen := 0
		for i, r := range slices.Backward(j.History) {
			if i < j.start() {
				break
			}
			req, ok := r.(*llm.Request)
			if !ok {
				continue
			}
			for k, p := range slices.Backward(req.Parts) {
				res, ok := p.(*llm.ToolResultPart)
				if !ok || len(c.Tools) > 0 && !slices.Contains(c.Tools, res.Tool) || slices.Contains(c.Except, res.Tool) {
					continue
				}
				if seen++; seen <= keep>>j.attempt || res.Stub != "" && len(res.Stub) < 500 { // a note that is worth keeping
					continue
				}
				text := "[This result was removed to save space. Call the tool again if you need it.]"
				if c.Text != nil {
					text = c.Text(res)
				} else if j.run != nil && stateOf(j.run).reader {
					text = fmt.Sprintf("[This result was removed to save space. If you need it, read it with %s(id=%q).]", readerName, res.CallID)
				}
				e.stub(i, k, text)
				if c.Args {
					e.stubArgs(i, res.CallID)
				}
			}
		}
		least := cmp.Or(c.Least, 0.1)
		if j.Reason == Full && float64(e.gained) < least*float64(j.Tokens) && j.Tokens < j.Window*9/10 {
			return nil, nil
		}
		return e.done(), nil
	}}
}

// editor changes copies of messages.
type editor struct {
	j      *Job
	h      llm.History
	first  int // changed message
	gained int
}

func edit(j *Job) *editor { return &editor{j: j, first: -1} }

func (e *editor) at(i int) {
	if e.h == nil {
		e.h = slices.Clone(e.j.History)
	}
	if e.first < 0 || i < e.first {
		e.first = i
	}
}

// stub replaces part k of request i for the model, if that makes it shorter.
func (e *editor) stub(i, k int, text string) {
	h := e.j.History
	if e.h != nil {
		h = e.h
	}
	r := h[i].(*llm.Request)
	res := r.Parts[k].(*llm.ToolResultPart)
	short := new(*res)
	short.Stub = text
	r = new(*r)
	r.Parts = slices.Clone(r.Parts)
	r.Parts[k] = short
	gained := e.j.Size(h[i:i+1]) - e.j.Size(llm.History{r})
	if gained <= 0 {
		return
	}
	e.at(i)
	e.h[i] = r
	e.gained += gained
}

// stubArgs removes the arguments of a call whose result is in request i.
func (e *editor) stubArgs(i int, callID string) {
	e.at(i)
	for ; i >= 0; i-- {
		r, ok := e.h[i].(*llm.Response)
		if !ok {
			continue
		}
		for k, p := range r.Parts {
			c, ok := p.(*llm.ToolCallPart)
			if !ok || c.CallID != callID {
				continue
			}
			if len(c.Args) > 100 && c.Stub == "" {
				c = new(*c)
				c.Stub = `{"note":"removed to save space"}`
				r = new(*r)
				r.Parts = slices.Clone(r.Parts)
				r.Parts[k] = c
				e.gained += e.j.Size(e.h[i:i+1]) - e.j.Size(llm.History{r})
				e.at(i)
				e.h[i] = r
			}
			return
		}
	}
}

// done returns the changed history, or nil if nothing has changed.
func (e *editor) done() llm.History {
	if e.gained <= 0 {
		return nil
	}
	unlink(e.h[e.first:])
	return e.h
}

// Outdated removes results that a later call has replaced, for example of
// reading a file that was read again. The key says what a call has looked at;
// calls with the same key replace each other, and those with an empty key stay.
// [SameArgs] returns such a function.
func Outdated(key func(c *llm.ToolCallPart) string) Strategy {
	return Strategy{"outdated results", func(ctx context.Context, j *Job) (llm.History, error) {
		e := edit(j)
		keys := map[string]string{}
		for _, m := range j.View() {
			if r, ok := m.(*llm.Response); ok {
				for _, c := range r.ToolCalls() {
					keys[c.CallID] = key(c)
				}
			}
		}
		newer := map[string]bool{}
		for i, m := range slices.Backward(j.History) {
			if i < j.start() {
				break
			}
			r, ok := m.(*llm.Request)
			if !ok {
				continue
			}
			for k, p := range slices.Backward(r.Parts) {
				res, ok := p.(*llm.ToolResultPart)
				if !ok || res.Outcome != llm.Succeeded || keys[res.CallID] == "" {
					continue
				}
				if key := keys[res.CallID]; newer[key] {
					e.stub(i, k, "[There is a newer result of the same call below.]")
				} else {
					newer[key] = true
				}
			}
		}
		return e.done(), nil
	}}
}

// SameArgs is a key for [Outdated]: calls of the given tools replace each other
// if all their arguments are the same.
func SameArgs(tools ...string) func(c *llm.ToolCallPart) string {
	return func(c *llm.ToolCallPart) string {
		if !slices.Contains(tools, c.Tool) {
			return ""
		}
		var args any
		if err := jsonx.Unmarshal([]byte(c.Object()), &args); err != nil {
			return ""
		}
		return c.Tool + string(jsonx.MustMarshal(args)) // sorts the keys
	}
}

// Window configures [Drop].
type Window struct {
	// Keep is how many tokens of the newest messages stay. The default is
	// a third of the context window.
	Keep int
	// KeepUser is how many tokens of what the user wrote before stay word for
	// word, the newest first. The first and the last message of the user always
	// do. The default is 2000.
	KeepUser int
	// Note is added to what the model is told, for example where it can look up
	// what is missing.
	Note string
}

// Drop removes all but the newest messages from the model's sight. An earlier
// summary stays. With a small Keep and a Note about a tool that finds earlier
// messages, an agent can work for days.
func Drop(c Window) Strategy {
	return Strategy{"drop", func(ctx context.Context, j *Job) (llm.History, error) {
		i := j.Tail(cmp.Or(c.Keep, j.Window/3))
		if i == 0 {
			return nil, nil
		}
		old := j.History[j.start():i]
		text := fmt.Sprintf("%d earlier messages (about %d tokens) were left out.", len(old), j.Size(old))
		if s := summaryOf(old); s != "" {
			text = s + "\n\nAfter that, " + text
		}
		if c.Note != "" {
			text += "\n" + c.Note
		}
		return j.Replace(i, &llm.CompactionPart{Summary: text, Kept: j.users(old, cmp.Or(c.KeepUser, 2000), true)}), nil
	}}
}

func summaryOf(h llm.History) string {
	if len(h) > 0 && isSummary(h[0]) {
		return h[0].(*llm.Response).Parts[0].(*llm.CompactionPart).Summary
	}
	return ""
}

// users returns what the user has written, as far as it fits into the budget.
func (j *Job) users(h llm.History, budget int, first bool) []*llm.UserPart {
	var all []*llm.UserPart
	for i, m := range h {
		switch m := m.(type) {
		case *llm.Response:
			if i == 0 && isSummary(m) {
				all = append(all, m.Parts[0].(*llm.CompactionPart).Kept...)
			}
		case *llm.Request:
			for _, p := range m.Parts {
				if u, ok := p.(*llm.UserPart); ok {
					all = append(all, u)
				}
			}
		}
	}
	var kept []*llm.UserPart
	for i, u := range slices.Backward(all) {
		n := tokens.User(u, j.count)
		if i == len(all)-1 || first && i == 0 || n <= budget {
			kept = append(kept, u)
		}
		if budget -= n; budget < 0 {
			budget = 0
		}
	}
	slices.Reverse(kept)
	return kept
}

// Native has the provider shorten the conversation, if it can. Other models then
// cannot read the result, and get the messages it was made from.
func Native() Strategy {
	return Strategy{"native", func(ctx context.Context, j *Job) (llm.History, error) {
		m, ok := llm.As[llm.Compactor](j.Model)
		i := j.Tail(0)
		if !ok || i == 0 {
			return nil, nil
		}
		p := &llm.Prompt{}
		if j.last != nil {
			p = new(*j.last)
		}
		p.Messages, p.Output, p.ToolChoice = j.History[:i].Repair(true), nil, llm.ToolChoice{}
		r, err := durable.Step(ctx, "compact", func(ctx context.Context) (*llm.Response, error) { return m.Compact(ctx, p) })
		if err != nil {
			return nil, err
		}
		if j.run != nil {
			if err := j.run.Spend(r.Usage); err != nil {
				return nil, err
			}
		}
		return j.replaceWith(i, r), nil
	}}
}

// Relevance configures [Judge].
type Relevance struct {
	// Model decides. By default it is the one of the run; a small one will do.
	Model llm.Model
	// Keep is the number of newest results that are not judged. The default is 3.
	Keep int
	// ResultChars is how much of each result the model is shown. The default is 2000.
	ResultChars int
}

type verdicts struct {
	Results []verdict `json:"results"`
}

type verdict struct {
	ID   string `json:"id" description:"The id of the tool result"`
	Keep bool   `json:"keep" description:"Whether the exact text of the result is still needed"`
	Note string `json:"note" description:"If it is not kept: what to remember of it, in one or two sentences with exact names and values"`
}

// Judge asks a model which of the older results of tools are still needed, and
// replaces the others with a note of what they said.
func Judge(c Relevance) Strategy {
	return Strategy{"judge", func(ctx context.Context, j *Job) (llm.History, error) {
		type place struct{ i, k int }
		places := map[string]place{}
		newest := 0
		for i, m := range slices.Backward(j.History) {
			r, ok := m.(*llm.Request)
			if i < j.start() {
				break
			}
			if !ok {
				continue
			}
			for k, p := range slices.Backward(r.Parts) {
				if res, ok := p.(*llm.ToolResultPart); ok {
					if newest++; newest > max(0, cmp.Or(c.Keep, 3)) && res.Stub == "" && len(res.Text)+4000*len(res.Files) > 400 {
						places[res.CallID] = place{i, k}
					}
				}
			}
		}
		if len(places) == 0 {
			return nil, nil
		}
		ids := slices.Sorted(maps.Keys(places))
		prompt := "<transcript>\n" + transcript.Render(j.View(), transcript.Options{ResultChars: cmp.Or(c.ResultChars, 2000)}) + "</transcript>\n\n" +
			"Judge the tool results with these ids: " + strings.Join(ids, ", ")
		if j.Focus != "" {
			prompt += "\nWhat matters most now: " + j.Focus
		}
		v, _, err := ask[verdicts](ctx, j, c.Model, llm.Settings{}, `The conversation of an assistant has become too long. Decide which of the older tool results it still needs word for word to finish its task, for example code it is changing or values it will use. All others are removed and replaced by your note. `+transcript.Note, prompt)
		if err != nil {
			return nil, err
		}
		e := edit(j)
		for _, v := range v.Results {
			if at, ok := places[v.ID]; ok && !v.Keep {
				e.stub(at.i, at.k, "[This result was removed to save space. It said: "+strings.TrimSpace(v.Note)+"]")
			}
		}
		return e.done(), nil
	}}
}
