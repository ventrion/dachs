package web

import (
	"context"
	"regexp"
	"strconv"
	"strings"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// MetaKey is where the results of the tools have the pages they contain, as a
// []Source in their Meta. So a page is known to those who follow the events of
// a run as soon as the tool has returned.
const MetaKey = "sources"

// Source is a page that the model has seen. Its number is the same in the whole
// conversation, and agents called by tools continue the count.
type Source struct {
	ID    int    `json:"id"`
	URL   string `json:"url"`
	Title string `json:"title,omitzero"`
}

// Sources returns the pages that the tools have found in a conversation.
func Sources(h llm.History) []Source {
	var list []Source
	known := map[int]bool{}
	for _, m := range h {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range r.Parts {
			if res, ok := p.(*llm.ToolResultPart); ok && res.Meta[MetaKey] != nil {
				var found []Source
				if jsonx.Convert(res.Meta[MetaKey], &found) != nil {
					continue // it belongs to another tool
				}
				for _, s := range found {
					if !known[s.ID] {
						known[s.ID] = true
						list = append(list, s)
					}
				}
			}
		}
	}
	return list
}

var references = regexp.MustCompile(`\[\d+(?:\s*,\s*\d+)*\]`)

// Cited returns the sources that a text refers to by their number, as in [3],
// in the order in which they are mentioned.
func Cited(text string, sources []Source) []Source {
	byID := map[int]Source{}
	for _, s := range sources {
		byID[s.ID] = s
	}
	var list []Source
	for _, ref := range references.FindAllString(text, -1) {
		for id := range strings.SplitSeq(ref[1:len(ref)-1], ",") {
			n, _ := strconv.Atoi(strings.TrimSpace(id))
			if s, ok := byID[n]; ok {
				list = append(list, s)
				delete(byID, n)
			}
		}
	}
	return list
}

// register keeps the numbers of a run and of all agents its tools call.
type register struct {
	mu   sync.Mutex
	ids  map[string]int // by URL
	last int
}

type registerKey struct{}

// registerOf returns the register for a run, with the numbers that are in its
// conversation and in that of the agent the user talks to.
func registerOf(run *agent.Run) *register {
	root := run
	for root.Parent() != nil {
		root = root.Parent()
	}
	r := root.Value(registerKey{}, func() any { return &register{ids: map[string]int{}} }).(*register)
	r.add(Sources(root.Messages()))
	r.add(Sources(run.Messages()))
	return r
}

func (r *register) add(pages []Source) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, s := range pages {
		if r.ids[s.URL] == 0 {
			r.ids[s.URL] = s.ID
		}
		r.last = max(r.last, s.ID)
	}
}

// follow is a hook that adds the numbers in results that were not made just
// now, but by a durable workflow before a restart.
func follow(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
	res, err := next(ctx, c)
	if old, ok := res.(*tool.Result); ok && old != nil && old.Meta[MetaKey] != nil {
		var pages []Source
		if jsonx.Convert(old.Meta[MetaKey], &pages) == nil {
			registerOf(agent.RunFrom(ctx)).add(pages)
		}
	}
	return res, err
}

// number gives pages their numbers.
func number(ctx context.Context, pages []Source) []Source {
	run := agent.RunFrom(ctx)
	if run == nil {
		for i := range pages {
			pages[i].ID = i + 1
		}
		return pages
	}
	r := registerOf(run)
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range pages {
		if r.ids[pages[i].URL] == 0 {
			r.last++
			r.ids[pages[i].URL] = r.last
		}
		pages[i].ID = r.ids[pages[i].URL]
	}
	return pages
}
