// Package search lets an agent find the places in a workspace that answer a
// question, when it does not know the names that an exact search needs.
//
//	a, err := agent.New[string](model,
//		files.Tools(ws, files.Options{}),
//		search.Workspace(ws, search.Options{
//			Embedder: embedder,
//			Store:    store.Sub(st, "index of my-project"),
//			Judge:    small,
//		}),
//	)
//
// The files are read anew for every search, so there is nothing to keep up to
// date by hand. Passages are ranked by the words they share with the question,
// and with an Embedder also by their meaning. A Judge, a small and fast model,
// then reads the best ones and drops those that do not belong to the answer.
// Without any models, the search is free and works on words alone.
//
// Files that git ignores, large and binary files are left out, and the result
// says so.
package search

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/gitignore"
	"github.com/ventrion/dachs/internal/textsearch"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

const (
	maxQuery    = 2000
	maxResults  = 20
	fewResults  = 5
	perFile     = 3
	excerptSize = 12
	excerptMax  = 40
	excerptText = 2500
)

// Options are the parts of a search that are not always wanted.
type Options struct {
	// Embedder finds passages that say the same in other words. The contents of
	// the files are sent to it.
	Embedder embedding.Model
	// Store keeps what the Embedder made of the files, so that only what has
	// changed is sent again. It should be for this workspace and Embedder alone,
	// see [store.Sub], as others would replace what is in it. Without a store,
	// the index is lost with the process.
	Store store.Store
	// Judge reads the best passages and decides which ones belong to the answer.
	Judge llm.Model
	// Hidden are patterns, as in a .gitignore file, of files that are never
	// read, for example with secrets. They belong in the options of the package
	// files too, which does not share its own.
	Hidden []string
}

// Workspace gives an agent the tool search_workspace.
func Workspace(ws workspace.Workspace, o Options) agent.Option {
	s := &searcher{ws: ws, judge: o.Judge, hidden: gitignore.Fold(o.Hidden...)}
	if o.Embedder != nil {
		s.index = newIndex(o.Embedder, o.Store)
	}
	return func(setup *agent.Setup) error {
		if ws == nil {
			return errors.New("search: there is no workspace")
		}
		return setup.Apply(agent.Tools(tool.New("search_workspace",
			"Finds the places in the files that answer a question or fit a description, such as: where is the size of uploads checked? Use it when you do not know which names to look for. To find a name or a text that you know, an exact search is better. The result is a selection and can miss places.",
			s.search, tool.OfKind(tool.Searches))))
	}
}

type searcher struct {
	ws     workspace.Workspace
	index  *index // nil without an embedder
	judge  llm.Model
	hidden gitignore.Rules
}

type searchArgs struct {
	Query     string `json:"query" description:"What you are looking for, as a question or description. Add names and terms that are likely to occur there"`
	Directory string `json:"directory,omitempty" description:"Search only in this directory"`
	Glob      string `json:"glob,omitempty" description:"Search only files whose path matches, such as *.go or docs/**"`
	Limit     int    `json:"limit,omitempty" description:"The most places to return. Default 5" minimum:"1" maximum:"20"`
}

func (s *searcher) search(ctx context.Context, in searchArgs) (string, error) {
	in.Query = strings.TrimSpace(in.Query)
	if in.Query == "" || len(in.Query) > maxQuery {
		return "", llm.Retryf("The query must have between 1 and %d characters.", maxQuery)
	}
	limit := fewResults
	if in.Limit > 0 {
		limit = min(in.Limit, maxResults)
	}
	c, err := s.collect(ctx, in.Directory, in.Glob)
	if err != nil {
		return "", err
	}
	order := keywords(c, in.Query)
	if s.index != nil && len(c.passages) > 0 {
		near, note, err := s.index.nearest(ctx, c, order, in.Query)
		switch _, over := errors.AsType[*agent.LimitError](err); {
		case ctx.Err() != nil:
			return "", context.Cause(ctx)
		case over:
			return "", err
		case err != nil:
			note = fmt.Sprintf("Only words were compared, not their meaning, as that has failed: %v.", err)
		}
		if note != "" {
			c.notes = append(c.notes, note)
		}
		order = fuse(order, near)
	}
	picked := make([]place, 0, len(order))
	for _, i := range order {
		picked = append(picked, place{passage: c.passages[i]})
	}
	if s.judge != nil && len(picked) > 0 {
		if picked, err = s.review(ctx, c, picked, in.Query); err != nil {
			return "", err
		}
	}
	return c.report(spread(picked, limit), in.Query), nil
}

// place is a passage that is a candidate for the result.
type place struct {
	passage
	from, to int // the lines that matter; 0 if nobody has said so
	worth    int
}

// keywords ranks passages by the words of a query. Those that contain a name
// from the query as it is written there come first.
func keywords(c *corpus, query string) []int {
	docs := make([]textsearch.Doc, len(c.passages))
	for i, p := range c.passages {
		docs[i] = textsearch.Doc{Name: c.names[p.file], Text: p.text}
	}
	hits := textsearch.Rank(docs, query)
	names := identifiers(query)
	order := make([]int, len(hits))
	exact := make(map[int]int, len(hits))
	for k, h := range hits {
		order[k] = h.Index
		for _, name := range names {
			if strings.Contains(c.passages[h.Index].text, name) {
				exact[h.Index]++
			}
		}
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(exact[b], exact[a]) })
	return order
}

var word = regexp.MustCompile(`[\pL_][\pL\pN_]{2,}`)

// identifiers returns the words of a query that look like names in a program,
// such as ReadFile, readFile or read_file.
func identifiers(query string) []string {
	var names []string
	for _, w := range word.FindAllString(query, 50) {
		inner := w[1:]
		if strings.Contains(strings.Trim(inner, "_"), "_") || strings.ToLower(inner) != inner && strings.ToUpper(inner) != inner {
			names = append(names, w)
		}
	}
	return names
}

// fuse combines rankings by the places that passages have in them.
func fuse(rankings ...[]int) []int {
	score := map[int]float64{}
	var all []int
	for _, r := range rankings {
		for rank, i := range r {
			if score[i] == 0 {
				all = append(all, i)
			}
			score[i] += 1 / float64(60+rank)
		}
	}
	slices.SortStableFunc(all, func(a, b int) int { return cmp.Compare(score[b], score[a]) })
	return all
}

// spread picks the best places, without letting a single file crowd out others.
func spread(places []place, limit int) []place {
	var picked, rest []place
	count := map[int]int{}
	for _, p := range places {
		if count[p.file]++; count[p.file] > perFile {
			rest = append(rest, p)
		} else {
			picked = append(picked, p)
		}
		if len(picked) == limit {
			return picked
		}
	}
	return append(picked, rest[:min(len(rest), limit-len(picked))]...)
}

// report writes down places for the model.
func (c *corpus) report(places []place, query string) string {
	var b strings.Builder
	wanted := map[string]bool{}
	for _, w := range textsearch.Words(query) {
		wanted[w] = true
	}
	for _, p := range places {
		if p.from == 0 {
			p.from, p.to = p.best(wanted)
		}
		fmt.Fprintf(&b, "%s:%d-%d\n", show(c.names[p.file]), p.from, p.to)
		room := excerptText
		for n, line := range p.lines() {
			if n < p.from || n > p.to {
				continue
			}
			line = strings.TrimRight(line, "\r\n")
			if len(line) > room {
				line = strings.ToValidUTF8(line[:room], "") + "…"
				room = 0
			}
			fmt.Fprintf(&b, "%6d\t%s\n", n, line)
			if room -= len(line); room <= 0 {
				break
			}
		}
		b.WriteString("\n")
	}
	if len(places) == 0 {
		b.WriteString("Nothing was found that fits. That does not prove that there is nothing: try other words or an exact search.\n\n")
	}
	fmt.Fprintf(&b, "(%s)", strings.Join(append([]string{fmt.Sprintf("Files searched: %d.", len(c.names))}, c.notes...), " "))
	return b.String()
}

// best returns the lines of a passage that share the most words with a query.
func (p passage) best(wanted map[string]bool) (from, to int) {
	last := p.line + strings.Count(strings.TrimSuffix(p.text, "\n"), "\n")
	if last-p.line < excerptSize {
		return p.line, last
	}
	have := make([][]string, last-p.line+1)
	for n, line := range p.lines() {
		for _, w := range textsearch.Words(line) {
			if wanted[w] {
				have[n-p.line] = append(have[n-p.line], w)
			}
		}
	}
	best, from := -1, p.line
	for i := 0; i+excerptSize <= len(have); i++ {
		different, all := map[string]bool{}, 0
		for _, words := range have[i : i+excerptSize] {
			for _, w := range words {
				different[w] = true
			}
			all += min(len(words), 3)
		}
		// Of equal ones take the last that still begins with something found, so
		// that what follows it can be seen.
		if score := 10*len(different) + all; score > best || score == best && len(have[i]) > 0 {
			best, from = score, p.line+i
		}
	}
	return from, from + excerptSize - 1
}

// show returns a name in a form that cannot be mistaken for something else.
func show(name string) string {
	if strings.TrimSpace(name) != name || !utf8.ValidString(name) || strings.ContainsFunc(name, func(r rune) bool { return !unicode.IsPrint(r) }) {
		return fmt.Sprintf("%q", name)
	}
	return name
}
