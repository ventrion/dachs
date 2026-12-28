package search

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"iter"
	"maps"
	"path"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/ventrion/dachs/internal/gitignore"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/workspace"
)

const (
	maxEntries  = 100_000 // files and directories
	maxFile     = 1 << 20
	maxText     = 32 << 20 // of all files
	maxRules    = 1 << 20
	passageSize = 4000
	passageMax  = 50 // lines
)

// corpus is what a search looks through.
type corpus struct {
	names    []string // of the files that were read
	passages []passage
	whole    bool // all files of the workspace are in it
	notes    []string
}

// passage is a part of a file.
type passage struct {
	file int // index in corpus.names
	line int // number of its first line
	text string
}

// lines returns the lines of a passage with their numbers.
func (p passage) lines() iter.Seq2[int, string] {
	return func(yield func(int, string) bool) {
		n := p.line
		for line := range strings.Lines(p.text) {
			if !yield(n, line) {
				return
			}
			n++
		}
	}
}

// split cuts a text into passages, at empty lines where that is possible.
func split(file int, text string) []passage {
	var all []passage
	for line := 1; text != ""; {
		size, lines := 0, 0
		cut, before := 0, 0 // the last empty line
		for size < len(text) && lines < passageMax {
			rest := text[size:min(len(text), size+passageSize+1)]
			n := strings.IndexByte(rest, '\n') + 1
			if n == 0 {
				n = len(rest)
			}
			if size > 0 && size+n > passageSize {
				break
			}
			size += n
			lines++
			if lines > passageMax/2 && strings.TrimSpace(text[size-n:size]) == "" {
				cut, before = size, lines
			}
		}
		switch {
		case size > passageSize: // the line goes on in the next passage
			size, lines = passageSize, 0
			for size > 0 && !utf8.RuneStart(text[size]) {
				size--
			}
		case size < len(text) && cut > 0:
			size, lines = cut, before
		}
		if strings.TrimSpace(text[:size]) != "" {
			all = append(all, passage{file, line, text[:size]})
		}
		text = text[size:]
		line += lines
	}
	return all
}

// collect reads the files below a directory.
func (s *searcher) collect(ctx context.Context, dir, glob string) (*corpus, error) {
	match := func(string) bool { return true }
	if glob != "" {
		re, err := gitignore.Glob(strings.TrimPrefix(strings.TrimSuffix(glob, "/"), "./"), false)
		if err != nil || strings.Trim(glob, "/") == "" {
			return nil, llm.Retryf("%q is not a valid glob pattern.", glob)
		}
		match = re.MatchString
	}
	start, err := s.ws.Resolve(ctx, cmp.Or(dir, "."))
	if err != nil {
		return nil, answer(ctx, dir, err)
	}
	if s.hidden.MatchTree(strings.TrimPrefix(start, "/")) {
		return nil, llm.Failf("%s is not available to you.", show(dir))
	}
	w, err := s.walk(ctx, start)
	if err != nil {
		return nil, err
	}
	names := slices.DeleteFunc(w.files, func(name string) bool {
		return !match(strings.TrimPrefix(strings.TrimPrefix(name, start), "/"))
	})
	c := &corpus{whole: start == "." && glob == "" && !w.cut && w.unreadable == 0}
	if w.cut {
		c.notes = append(c.notes, fmt.Sprintf("There are more than %d files, and only some were searched: choose a directory.", maxEntries))
	}
	if w.ignored {
		c.notes = append(c.notes, "Files that git ignores were left out.")
	}
	large, other, unreadable, total, late := 0, 0, w.unreadable, 0, 0
	for f, err := range workspace.ReadFiles(ctx, s.ws, names, maxFile) {
		if err != nil {
			return nil, err
		}
		switch {
		case f.Err != nil && !errors.Is(f.Err, fs.ErrNotExist):
			unreadable++
		case f.Err != nil:
		case f.TooLarge:
			large++
		case !readable(f.Data):
			other++
		case total+len(f.Data) > maxText:
			late++
		default:
			total += len(f.Data)
			c.passages = append(c.passages, split(len(c.names), string(f.Data))...)
			c.names = append(c.names, f.Name)
		}
	}
	for _, left := range []struct {
		n    int
		what string
	}{{large, "larger than 1 MB"}, {other, "binary or generated"}, {unreadable, "not readable"}, {late, "beyond the 32 MB that one search can take, so choose a directory"}} {
		if left.n > 0 {
			c.notes = append(c.notes, fmt.Sprintf("Left out, because %s: %d.", left.what, left.n))
			c.whole = c.whole && left.what != "not readable"
		}
	}
	return c, nil
}

// readable reports whether data is text that somebody has written, and not
// something that was packed into a few long lines by a program.
func readable(data []byte) bool {
	return !bytes.ContainsRune(data, 0) && utf8.Valid(data) && len(data) < 5000+500*bytes.Count(data, []byte("\n"))
}

// walked is what is below a directory.
type walked struct {
	files      []string
	ignored    bool // something was left out
	cut        bool
	unreadable int
}

type directory struct {
	name  string
	rules []ruleFile // of the .gitignore files that apply to it
}

type ruleFile struct {
	dir   string // with a slash, or empty
	rules gitignore.Rules
}

func ignored(files []ruleFile, name string, dir bool) bool {
	for _, f := range slices.Backward(files) {
		if yes, matched := f.rules.Match(strings.TrimPrefix(name, f.dir), dir); matched {
			return yes
		}
	}
	return false
}

// walk lists the files below a directory. It reads the directories level by
// level, as a workspace can be far away, and does not follow symbolic links.
func (s *searcher) walk(ctx context.Context, start string) (*walked, error) {
	w := &walked{}
	level := []directory{{name: start}}
	if !path.IsAbs(start) && start != "." {
		var err error
		if level[0].rules, err = s.rulesAbove(ctx, start); err != nil {
			return nil, err
		}
	}
	entries := 0
	for first := true; len(level) > 0; first = false {
		names := make([]string, len(level))
		for i, d := range level {
			names[i] = d.name
		}
		listings, err := workspace.ReadDirs(ctx, s.ws, names)
		if err != nil {
			return nil, err
		}
		if first && listings[0].Err != nil {
			return nil, answer(ctx, start, listings[0].Err)
		}
		if err := s.readRules(ctx, level, listings); err != nil {
			return nil, err
		}
		var next []directory
		for i, d := range level {
			if err := listings[i].Err; err != nil && !errors.Is(err, fs.ErrNotExist) {
				w.unreadable++
			}
			for _, e := range listings[i].Entries {
				if err := ctx.Err(); err != nil { // there can be many rules
					return nil, err
				}
				name := path.Join(d.name, e.Name())
				if hidden, _ := s.hidden.Match(strings.TrimPrefix(name, "/"), e.IsDir()); hidden || e.Name() == ".git" || !e.IsDir() && !e.Type().IsRegular() {
					continue
				}
				if ignored(d.rules, name, e.IsDir()) {
					w.ignored = true
					continue
				}
				if entries++; entries > maxEntries {
					w.cut = true
					return w, nil
				}
				if e.IsDir() {
					next = append(next, directory{name, d.rules})
				} else {
					w.files = append(w.files, name)
				}
			}
		}
		level = next
	}
	return w, nil
}

// readRules adds the .gitignore files of some directories to their rules.
func (s *searcher) readRules(ctx context.Context, level []directory, listings []workspace.Listing) error {
	have := map[string]*directory{}
	for i, l := range listings {
		if slices.ContainsFunc(l.Entries, func(e fs.DirEntry) bool { return e.Name() == ".gitignore" && e.Type().IsRegular() }) {
			have[path.Join(level[i].name, ".gitignore")] = &level[i]
		}
	}
	for f, err := range workspace.ReadFiles(ctx, s.ws, slices.Sorted(maps.Keys(have)), maxRules) {
		if err = cmp.Or(err, ctx.Err()); err != nil {
			return err
		}
		if d := have[f.Name]; f.Err == nil && !f.TooLarge {
			d.rules = append(slices.Clip(d.rules), rulesOf(d.name, f.Data))
		}
	}
	return nil
}

func rulesOf(dir string, data []byte) ruleFile {
	if dir == "." {
		return ruleFile{"", gitignore.Parse(string(data))}
	}
	return ruleFile{dir + "/", gitignore.Parse(string(data))}
}

// rulesAbove returns the rules for a directory from the .gitignore files above
// it. If it is ignored itself, there are none: whoever names it wants to see
// what is in there.
func (s *searcher) rulesAbove(ctx context.Context, start string) ([]ruleFile, error) {
	var dirs, names []string
	for dir := path.Dir(start); ; dir = path.Dir(dir) {
		dirs, names = append(dirs, dir), append(names, path.Join(dir, ".gitignore"))
		if dir == "." {
			break
		}
	}
	slices.Reverse(dirs)
	slices.Reverse(names)
	var rules []ruleFile
	i := 0
	for f, err := range workspace.ReadFiles(ctx, s.ws, names, maxRules) {
		if err != nil {
			return nil, err
		}
		if f.Err == nil && !f.TooLarge {
			rules = append(rules, rulesOf(dirs[i], f.Data))
		}
		below := start
		if i++; i < len(dirs) {
			below = dirs[i]
		}
		if ignored(rules, below, true) {
			return nil, nil
		}
	}
	return rules, nil
}

// answer turns an error of the workspace into something that the model can work
// with. Only when the workspace itself is lost does the run end.
func answer(ctx context.Context, name string, err error) error {
	switch {
	case ctx.Err() != nil || errors.Is(err, workspace.ErrUnavailable):
		return err
	case errors.Is(err, workspace.ErrOutside):
		return llm.Failf("%s is outside of the workspace.", show(name))
	case errors.Is(err, fs.ErrNotExist):
		return llm.Failf("%s does not exist.", show(name))
	}
	if pe, ok := errors.AsType[*fs.PathError](err); ok {
		err = pe.Err
	}
	return llm.Failf("%s: %v.", show(name), err)
}
