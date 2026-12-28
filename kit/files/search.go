package files

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"path"
	"regexp"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/ventrion/dachs/internal/gitignore"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/workspace"
)

const (
	maxResults = 200     // of a search, unless the model asks for fewer
	maxEntries = 1000    // of a listing
	maxWalk    = 100_000 // entries of all directories together
	maxAround  = 400     // characters that grep shows of a long line
	maxContext = 20      // lines that grep shows around a match
)

type listArgs struct {
	Path  string `json:"path,omitzero" description:"The directory. The default is the working directory"`
	Depth int    `json:"depth,omitzero" description:"How many levels to show. With 1, the default, only the directory itself. Deeper levels leave out what git ignores"`
	Skip  int    `json:"skip,omitzero" description:"Leave out this many entries, to read on"`
}

func (f *files) list(ctx context.Context, in listArgs) (string, error) {
	name, err := f.start(ctx, in.Path)
	if err != nil {
		return "", err
	}
	found, err := f.walk(ctx, name, walking{depth: max(in.Depth, 1)})
	if err != nil {
		return "", err
	}
	if len(found.entries) == 0 {
		return "(The directory is empty.)", nil
	}
	p := page{max: maxEntries, bytes: f.MaxBytes, skip: in.Skip, what: "entries"}
	for _, e := range found.entries {
		line := show(e.name)
		switch info, err := e.Info(); {
		case e.IsDir():
			line += "/"
		case e.Type()&fs.ModeSymlink != 0:
			line += " (symbolic link)"
		case !e.Type().IsRegular():
			line += " (no regular file)"
		case err == nil:
			line += " (" + size(info.Size()) + ")"
		}
		p.add(line)
	}
	return p.String() + found.remarks(), nil
}

type findArgs struct {
	Pattern string `json:"pattern" description:"A glob such as *.go or src/**/test_*.{py,pyi}. Without a slash it matches names in all directories, with one the path relative to the directory that is searched"`
	Path    string `json:"path,omitzero" description:"The directory to search. The default is the working directory"`
	Ignored bool   `json:"include_ignored,omitzero" description:"Also find what git ignores"`
	Skip    int    `json:"skip,omitzero" description:"Leave out this many results, to read on"`
}

func (f *files) findFiles(ctx context.Context, in findArgs) (string, error) {
	matches, err := glob(in.Pattern)
	if err != nil {
		return "", err
	}
	name, err := f.start(ctx, in.Path)
	if err != nil {
		return "", err
	}
	found, err := f.walk(ctx, name, walking{ignored: in.Ignored})
	if err != nil {
		return "", err
	}
	p := page{max: maxResults, bytes: f.MaxBytes, skip: in.Skip, what: "files"}
	for _, e := range found.entries {
		if matches(e.below) {
			if e.IsDir() {
				p.add(show(e.name) + "/")
			} else {
				p.add(show(e.name))
			}
		}
	}
	if p.total == 0 {
		return "No files match." + found.hint(in.Ignored), nil
	}
	return p.String() + found.remarks(), nil
}

type grepArgs struct {
	Pattern    string `json:"pattern" description:"A regular expression in the syntax of RE2. It is compared with single lines"`
	Path       string `json:"path,omitzero" description:"The file or directory to search. The default is the working directory"`
	Glob       string `json:"glob,omitzero" description:"Only search files that match, such as *.go or src/**/*.ts"`
	IgnoreCase bool   `json:"ignore_case,omitzero" description:"Do not distinguish between upper and lower case"`
	Context    int    `json:"context,omitzero" description:"How many lines to show before and after each match"`
	NamesOnly  bool   `json:"names_only,omitzero" description:"Only show the names of the files and how many lines match"`
	Ignored    bool   `json:"include_ignored,omitzero" description:"Also search what git ignores"`
	Skip       int    `json:"skip,omitzero" description:"Leave out this many matches, to read on"`
}

func (f *files) grep(ctx context.Context, in grepArgs) (string, error) {
	pattern := in.Pattern
	if in.IgnoreCase {
		pattern = "(?i)" + pattern
	}
	re, err := regexp.Compile(pattern)
	if err != nil {
		return "", llm.Retryf("The pattern is no regular expression in the syntax of RE2 (%v). Put a backslash in front of special characters that stand for themselves; there are no lookarounds and backreferences.", err)
	}
	matches := func(string) bool { return true }
	if in.Glob != "" {
		if matches, err = glob(in.Glob); err != nil {
			return "", err
		}
	}
	start, err := f.find(ctx, orDot(in.Path))
	if err != nil {
		return "", err
	}
	info, err := f.ws.Stat(ctx, start)
	if err != nil {
		return "", f.answer(ctx, in.Path, err)
	}
	found, names := &found{}, []string{start}
	if info.IsDir() {
		if found, err = f.walk(ctx, start, walking{ignored: in.Ignored}); err != nil {
			return "", err
		}
		names = names[:0]
		for _, e := range found.entries {
			if !e.Type().IsRegular() || !matches(e.below) {
				continue
			}
			if info, err := e.Info(); err == nil && info.Size() > maxText {
				found.large = append(found.large, show(e.name))
				continue
			}
			names = append(names, e.name)
		}
	}

	what := "matching lines"
	if in.NamesOnly {
		what = "files"
	}
	p := page{max: maxResults, bytes: f.MaxBytes, skip: in.Skip, what: what}
	prefix, _ := re.LiteralPrefix()
	for c, err := range workspace.ReadFiles(ctx, f.ws, names, maxText) {
		switch {
		case err != nil:
			return "", err
		case c.TooLarge:
			found.large = append(found.large, show(c.Name))
			continue
		case errors.Is(c.Err, fs.ErrNotExist) && info.IsDir(): // deleted since
			continue
		case c.Err != nil:
			found.unreadable = append(found.unreadable, show(c.Name))
			continue
		case !bytes.Contains(c.Data, []byte(prefix)) || binary(c.Data):
			continue
		}
		if in.NamesOnly {
			n := 0
			for line := range bytes.Lines(c.Data) {
				if re.Match(bytes.TrimRight(line, "\r\n")) {
					n++
				}
			}
			if n > 0 {
				p.add(fmt.Sprintf("%s (%d)", show(c.Name), n))
			}
		} else {
			grepLines(&p, re, show(c.Name), c.Data, min(max(in.Context, 0), maxContext))
		}
		if p.full() {
			break
		}
	}
	if p.total == 0 {
		return "Nothing matches." + found.remarks() + found.hint(in.Ignored), nil
	}
	return p.String() + found.remarks(), nil
}

// grepLines adds the lines of a file that match, with some lines around them.
func grepLines(p *page, re *regexp.Regexp, name string, data []byte, around int) {
	lines := bytes.Split(data, []byte("\n"))
	if len(lines[len(lines)-1]) == 0 {
		lines = lines[:len(lines)-1]
	}
	shown := 0 // lines up to this one have been printed
	for i, line := range lines {
		line = bytes.TrimSuffix(line, []byte("\r"))
		at := re.FindIndex(line)
		if at == nil {
			continue
		}
		var b strings.Builder
		if first := max(shown, i-around); around > 0 {
			if first > shown && shown > 0 {
				b.WriteString("--\n")
			}
			for j := first; j < i; j++ {
				fmt.Fprintf(&b, "%s-%d-%s\n", name, j+1, window(lines[j], 0))
			}
		}
		fmt.Fprintf(&b, "%s:%d:%s", name, i+1, window(line, at[0]))
		shown = i + 1
		for ; shown < min(len(lines), i+1+around) && !re.Match(bytes.TrimSuffix(lines[shown], []byte("\r"))); shown++ {
			fmt.Fprintf(&b, "\n%s-%d-%s", name, shown+1, window(lines[shown], 0))
		}
		p.add(b.String())
		if p.full() {
			return
		}
	}
}

// window returns the part of a long line that is around the byte at.
func window(line []byte, at int) string {
	line = bytes.TrimSuffix(line, []byte("\r"))
	if len(line) <= maxAround {
		return strings.ToValidUTF8(string(line), "\uFFFD")
	}
	from := max(0, min(at-maxAround/4, len(line)-maxAround))
	to := from + maxAround
	for from > 0 && !utf8.RuneStart(line[from]) {
		from--
	}
	for to < len(line) && !utf8.RuneStart(line[to]) {
		to++
	}
	text := strings.ToValidUTF8(string(line[from:to]), "\uFFFD")
	if from > 0 {
		text = "…" + text
	}
	if to < len(line) {
		text += "…"
	}
	return text
}

// page collects the lines of a result up to a limit.
type page struct {
	max, bytes, skip int
	what             string
	b                strings.Builder
	total, shown     int
	cut              bool
}

func (p *page) add(line string) {
	p.total++
	switch {
	case p.total <= p.skip || p.cut:
	case p.shown == p.max || p.shown > 0 && p.b.Len()+len(line) > p.bytes:
		p.cut = true
	default:
		p.b.WriteString(line + "\n")
		p.shown++
	}
}

// full reports whether nothing can be added any more.
func (p *page) full() bool { return p.cut }

func (p *page) String() string {
	if p.shown == 0 {
		return fmt.Sprintf("There are only %d %s.\n", p.total, p.what)
	}
	if p.cut {
		return fmt.Sprintf("%s\n(There are more %s. Be more specific, or read on with skip %d.)\n", p.b.String(), p.what, max(p.skip, 0)+p.shown)
	}
	return p.b.String()
}

func orDot(name string) string {
	if name == "" {
		return "."
	}
	return name
}

// start returns the canonical name of a directory to search.
func (f *files) start(ctx context.Context, name string) (string, error) {
	name = orDot(name)
	real, err := f.find(ctx, name)
	if err != nil {
		return "", err
	}
	info, err := f.ws.Stat(ctx, real)
	if err != nil {
		return "", f.answer(ctx, name, err)
	}
	if !info.IsDir() {
		return "", llm.Failf("%s is not a directory.", show(name))
	}
	return real, nil
}

// glob returns a function that matches paths relative to the start of a search.
func glob(pattern string) (func(below string) bool, error) {
	re, err := gitignore.Glob(strings.TrimPrefix(strings.TrimSuffix(pattern, "/"), "./"), false)
	if err != nil || strings.Trim(pattern, "/") == "" {
		return nil, llm.Retryf("%q is not a valid glob pattern.", pattern)
	}
	return re.MatchString, nil
}

// found is the result of a walk.
type found struct {
	entries           []entry
	ignored           bool // something was left out
	cut               bool
	unreadable, large []string
}

type entry struct {
	fs.DirEntry
	name  string // in the workspace
	below string // relative to the start of the walk
}

// remarks says what is missing in a result.
func (f *found) remarks() string {
	var b strings.Builder
	for _, r := range []struct {
		names []string
		what  string
	}{{f.unreadable, "could not be read"}, {f.large, fmt.Sprintf("was not searched because it is larger than %s", size(maxText))}} {
		if n := len(r.names); n > 3 {
			fmt.Fprintf(&b, "\n(%s and %d more: %s.)", strings.Join(r.names[:3], ", "), n-3, r.what)
		} else if n > 0 {
			fmt.Fprintf(&b, "\n(%s: %s.)", strings.Join(r.names, ", "), r.what)
		}
	}
	if f.cut {
		fmt.Fprintf(&b, "\n(There are more than %d files, so not all of them were looked at. Search a smaller directory.)", maxWalk)
	}
	return b.String()
}

// hint helps with a search that has found nothing.
func (f *found) hint(ignored bool) string {
	if f.ignored && !ignored {
		return " Files that git ignores were left out; include_ignored adds them."
	}
	return ""
}

// scope is a directory to walk, with the rules of the .gitignore files above it.
type scope struct {
	name, below string
	rules       []ignoreFile
}

type ignoreFile struct {
	dir   string
	rules gitignore.Rules
}

func ignored(files []ignoreFile, name string, dir bool) bool {
	for _, f := range slices.Backward(files) {
		if ignored, matched := f.rules.Match(strings.TrimPrefix(name, f.dir), dir); matched {
			return ignored
		}
	}
	return false
}

type walking struct {
	depth   int  // 0 is unlimited, and 1 the only one that shows what is ignored
	ignored bool // include what git ignores
	hidden  bool // include hidden files and the data of git
}

// walk returns what is in a directory, in the order of the paths. It reads the
// directories level by level, as a workspace can be far away, and does not
// follow symbolic links to directories.
func (f *files) walk(ctx context.Context, start string, o walking) (*found, error) {
	result := &found{}
	top := scope{name: start}
	if !o.ignored && !path.IsAbs(start) && start != "." {
		rules, err := f.rulesAbove(ctx, start)
		if err != nil {
			return nil, err
		}
		top.rules = rules
	}
	for level, dirs := 1, []scope{top}; len(dirs) > 0; level++ {
		names := make([]string, len(dirs))
		for i, d := range dirs {
			names[i] = d.name
		}
		listings, err := workspace.ReadDirs(ctx, f.ws, names)
		if err != nil {
			return nil, err
		}
		if err := listings[0].Err; level == 1 && err != nil {
			return nil, f.answer(ctx, start, err)
		}
		if !o.ignored {
			if err := f.readRules(ctx, dirs, listings); err != nil {
				return nil, err
			}
		}
		var next []scope
		for i, d := range dirs {
			if listings[i].Err != nil {
				if !errors.Is(listings[i].Err, fs.ErrNotExist) {
					result.unreadable = append(result.unreadable, show(d.name))
				}
				continue
			}
			for _, e := range listings[i].Entries {
				if err := ctx.Err(); err != nil { // there can be many rules
					return nil, err
				}
				name, below := path.Join(d.name, e.Name()), path.Join(d.below, e.Name())
				hidden, _ := f.hidden.Match(rel(name), e.IsDir())
				if !o.hidden && (hidden || e.Name() == ".git" && o.depth != 1) {
					continue
				}
				if o.depth != 1 && !o.ignored && ignored(d.rules, name, e.IsDir()) {
					result.ignored = true
					continue
				}
				if len(result.entries) == maxWalk {
					result.cut = true
					break
				}
				result.entries = append(result.entries, entry{e, name, below})
				if e.IsDir() && level != o.depth {
					next = append(next, scope{name, below, d.rules})
				}
			}
		}
		if dirs = next; result.cut {
			break
		}
	}
	slices.SortFunc(result.entries, func(a, b entry) int {
		return slices.Compare(strings.Split(a.below, "/"), strings.Split(b.below, "/"))
	})
	return result, nil
}

// readRules adds the .gitignore files of some directories to their rules.
func (f *files) readRules(ctx context.Context, dirs []scope, listings []workspace.Listing) error {
	have := map[string]*scope{}
	for i, l := range listings {
		for _, e := range l.Entries {
			if e.Name() == ".gitignore" && e.Type().IsRegular() {
				have[path.Join(dirs[i].name, ".gitignore")] = &dirs[i]
			}
		}
	}
	for c, err := range workspace.ReadFiles(ctx, f.ws, slices.Sorted(maps.Keys(have)), maxCheckSize) {
		if err = cmp.Or(err, ctx.Err()); err != nil {
			return err
		}
		if d := have[c.Name]; c.Err == nil && !c.TooLarge {
			d.rules = append(slices.Clip(d.rules), ignoreFile{dirPrefix(d.name), gitignore.Parse(string(c.Data))})
		}
	}
	return nil
}

func dirPrefix(name string) string {
	if name == "." {
		return ""
	}
	return strings.TrimSuffix(name, "/") + "/"
}

// rulesAbove returns the rules for a directory from the .gitignore files
// between the working directory and it. A directory that is ignored itself has
// none: whoever searches there wants to see what is in it.
func (f *files) rulesAbove(ctx context.Context, start string) ([]ignoreFile, error) {
	dirs := []string{"."}
	for i, c := range start {
		if c == '/' {
			dirs = append(dirs, start[:i])
		}
	}
	names := make([]string, len(dirs))
	for i, dir := range dirs {
		names[i] = path.Join(dir, ".gitignore")
	}
	var rules []ignoreFile
	i := 0
	for c, err := range workspace.ReadFiles(ctx, f.ws, names, maxCheckSize) {
		if err != nil {
			return nil, err
		}
		if c.Err == nil && !c.TooLarge {
			rules = append(rules, ignoreFile{dirPrefix(dirs[i]), gitignore.Parse(string(c.Data))})
		}
		i++
		below := start
		if i < len(dirs) {
			below = dirs[i]
		}
		if ignored(rules, below, true) {
			return nil, nil
		}
	}
	return rules, nil
}
