package files

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path"
	"slices"
	"strings"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// changing returns the tools that change files. They run alone, so that a model
// can write a file and read it in the same response.
func (f *files) changing() tool.List {
	opts := []tool.Option{tool.OfKind(tool.Edits), tool.Exclusive()}
	return tool.List{
		tool.New("write_file", "Creates a file, or replaces all of its contents. Missing directories are created. An existing file has to be read first. To change a part of a file, use edit_file.",
			f.write, opts...),
		tool.New("edit_file", "Replaces passages of a text file. Give several edits of a file in one call; they are made one after the other, and either all of them or none.",
			f.edit, opts...),
		tool.New("move_file", "Moves or renames a file or directory. It does not replace existing files.", f.move, opts...),
		tool.New("delete_file", "Deletes a file, a symbolic link or an empty directory.", f.delete, opts...),
	}
}

type writeArgs struct {
	Path    string `json:"path" description:"The file, relative to the working directory or absolute"`
	Content string `json:"content" description:"The complete contents"`
}

func (f *files) write(ctx context.Context, in writeArgs) (tool.Result, error) {
	none := tool.Result{}
	f.changes.Lock()
	defer f.changes.Unlock()
	name, err := f.findToChange(ctx, in.Path)
	if err != nil {
		return none, err
	}
	before, exists, err := f.current(ctx, in.Path, name)
	if err != nil {
		return none, err
	}
	if exists {
		switch known, current, complete := f.seen.knows(ctx, name, before); {
		case string(before) == in.Content:
			return tool.Result{Value: show(in.Path) + " already has these contents.", Meta: f.seen.remember(ctx, note(name, hashOf(before), 1, -1))}, nil
		case len(before) == 0:
		case !known:
			return none, llm.Failf("%s exists, and you have not read it. Read it first so that nothing gets lost, or change parts of it with edit_file.", show(in.Path))
		case !current:
			return none, llm.Failf("%s has changed since you read it. Read it again, so that these changes do not get lost.", show(in.Path))
		case !complete:
			return none, llm.Failf("You have read only a part of %s. Read the rest first, or change parts of it with edit_file.", show(in.Path))
		}
	}
	c := &Changed{Action: "changed", Path: name, Diff: diff(name, name, string(before), in.Content)}
	if !exists {
		c.Action, c.Diff = "created", diff("/dev/null", name, "", in.Content)
	}
	if err := ask(ctx, name, c.Diff); err != nil {
		return none, err
	}
	if err := f.ws.WriteFile(ctx, name, []byte(in.Content), 0o644); err != nil {
		return none, f.answer(ctx, in.Path, err)
	}
	emit(ctx, c)
	lines, crlf := splitLines([]byte(in.Content))
	text := fmt.Sprintf("%s %s (lines: %d).", strings.ToUpper(c.Action[:1])+c.Action[1:], show(in.Path), len(lines))
	if usesCRLF(string(before)) && !crlf {
		text += " Its lines ended with CRLF before, now with LF."
	}
	return tool.Result{Value: text, Meta: f.seen.remember(ctx, note(name, hashOf([]byte(in.Content)), 1, -1))}, nil
}

// current reads a file that is going to be changed.
func (f *files) current(ctx context.Context, given, name string) (data []byte, exists bool, err error) {
	info, err := f.ws.Stat(ctx, name)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return nil, false, nil
	case err != nil:
		return nil, false, f.answer(ctx, given, err)
	case !info.Mode().IsRegular():
		return nil, false, llm.Failf("%s is not a regular file.", show(given))
	case info.Size() > maxText:
		return nil, false, llm.Failf("%s is larger than %s and cannot be changed with this tool.", show(given), size(maxText))
	}
	if data, err = workspace.ReadFile(ctx, f.ws, name, maxText); err != nil {
		return nil, false, f.answer(ctx, given, err)
	}
	return data, true, nil
}

type editArgs struct {
	Path  string `json:"path" description:"The file, relative to the working directory or absolute"`
	Edits []edit `json:"edits" description:"The replacements"`
}

// Validate refuses calls that cannot be meant.
func (a editArgs) Validate() error {
	if len(a.Edits) == 0 {
		return errors.New("edits is empty")
	}
	for i, e := range a.Edits {
		if e.Old == "" {
			return fmt.Errorf("edit %d: old_text is empty. To add something, replace a line next to it with both. For a new file use write_file", i+1)
		}
		if e.Old == e.New {
			return fmt.Errorf("edit %d: old_text and new_text are the same", i+1)
		}
	}
	return nil
}

type edit struct {
	Old string `json:"old_text" description:"The passage to replace, exactly as it is in the file, with its indentation but without the line numbers of read_file. It must occur only once, so include some lines around it if necessary"`
	New string `json:"new_text" description:"What to put in its place"`
	All bool   `json:"replace_all,omitzero" description:"Replace old_text wherever it occurs"`
}

func (f *files) edit(ctx context.Context, in editArgs) (tool.Result, error) {
	none := tool.Result{}
	f.changes.Lock()
	defer f.changes.Unlock()
	name, err := f.findToChange(ctx, in.Path)
	if err != nil {
		return none, err
	}
	data, exists, err := f.current(ctx, in.Path, name)
	switch {
	case err != nil:
		return none, err
	case !exists:
		return none, llm.Failf("%s does not exist.", show(in.Path))
	case binary(data):
		return none, llm.Failf("%s is not a text file.", show(in.Path))
	}
	known, current, complete := f.seen.knows(ctx, name, data)
	before := string(data)
	after, replaced := before, 0
	for i, e := range in.Edits {
		var n int
		if after, n, err = e.apply(after); err != nil {
			var which, stale string
			if len(in.Edits) > 1 {
				which = fmt.Sprintf("Edit %d: ", i+1)
			}
			if known && !current {
				stale = " The file has changed since you read it."
			}
			return none, llm.Failf("%s%v%s %s was not changed.", which, err, stale, show(in.Path))
		}
		replaced += n
	}
	if after == before {
		return none, llm.Failf("The edits cancel each other out. %s was not changed.", show(in.Path))
	}
	c := &Changed{Action: "changed", Path: name, Diff: diff(name, name, before, after)}
	if err := ask(ctx, name, c.Diff); err != nil {
		return none, err
	}
	if err := f.ws.WriteFile(ctx, name, []byte(after), 0o644); err != nil {
		return none, f.answer(ctx, in.Path, err)
	}
	emit(ctx, c)
	r := tool.Result{Value: fmt.Sprintf("Replaced %d passages of %s.", replaced, show(in.Path))}
	if replaced == 1 {
		r.Value = fmt.Sprintf("Replaced a passage of %s.", show(in.Path))
	}
	switch {
	case known && !current:
		r.Value = fmt.Sprint(r.Value, " Something else in the file has changed since you read it.")
	case complete:
		r.Meta = f.seen.remember(ctx, note(name, hashOf([]byte(after)), 1, -1))
	default:
		// The numbers of the lines that were read are no longer right.
		r.Meta = f.seen.remember(ctx, note(name, hashOf([]byte(after)), 1, 0))
	}
	return r, nil
}

// apply makes a replacement and returns how many passages it has changed.
func (e edit) apply(text string) (string, int, error) {
	from, to := e.Old, e.New
	n := strings.Count(text, from)
	// Models write LF, whatever the file has.
	if crlf := toCRLF(from); usesCRLF(text) || n == 0 && strings.Contains(text, crlf) {
		from, to = crlf, toCRLF(to)
		n = strings.Count(text, from)
	}
	switch {
	case n == 0:
		return "", 0, errors.New(e.explain(text))
	case n > 1 && !e.All:
		var lines []string
		for at, rest := 0, text; len(lines) < 5; {
			i := strings.Index(rest, from)
			if i < 0 {
				break
			}
			at += i
			lines = append(lines, fmt.Sprint(1+strings.Count(text[:at], "\n")))
			at, rest = at+len(from), rest[i+len(from):]
		}
		more := ""
		if n > len(lines) {
			more = " and others"
		}
		return "", 0, fmt.Errorf("old_text occurs %d times, in the lines %s%s. Include some lines around the one you mean, or set replace_all.", n, strings.Join(lines, ", "), more)
	}
	return strings.ReplaceAll(text, from, to), n, nil
}

func toCRLF(s string) string {
	return strings.ReplaceAll(strings.ReplaceAll(s, "\r\n", "\n"), "\n", "\r\n")
}

// explain says why old_text was not found. What is similar is only shown, never
// taken for what was meant: a wrong guess would change the wrong place.
func (e edit) explain(text string) string {
	lines, _ := splitLines([]byte(text))
	want, _ := splitLines([]byte(e.Old))
	numbered := func(line string) bool {
		number, _, ok := strings.Cut(strings.TrimLeft(line, " "), "\t")
		return ok && number != "" && strings.Trim(number, "0123456789") == "" || strings.TrimSpace(line) == ""
	}
	if !slices.ContainsFunc(want, func(l string) bool { return !numbered(l) }) && strings.TrimSpace(e.Old) != "" {
		return "old_text was not found. It contains the line numbers of read_file, which are not part of the file."
	}
	for len(want) > 0 && fold(want[0]) == "" {
		want = want[1:]
	}
	for len(want) > 0 && fold(want[len(want)-1]) == "" {
		want = want[:len(want)-1]
	}
	if len(want) == 0 {
		return "old_text was not found."
	}
	folded := make([]string, len(lines))
	for i, line := range lines {
		folded[i] = fold(line)
	}
	for i, line := range want {
		want[i] = fold(line)
	}
	best, at := 0, 0 // the longest beginning of old_text and where it is
	for i := range folded {
		n := 0
		for n < len(want) && i+n < len(folded) && folded[i+n] == want[n] {
			n++
		}
		if n > best {
			best, at = n, i
		}
	}
	const most = 10 // lines that are shown
	quote := func(from, to int) string {
		var b strings.Builder
		for i := from; i < min(to, from+most, len(lines)); i++ {
			fmt.Fprintf(&b, "%6d\t%s\n", i+1, cut(lines[i], maxAround))
		}
		return b.String()
	}
	switch {
	case best == len(want):
		return fmt.Sprintf("old_text was not found, but something that only differs in white space, quotation marks or dashes. This is what the file contains:\n%s", quote(at, at+best))
	case len(strings.TrimSpace(e.New)) > 10 && strings.Contains(text, e.New):
		return "old_text was not found, but new_text is already there."
	case best > 0:
		return fmt.Sprintf("old_text was not found. Its first %d lines are there, but then the file goes on differently:\n%s", best, quote(at+best-1, at+best+3))
	case strings.Contains(e.Old, "\uFFFD"):
		return "old_text was not found. The character \uFFFD stands for bytes that are no valid text; only use what is around it."
	}
	return "old_text was not found. Read the file again."
}

var foldQuotes = strings.NewReplacer("“", `"`, "”", `"`, "„", `"`, "‘", "'", "’", "'", "–", "-", "—", "-", "\u2212", "-", "\u00a0", " ")

// fold makes lines equal that look alike.
func fold(line string) string { return strings.Join(strings.Fields(foldQuotes.Replace(line)), " ") }

type moveArgs struct {
	From string `json:"from" description:"The file or directory"`
	To   string `json:"to" description:"The new name, including the name of the file. Missing directories are created"`
}

func (f *files) move(ctx context.Context, in moveArgs) (tool.Result, error) {
	none := tool.Result{}
	f.changes.Lock()
	defer f.changes.Unlock()
	from, err := f.findEntry(ctx, in.From)
	if err != nil {
		return none, err
	}
	to, err := f.findEntry(ctx, in.To)
	if err != nil {
		return none, err
	}
	info, err := f.entry(ctx, in.From, from)
	if err != nil {
		return none, err
	}
	if info.IsDir() {
		if err := f.canMove(ctx, in.From, from, to); err != nil {
			return none, err
		}
	}
	if _, err := f.entry(ctx, in.To, to); err == nil {
		return none, llm.Failf("%s already exists.", show(in.To))
	}
	if err := ask(ctx, from, fmt.Sprintf("rename from %s\nrename to %s\n", from, to)); err != nil {
		return none, err
	}
	if err := f.ws.Rename(ctx, from, to); err != nil {
		switch {
		case errors.Is(err, fs.ErrExist):
			return none, llm.Failf("%s already exists.", show(in.To))
		case errors.Is(err, errors.ErrUnsupported):
			return none, llm.Failf("The directories are on different parts of the workspace. Create a new file and delete the old one.")
		}
		return none, f.answer(ctx, in.From, err)
	}
	emit(ctx, &Changed{Action: "moved", Path: to, From: from})
	return tool.Result{Value: fmt.Sprintf("Moved %s to %s.", show(in.From), show(in.To)), Meta: f.seen.moved(ctx, from, to)}, nil
}

// canMove looks for files in a directory that would escape their protection.
func (f *files) canMove(ctx context.Context, given, from, to string) error {
	found, err := f.walk(ctx, from, walking{ignored: true, hidden: true})
	if err != nil {
		return err
	}
	if found.cut || len(found.unreadable) > 0 {
		return llm.Failf("%s contains too much to move it, or parts that cannot be read.", show(given))
	}
	for _, e := range found.entries {
		for _, name := range []string{e.name, path.Join(to, e.below)} {
			if f.hidden.MatchTree(rel(name)) || f.protected.MatchTree(rel(name)) {
				return llm.Failf("%s contains protected files and cannot be moved there.", show(given))
			}
		}
	}
	return nil
}

type deleteArgs struct {
	Path string `json:"path" description:"The file"`
}

func (f *files) delete(ctx context.Context, in deleteArgs) (tool.Result, error) {
	none := tool.Result{}
	f.changes.Lock()
	defer f.changes.Unlock()
	name, err := f.findEntry(ctx, in.Path)
	if err != nil {
		return none, err
	}
	info, err := f.entry(ctx, in.Path, name)
	if err != nil {
		return none, err
	}
	c := &Changed{Action: "deleted", Path: name}
	if info.Type().IsRegular() {
		data, err := workspace.ReadFile(ctx, f.ws, name, maxText)
		if err == nil {
			if known, current, _ := f.seen.knows(ctx, name, data); known && !current {
				return none, llm.Failf("%s has changed since you read it. Read it again to see whether it is still not needed.", show(in.Path))
			}
			c.Diff = diff(name, "/dev/null", string(data), "")
		} else if ctx.Err() != nil {
			return none, err
		}
	}
	if err := ask(ctx, name, c.Diff); err != nil {
		return none, err
	}
	if err := f.ws.Remove(ctx, name); err != nil {
		if info.IsDir() && !errors.Is(err, fs.ErrPermission) && ctx.Err() == nil && !errors.Is(err, workspace.ErrUnavailable) {
			return none, llm.Failf("%s is not empty. Delete what is in it first.", show(in.Path))
		}
		return none, f.answer(ctx, in.Path, err)
	}
	emit(ctx, c)
	return tool.Result{Value: fmt.Sprintf("Deleted %s.", show(in.Path)), Meta: f.seen.remember(ctx, note(name, "", 0, 0))}, nil
}

// findEntry is like findToChange, but does not follow a symbolic link in the
// last part of the name: a link is moved or deleted, not the file.
func (f *files) findEntry(ctx context.Context, name string) (string, error) {
	clean := path.Clean(name)
	base := path.Base(clean)
	if name == "" || base == "." || base == ".." || base == "/" {
		return "", llm.Failf("%s cannot be moved or deleted.", show(name))
	}
	dir, err := f.findToChange(ctx, path.Dir(clean))
	if err != nil {
		return "", err
	}
	entry := path.Join(dir, base)
	for _, n := range []string{entry, clean} {
		if f.hidden.MatchTree(rel(n)) {
			return "", llm.Failf("%s is not available to you.", show(name))
		}
		if f.protected.MatchTree(rel(n)) {
			return "", llm.Failf("%s is protected and cannot be changed. If the change is necessary, ask the user to make it.", show(name))
		}
	}
	return entry, nil
}

// entry returns an entry of a directory without following links.
func (f *files) entry(ctx context.Context, given, name string) (fs.DirEntry, error) {
	entries, err := f.ws.ReadDir(ctx, path.Dir(name))
	if err != nil {
		return nil, f.answer(ctx, given, err)
	}
	i := slices.IndexFunc(entries, func(e fs.DirEntry) bool { return e.Name() == path.Base(name) })
	if i < 0 {
		return nil, llm.Failf("%s does not exist.", show(given))
	}
	return entries[i], nil
}
