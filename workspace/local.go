package workspace

import (
	"cmp"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
)

// Local is a directory of this machine. Its zero value is the current directory.
//
// The file methods stay within the directory, even while other processes swap
// files for symbolic links. Commands are not confined: use [Bubblewrap] or a
// container for a model you do not trust with your user account.
type Local struct {
	// Dir is the working directory, by default the current one.
	Dir string
	// Readable and Writable are further directories that belong to the workspace.
	// They can also be below Dir or each other; the innermost one decides. So
	// Readable protects a part of the working directory, like ".git/hooks". They
	// can also be single files.
	Readable, Writable []string
	// ReadOnly protects Dir. There are no commands then, because nothing would
	// keep them from writing.
	ReadOnly bool
	// Env is set for all commands. They get none of the variables of this
	// process, which often contain secrets, apart from the usual ones such as
	// PATH, HOME and LANG, and those listed in Inherit.
	Env     map[string]string
	Inherit []string
}

// usualEnv are variables that programs need and that do not hold secrets.
var usualEnv = []string{
	"PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR",
	// Windows
	"SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERNAME", "USERPROFILE",
	"HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES",
}

// Info implements [Workspace].
func (l *Local) Info(context.Context) (*Info, error) {
	places, err := l.places()
	if err != nil {
		return nil, err
	}
	info := &Info{Dir: filepath.ToSlash(places[0].dir), OS: runtime.GOOS, Arch: runtime.GOARCH}
	switch {
	case l.ReadOnly:
	case runtime.GOOS == "windows":
		info.Shell = []string{cmp.Or(os.Getenv("COMSPEC"), "cmd"), "/C"}
	default:
		info.Shell = localShell()
	}
	return info, nil
}

func localShell() []string {
	for _, file := range []string{"/bin/bash", "/usr/bin/bash", "/usr/local/bin/bash"} {
		if _, err := os.Stat(file); err == nil {
			return []string{file, "-c"}
		}
	}
	return []string{"/bin/sh", "-c"}
}

// places returns the directories of the workspace, the working directory first.
func (l *Local) places() ([]place, error) {
	var all []place
	add := func(dir string, write bool) error {
		alias, err := filepath.Abs(dir)
		if err == nil {
			dir, err = filepath.EvalSymlinks(alias)
		}
		if err != nil {
			return fmt.Errorf("%w: %w", ErrUnavailable, err)
		}
		// Commands can put a link in the place of a directory below another one.
		// Following it would make them choose what belongs to the workspace.
		for _, p := range all {
			for _, outer := range []string{p.dir, p.alias} {
				if r, ok := within(filepath.ToSlash(outer), filepath.ToSlash(alias)); ok && dir != filepath.Join(p.dir, filepath.FromSlash(r)) {
					return fmt.Errorf("%w: %s is reached through a symbolic link in the workspace", ErrUnavailable, alias)
				}
			}
		}
		all = append(all, place{dir, alias, write})
		return nil
	}
	if err := add(l.Dir, !l.ReadOnly); err != nil {
		return nil, err
	}
	for _, more := range []struct {
		dirs  []string
		write bool
	}{{l.Readable, false}, {l.Writable, true}} {
		for _, dir := range more.dirs {
			if !filepath.IsAbs(dir) {
				dir = filepath.Join(all[0].dir, dir)
			}
			if err := add(dir, more.write); err != nil {
				return nil, err
			}
		}
	}
	return all, nil
}

// target is a file after all symbolic links on the way to it were followed.
type target struct {
	// root is the directory of the file, or if that does not exist, the innermost
	// one that does. path is relative to it.
	root  *os.Root
	path  string
	place place
	abs   string
	name  string // canonical, see Resolve
}

// locate finds the file that name leads to and opens the directory it is in,
// which the caller has to close. Unless follow is set, a symbolic link at the
// very end is the target itself.
//
// The links are read before anything is opened, so a process can exchange a
// directory for a link in between, to one that is only Readable for example.
// That is why the way to the file is taken in single steps, none of which
// follows a link.
func (l *Local) locate(op, name string, follow bool) (*target, error) {
	if err := checkName(op, name); err != nil {
		return nil, err
	}
	places, err := l.places()
	if err != nil {
		return nil, err
	}
	abs := filepath.FromSlash(name)
	if !filepath.IsAbs(abs) {
		abs = filepath.Join(places[0].dir, abs)
	}
	abs = filepath.Clean(abs)
	for range 40 {
		var in place
		rel, found := "", false
		for _, p := range places {
			for _, dir := range []string{p.dir, p.alias} {
				r, ok := within(filepath.ToSlash(dir), filepath.ToSlash(abs))
				if ok && (!found || len(p.dir) > len(in.dir)) {
					in, rel, found = p, filepath.FromSlash(r), true
				}
			}
		}
		if !found {
			return nil, pathError(op, name, ErrOutside)
		}
		abs = filepath.Join(in.dir, rel)
		t := &target{place: in, abs: abs, name: filepath.ToSlash(abs)}
		if r, ok := within(filepath.ToSlash(places[0].dir), t.name); ok {
			t.name = r
		}
		next, err := t.open(places, follow)
		switch {
		case errors.Is(err, errReplaced):
			continue
		case errors.Is(err, ErrUnavailable):
			return nil, err
		case err != nil:
			return nil, pathError(op, name, err)
		case next == "":
			return t, nil
		}
		abs = next
	}
	return nil, pathError(op, name, errLinks)
}

// open sets root and path. If there is a symbolic link on the way, it returns
// where it leads instead.
func (t *target) open(places []place, follow bool) (next string, err error) {
	// The way begins where no command can change anything.
	outer := t.place.dir
	for _, p := range places {
		if _, ok := within(filepath.ToSlash(p.dir), filepath.ToSlash(outer)); ok {
			outer = p.dir
		}
	}
	if info, err := os.Stat(outer); err != nil {
		return "", fmt.Errorf("%w: %w", ErrUnavailable, err)
	} else if !info.IsDir() { // a single file
		outer = filepath.Dir(outer)
	}
	root, err := os.OpenRoot(outer)
	if err != nil {
		return "", fmt.Errorf("%w: %w", ErrUnavailable, err)
	}
	t.root = root
	t.path, err = filepath.Rel(outer, t.abs)
	if err == nil {
		next, err = followLink(root, outer, t.path, follow)
	}
	for err == nil && next == "" {
		first, rest, more := strings.Cut(t.path, string(filepath.Separator))
		if !more {
			return "", nil
		}
		if err = t.enter(first); errors.Is(err, fs.ErrNotExist) {
			return "", nil
		}
		t.path = rest
	}
	t.root.Close()
	return next, err
}

var errReplaced = errors.New("was replaced meanwhile")

// enter moves root to a directory in it, which must not be a symbolic link.
func (t *target) enter(name string) error {
	info, err := t.root.Lstat(name)
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return errReplaced
	}
	root, err := t.root.OpenRoot(name)
	if err != nil {
		return err
	}
	if opened, err := root.Stat("."); err != nil || !os.SameFile(info, opened) {
		root.Close()
		return cmp.Or(err, errReplaced)
	}
	t.root.Close()
	t.root = root
	return nil
}

// makeParents creates the directories that are missing on the way to the file.
func (t *target) makeParents() error {
	for {
		first, rest, more := strings.Cut(t.path, string(filepath.Separator))
		if !more {
			return nil
		}
		if err := t.root.Mkdir(first, 0o777); err != nil && !errors.Is(err, fs.ErrExist) {
			return err
		}
		if err := t.enter(first); err != nil {
			return err
		}
		t.path = rest
	}
}

// followLink returns the absolute path that results from following the first
// symbolic link in path, or "" if there is none.
func followLink(root *os.Root, dir, path string, last bool) (string, error) {
	if path == "." {
		return "", nil
	}
	parts := strings.Split(path, string(filepath.Separator))
	for i := range parts {
		if i == len(parts)-1 && !last {
			break
		}
		sofar := filepath.Join(parts[:i+1]...)
		info, err := root.Lstat(sofar)
		if errors.Is(err, fs.ErrNotExist) {
			break
		}
		if err != nil {
			return "", err
		}
		if info.Mode()&fs.ModeSymlink == 0 {
			if i < len(parts)-1 && !info.IsDir() {
				return "", errNotDir
			}
			continue
		}
		link, err := root.Readlink(sofar)
		if err != nil {
			return "", err
		}
		if !filepath.IsAbs(link) {
			link = filepath.Join(dir, filepath.Dir(sofar), link)
		}
		return filepath.Join(append([]string{link}, parts[i+1:]...)...), nil
	}
	return "", nil
}

// Resolve implements [Workspace].
func (l *Local) Resolve(_ context.Context, name string) (string, error) {
	t, err := l.locate("resolve", name, true)
	if err != nil {
		return "", err
	}
	t.root.Close()
	return t.name, nil
}

// Stat implements [Workspace].
func (l *Local) Stat(_ context.Context, name string) (fs.FileInfo, error) {
	t, err := l.locate("stat", name, true)
	if err != nil {
		return nil, err
	}
	defer t.root.Close()
	info, err := t.root.Lstat(t.path)
	if err != nil {
		return nil, pathError("stat", name, err)
	}
	if base := filepath.Base(filepath.FromSlash(name)); info.Name() != base {
		info = &fileInfo{base, info.Size(), info.Mode(), info.ModTime()}
	}
	return info, nil
}

// Open implements [Workspace].
func (l *Local) Open(_ context.Context, name string) (fs.File, error) {
	return l.open("open", name, false)
}

// open opens a regular file or a directory. It looks at the file before, because
// opening a device can have effects, and again afterwards, because it can have
// been replaced since. Opening a pipe does not block with the flag used here.
func (l *Local) open(op, name string, dir bool) (*os.File, error) {
	t, err := l.locate(op, name, true)
	if err != nil {
		return nil, err
	}
	defer t.root.Close()
	check := func(info fs.FileInfo, err error) error {
		switch {
		case err != nil:
			return err
		case dir && !info.IsDir():
			return errNotDir
		case !dir && info.IsDir():
			return errIsDir
		case !dir && !info.Mode().IsRegular():
			return errNotFile
		}
		return nil
	}
	if err := check(t.root.Lstat(t.path)); err != nil {
		return nil, pathError(op, name, err)
	}
	f, err := t.root.OpenFile(t.path, os.O_RDONLY|nonBlocking, 0)
	if err != nil {
		return nil, pathError(op, name, err)
	}
	if err := check(f.Stat()); err != nil {
		f.Close()
		return nil, pathError(op, name, err)
	}
	return f, nil
}

// ReadDir implements [Workspace].
func (l *Local) ReadDir(_ context.Context, name string) ([]fs.DirEntry, error) {
	f, err := l.open("readdir", name, true)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	entries, err := f.ReadDir(maxEntries + 1)
	switch {
	case len(entries) > maxEntries:
		return nil, pathError("readdir", name, fmt.Errorf("more than %d entries", maxEntries))
	case err != nil && err != io.EOF:
		return nil, pathError("readdir", name, err)
	}
	return sortEntries(entries), nil
}

// WriteFile implements [Workspace].
func (l *Local) WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode) error {
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	t, err := l.locate("write", name, true)
	if err != nil {
		return err
	}
	defer t.root.Close()
	if err := t.write(data, perm.Perm()); err != nil {
		return pathError("write", name, err)
	}
	return nil
}

func (t *target) write(data []byte, perm fs.FileMode) error {
	if !t.place.write {
		return errReadOnly
	}
	old, err := t.root.Lstat(t.path)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		if err := t.makeParents(); err != nil {
			return err
		}
	case err != nil:
		return err
	case old.IsDir():
		return errIsDir
	case !old.Mode().IsRegular():
		return errNotFile
	default:
		// The directory alone decides whether a file can be replaced. Somebody
		// who has made the file read-only expects it to be left alone.
		f, err := t.root.OpenFile(t.path, os.O_WRONLY|nonBlocking, 0)
		if err != nil {
			return err
		}
		f.Close()
	}

	temp := ".dachs-" + rand.Text()
	f, err := t.root.OpenFile(temp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, perm)
	if err != nil {
		return err
	}
	_, err = f.Write(data)
	if err == nil && old != nil {
		keepOwner(f, old)
		err = f.Chmod(old.Mode().Perm())
	}
	if err == nil {
		err = f.Sync()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = t.root.Rename(temp, t.path)
	}
	if err != nil {
		t.root.Remove(temp)
	}
	return err
}

// Mkdir implements [Workspace].
func (l *Local) Mkdir(_ context.Context, name string) error {
	t, err := l.locate("mkdir", name, true)
	if err != nil {
		return err
	}
	defer t.root.Close()
	if info, err := t.root.Lstat(t.path); err == nil && info.IsDir() {
		return nil
	}
	if !t.place.write {
		return pathError("mkdir", name, errReadOnly)
	}
	err = t.makeParents()
	if err == nil {
		err = t.root.Mkdir(t.path, 0o777)
	}
	if err != nil {
		return pathError("mkdir", name, err)
	}
	return nil
}

// change finds a file that is about to be removed or renamed.
func (l *Local) change(op, name string) (*target, error) {
	t, err := l.locate(op, name, false)
	if err != nil {
		return nil, err
	}
	switch {
	case t.abs == t.place.dir:
		err = errRoot
	case !t.place.write:
		err = errReadOnly
	default:
		return t, nil
	}
	t.root.Close()
	return nil, pathError(op, name, err)
}

// holds reports whether t is a directory with another one of the workspace in it.
func (l *Local) holds(t *target) bool {
	places, err := l.places()
	return err != nil || slices.ContainsFunc(places, func(p place) bool {
		_, ok := within(filepath.ToSlash(t.abs), filepath.ToSlash(p.dir))
		return ok
	})
}

// Remove implements [Workspace].
func (l *Local) Remove(_ context.Context, name string) error {
	t, err := l.change("remove", name)
	if err != nil {
		return err
	}
	defer t.root.Close()
	if err := t.root.Remove(t.path); err != nil {
		return pathError("remove", name, err)
	}
	return nil
}

// Rename implements [Workspace]. Both names must be in the same directory of the
// workspace: Dir or one of the others.
func (l *Local) Rename(_ context.Context, from, to string) error {
	src, err := l.change("rename", from)
	if err != nil {
		return err
	}
	defer src.root.Close()
	dst, err := l.change("rename", to)
	if err != nil {
		return err
	}
	defer dst.root.Close()
	if _, err := src.root.Lstat(src.path); err != nil {
		return pathError("rename", from, err)
	}
	if l.holds(src) {
		return pathError("rename", from, errHolds)
	}
	if src.place != dst.place {
		return pathError("rename", to, fmt.Errorf("another directory of the workspace: %w", errors.ErrUnsupported))
	}
	if _, err := dst.root.Lstat(dst.path); err == nil {
		return pathError("rename", to, fs.ErrExist)
	}
	if err := dst.makeParents(); err != nil {
		return pathError("rename", to, err)
	}
	if err := move(src, dst); err != nil {
		return pathError("rename", from, err)
	}
	return nil
}

// Run implements [Workspace].
func (l *Local) Run(ctx context.Context, c *Command) (int, error) {
	if l.ReadOnly {
		return -1, fmt.Errorf("workspace: commands in a read-only directory without a sandbox: %w", errors.ErrUnsupported)
	}
	if err := c.check(); err != nil {
		return -1, err
	}
	dir, err := l.commandDir(c.Dir)
	if err != nil {
		return -1, err
	}
	env, err := l.environ(c)
	if err != nil {
		return -1, err
	}
	path, status := lookPath(c.Args[0], dir, env["PATH"])
	if status != 0 {
		return notRun(c, status), nil
	}
	p := &process{path: path, args: c.Args, dir: dir, env: list(env), stdin: c.Stdin, stdout: c.Stdout, stderr: c.Stderr, grace: c.Grace}
	exit, err := p.run(ctx)
	if status := startFailure(err); status != 0 {
		return notRun(c, status), nil
	}
	return exit, err
}

func (l *Local) commandDir(name string) (string, error) {
	t, err := l.locate("chdir", cmp.Or(name, "."), true)
	if err != nil {
		return "", err
	}
	defer t.root.Close()
	info, err := t.root.Lstat(t.path)
	if err == nil && !info.IsDir() {
		err = errNotDir
	}
	if err != nil {
		return "", pathError("chdir", name, err)
	}
	return t.abs, nil
}

func (l *Local) environ(c *Command) (map[string]string, error) {
	env := map[string]string{}
	for _, name := range slices.Concat(usualEnv, l.Inherit) {
		if v, ok := os.LookupEnv(name); ok {
			env[name] = v
		}
	}
	for _, more := range []map[string]string{l.Env, c.Env} {
		if err := checkEnv(more); err != nil {
			return nil, err
		}
		maps.Copy(env, more)
	}
	return env, nil
}

func list(env map[string]string) []string {
	out := make([]string, 0, len(env)+1)
	for _, name := range slices.Sorted(maps.Keys(env)) {
		out = append(out, name+"="+env[name])
	}
	return out
}
