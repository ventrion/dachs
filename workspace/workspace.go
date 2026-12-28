// Package workspace gives agents a place to work in: files and a way to run
// commands. The place can be a directory of this machine, the same in a
// sandbox, a container, or another machine:
//
//	ws := &workspace.Local{Dir: "/home/me/project"}
//	ws := &workspace.Bubblewrap{Local: workspace.Local{Dir: "/home/me/project"}}
//	ws := &workspace.Remote{Exec: (&workspace.SSH{Host: "build.example.com"}).Exec, Dir: "/srv/project"}
//
//	exit, err := ws.Run(ctx, &workspace.Command{Args: []string{"go", "test", "./..."}, Stdout: os.Stdout})
//
// The packages kit/files and kit/shell turn a workspace into tools. To use a
// place that is not covered here, look at [Remote] first: it needs only a
// function that starts a program. For everything else implement [Workspace] and
// test it with package workspacetest.
//
// # What protects what
//
// The file methods never leave the directories of a workspace, whatever names
// and symbolic links they meet. Commands are different: only [Bubblewrap] and a
// container keep them in. A command that runs in a [Local] workspace, or through
// [SSH], can do everything that the user can do under whose name it runs.
package workspace

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"iter"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// Workspace is a place with files and commands. Its methods can be called
// concurrently, and return early when their context is cancelled.
//
// Names of files are separated by slashes on every system. A relative name
// starts at the working directory. An absolute name works if it leads to a
// directory that belongs to the workspace. Everything else is refused with
// [ErrOutside], also when a symbolic link leads there. Other errors match those
// of io/fs, like [fs.ErrNotExist], where they fit, and [ErrUnavailable] says that
// it is not the call that failed but the workspace.
type Workspace interface {
	// Info describes the workspace.
	Info(ctx context.Context) (*Info, error)

	// Resolve follows all symbolic links and returns the name of the file they
	// lead to: relative to the working directory if it is in there, and absolute
	// otherwise. The file need not exist.
	Resolve(ctx context.Context, name string) (string, error)
	// Open opens a regular file for reading. Everything else, such as a
	// directory, a device or a pipe, is refused without blocking.
	Open(ctx context.Context, name string) (fs.File, error)
	// Stat describes the file that name leads to.
	Stat(ctx context.Context, name string) (fs.FileInfo, error)
	// ReadDir returns the contents of a directory, sorted by name. Symbolic
	// links in it are not followed.
	ReadDir(ctx context.Context, name string) ([]fs.DirEntry, error)
	// WriteFile replaces the contents of a file in one step, so that nobody sees
	// half of them. The file keeps its permissions; a new one gets perm, less
	// what the umask forbids. Missing directories are created.
	WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode) error
	// Mkdir creates a directory and those above it, where they do not exist.
	Mkdir(ctx context.Context, name string) error
	// Remove deletes a file, a symbolic link or an empty directory.
	Remove(ctx context.Context, name string) error
	// Rename moves a file or directory. It creates missing directories, and
	// fails with [fs.ErrExist] rather than to replace something.
	Rename(ctx context.Context, from, to string) error

	// Run runs a command and returns its exit status. Failure of the command is
	// not an error: err is only set if the command could not be started or was
	// stopped because ctx was done, in which case it wraps the context's cause.
	//
	// When Run returns, the command and all processes it has started are gone,
	// also those it wanted to leave in the background. Workspaces without
	// commands return an error that wraps [errors.ErrUnsupported].
	Run(ctx context.Context, c *Command) (exit int, err error)
}

// Command is a program to run.
type Command struct {
	// Args are the program and its arguments. No shell interprets them; for a
	// line of shell code append it to [Info.Shell]. As with a shell, the exit
	// status is 127 if there is no such program and 126 if it cannot be run.
	Args []string
	// Dir is where the command starts, by default the working directory.
	Dir string
	// Env are environment variables in addition to those the workspace sets.
	Env map[string]string

	// Stdin is empty if it is nil. Run does not wait for a Read that is still
	// blocked when the command has ended.
	Stdin io.Reader
	// Stdout and Stderr receive the output, which is discarded if they are nil.
	// If both are the same the output arrives in the order in which it was
	// written, and Write is not called concurrently.
	Stdout, Stderr io.Writer

	// Grace is how long the command may take to end by itself, after a SIGTERM,
	// when its context is done. By default it is killed at once.
	Grace time.Duration
}

// Info describes a workspace.
type Info struct {
	// Dir is the absolute path of the working directory, as commands see it.
	Dir string
	// OS and Arch are named as in Go: linux, amd64.
	OS, Arch string
	// Shell is what to put in front of a line of shell code to run it, for
	// example "/bin/bash", "-c". It is empty if there are no commands.
	Shell []string
}

var (
	// ErrOutside means that a name leads out of the workspace. It is also an
	// [fs.ErrPermission].
	ErrOutside = fmt.Errorf("outside of the workspace: %w", fs.ErrPermission)
	// ErrUnavailable means that the workspace cannot be used at all: the
	// connection is lost, the container has ended, the sandbox does not start.
	ErrUnavailable = errors.New("workspace unavailable")

	errReadOnly = fmt.Errorf("read-only: %w", fs.ErrPermission)
	errIsDir    = errors.New("is a directory")
	errNotDir   = errors.New("not a directory")
	errNotFile  = errors.New("not a regular file")
	errNotEmpty = errors.New("directory not empty")
	errLinks    = errors.New("too many symbolic links")
	errRoot     = fmt.Errorf("the workspace itself: %w", fs.ErrPermission)
	errHolds    = fmt.Errorf("a directory with other permissions is inside: %w", fs.ErrPermission)
)

// maxEntries is how many entries of a directory are read.
const maxEntries = 100_000

func pathError(op, name string, err error) error {
	if pe, ok := errors.AsType[*fs.PathError](err); ok {
		err = pe.Err
	}
	return &fs.PathError{Op: op, Path: name, Err: err}
}

// checkName refuses names that no system can have.
func checkName(op, name string) error {
	switch {
	case name == "":
		return pathError(op, name, fmt.Errorf("empty name: %w", fs.ErrInvalid))
	case strings.ContainsRune(name, 0):
		return pathError(op, strings.ReplaceAll(name, "\x00", `\0`), fmt.Errorf("NUL in the name: %w", fs.ErrInvalid))
	}
	return nil
}

// check refuses commands that no system can run.
func (c *Command) check() error {
	if len(c.Args) == 0 || c.Args[0] == "" {
		return errors.New("workspace: no command")
	}
	for _, a := range c.Args {
		if strings.ContainsRune(a, 0) {
			return errors.New("workspace: NUL in the command")
		}
	}
	return nil
}

func checkEnv(env map[string]string) error {
	for name, value := range env {
		valid := name != "" && !('0' <= name[0] && name[0] <= '9') && !strings.ContainsFunc(name, func(r rune) bool {
			return r != '_' && (r < '0' || r > '9') && (r < 'A' || r > 'Z') && (r < 'a' || r > 'z')
		})
		if !valid || strings.ContainsRune(value, 0) {
			return fmt.Errorf("workspace: environment variable %q: bad name, or NUL in its value", name)
		}
	}
	return nil
}

// place is a directory that belongs to a workspace.
type place struct {
	dir   string // with links followed
	alias string // as it was given
	write bool
}

// within returns name relative to dir. Both are absolute and clean.
func within(dir, name string) (string, bool) {
	if name == dir {
		return ".", true
	}
	return strings.CutPrefix(name, strings.TrimSuffix(dir, "/")+"/")
}

// between returns the directories on the way from outer to inner, which is
// somewhere below it. A program that may change outer, but not inner, must not
// get to rename them: with that it could put another directory in their place.
func between(outer, inner string) []string {
	var dirs []string
	for d := filepath.Dir(inner); len(d) > len(outer); d = filepath.Dir(d) {
		dirs = append(dirs, d)
	}
	slices.Reverse(dirs)
	return dirs
}

// Batch is implemented by workspaces in which every call is slow, because it goes
// to another machine. [ReadDirs] and [ReadFiles] use it.
type Batch interface {
	ReadDirs(ctx context.Context, names []string) ([]Listing, error)
	ReadFiles(ctx context.Context, names []string, limit int64) iter.Seq2[Content, error]
}

// Listing is a directory read by [ReadDirs].
type Listing struct {
	Name    string
	Entries []fs.DirEntry
	Err     error
}

// Content is a file read by [ReadFiles].
type Content struct {
	Name string
	Data []byte
	// TooLarge is set instead of Data if the file exceeds the limit.
	TooLarge bool
	Err      error
}

// ReadDirs reads several directories. The result has the order of names. Whether
// a directory could be read says its Err.
func ReadDirs(ctx context.Context, ws Workspace, names []string) ([]Listing, error) {
	if b, ok := ws.(Batch); ok {
		return b.ReadDirs(ctx, names)
	}
	all := make([]Listing, len(names))
	for i, name := range names {
		entries, err := ws.ReadDir(ctx, name)
		if fatal(ctx, err) {
			return nil, err
		}
		all[i] = Listing{name, entries, err}
	}
	return all, nil
}

// ReadFiles reads several files, in the order of names, of up to limit bytes
// each. Whether a file could be read says its Err; an error of the sequence ends
// it.
func ReadFiles(ctx context.Context, ws Workspace, names []string, limit int64) iter.Seq2[Content, error] {
	if b, ok := ws.(Batch); ok {
		return b.ReadFiles(ctx, names, limit)
	}
	return func(yield func(Content, error) bool) {
		for _, name := range names {
			c := Content{Name: name}
			c.Data, c.TooLarge, c.Err = readFile(ctx, ws, name, limit)
			if fatal(ctx, c.Err) {
				yield(Content{}, c.Err)
				return
			}
			if !yield(c, nil) {
				return
			}
		}
	}
}

// ReadFile returns the contents of a file of up to limit bytes. A larger one is
// an error.
func ReadFile(ctx context.Context, ws Workspace, name string, limit int64) ([]byte, error) {
	data, large, err := readFile(ctx, ws, name, limit)
	if large {
		return nil, pathError("read", name, fmt.Errorf("larger than %d bytes", limit))
	}
	return data, err
}

func readFile(ctx context.Context, ws Workspace, name string, limit int64) (data []byte, tooLarge bool, err error) {
	f, err := ws.Open(ctx, name)
	if err != nil {
		return nil, false, err
	}
	defer f.Close()
	if info, err := f.Stat(); err == nil && info.Size() > limit {
		return nil, true, nil
	}
	data, err = io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, false, err
	}
	if int64(len(data)) > limit {
		return nil, true, nil
	}
	return data, false, nil
}

// fatal reports whether an error concerns more than a single file.
func fatal(ctx context.Context, err error) bool {
	return err != nil && (ctx.Err() != nil || errors.Is(err, ErrUnavailable))
}

func sortEntries(entries []fs.DirEntry) []fs.DirEntry {
	slices.SortFunc(entries, func(a, b fs.DirEntry) int { return strings.Compare(a.Name(), b.Name()) })
	return entries
}

// FS makes the working directory available to packages that read files from an
// [fs.FS], such as html/template. All calls use ctx.
func FS(ctx context.Context, ws Workspace) fs.FS { return fileSystem{ctx, ws} }

type fileSystem struct {
	ctx context.Context
	ws  Workspace
}

func (f fileSystem) Open(name string) (fs.File, error) {
	info, err := f.Stat(name)
	if err != nil {
		return nil, pathError("open", name, err)
	}
	if info.IsDir() {
		return &openDir{fs: f, name: name, info: info}, nil
	}
	return f.ws.Open(f.ctx, name)
}

func (f fileSystem) Stat(name string) (fs.FileInfo, error) {
	if !fs.ValidPath(name) {
		return nil, pathError("stat", name, fs.ErrInvalid)
	}
	return f.ws.Stat(f.ctx, name)
}

func (f fileSystem) ReadDir(name string) ([]fs.DirEntry, error) {
	if !fs.ValidPath(name) {
		return nil, pathError("readdir", name, fs.ErrInvalid)
	}
	return f.ws.ReadDir(f.ctx, name)
}

type openDir struct {
	fs   fileSystem
	name string
	info fs.FileInfo
	read bool
	rest []fs.DirEntry
}

func (d *openDir) Stat() (fs.FileInfo, error) { return d.info, nil }
func (d *openDir) Close() error               { return nil }
func (d *openDir) Read([]byte) (int, error)   { return 0, pathError("read", d.name, errIsDir) }

func (d *openDir) ReadDir(n int) ([]fs.DirEntry, error) {
	if !d.read {
		entries, err := d.fs.ReadDir(d.name)
		if err != nil {
			return nil, err
		}
		d.rest, d.read = entries, true
	}
	if n > 0 && len(d.rest) == 0 {
		return nil, io.EOF
	}
	if n <= 0 || n > len(d.rest) {
		n = len(d.rest)
	}
	out := d.rest[:n:n]
	d.rest = d.rest[n:]
	return out, nil
}
