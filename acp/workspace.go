package acp

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"iter"
	"maps"
	"os"
	"path"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

const (
	maxText   = 4 << 20         // of a file that goes through the editor
	maxOutput = 1 << 20         // of a command in a terminal of the editor
	giveUp    = 5 * time.Second // on an editor that does not answer when a command is to be stopped
)

// Workspace returns a workspace that works through the editor, as far as the
// editor offers that, and otherwise with base:
//
//   - Text files are read as the editor has them, including changes that are not
//     saved, and written by the editor, which can then show what has changed.
//     Reading many files at once, as a search does, reads those from base that
//     were not opened one by one before.
//   - Commands without input whose outputs go to the same place run in a
//     terminal that the user can watch. Then Stdout gets the last megabyte of the
//     output, when the command has ended, and there is no [workspace.Command.Grace].
//     This is only done if base is a [*workspace.Local], since others may confine
//     what a command can do.
//
// What tools do with it appears with their calls. base has to be the place that
// the editor sees too, and decides which files can be used. By default it is
// [Session.Dir] on this machine, together with [Session.Dirs].
func (s *Session) Workspace(base workspace.Workspace) workspace.Workspace {
	if base == nil {
		base = &workspace.Local{Dir: s.Dir, Writable: s.Dirs}
	}
	if c := s.server.client; !c.FS.Read && !c.FS.Write && !c.Terminal {
		return base
	}
	return &editorWorkspace{Workspace: base, s: s, opened: map[string]bool{}}
}

type editorWorkspace struct {
	workspace.Workspace
	s *Session

	mu     sync.Mutex
	opened map[string]bool // names of files that were read or written one by one
}

func (w *editorWorkspace) note(names ...string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	for _, name := range names {
		w.opened[path.Clean(name)] = true
	}
}

// file returns the path by which the editor knows a file, and its canonical name.
func (w *editorWorkspace) file(ctx context.Context, name string) (file, real string, err error) {
	if real, err = w.Resolve(ctx, name); err != nil {
		return "", "", err
	}
	return w.s.abs(real), real, nil
}

// buffer returns a file as the editor has it, or what is on the disk if the
// editor does not have it or it is not a text.
func (w *editorWorkspace) buffer(ctx context.Context, name string, disk []byte) ([]byte, error) {
	if !w.s.server.client.FS.Read || len(disk) > maxText || !isText(disk) {
		return disk, nil
	}
	file, _, err := w.file(ctx, name)
	if err != nil {
		return nil, err
	}
	var out struct {
		Content string `json:"content"`
	}
	in := map[string]string{"sessionId": w.s.ID, "path": file}
	if err := w.s.server.conn.Call(ctx, "fs/read_text_file", in, &out); err != nil {
		if ctx.Err() != nil {
			return nil, context.Cause(ctx)
		}
		return disk, nil // for example because it ignores the file
	}
	return []byte(out.Content), nil
}

func isText(data []byte) bool { return utf8.Valid(data) && bytes.IndexByte(data, 0) < 0 }

// Open implements [workspace.Workspace].
func (w *editorWorkspace) Open(ctx context.Context, name string) (fs.File, error) {
	f, err := w.Workspace.Open(ctx, name)
	if err != nil {
		return nil, err
	}
	info, err := f.Stat()
	if err != nil || info.Size() > maxText || !w.s.server.client.FS.Read {
		return f, nil
	}
	defer f.Close()
	data, err := io.ReadAll(f)
	if err != nil {
		return nil, err
	}
	if data, err = w.buffer(ctx, name, data); err != nil {
		return nil, &fs.PathError{Op: "open", Path: name, Err: err}
	}
	w.note(name)
	return &openBuffer{bytes.NewReader(data), &bufferInfo{info, int64(len(data))}}, nil
}

type openBuffer struct {
	*bytes.Reader
	info fs.FileInfo
}

func (b *openBuffer) Stat() (fs.FileInfo, error) { return b.info, nil }
func (b *openBuffer) Close() error               { return nil }

type bufferInfo struct {
	fs.FileInfo
	size int64
}

func (i *bufferInfo) Size() int64 { return i.size }

// ReadDirs implements [workspace.Batch].
func (w *editorWorkspace) ReadDirs(ctx context.Context, names []string) ([]workspace.Listing, error) {
	return workspace.ReadDirs(ctx, w.Workspace, names)
}

// ReadFiles implements [workspace.Batch].
func (w *editorWorkspace) ReadFiles(ctx context.Context, names []string, limit int64) iter.Seq2[workspace.Content, error] {
	return func(yield func(workspace.Content, error) bool) {
		for c, err := range workspace.ReadFiles(ctx, w.Workspace, names, limit) {
			w.mu.Lock()
			opened := w.opened[path.Clean(c.Name)]
			w.mu.Unlock()
			if err == nil && c.Err == nil && !c.TooLarge && opened {
				if c.Data, err = w.buffer(ctx, c.Name, c.Data); int64(len(c.Data)) > limit {
					c.Data, c.TooLarge = nil, true
				}
			}
			if !yield(c, err) || err != nil {
				return
			}
		}
	}
}

// WriteFile implements [workspace.Workspace].
func (w *editorWorkspace) WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode) error {
	direct := func() error { return w.Workspace.WriteFile(ctx, name, data, perm) }
	if !w.s.server.client.FS.Write || len(data) > maxText || !isText(data) {
		return direct()
	}
	file, real, err := w.file(ctx, name)
	if err != nil {
		return err
	}
	failed := func(err error) error { return &fs.PathError{Op: "write", Path: name, Err: err} }
	change := &Diff{Path: file, New: string(data)}
	info, err := w.Workspace.Stat(ctx, real)
	switch {
	case errors.Is(err, fs.ErrNotExist):
		// Creating the file here finds out whether that is allowed, creates its
		// directory, and gives it the right permissions.
		if err := w.Workspace.WriteFile(ctx, real, nil, perm); err != nil {
			return err
		}
		change.Created = true
	case err != nil || !info.Mode().IsRegular():
		return direct()
	default:
		// The editor does not know what is protected. Moving a file to its own
		// place changes nothing, but is refused if the file must not be changed.
		if err := w.Workspace.Rename(ctx, real, real); info.Mode()&0o222 == 0 || errors.Is(err, fs.ErrPermission) {
			return failed(fs.ErrPermission)
		}
		old, err := workspace.ReadFile(ctx, w, real, maxText)
		if err != nil || !isText(old) {
			change = nil
		} else {
			change.Old = string(old)
		}
	}
	in := map[string]string{"sessionId": w.s.ID, "path": file, "content": string(data)}
	if err := w.s.server.conn.Call(ctx, "fs/write_text_file", in, nil); err != nil {
		if change != nil && change.Created {
			w.Workspace.Remove(context.WithoutCancel(ctx), real)
		}
		return failed(fmt.Errorf("by the editor: %w", err))
	}
	w.note(name, real)
	if change != nil && change.Old != change.New {
		emit(ctx, Content{Diff: change})
	}
	return nil
}

func emit(ctx context.Context, c Content) {
	if run := agent.RunFrom(ctx); run != nil {
		run.Emit(&shownContent{tool.CallFrom(ctx).ID, c})
	}
}

// Run implements [workspace.Workspace].
func (w *editorWorkspace) Run(ctx context.Context, c *workspace.Command) (int, error) {
	local, ok := w.Workspace.(*workspace.Local)
	if !ok || local.ReadOnly || !w.s.server.client.Terminal || len(c.Args) == 0 || c.Stdin != nil || !same(c.Stdout, c.Stderr) {
		return w.Workspace.Run(ctx, c)
	}
	env := map[string]string{}
	for _, name := range local.Inherit {
		if value, ok := os.LookupEnv(name); ok {
			env[name] = value
		}
	}
	maps.Copy(env, local.Env)
	maps.Copy(env, c.Env)
	place := cmp.Or(c.Dir, ".")
	dir, _, err := w.file(ctx, place)
	if err != nil {
		return -1, err
	}
	if info, err := w.Workspace.Stat(ctx, place); err != nil || !info.IsDir() || !possible(c.Args, env) {
		return w.Workspace.Run(ctx, c) // which knows what to say about it
	}
	exit, output, err := w.s.terminal(ctx, dir, c.Args, env)
	if c.Stdout != nil {
		if _, werr := io.WriteString(c.Stdout, output); err == nil && werr != nil {
			return exit, werr
		}
	}
	return exit, err
}

// possible reports whether nothing is obviously wrong with a command.
func possible(args []string, env map[string]string) bool {
	for name, value := range env {
		if !variable.MatchString(name) || strings.Contains(value, "\x00") {
			return false
		}
	}
	return !slices.ContainsFunc(args, func(arg string) bool { return strings.Contains(arg, "\x00") })
}

var variable = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

// same reports whether two writers are certainly the same.
func same(a, b io.Writer) bool {
	if a == nil || b == nil {
		return a == b
	}
	return reflect.TypeOf(a) == reflect.TypeOf(b) && reflect.TypeOf(a).Comparable() && a == b
}

type terminalRequest struct {
	Session  string      `json:"sessionId"`
	Terminal string      `json:"terminalId,omitzero"`
	Command  string      `json:"command,omitzero"`
	Args     []string    `json:"args,omitempty"`
	Env      []nameValue `json:"env,omitempty"`
	Dir      string      `json:"cwd,omitzero"`
	Limit    *int        `json:"outputByteLimit,omitzero"`
}

type exitStatus struct {
	Code   *int    `json:"exitCode"`
	Signal *string `json:"signal"`
}

type terminalOutput struct {
	Output    string      `json:"output"`
	Truncated bool        `json:"truncated"`
	Exit      *exitStatus `json:"exitStatus,omitzero"`
}

// terminal runs a command in a terminal of the editor.
func (s *Session) terminal(ctx context.Context, dir string, args []string, env map[string]string) (int, string, error) {
	in := &terminalRequest{Session: s.ID, Command: args[0], Args: args[1:], Dir: dir, Limit: new(maxOutput)}
	for _, name := range slices.Sorted(maps.Keys(env)) {
		in.Env = append(in.Env, nameValue{name, env[name]})
	}
	var created struct {
		ID string `json:"terminalId"`
	}
	// The terminal has to be released even if ctx ends while it is created.
	late, cancel := context.WithCancel(context.WithoutCancel(ctx))
	defer cancel()
	defer context.AfterFunc(ctx, func() { time.AfterFunc(giveUp, cancel) })()
	if err := s.server.conn.Call(late, "terminal/create", in, &created); err != nil {
		return -1, "", cmp.Or(context.Cause(ctx), fmt.Errorf("the editor could not run the command: %w", err))
	}
	call := func(ctx context.Context, method string, out any) error {
		return s.server.conn.Call(ctx, method, &terminalRequest{Session: s.ID, Terminal: created.ID}, out)
	}
	finally := func(method string, out any) error {
		ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), giveUp)
		defer cancel()
		return call(ctx, method, out)
	}
	defer finally("terminal/release", nil)
	emit(ctx, Content{Terminal: created.ID})

	var status exitStatus
	err := call(ctx, "terminal/wait_for_exit", &status)
	if err != nil {
		finally("terminal/kill", nil)
	}
	var out terminalOutput
	if failed := finally("terminal/output", &out); err == nil {
		err = failed
	}
	if out.Truncated {
		out.Output = "[the beginning is missing]\n" + out.Output
	}
	if err != nil {
		return -1, out.Output, fmt.Errorf("the command was stopped: %w", cmp.Or(context.Cause(ctx), err))
	}
	switch {
	case status.Code != nil:
		return *status.Code, out.Output, nil
	case status.Signal != nil:
		return 128 + signals[strings.TrimPrefix(strings.ToUpper(*status.Signal), "SIG")], out.Output, nil
	}
	return -1, out.Output, errors.New("the editor does not say how the command has ended")
}

var signals = map[string]int{"HUP": 1, "INT": 2, "QUIT": 3, "ILL": 4, "ABRT": 6, "FPE": 8, "KILL": 9, "SEGV": 11, "PIPE": 13, "ALRM": 14, "TERM": 15}
