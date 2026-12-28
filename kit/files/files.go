// Package files gives agents tools for the files of a workspace: to read,
// write and edit them, and to find something in them.
//
//	ws := &workspace.Local{Dir: "/home/me/project"}
//	a := agent.New[string](model, files.New(ws, files.Options{}))
//
// To have a person agree to every change:
//
//	files.New(ws, files.Options{Approve: files.Changes})
//
// The model cannot overwrite a file it has not read, or one that has changed
// since. It is told when files that it knows are changed by somebody else.
package files

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io/fs"
	"path"
	"strings"
	"sync"
	"unicode"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/gitignore"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// Options changes what the tools can do. The zero value lets the model use all
// files of the workspace but the protected ones.
type Options struct {
	// ReadOnly leaves out the tools that change files.
	ReadOnly bool
	// Protected are patterns of files that the tools do not change, written as in
	// a .gitignore file but without regard to case. A pattern that matches a
	// directory covers everything in it. The default is [DefaultProtected]; an
	// empty list that is not nil protects nothing.
	//
	// This keeps a model from mistakes. It does not bind other tools, such as a
	// shell; what must not be changed at all has to be protected by the workspace.
	Protected []string
	// Hidden are patterns of files that the tools neither read nor show, for
	// example ".env".
	Hidden []string
	// Approve reports whether a person has to agree to a call, like the condition
	// of [tool.Approve]. It is only asked about changes that are possible, and the
	// question has a diff in the Meta "diff" and the file in "path".
	Approve func(ctx context.Context, t tool.Tool, args jsontext.Value) bool
	// NoReminders keeps quiet about files that were changed by somebody else.
	// They still have to be read again before they can be overwritten.
	NoReminders bool
	// MaxLines and MaxBytes limit the result of a call. The defaults are 2000
	// lines of a file and 50,000 bytes. The model learns how to get the rest.
	MaxLines, MaxBytes int
}

// DefaultProtected are the files that are protected unless [Options] say
// something else: the data of git, and files that usually contain secrets.
var DefaultProtected = []string{
	".git", ".env", ".env.*", "!.env.example", "!.env.sample", "!.env.template", "*.pem", "*.key", "secrets*",
}

// Changes is a condition for [Options.Approve]: a person has to agree to
// everything that changes files.
func Changes(_ context.Context, t tool.Tool, _ jsontext.Value) bool { return t.Kind == tool.Edits }

const (
	defaultLines = 2000
	defaultBytes = 50_000
	maxLine      = 2000     // characters of a line that are shown
	maxText      = 10 << 20 // bytes of a file that is read as text
	maxMedia     = 5 << 20  // bytes of a file that the model gets as it is
)

// New gives an agent the tools read_file, list_files, find_files and grep, and
// for changes write_file, edit_file, move_file and delete_file.
func New(ws workspace.Workspace, o Options) agent.Option {
	return func(s *agent.Setup) error {
		protected := o.Protected
		if protected == nil {
			protected = DefaultProtected
		}
		f := &files{
			Options: o, ws: ws, protected: gitignore.Fold(protected...), hidden: gitignore.Fold(o.Hidden...),
			seen: seen{files: map[string]*seenFile{}, calls: map[string]int{}},
		}
		f.MaxLines, f.MaxBytes = cmp.Or(o.MaxLines, defaultLines), cmp.Or(o.MaxBytes, defaultBytes)
		tools := f.reading()
		if !o.ReadOnly {
			tools = append(tools, f.changing()...)
		}
		opts := []agent.Option{agent.Tools(f.approved(tools))}
		if !o.NoReminders {
			opts = append(opts, agent.State("files", func(ctx context.Context) (string, error) {
				return durable.Step(ctx, "changed files", f.changedByOthers)
			}))
		}
		return s.Apply(opts...)
	}
}

// files is the state of a run.
type files struct {
	Options
	ws                workspace.Workspace
	protected, hidden gitignore.Rules
	seen              seen
	changes           sync.Mutex // held while a file is changed
}

type approveKey struct{}

// approved makes the tools ask for consent. Those that change something do it
// themselves, once they know that the change is possible.
func (f *files) approved(tools tool.List) tool.Set {
	if f.Approve == nil {
		return tools
	}
	return tool.Map(tools, func(_ context.Context, t *tool.Tool) (bool, error) {
		def, next := *t, t.Handler
		t.Handler = func(ctx context.Context, args jsontext.Value) (any, error) {
			if !tool.CallFrom(ctx).Approved && f.Approve(ctx, def, args) {
				if def.Kind != tool.Edits {
					return nil, tool.AskApproval(nil)
				}
				ctx = context.WithValue(ctx, approveKey{}, true)
			}
			return next(ctx, args)
		}
		return true, nil
	})
}

// ask returns an error that asks a person for consent, if that is necessary.
func ask(ctx context.Context, file, diff string) error {
	if ctx.Value(approveKey{}) == nil {
		return nil
	}
	return tool.AskApproval(map[string]any{"path": file, "diff": diff})
}

// find returns the canonical name of a file, unless the model may not know it.
func (f *files) find(ctx context.Context, name string) (string, error) {
	real, err := f.ws.Resolve(ctx, name)
	if err != nil {
		return "", f.answer(ctx, name, err)
	}
	if f.hidden.MatchTree(rel(real)) || f.hidden.MatchTree(rel(path.Clean(name))) {
		return "", llm.Failf("%s is not available to you.", show(name))
	}
	return real, nil
}

// findToChange is like find for a file that is going to be changed. A symbolic
// link does not help to get around the protection, and neither does the name of
// a file in a protected directory that does not exist yet.
func (f *files) findToChange(ctx context.Context, name string) (string, error) {
	real, err := f.find(ctx, name)
	if err != nil {
		return "", err
	}
	if f.protected.MatchTree(rel(real)) || f.protected.MatchTree(rel(path.Clean(name))) {
		return "", llm.Failf("%s is protected and cannot be changed. If the change is necessary, ask the user to make it.", show(name))
	}
	return real, nil
}

// rel makes an absolute name fit for the patterns.
func rel(name string) string { return strings.TrimPrefix(name, "/") }

// answer turns an error of the workspace into something the model can work with.
// Only when the workspace itself is lost does the run end.
func (f *files) answer(ctx context.Context, name string, err error) error {
	if err == nil {
		return nil
	}
	if ctx.Err() != nil || errors.Is(err, workspace.ErrUnavailable) {
		return err
	}
	reason := err
	if pe, ok := errors.AsType[*fs.PathError](err); ok {
		reason = pe.Err
	}
	switch {
	case errors.Is(err, workspace.ErrOutside):
		return llm.Failf("%s is outside of the workspace.", show(name))
	case errors.Is(err, fs.ErrNotExist):
		return llm.Failf("%s does not exist.", show(name))
	}
	return llm.Failf("%s: %v.", show(name), reason)
}

// show prints a name. One that could be mistaken for something else is quoted.
func show(name string) string {
	if name == "" || strings.TrimSpace(name) != name || strings.ContainsFunc(name, func(r rune) bool { return !unicode.IsPrint(r) }) {
		return fmt.Sprintf("%q", name)
	}
	return name
}

// Changed is the event for a file that a tool has changed.
type Changed struct {
	// CallID is the ID of the tool call that made the change.
	CallID string `json:"call_id,omitzero"`
	// Action is "created", "changed", "deleted" or "moved".
	Action string `json:"action"`
	Path   string `json:"path"`
	// From is where a moved file was.
	From string `json:"from,omitzero"`
	// Diff shows the change in the unified format. It is empty for files that
	// are no text.
	Diff string `json:"diff,omitzero"`
}

// EventKind implements [agent.Event].
func (*Changed) EventKind() string { return "file_changed" }

func emit(ctx context.Context, c *Changed) {
	if run := agent.RunFrom(ctx); run != nil {
		c.CallID = tool.CallFrom(ctx).ID
		run.Emit(c)
	}
}
