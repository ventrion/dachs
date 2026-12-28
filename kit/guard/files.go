package guard

import (
	"bytes"
	"context"
	"errors"
	"io/fs"
	"slices"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// Scan looks at a file and returns it, or another one to replace it. Its errors
// are those of a [Check]. It must not change the file it is given.
type Scan func(ctx context.Context, f *llm.File) (*llm.File, error)

// Files scans the files that tools return, before the model or anybody else
// gets them. If one is refused, the model learns why. A file that is only an
// address has no Data; the scan has to fetch it if it wants to know more.
func Files(scan Scan) agent.Option {
	return func(s *agent.Setup) error {
		if scan == nil {
			return errors.New("guard.Files needs a function")
		}
		s.Last(func(s *agent.Setup) error {
			return s.Apply(agent.Use(agent.Hooks{Tool: func(ctx context.Context, c *agent.ToolCall, next agent.ToolFunc) (any, error) {
				v, err := next(ctx, c)
				if err != nil {
					return v, err
				}
				res, text, err := tool.Render(v)
				if err != nil || len(res.Files) == 0 {
					return v, nil // The agent reports the error.
				}
				files, err := eachFile(res.Files, func(f *llm.File) (*llm.File, error) {
					out, err := scan(ctx, f)
					if refusal, ok := errors.AsType[*Refusal](err); ok {
						agent.RunFrom(ctx).Emit(&Acted{Place: AtFile, Action: Refusing, Reason: refusal.Reason, Tool: c.Tool.Name, CallID: c.ID})
					}
					return out, withheld(ctx, err)
				})
				if err != nil {
					return nil, err
				}
				if slices.Equal(files, res.Files) {
					return v, nil
				}
				return &tool.Result{Value: text, Files: files, Meta: res.Meta, Failed: res.Failed}, nil
			}}))
		})
		return nil
	}
}

func eachFile(files []*llm.File, fn func(*llm.File) (*llm.File, error)) ([]*llm.File, error) {
	out := slices.Clone(files)
	for i, f := range files {
		var err error
		if out[i], err = fn(f); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Contents applies checks to the contents of text files, in UTF-8 whatever they
// claim to be. It lets other files pass.
func Contents(checks ...Check) Scan {
	check := All(checks...)
	return func(ctx context.Context, f *llm.File) (*llm.File, error) {
		return changed(f, func(text string) (string, error) { return check(scope(ctx, AtFile, text), text) })
	}
}

// contents applies a check to a text file at a place.
func contents(ctx context.Context, check Check, place Place, f *llm.File) (*llm.File, error) {
	return changed(f, func(text string) (string, error) { return check.at(ctx, place, text) })
}

func changed(f *llm.File, check func(string) (string, error)) (*llm.File, error) {
	if f == nil || len(f.Data) == 0 || bytes.IndexByte(f.Data, 0) >= 0 || !utf8.Valid(f.Data) {
		return f, nil
	}
	before := string(f.Data)
	after, err := check(before)
	if err != nil {
		return nil, err
	}
	if after != before {
		f = new(*f)
		f.Data = []byte(after)
	}
	return f, nil
}

// Workspace returns a workspace that scans files before they are written, so
// that nothing gets into them on which somebody relies later: secrets, or
// instructions for the next agent that reads them.
//
//	ws = guard.Workspace(ws, guard.Contents(guard.Forbid(guard.Secrets, guard.Injections, guard.Invisible)))
//
// The scan gets the whole file as it will be. The model is told if it is
// refused. What commands write is not scanned.
func Workspace(ws workspace.Workspace, scan Scan) workspace.Workspace {
	w := &scanned{ws, scan}
	if b, ok := ws.(workspace.Batch); ok {
		return struct {
			*scanned
			workspace.Batch
		}{w, b}
	}
	return w
}

type scanned struct {
	workspace.Workspace
	scan Scan
}

func (w *scanned) WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode) error {
	f, err := w.scan(ctx, &llm.File{Name: name, MediaType: llm.MediaTypeByName(name), Data: data})
	if refusal, ok := errors.AsType[*Refusal](err); ok {
		return llm.Denyf("%s was not written, because its contents were refused: %s", name, refusal.Reason)
	}
	if err != nil {
		return err
	}
	return w.Workspace.WriteFile(ctx, name, f.Data, perm)
}
