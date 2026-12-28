package media

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"net/url"
	"path"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/transcribe"
	"github.com/ventrion/dachs/workspace"
)

type imageArgs struct {
	Prompt      string   `json:"prompt" description:"What the image shows: subject, style, composition and light, and any text in it word for word. Whoever makes the image knows only this and the images you name"`
	Images      []string `json:"images,omitempty" description:"Names of images in this conversation that are to be changed or used as a reference"`
	AspectRatio string   `json:"aspect_ratio,omitempty" description:"Such as 16:9, if it matters"`
}

func (t *tools) image(ctx context.Context, in imageArgs) (tool.Result, error) {
	var none tool.Result
	r := t.Image
	r.Prompt = in.Prompt
	if strings.TrimSpace(in.Prompt) == "" {
		return none, llm.Retryf("The prompt is empty.")
	}
	if in.AspectRatio != "" {
		r.AspectRatio, r.Size = in.AspectRatio, ""
	}
	for _, name := range in.Images {
		f, err := Find(ctx, name)
		if err != nil {
			return none, err
		}
		if !f.IsImage() {
			return none, llm.Retryf("%q is not an image.", name)
		}
		r.Input = append(r.Input[:len(r.Input):len(r.Input)], f)
	}
	run := agent.RunFrom(ctx)
	if err := run.Allow(llm.Usage{Requests: 1}); err != nil {
		return none, err
	}
	res, err := t.Images.Images(ctx, &r)
	switch {
	case errors.Is(err, llm.ErrContentFiltered):
		return none, llm.Retryf("The image was refused because of its content: %v. Describe something else, or tell the user that it cannot be made.", err)
	case errors.Is(err, llm.ErrUnsupported):
		return none, llm.Failf("%v", err)
	case err != nil:
		return none, err
	}
	if err := run.Spend(res.Usage); err != nil {
		return none, err
	}
	var out tool.Result
	var text strings.Builder
	for _, image := range res.Images {
		if image.File == nil {
			continue
		}
		f := new(*image.File)
		if got, err := load(ctx, f); err == nil { // addresses of new images do not last
			f = new(*got)
		}
		label := f.Label()
		f.Name = "image-" + label
		if ext := f.Extension(); ext != "" {
			f.Name += "." + ext
		}
		out.Files = append(out.Files, f)
		fmt.Fprintf(&text, "Made %s.", f.Name)
		if image.RevisedPrompt != "" && image.RevisedPrompt != in.Prompt {
			fmt.Fprintf(&text, " The prompt was changed to: %s", image.RevisedPrompt)
		}
		text.WriteString("\n")
	}
	if len(out.Files) == 0 {
		return none, llm.Failf("No image was made.")
	}
	out.Value = strings.TrimSpace(text.String())
	return out, nil
}

type speechArgs struct {
	File     string `json:"file" description:"Name of the recording"`
	Language string `json:"language,omitempty" description:"The language spoken, as a code such as en, if you know it"`
}

func (t *tools) speech(ctx context.Context, in speechArgs) (string, error) {
	f, err := Find(ctx, in.File)
	if err != nil {
		return "", err
	}
	if !f.IsAudio() && !f.IsVideo() {
		return "", llm.Retryf("%q is not a recording.", in.File)
	}
	r := t.Recording
	if in.Language != "" {
		r.Language = in.Language
	}
	text, err := transcript(ctx, t.Speech, r, f)
	if errors.Is(err, llm.ErrUnsupported) {
		return "", llm.Failf("%v", err)
	}
	if err == nil && text == "" {
		return "Nothing is said in the recording.", nil
	}
	return text, err
}

// transcript writes down a recording. Longer pauses, other speakers and every
// half minute begin a new line if the model says when something was said.
func transcript(ctx context.Context, m transcribe.Model, r transcribe.Request, f *llm.File) (string, error) {
	run := agent.RunFrom(ctx)
	if run != nil {
		if err := run.Allow(llm.Usage{Requests: 1}); err != nil {
			return "", err
		}
	}
	r.Audio = f
	res, err := m.Transcribe(ctx, &r)
	if err != nil {
		return "", err
	}
	if run != nil {
		if err := run.Spend(res.Usage); err != nil {
			return "", err
		}
	}
	if len(res.Segments) == 0 {
		return strings.TrimSpace(res.Text), nil
	}
	var b strings.Builder
	var line transcribe.Segment // the first of the current line
	var end time.Duration
	for i, s := range res.Segments {
		if i == 0 || s.Speaker != line.Speaker || s.Start-line.Start >= 30*time.Second || s.Start-end >= 2*time.Second {
			at := s.Start.Truncate(time.Second)
			fmt.Fprintf(&b, "\n[%d:%02d:%02d]", int(at.Hours()), int(at.Minutes())%60, int(at.Seconds())%60)
			if s.Speaker != "" {
				fmt.Fprintf(&b, " %s:", s.Speaker)
			}
			line = s
		}
		b.WriteString(" " + strings.TrimSpace(s.Text))
		end = s.End
	}
	return strings.TrimSpace(b.String()), nil
}

type saveArgs struct {
	File string `json:"file" description:"Name of the file in this conversation"`
	Path string `json:"path,omitempty" description:"Where to put it in the workspace. By default it keeps its name and goes to the working directory"`
}

func (t *tools) save(ctx context.Context, in saveArgs) (string, error) {
	f, err := Find(ctx, in.File)
	if err != nil {
		return "", err
	}
	name := in.Path
	if name == "" {
		// Users and tools choose names, so only the last element counts.
		name = path.Base(path.Clean("/" + strings.ReplaceAll(f.Label(), `\`, "/")))
		if ext := f.Extension(); path.Ext(name) == "" && ext != "" {
			name += "." + ext
		}
	}
	if name = path.Clean(name); name == "." || name == "/" || strings.HasSuffix(in.Path, "/") {
		return "", llm.Retryf("%q is not the name of a file.", in.Path)
	}
	if _, err := t.Workspace.Stat(ctx, name); err == nil {
		return "", llm.Retryf("%s already exists. Choose another path.", name)
	} else if !errors.Is(err, fs.ErrNotExist) {
		return "", answer(ctx, name, err)
	}
	if err := t.Workspace.WriteFile(ctx, name, f.Data, 0o644); err != nil {
		return "", answer(ctx, name, err)
	}
	return fmt.Sprintf("Wrote %s (%s).", name, size(len(f.Data))), nil
}

type sendArgs struct {
	Path string `json:"path" description:"The file in the workspace"`
}

func (t *tools) send(ctx context.Context, in sendArgs) (tool.Result, error) {
	data, err := workspace.ReadFile(ctx, t.Workspace, in.Path, maxFile)
	if err != nil {
		return tool.Result{}, answer(ctx, in.Path, err)
	}
	if len(data) == 0 {
		return tool.Result{}, llm.Retryf("%s is empty.", in.Path)
	}
	name := path.Base(in.Path)
	f := llm.Data(data, llm.FileURL("/"+url.PathEscape(name)).MediaType)
	f.Name = name
	agent.RunFrom(ctx).Emit(&Sent{File: f, Path: in.Path})
	return tool.Result{Value: fmt.Sprintf("The user got %s (%s, %s).", name, f.MediaType, size(len(data))), Files: []*llm.File{f}}, nil
}

// answer turns an error of the workspace into something that the model can work
// with. Only when the workspace itself is lost does the run end.
func answer(ctx context.Context, name string, err error) error {
	switch {
	case ctx.Err() != nil || errors.Is(err, workspace.ErrUnavailable):
		return err
	case errors.Is(err, workspace.ErrOutside):
		return llm.Failf("%s is outside of the workspace.", name)
	case errors.Is(err, fs.ErrNotExist):
		return llm.Failf("%s does not exist.", name)
	}
	if pe, ok := errors.AsType[*fs.PathError](err); ok {
		err = pe.Err
	}
	return llm.Failf("%s: %v.", name, err)
}
