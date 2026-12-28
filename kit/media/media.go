// Package media lets an agent work with images, recordings and other files that
// are part of the conversation: make and change images, write down what is said
// in a recording, and carry files between the user, its tools and a workspace.
//
//	a, err := agent.New[string](model,
//		media.Tools(media.Config{Images: painter, Speech: listener, Workspace: ws}),
//		convert.Files(convert.Options{Converters: map[string]convert.Converter{
//			"image/": media.Describer(seeing, ""),
//			"audio/": media.Transcriber(listener, transcribe.Request{}),
//		}}),
//	)
//
// Files are known by name. The model is told the names of all files in the
// conversation and passes them to the tools, so that the contents need not go
// through its answers. Tools of the application can do the same with [Find].
//
// [Describer] and [Transcriber] are for models that cannot see or hear. They
// plug into the package convert, which puts the texts in place of the files.
//
// To keep files out of the stored conversation, use the package chat: its Store
// keeps large files apart by itself.
package media

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/transcribe"
	"github.com/ventrion/dachs/workspace"
)

const (
	source   = "files"
	maxShown = 50
	maxFile  = 50 << 20

	imageTool  = "generate_image"
	speechTool = "transcribe_audio"
	saveTool   = "save_file"
	sendTool   = "send_file"
)

// Config says which tools an agent gets. A tool needs what it works with; those
// for which it is missing do not exist.
type Config struct {
	// Images makes and changes images, for the tool generate_image. If the model
	// of the run is from the same provider and that offers a tool of its own for
	// images, the model gets that instead.
	Images imagegen.Model
	// Image has the settings for images. The prompt and the input come from the
	// model, and so does the aspect ratio if it asks for one.
	Image imagegen.Request
	// Local makes images always from here, never with a tool of the provider.
	Local bool

	// Speech writes down recordings, for the tool transcribe_audio.
	Speech transcribe.Model
	// Recording has the settings for recordings.
	Recording transcribe.Request

	// Workspace is where the tool save_file puts files of the conversation, so
	// that commands can work with them, and from where send_file takes those that
	// the user is to get.
	Workspace workspace.Workspace
}

// Sent is an event for a file from the workspace that the model gives to the
// user. The file is also part of the tool's result in the conversation.
type Sent struct {
	File *llm.File
	// Path is its name in the workspace.
	Path string
}

func (*Sent) EventKind() string { return "file_sent" }

// Tools gives an agent tools for images, recordings and files. See [Config].
func Tools(c Config) agent.Option {
	t := &tools{Config: c}
	var all []tool.Set
	opts := []agent.Option{agent.Use(agent.Hooks{Inform: inform, Compose: conceal, Request: skipImages})}
	if c.Images != nil {
		all = append(all, tool.New(imageTool, "Makes an image from a description, or changes images of this conversation. The user sees the result.", t.image,
			tool.OfKind(tool.Fetches), tool.PreparedBy(func(ctx context.Context, _ *tool.Tool) (bool, error) { return !t.remote(ctx), nil })))
		opts = append(opts, agent.NativeFunc(func(ctx context.Context) ([]llm.NativeTool, error) {
			if !t.remote(ctx) {
				return nil, nil
			}
			i := c.Image
			return []llm.NativeTool{&native.ImageGeneration{
				Model: c.Images.Info().Name, Size: i.Size, AspectRatio: i.AspectRatio, Quality: i.Quality, Background: i.Background, Format: i.Format, Compression: i.Compression,
			}}, nil
		}))
	}
	if c.Speech != nil {
		all = append(all, tool.New(speechTool, "Writes down what is said in a recording that is part of this conversation.", t.speech, tool.OfKind(tool.Fetches)))
	}
	if c.Workspace != nil {
		all = append(all,
			tool.New(saveTool, "Writes a file of this conversation to the workspace, so that you can work with it there. It never replaces a file.", t.save, tool.OfKind(tool.Edits), tool.Exclusive()),
			tool.New(sendTool, "Gives a file from the workspace to the user. Use it for results that the user wants to have as a file. You do not see its contents.", t.send, tool.OfKind(tool.Reads)))
	}
	return func(s *agent.Setup) error {
		if len(all) == 0 {
			return errors.New("media: Tools needs a model for images or speech, or a workspace")
		}
		return s.Apply(append(opts, agent.Tools(all...))...)
	}
}

type tools struct{ Config }

// remote reports whether the provider makes the images itself.
func (t *tools) remote(ctx context.Context) bool {
	m := agent.RunFrom(ctx).Model()
	return !t.Local && m != nil && m.Info().Provider == t.Images.Info().Provider && m.Info().Profile.Supports(native.KindImageGeneration)
}

// entry is a file of the conversation.
type entry struct {
	name   string // unique
	origin string
	file   *llm.File
}

// list returns the files of a conversation, oldest first. A file that occurs
// several times is listed once, and different ones with the same name get
// numbers.
func list(h llm.History) []entry {
	var all []entry
	same := map[string][]*llm.File{} // by the name they came with
	taken := map[string]bool{}
	add := func(f *llm.File, origin string) {
		if f == nil {
			return
		}
		label := strings.Join(strings.Fields(f.Label()), " ")
		if len(label) > 200 {
			label = strings.ToValidUTF8(label[:200], "")
		}
		if slices.ContainsFunc(same[label], f.Equal) {
			return
		}
		same[label] = append(same[label], f)
		name := label
		for n := len(same[label]); n > 1 && name == label || taken[name]; n++ {
			name = fmt.Sprintf("%s (%d)", label, max(n, 2))
		}
		taken[name] = true
		all = append(all, entry{name, origin, f})
	}
	for _, m := range h {
		switch m := m.(type) {
		case *llm.Request:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.UserPart:
					for _, c := range p.Content {
						if f, ok := c.(*llm.File); ok {
							add(f, "from "+cmp.Or(p.Author, "the user"))
						}
					}
				case *llm.ToolResultPart:
					for _, f := range p.Files {
						add(f, "from the tool "+p.Tool)
					}
				}
			}
		case *llm.Response:
			for f := range llm.FilesIn(m) {
				add(f, "made by you")
			}
		}
	}
	return all
}

// Find returns the file of the conversation that the model means by a name, for
// tools that work with files. The error for an unknown name tells the model
// which names there are. Files that were given as a URL are downloaded, so the
// result always has Data.
func Find(ctx context.Context, name string) (*llm.File, error) {
	run := agent.RunFrom(ctx)
	if run == nil {
		return nil, errors.New("media: Find needs the context of a run")
	}
	all := list(run.Messages())
	i := slices.IndexFunc(all, func(e entry) bool { return e.name == name })
	if i < 0 {
		if len(all) == 0 {
			return nil, llm.Failf("There are no files in this conversation.")
		}
		return nil, llm.Retryf("There is no file %q in this conversation. These are there:\n%s", name, describe(all))
	}
	return load(ctx, all[i].file)
}

// load returns f with its contents.
func load(ctx context.Context, f *llm.File) (*llm.File, error) {
	if len(f.Data) > 0 {
		return f, nil
	}
	if f.URL == "" {
		return nil, llm.Failf("The file %q is kept by the provider of the model. Tools cannot read it.", f.Label())
	}
	got, err := (&safehttp.Fetcher{MaxBytes: maxFile}).Get(ctx, f.URL)
	if err != nil {
		if ctx.Err() != nil {
			return nil, context.Cause(ctx)
		}
		return nil, llm.Failf("The file %q cannot be downloaded: %v", f.Label(), err)
	}
	f = new(*f)
	f.Data, f.MediaType = got.Data, cmp.Or(f.MediaType, got.MediaType)
	return f, nil
}

// describe lists files for the model.
func describe(all []entry) string {
	var b strings.Builder
	if n := len(all) - maxShown; n > 0 {
		fmt.Fprintf(&b, "(%d older files)\n", n)
		all = all[n:]
	}
	for _, e := range all {
		fmt.Fprintf(&b, "- %q (%s", e.name, cmp.Or(e.file.MediaType, "unknown type"))
		if n := len(e.file.Data); n > 0 {
			fmt.Fprintf(&b, ", %s", size(n))
		}
		fmt.Fprintf(&b, "), %s\n", e.origin)
	}
	return strings.TrimSpace(b.String())
}

func size(n int) string {
	switch {
	case n < 1000:
		return fmt.Sprintf("%d bytes", n)
	case n < 1_000_000:
		return fmt.Sprintf("%d kB", n/1000)
	}
	return fmt.Sprintf("%.1f MB", float64(n)/1_000_000)
}

// inform tells the model the names of the files, whenever there is a new one.
func inform(ctx context.Context, known llm.History) ([]llm.RequestPart, error) {
	run := agent.RunFrom(ctx)
	all := list(run.Messages())
	if len(all) == 0 {
		return nil, nil
	}
	text := "Files in this conversation, by the names that tools know them by:\n" + describe(all)
	last := ""
	for _, m := range known {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				if c, ok := p.(*llm.ContextPart); ok && c.Source == source {
					last = c.Text
				}
			}
		}
	}
	if text == last {
		return nil, nil
	}
	// Names come from users and tools, so they are nothing to obey.
	return []llm.RequestPart{&llm.ContextPart{Source: source, Text: text, Authority: llm.NoAuthority, Time: run.Runtime().Now()}}, nil
}

// conceal keeps the files that the user got in the conversation, but the model
// does not read them.
func conceal(_ context.Context, r *llm.Request) error {
	for i, p := range r.Parts {
		if res, ok := p.(*llm.ToolResultPart); ok && res.Tool == sendTool && len(res.Files) > 0 && res.Stub == "" {
			res = new(*res)
			res.Stub = res.Text
			r.Parts[i] = res
		}
	}
	return nil
}

// skipImages lets models that see no images make some all the same: they only
// read that it was done.
func skipImages(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
	types := agent.RunFrom(ctx).Model().Info().Profile.InputTypes
	if types == nil {
		return next(ctx, p)
	}
	p.Messages = slices.Clone(p.Messages)
	for i, m := range p.Messages {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for j, part := range r.Parts {
			res, ok := part.(*llm.ToolResultPart)
			if !ok || res.Tool != imageTool || !slices.ContainsFunc(res.Files, func(f *llm.File) bool { return !accepts(types, f.MediaType) }) {
				continue
			}
			if p.Messages[i] == m { // both belong to the conversation
				r = new(*r)
				r.Parts = slices.Clone(r.Parts)
				p.Messages[i] = r
			}
			res = new(*res)
			res.Files = nil
			r.Parts[j] = res
		}
	}
	return next(ctx, p)
}

func accepts(types []string, mediaType string) bool {
	return slices.ContainsFunc(types, func(prefix string) bool { return strings.HasPrefix(mediaType, prefix) })
}
