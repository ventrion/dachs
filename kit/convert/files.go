package convert

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

// Converter turns a file into another one, for example a PDF into text or a TIFF
// into a PNG. The result can be of any type that the model reads or that this
// package can convert. If it is nil, the file is treated as if there were no
// converter.
type Converter func(ctx context.Context, f *llm.File) (*llm.File, error)

// Options configures [Files]. The zero value works.
type Options struct {
	// Converters are for what this package cannot convert, or not well enough,
	// by media type, such as "application/pdf", or by its first half, such as
	// "audio/". See [Program] for using external programs.
	Converters map[string]Converter
	// Only leaves all files as they are for which Converters has nothing, so that
	// another use of Files that comes later can take care of them.
	Only bool
	// Store keeps the results of Converters. Without it they are made again in
	// every run in which the conversation contains the file. Results are found
	// by the contents of the file, so use another store when a converter changes,
	// and one for each use of Files.
	Store store.Store
	// TextLimit is how many characters of a document the model gets. The default
	// is 200,000.
	TextLimit int
	// ImageSide is how many pixels an image can be wide or high. The default is
	// 2000, which all known models accept. Larger ones are made smaller.
	ImageSide int
	// ImageBytes is how large the file of an image can be. The default is
	// 3,750,000.
	ImageBytes int
}

// Converted is an event that reports that the model gets something else in place
// of a file. It comes once per run for each file.
type Converted struct {
	File *llm.File
	// Result is nil if the conversion has failed. The model is then told that it
	// cannot read the file.
	Result *llm.File
	Err    error
}

func (*Converted) EventKind() string { return "file_converted" }

// Files converts files that the model of the run cannot read, as its
// [llm.Profile] says, wherever they are in the conversation: in messages of the
// user, in results of tools, and in what was said before the run. Documents
// become Markdown and images PNG or JPEG. Images that are larger than models
// allow are made smaller.
//
// The conversation keeps the original files, so another model that can read them
// still gets them. Files that are given as a URL or that were uploaded to a
// provider are left as they are.
func Files(o Options) agent.Option {
	o.TextLimit = cmp.Or(o.TextLimit, defaultText)
	o.ImageSide = cmp.Or(o.ImageSide, defaultSide)
	o.ImageBytes = cmp.Or(o.ImageBytes, defaultBytes)
	decoding := make(chan struct{}, 1) // large images need a lot of memory
	return func(s *agent.Setup) error {
		if o.TextLimit < 0 || o.ImageSide < 0 || o.ImageBytes < 0 {
			return errors.New("convert: a limit is negative")
		}
		c := &conversions{Options: o, decoding: decoding, keys: map[*llm.File]string{}, done: map[string]*conversion{}}
		return s.Apply(agent.Use(agent.Hooks{Request: c.request}))
	}
}

// conversions is what was converted in a run.
type conversions struct {
	Options
	decoding chan struct{}
	keys     map[*llm.File]string
	done     map[string]*conversion
}

type conversion struct {
	file   *llm.File
	result *llm.File // the same if nothing had to be done
	err    error
}

func (c *conversions) request(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
	run := agent.RunFrom(ctx)
	types := run.Model().Info().Profile.InputTypes

	var open []*conversion
	for _, m := range p.Messages {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for f := range llm.FilesIn(r) {
			if len(f.Data) == 0 || f.ID != "" {
				continue
			}
			if key := c.key(f, types); c.done[key] == nil {
				c.done[key] = &conversion{file: f}
				open = append(open, c.done[key])
			}
		}
	}
	var group sync.WaitGroup
	slots := make(chan struct{}, 4)
	for _, x := range open {
		group.Go(func() {
			slots <- struct{}{}
			defer func() { <-slots }()
			x.result, x.err = c.convert(ctx, x.file, types)
		})
	}
	group.Wait()
	if ctx.Err() != nil {
		for _, x := range open {
			delete(c.done, c.key(x.file, types))
		}
		return nil, context.Cause(ctx)
	}
	for _, x := range open {
		if x.result != x.file {
			run.Emit(&Converted{File: x.file, Result: x.result, Err: x.err})
		}
	}

	p.Messages = slices.Clone(p.Messages)
	for i, m := range p.Messages {
		if r, ok := m.(*llm.Request); ok {
			p.Messages[i] = c.message(r, types)
		}
	}
	return next(ctx, p)
}

// key identifies the conversion of a file for a model.
func (c *conversions) key(f *llm.File, types []string) string {
	if c.keys[f] == "" {
		c.keys[f] = digest(f)
	}
	return c.keys[f] + strings.Join(types, ",")
}

func digest(f *llm.File) string {
	h := sha256.New()
	fmt.Fprintf(h, "%q %q ", f.MediaType, f.Name)
	h.Write(f.Data)
	return fmt.Sprintf("%x", h.Sum(nil))
}

// message returns r with the converted files. r is part of the conversation, so
// it stays as it is.
func (c *conversions) message(r *llm.Request, types []string) *llm.Request {
	replace := func(f *llm.File) llm.Content {
		if f == nil {
			return f
		}
		x := c.done[c.key(f, types)]
		if x == nil || x.result == f {
			return f
		}
		if x.result == nil {
			return llm.Text(fmt.Sprintf("[There is a file here, %s, that you cannot read, and converting it has failed. If it matters for the task, say so.]", describe(f)))
		}
		if x.result.IsText() && reads(types, x.result.MediaType) != yes {
			return llm.Text(fmt.Sprintf("<file name=%q>\n%s\n</file>", x.result.Name, strings.ReplaceAll(string(x.result.Data), "</file", `<\/file`)))
		}
		return x.result
	}
	out := r
	for i, p := range r.Parts {
		var changed llm.RequestPart
		switch p := p.(type) {
		case *llm.UserPart:
			q := new(*p)
			q.Content = slices.Clone(p.Content)
			for i, content := range q.Content {
				if f, ok := content.(*llm.File); ok {
					q.Content[i] = replace(f)
				}
			}
			if !slices.Equal(q.Content, p.Content) {
				changed = q
			}
		case *llm.ToolResultPart:
			if p.Stub != "" || len(p.Files) == 0 {
				continue
			}
			q := new(*p)
			q.Files = nil
			for _, f := range p.Files {
				switch content := replace(f).(type) {
				case *llm.File:
					q.Files = append(q.Files, content)
				case llm.Text:
					q.Text = strings.TrimSpace(q.Text + "\n\n" + string(content))
				}
			}
			if !slices.Equal(q.Files, p.Files) {
				changed = q
			}
		}
		if changed == nil {
			continue
		}
		if out == r {
			out = new(*r)
			out.Parts = slices.Clone(r.Parts)
		}
		out.Parts[i] = changed
	}
	return out
}

// describe names f the way tools know it.
func describe(f *llm.File) string {
	return fmt.Sprintf("%q of type %s", f.Label(), orUnknown(f.MediaType))
}

// convert returns what a model gets in place of a file: the file itself if it
// can stay, or an error if the model certainly cannot read it.
func (c *conversions) convert(ctx context.Context, original *llm.File, types []string) (*llm.File, error) {
	f := original
	if t := baseType(f.MediaType); t == "" || t == "application/octet-stream" {
		if t := http.DetectContentType(f.Data); t != "application/octet-stream" && t != "application/zip" {
			f = new(*f)
			f.MediaType = baseType(t)
		}
	}
	can := reads(types, f.MediaType)
	if x := formatOf(f); x != nil && !x.text && can == yes {
		can = maybe // the source of a document, such as RTF, is a text, but of no use
	}
	out, err := f, error(nil)
	if can != yes {
		out, err = c.custom(ctx, f)
	}
	if c.Only && out == f {
		return original, nil
	}
	switch {
	case err != nil:
	case out.IsImage() && baseType(out.MediaType) != "image/svg+xml":
		out, err = c.image(ctx, out, types)
	case can != yes && (out.IsText() || reads(types, out.MediaType) != yes):
		var text *llm.File
		text, err = c.text(ctx, f, out)
		if err == nil {
			out = text
		} else if errors.Is(err, llm.ErrUnsupported) && out != f && reads(types, out.MediaType) == maybe {
			err = nil // the application wants the model to get this
		}
	case out.IsText() && !utf8.Valid(out.Data):
		out = new(*out)
		out.Data = []byte(decodeText(out.Data))
	}
	switch {
	case err != nil && can == no:
		return nil, err
	case err != nil: // the provider knows better whether the model can read it
		return original, nil
	case out == f && f.MediaType == original.MediaType:
		return original, nil
	}
	return out, nil
}

// image makes an image fit for a model.
func (c *conversions) image(ctx context.Context, f *llm.File, types []string) (*llm.File, error) {
	select {
	case c.decoding <- struct{}{}:
		defer func() { <-c.decoding }()
	case <-ctx.Done():
		return nil, context.Cause(ctx)
	}
	return fit(ctx, f, c.ImageSide, c.ImageBytes, func(mediaType string) bool {
		return types == nil || reads(types, mediaType) == yes
	})
}

// text returns what is written in out, which was made from f or is f.
func (c *conversions) text(ctx context.Context, f, out *llm.File) (*llm.File, error) {
	text, err := Text(ctx, out, c.TextLimit)
	if err != nil {
		return nil, err
	}
	origin := "[Converted from a file, " + describe(f) + ".]"
	if out == f {
		origin = "[The text of a file, " + describe(f) + ", without its layout and pictures.]"
	}
	return &llm.File{MediaType: "text/markdown", Name: f.Label() + ".md", Data: []byte(origin + "\n\n" + text)}, nil
}

// custom applies the converter of the application, if there is one.
func (c *conversions) custom(ctx context.Context, f *llm.File) (*llm.File, error) {
	mediaType, best := baseType(f.MediaType), ""
	for t := range c.Converters {
		if (t == mediaType || strings.HasSuffix(t, "/") && strings.HasPrefix(mediaType, t)) && len(t) > len(best) {
			best = t
		}
	}
	convert := c.Converters[best]
	if convert == nil {
		return f, nil
	}
	key := digest(f)
	out, err := durable.Step(ctx, "convert "+key[:16], func(ctx context.Context) (*llm.File, error) {
		if c.Store != nil {
			kept, _, err := store.Load[*llm.File](ctx, c.Store, key)
			if err == nil || !errors.Is(err, store.ErrNotFound) {
				return kept, err
			}
		}
		out, err := convert(ctx, f)
		if err == nil && out != nil && len(out.Data) == 0 {
			err = errors.New("the converter has returned an empty file")
		}
		if err == nil && c.Store != nil {
			_, err = store.Save(ctx, c.Store, key, out, store.Any)
		}
		return out, err
	})
	if err != nil {
		return nil, fmt.Errorf("converting %s: %w", describe(f), err)
	}
	if out == nil {
		return f, nil
	}
	return out, nil
}

type verdict int

const (
	no verdict = iota
	maybe
	yes
)

// reads says whether a model with the given input types reads a type of file.
// Profiles are generous: "image/" does not mean every format there is.
func reads(types []string, mediaType string) verdict {
	mediaType = baseType(mediaType)
	text := (&llm.File{MediaType: mediaType}).IsText()
	if types == nil { // nobody knows, but texts can be sent to all of them
		if text {
			return yes
		}
		return maybe
	}
	out := no
	for _, t := range types {
		switch {
		case !strings.HasPrefix(mediaType, t):
		case !strings.HasSuffix(t, "/"), t == "text/", t == "audio/", t == "video/", slices.Contains(common, mediaType):
			return yes
		default:
			out = maybe
		}
	}
	if text && slices.Contains(types, "text/") {
		return yes // JSON and the like
	}
	return out
}

// common are the types that every model reads that reads such files at all.
var common = []string{"image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf", "application/json", "application/xml"}
