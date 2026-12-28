package convert_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/convert"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// reader is a model that reads files of the given types.
func reader(types []string, steps ...agenttest.Step) *agenttest.Model {
	m := agenttest.Script(steps...)
	m.ModelInfo.Profile = agenttest.Profile()
	m.ModelInfo.Profile.InputTypes = types
	return m
}

// seen returns what a model was given with a request: the contents of messages
// and the files and texts of results, in order.
func seen(p *llm.Prompt) (out []llm.Content) {
	for _, m := range p.Messages {
		if r, ok := m.(*llm.Request); ok {
			for _, part := range r.Parts {
				switch part := part.(type) {
				case *llm.UserPart:
					out = append(out, part.Content...)
				case *llm.ToolResultPart:
					out = append(out, llm.Text(part.Text))
					for _, f := range part.Files {
						out = append(out, f)
					}
				}
			}
		}
	}
	return out
}

func text(c llm.Content) string {
	switch c := c.(type) {
	case llm.Text:
		return string(c)
	case *llm.File:
		return string(c.Data)
	}
	return ""
}

func events(got *[]*convert.Converted) agent.Option {
	return agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if c, ok := ev.(*convert.Converted); ok {
			*got = append(*got, c)
		}
	})
}

func picture(w, h int, c color.Color) *image.NRGBA {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	draw.Draw(img, img.Rect, image.NewUniform(c), image.Point{}, draw.Src)
	return img
}

func pngOf(t *testing.T, img image.Image) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, img); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func jpegOf(t *testing.T, img image.Image) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := jpeg.Encode(&b, img, &jpeg.Options{Quality: 95}); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestFiles(t *testing.T) {
	letter := &llm.File{MediaType: "application/vnd.openxmlformats-officedocument.wordprocessingml.document", Name: "letter.docx", Data: word(t, p("Dear Ann"))}
	photo := llm.Data(pngOf(t, picture(4, 4, color.White)), "image/png")
	old := &llm.File{MediaType: "application/msword", Name: "old.doc", Data: []byte("\xd0\xcf\x11\xe0")}
	note := llm.Data([]byte("caf\xe9"), "text/plain")
	link := llm.FileURL("https://example.com/a.docx")
	upload := llm.Upload("test", "file-1")
	page := llm.Data([]byte("<p>page</p>"), "text/html")
	give := agent.Tools(tool.New("give", "Gives files.", func(context.Context, struct{}) (tool.Result, error) {
		return tool.Result{Value: "here", Files: []*llm.File{letter, photo}}, nil
	}))
	const converted = "[The text of a file, \"letter.docx\" of type application/vnd.openxmlformats-officedocument.wordprocessingml.document, without its layout and pictures.]\n\nDear Ann"
	const failed = "[There is a file here, \"old.doc\" of type application/msword, that you cannot read, and converting it has failed. If it matters for the task, say so.]"

	t.Run("texts and images", func(t *testing.T) {
		var got []*convert.Converted
		m := reader([]string{"image/png", "text/"}, agenttest.Call("give", "{}"), agenttest.Text("ok"), agenttest.Text("again"))
		a := agent.Must(agent.New[string](m, convert.Files(convert.Options{}), give, events(&got)))
		r, err := a.Run(t.Context(), "Read.", agent.Attach(letter, photo, old, note, link, upload, page))
		if err != nil {
			t.Fatal(err)
		}
		c := seen(m.Prompts()[1])
		if f, ok := c[1].(*llm.File); !ok || f.MediaType != "text/markdown" || f.Name != "letter.docx.md" || string(f.Data) != converted {
			t.Errorf("letter: %#v", c[1])
		}
		if c[2] != llm.Content(photo) || c[5] != llm.Content(link) || c[6] != llm.Content(upload) || c[7] != llm.Content(page) {
			t.Error("a file that the model reads, or that is elsewhere, was changed")
		}
		if text(c[3]) != failed || text(c[4]) != "café" {
			t.Errorf("%q %q", text(c[3]), text(c[4]))
		}
		if text(c[8]) != "here" || text(c[9]) != converted || c[10] != llm.Content(photo) {
			t.Errorf("result: %q", c[8:])
		}
		if len(got) != 3 || got[0].File != letter || got[0].Result == nil || got[1].File != old || !errors.Is(got[1].Err, llm.ErrUnsupported) || got[2].File != note {
			t.Errorf("events: %+v", got)
		}

		// The conversation still has the originals, also for a model that reads
		// everything.
		if c := seen(&llm.Prompt{Messages: r.Conversation.Messages}); c[1] != llm.Content(letter) || c[4] != llm.Content(note) || c[9] != llm.Content(letter) {
			t.Error("the conversation was changed")
		}
		if _, err := a.Run(t.Context(), "Again.", agent.Continue(r.Conversation)); err != nil {
			t.Fatal(err)
		}
		if c := seen(m.Prompts()[2]); text(c[1]) != converted || text(c[9]) != converted || len(got) != 6 {
			t.Error("history:", text(c[1]), len(got))
		}
	})

	t.Run("no files at all", func(t *testing.T) {
		m := reader([]string{}, agenttest.Call("give", "{}"), agenttest.Text("ok"))
		a := agent.Must(agent.New[string](m, convert.Files(convert.Options{}), give))
		if _, err := a.Run(t.Context(), "Read.", agent.Attach(letter)); err != nil {
			t.Fatal(err)
		}
		c := seen(m.Prompts()[1])
		framed := "<file name=\"letter.docx.md\">\n" + converted + "\n</file>"
		if c[1] != llm.Content(llm.Text(framed)) || !strings.HasPrefix(text(c[2]), "here\n\n"+framed+"\n\n[There is a file here, \"") || len(c) != 3 {
			t.Errorf("%q", c)
		}
	})

	t.Run("nobody knows", func(t *testing.T) {
		m := reader(nil, agenttest.Text("ok"))
		a := agent.Must(agent.New[string](m, convert.Files(convert.Options{})))
		if _, err := a.Run(t.Context(), "Read.", agent.Attach(letter, photo, old)); err != nil {
			t.Fatal(err)
		}
		if c := seen(m.Prompts()[0]); text(c[1]) != converted || c[2] != llm.Content(photo) || c[3] != llm.Content(old) {
			t.Errorf("%q", c)
		}
	})

	t.Run("generous profile", func(t *testing.T) {
		m := reader([]string{"image/", "application/", "text/"}, agenttest.Text("ok"))
		a := agent.Must(agent.New[string](m, convert.Files(convert.Options{})))
		rich := llm.Data([]byte(`{\rtf1 rich}`), "text/rtf")
		data := llm.Data([]byte(`{"a":1}`), "application/json")
		drawing := llm.Data([]byte(`<svg/>`), "image/svg+xml")
		unknown := &llm.File{Name: "x", Data: []byte("%PDF-1.7 \x00")}
		if _, err := a.Run(t.Context(), "Read.", agent.Attach(letter, rich, data, drawing, unknown)); err != nil {
			t.Fatal(err)
		}
		c := seen(m.Prompts()[0])
		if text(c[1]) != converted || !strings.HasSuffix(text(c[2]), "\n\nrich") || c[3] != llm.Content(data) || c[4] != llm.Content(drawing) {
			t.Errorf("%q", c)
		}
		if f, ok := c[5].(*llm.File); !ok || f.MediaType != "application/pdf" || unknown.MediaType != "" {
			t.Errorf("type not found: %#v", c[5])
		}
	})

	t.Run("text frames", func(t *testing.T) {
		m := reader([]string{}, agenttest.Text("ok"))
		a := agent.Must(agent.New[string](m, convert.Files(convert.Options{TextLimit: 30})))
		if _, err := a.Run(t.Context(), "Read.", agent.Attach(llm.Data([]byte("a</file>b, and much more than fits"), "text/plain"))); err != nil {
			t.Fatal(err)
		}
		if c := seen(m.Prompts()[0]); !strings.Contains(text(c[1]), `a<\/file>b, and`) || !strings.Contains(text(c[1]), "The rest was left out") {
			t.Errorf("%q", c)
		}
	})
	if _, err := agent.New[string](reader(nil), convert.Files(convert.Options{TextLimit: -1})); err == nil {
		t.Error("negative limit")
	}
}

func TestConverters(t *testing.T) {
	pdf := &llm.File{MediaType: "application/pdf", Name: "a.pdf", Data: []byte("%PDF")}
	song := llm.Data([]byte("la"), "audio/mpeg")
	speech := llm.Data([]byte("bla"), "audio/wav")
	other := llm.Data([]byte("x"), "application/x-odd")
	bad := llm.Data([]byte("x"), "video/mp4")
	docx := llm.Data(word(t, p("built in")), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
	var calls atomic.Int32
	gives := func(mediaType, data string) convert.Converter {
		return func(context.Context, *llm.File) (*llm.File, error) {
			calls.Add(1)
			return llm.Data([]byte(data), mediaType), nil
		}
	}
	kept := &store.Memory{}
	opts := convert.Files(convert.Options{Store: kept, Converters: map[string]convert.Converter{
		"application/pdf": gives("text/html", "<h1>Title</h1>"),
		"audio/":          gives("text/plain", "singing"),
		"audio/wav":       gives("text/plain", "speaking"),
		"video/mp4":       func(context.Context, *llm.File) (*llm.File, error) { return nil, errors.New("secret reason") },
		"application/vnd.openxmlformats-officedocument.wordprocessingml.document": func(context.Context, *llm.File) (*llm.File, error) { calls.Add(1); return nil, nil },
		"application/x-odd": gives("image/png", string(pngOf(t, picture(2, 2, color.Black)))),
	}})
	attach := agent.Attach(pdf, song, speech, other, bad, docx)
	look := func(p *llm.Prompt) {
		t.Helper()
		c := seen(p)
		for i, want := range []string{"[Converted from a file, \"a.pdf\" of type application/pdf.]\n\n# Title", "[Converted from a file, \"b737ca\" of type audio/mpeg.]\n\nsinging", "speaking", "PNG", "converting it has failed", "built in"} {
			if got := text(c[i+1]); !strings.Contains(got, want) || strings.Contains(got, "secret") {
				t.Errorf("%d: %q, want %q", i, got, want)
			}
		}
	}
	m := reader([]string{"image/png", "text/"}, agenttest.Text("ok"), agenttest.Text("ok"))
	a := agent.Must(agent.New[string](m, opts))
	for i := range 2 {
		if _, err := a.Run(t.Context(), "Go.", attach); err != nil {
			t.Fatal(err)
		}
		look(m.Prompts()[i])
		if n := calls.Load(); n != 5 {
			t.Errorf("run %d: %d calls, although the results are in the store", i, n)
		}
	}

	// A model that reads PDF gets it.
	m = reader([]string{"application/pdf"}, agenttest.Text("ok"))
	if _, err := agent.Must(agent.New[string](m, opts)).Run(t.Context(), "Go.", agent.Attach(pdf)); err != nil || seen(m.Prompts()[0])[1] != llm.Content(pdf) {
		t.Error(err)
	}

	// An unknown model gets what the application has made, even if this package
	// cannot check it.
	m = reader(nil, agenttest.Text("ok"))
	a = agent.Must(agent.New[string](m, convert.Files(convert.Options{Converters: map[string]convert.Converter{"application/x-odd": gives("application/pdf", "%PDF")}})))
	if _, err := a.Run(t.Context(), "Go.", agent.Attach(other)); err != nil || text(seen(m.Prompts()[0])[1]) != "%PDF" {
		t.Error(err, seen(m.Prompts()[0]))
	}

	// Nothing comes of it.
	m = reader([]string{}, agenttest.Text("ok"))
	a = agent.Must(agent.New[string](m, convert.Files(convert.Options{Converters: map[string]convert.Converter{"video/": gives("text/plain", "")}})))
	if _, err := a.Run(t.Context(), "Go.", agent.Attach(bad)); err != nil || !strings.Contains(text(seen(m.Prompts()[0])[1]), "has failed") {
		t.Error(err, seen(m.Prompts()[0]))
	}
}

// broken is a store that does not work.
type broken struct{ store.Store }

func (broken) Get(context.Context, string) (store.Item, error) {
	return store.Item{}, errors.New("down")
}

// Several uses share the work: one only does what it has a converter for.
func TestOnly(t *testing.T) {
	sound, page := llm.Data([]byte("la"), "audio/mpeg"), llm.Data([]byte("<b>x</b>"), "text/html")
	paper, big := llm.Data([]byte("%PDF"), "application/pdf"), llm.Data(pngOf(t, picture(3000, 1, color.White)), "image/png")
	m := reader([]string{"text/plain"}, agenttest.Text("ok"))
	a := agent.Must(agent.New[string](m, convert.Files(convert.Options{Only: true, Converters: map[string]convert.Converter{
		"audio/": func(context.Context, *llm.File) (*llm.File, error) {
			return llm.Data([]byte("singing"), "text/plain"), nil
		},
		"application/pdf": func(context.Context, *llm.File) (*llm.File, error) { return nil, nil },
	}})))
	if _, err := a.Run(t.Context(), "Go.", agent.Attach(sound, page, paper, big)); err != nil {
		t.Fatal(err)
	}
	got := seen(m.Prompts()[0])
	if !strings.HasSuffix(text(got[1]), "singing\n</file>") || got[2] != page || got[3] != paper || got[4] != big {
		t.Errorf("%q", got)
	}
}

func TestBrokenStore(t *testing.T) {
	var got []*convert.Converted
	m := reader([]string{"text/"}, agenttest.Text("ok"))
	a := agent.Must(agent.New[string](m, events(&got), convert.Files(convert.Options{Store: broken{}, Converters: map[string]convert.Converter{"video/": nil, "audio/": func(context.Context, *llm.File) (*llm.File, error) { return nil, nil }}})))
	if _, err := a.Run(t.Context(), "Go.", agent.Attach(llm.Data([]byte("x"), "audio/wav"))); err != nil || len(got) != 1 || !strings.Contains(got[0].Err.Error(), "down") {
		t.Error(err, got)
	}
}

// What is made outside of this program happens once in a workflow.
func TestDurable(t *testing.T) {
	calls := 0
	convertPDF := func(context.Context, *llm.File) (*llm.File, error) {
		calls++
		return llm.Data([]byte("text of it"), "text/plain"), nil
	}
	m := reader([]string{"text/"}, agenttest.Text("done"))
	a := agent.Must(agent.New[string](m, durable.Agent(), convert.Files(convert.Options{Converters: map[string]convert.Converter{"application/pdf": convertPDF}})))
	e := &durable.Engine{Store: &store.Memory{}}
	crash := true
	flow := e.Workflow("read", func(ctx context.Context, _ string) (string, error) {
		r, err := a.Run(ctx, "Read.", agent.Attach(&llm.File{MediaType: "application/pdf", Data: []byte("%PDF")}))
		if err != nil {
			return "", err
		}
		if crash {
			crash = false
			return "", errors.New("crash")
		}
		return r.Output, nil
	})
	if _, err := flow.Run(t.Context(), "1", ""); err == nil {
		t.Fatal("expected a crash")
	}
	if err := e.Restart(t.Context(), "1"); err != nil {
		t.Fatal(err)
	}
	if out, err := flow.Run(t.Context(), "1", ""); err != nil || out != "done" || calls != 1 {
		t.Error(out, err, calls)
	}
}

func TestCanceled(t *testing.T) {
	ctx, cancel := context.WithCancelCause(t.Context())
	stop := errors.New("stop")
	a := agent.Must(agent.New[string](reader([]string{}), convert.Files(convert.Options{Converters: map[string]convert.Converter{"video/": func(ctx context.Context, _ *llm.File) (*llm.File, error) {
		cancel(stop)
		return nil, ctx.Err()
	}}})))
	if _, err := a.Run(ctx, "Go.", agent.Attach(llm.Data([]byte("x"), "video/mp4"), llm.Data(pngOf(t, picture(3, 3, color.White)), "image/png"))); !errors.Is(err, stop) {
		t.Error(err)
	}
}

// A request that has taken too long says nothing about the files in it.
func TestSecondTry(t *testing.T) {
	try := 0
	twice := agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
		ended, cancel := context.WithCancel(ctx)
		cancel()
		if _, err := next(ended, new(*p)); err == nil {
			t.Error("the first request went well")
		}
		return next(ctx, p)
	}})
	m := reader([]string{"text/"}, agenttest.Text("ok"))
	a := agent.Must(agent.New[string](m, twice, convert.Files(convert.Options{Converters: map[string]convert.Converter{"audio/": func(ctx context.Context, _ *llm.File) (*llm.File, error) {
		if try++; ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return llm.Data([]byte("singing"), "text/plain"), nil
	}}})))
	if _, err := a.Run(t.Context(), "Go.", agent.Attach(llm.Data([]byte("la"), "audio/mpeg"))); err != nil {
		t.Fatal(err)
	}
	if got := text(seen(m.Prompts()[0])[1]); try != 2 || !strings.HasSuffix(got, "singing") {
		t.Error(try, got)
	}
}

// adapt returns what a model that reads types gets for an image.
func adapt(t *testing.T, o convert.Options, f *llm.File, types ...string) (*llm.File, image.Image) {
	t.Helper()
	m := reader(types, agenttest.Text("ok"))
	a := agent.Must(agent.New[string](m, convert.Files(o)))
	if _, err := a.Run(t.Context(), "Look.", agent.Attach(f)); err != nil {
		t.Fatal(err)
	}
	out, ok := seen(m.Prompts()[0])[1].(*llm.File)
	if !ok {
		return nil, nil
	}
	img, _, _ := image.Decode(bytes.NewReader(out.Data))
	return out, img
}

func near(t *testing.T, img image.Image, x, y int, r, g, b int) {
	t.Helper()
	c := color.NRGBAModel.Convert(img.At(x, y)).(color.NRGBA)
	for _, d := range []int{int(c.R) - r, int(c.G) - g, int(c.B) - b} {
		if d < -12 || d > 12 {
			t.Errorf("at %d,%d: %v, want %d %d %d", x, y, c, r, g, b)
			return
		}
	}
}

func TestImages(t *testing.T) {
	// The left half is red, the right one has thin blue lines on white.
	src := picture(300, 90, color.NRGBA{255, 0, 0, 255})
	for x := 150; x < 300; x++ {
		c := color.NRGBA{255, 255, 255, 255}
		if x%3 == 0 {
			c = color.NRGBA{0, 0, 255, 255}
		}
		for y := range 90 {
			src.SetNRGBA(x, y, c)
		}
	}
	small := convert.Options{ImageSide: 100}
	for _, f := range []*llm.File{llm.Data(pngOf(t, src), "image/png"), llm.Data(jpegOf(t, src), "image/jpeg")} {
		f.Name = "lines"
		out, img := adapt(t, small, f, "image/")
		if out.MediaType != f.MediaType || out.Name != "lines" || img.Bounds() != image.Rect(0, 0, 100, 30) {
			t.Fatal(out.MediaType, out.Name, img.Bounds())
		}
		near(t, img, 20, 15, 255, 0, 0)
		if f.MediaType == "image/png" { // JPEG blurs colors by itself
			near(t, img, 80, 15, 170, 170, 255)
		}
	}

	// Sizes that do not divide evenly: the average of the whole stays.
	stripes := picture(101, 101, color.White)
	for x := range 101 {
		if x%2 == 0 {
			draw.Draw(stripes, image.Rect(x, 0, x+1, 101), image.Black, image.Point{}, draw.Src)
		}
	}
	_, img := adapt(t, convert.Options{ImageSide: 70}, llm.Data(pngOf(t, stripes), "image/png"), "image/png")
	sum := 0
	for x := range 70 {
		for y := range 70 {
			sum += int(color.GrayModel.Convert(img.At(x, y)).(color.Gray).Y)
		}
	}
	if mean := sum / 4900; mean < 124 || mean > 129 {
		t.Error("mean brightness:", mean)
	}

	// Another format, with and without transparency.
	clear := picture(10, 10, color.NRGBA{0, 0, 255, 0})
	draw.Draw(clear, image.Rect(0, 0, 5, 10), image.NewUniform(color.NRGBA{0, 255, 0, 255}), image.Point{}, draw.Src)
	out, img := adapt(t, convert.Options{}, llm.Data(pngOf(t, clear), "image/png"), "image/jpeg")
	if out.MediaType != "image/jpeg" {
		t.Fatal(out.MediaType)
	}
	near(t, img, 1, 5, 0, 255, 0)
	near(t, img, 8, 5, 255, 255, 255)

	var moving bytes.Buffer
	frame := image.NewPaletted(image.Rect(0, 0, 8, 8), color.Palette{color.Black, color.White})
	if err := gif.EncodeAll(&moving, &gif.GIF{Image: []*image.Paletted{frame, frame}, Delay: []int{1, 1}}); err != nil {
		t.Fatal(err)
	}
	animation := llm.Data(moving.Bytes(), "image/gif")
	if out, _ := adapt(t, convert.Options{}, animation, "image/"); out != animation {
		t.Error("an image was changed that the model reads")
	}
	if out, img := adapt(t, convert.Options{}, animation, "image/png", "image/jpeg"); out.MediaType != "image/png" || img.Bounds().Dx() != 8 {
		t.Error(out.MediaType)
	}

	// Noise does not compress, so it becomes a JPEG and then smaller.
	noise := image.NewNRGBA(image.Rect(0, 0, 200, 200))
	seed := uint32(1)
	for i := range noise.Pix {
		seed = seed*1664525 + 1013904223
		noise.Pix[i] = uint8(seed>>24) | 1
	}
	for i := 3; i < len(noise.Pix); i += 4 {
		noise.Pix[i] = 255
	}
	for limit, want := range map[int]string{40_000: "image/jpeg", 6000: "image/jpeg"} {
		out, img := adapt(t, convert.Options{ImageBytes: limit}, llm.Data(pngOf(t, noise), "image/png"), "image/")
		if out.MediaType != want || len(out.Data) > limit || (img.Bounds().Dx() == 200) != (limit == 40_000) {
			t.Error(limit, out.MediaType, len(out.Data), img.Bounds())
		}
	}
	if out, img := adapt(t, convert.Options{ImageBytes: 6000}, llm.Data(pngOf(t, noise), "image/png"), "image/png"); out.MediaType != "image/png" || len(out.Data) > 6000 || img == nil {
		t.Error(out.MediaType, len(out.Data))
	}

	// Wrong labels are put right, and what cannot be converted stays.
	tiny := pngOf(t, picture(2, 2, color.White))
	if out, _ := adapt(t, convert.Options{}, llm.Data(tiny, "image/jpeg"), "image/"); out.MediaType != "image/png" || !bytes.Equal(out.Data, tiny) {
		t.Error(out.MediaType)
	}
	for name, f := range map[string]*llm.File{
		"unknown":       llm.Data([]byte("RIFF....WEBP"), "image/webp"),
		"too many":      llm.Data(header(60_000, 60_000), "image/png"),
		"not that much": llm.Data(append(jpegHeader(5000, 5000), make([]byte, 100)...), "image/jpeg"),
		"damaged":       llm.Data(header(3000, 3000), "image/png"),
	} {
		if out, _ := adapt(t, convert.Options{}, f, "image/"); out != f {
			t.Error(name, "was changed")
		}
		if out, _ := adapt(t, convert.Options{}, f, "text/"); out != nil {
			t.Error(name, "was sent")
		}
	}
	if out, _ := adapt(t, convert.Options{ImageBytes: 10}, llm.Data(tiny, "image/png"), "text/"); out != nil {
		t.Error("an image for a model that sees none")
	}
	if out, _ := adapt(t, convert.Options{ImageBytes: 10}, llm.Data(tiny, "image/bmp"), "image/png"); out != nil {
		t.Error("larger than allowed")
	}
}

// Images that need much memory are refused before they are decoded.
func TestImageBombs(t *testing.T) {
	for want, f := range map[string]*llm.File{
		"60000 × 60000 pixels is too large": llm.Data(header(60_000, 60_000), "image/png"),
		"less data than its size needs":     llm.Data(jpegHeader(7000, 7000), "image/jpeg"),
	} {
		var got []*convert.Converted
		a := agent.Must(agent.New[string](reader([]string{"text/"}, agenttest.Text("ok")), events(&got), convert.Files(convert.Options{})))
		if _, err := a.Run(t.Context(), "Look.", agent.Attach(f)); err != nil || len(got) != 1 || !strings.Contains(fmt.Sprint(got[0].Err), want) {
			t.Errorf("%v %v, want %q", err, got, want)
		}
	}
}

// header is the beginning of a PNG of some size.
func header(w, h uint32) []byte {
	var b bytes.Buffer
	_ = png.Encode(&b, image.NewGray(image.Rect(0, 0, 1, 1)))
	data := b.Bytes()
	binary.BigEndian.PutUint32(data[16:], w)
	binary.BigEndian.PutUint32(data[20:], h)
	binary.BigEndian.PutUint32(data[29:], crc(data[12:29]))
	return data
}

func crc(data []byte) uint32 {
	c := ^uint32(0)
	for _, b := range data {
		c ^= uint32(b)
		for range 8 {
			c = c>>1 ^ 0xedb88320*(c&1)
		}
	}
	return ^c
}

func jpegHeader(w, h uint16) []byte {
	var b bytes.Buffer
	_ = jpeg.Encode(&b, image.NewGray(image.Rect(0, 0, 8, 8)), nil)
	data := b.Bytes()
	i := bytes.Index(data, []byte{0xff, 0xc0})
	binary.BigEndian.PutUint16(data[i+5:], h)
	binary.BigEndian.PutUint16(data[i+7:], w)
	return data
}

// Cameras do not turn images but write down how they were held.
func TestOrientation(t *testing.T) {
	// Red is top left, green top right, blue bottom left, white bottom right.
	src := picture(64, 32, color.White)
	draw.Draw(src, image.Rect(0, 0, 32, 16), image.NewUniform(color.NRGBA{255, 0, 0, 255}), image.Point{}, draw.Src)
	draw.Draw(src, image.Rect(32, 0, 64, 16), image.NewUniform(color.NRGBA{0, 255, 0, 255}), image.Point{}, draw.Src)
	draw.Draw(src, image.Rect(0, 16, 32, 32), image.NewUniform(color.NRGBA{0, 0, 255, 255}), image.Point{}, draw.Src)
	names := func(img image.Image) string {
		var s strings.Builder
		b := img.Bounds()
		for _, at := range []image.Point{{b.Dx() / 4, b.Dy() / 4}, {b.Dx() * 3 / 4, b.Dy() / 4}, {b.Dx() / 4, b.Dy() * 3 / 4}, {b.Dx() * 3 / 4, b.Dy() * 3 / 4}} {
			c := color.NRGBAModel.Convert(img.At(at.X, at.Y)).(color.NRGBA)
			switch {
			case c.R > 128 && c.G > 128:
				s.WriteString("W")
			case c.R > 128:
				s.WriteString("R")
			case c.G > 128:
				s.WriteString("G")
			default:
				s.WriteString("B")
			}
		}
		return s.String()
	}
	plain := jpegOf(t, src)
	for turn, want := range map[uint16]string{1: "RGBW", 2: "GRWB", 3: "WBGR", 4: "BWRG", 5: "RBGW", 6: "BRWG", 7: "WGBR", 8: "GWRB", 99: "RGBW"} {
		for _, order := range []binary.AppendByteOrder{binary.BigEndian, binary.LittleEndian} {
			tiff := []byte("MM\x00\x2a")
			if order == binary.AppendByteOrder(binary.LittleEndian) {
				tiff = []byte("II\x2a\x00")
			}
			tiff = order.AppendUint32(tiff, 8)
			tiff = order.AppendUint16(tiff, 2)
			tiff = append(tiff, make([]byte, 12)...)
			tiff = order.AppendUint16(tiff, 0x0112)
			tiff = order.AppendUint16(tiff, 3)
			tiff = order.AppendUint32(tiff, 1)
			tiff = order.AppendUint16(tiff, turn)
			tiff = append(tiff, 0, 0)
			exif := append([]byte("Exif\x00\x00"), tiff...)
			data := append([]byte{0xff, 0xd8, 0xff, 0xe1}, binary.BigEndian.AppendUint16(nil, uint16(len(exif)+2))...)
			data = append(append(data, exif...), plain[2:]...)
			_, img := adapt(t, convert.Options{ImageSide: 40}, llm.Data(data, "image/jpeg"), "image/")
			if got := names(img); got != want || (img.Bounds().Dx() == 40) != (turn < 5 || turn > 8) {
				t.Errorf("%d: %s, want %s, %v", turn, got, want, img.Bounds())
			}
			// A damaged one does no harm.
			for cut := range len(exif) {
				broken := append([]byte{0xff, 0xd8, 0xff, 0xe1}, binary.BigEndian.AppendUint16(nil, uint16(cut+2))...)
				broken = append(append(broken, exif[:cut]...), plain[2:]...)
				if turn == 1 {
					adapt(t, convert.Options{ImageSide: 40}, llm.Data(broken, "image/jpeg"), "image/")
				}
			}
		}
	}
}

func TestProgram(t *testing.T) {
	var got *workspace.Command
	ws := &workspace.Memory{Exec: func(_ context.Context, c *workspace.Command) (int, error) {
		got = c
		in, _ := io.ReadAll(c.Stdin)
		switch c.Args[0] {
		case "missing":
			return 127, nil
		case "fails":
			_, _ = io.WriteString(c.Stderr, "no such page\n"+strings.Repeat("x", 5000))
			return 2, nil
		case "broken":
			return -1, errors.New("no connection")
		case "talks":
			for range 60 {
				_, _ = c.Stdout.Write(make([]byte, 1<<20))
			}
		}
		_, err := c.Stdout.Write(bytes.ToUpper(in))
		return 0, err
	}}
	f := &llm.File{MediaType: "application/pdf", Name: "a.pdf", Data: []byte("hello")}
	out, err := convert.Program(ws, "upper", "-")(t.Context(), f)
	if err != nil || out.MediaType != "text/plain" || string(out.Data) != "HELLO" || out.Name != "a.pdf" || strings.Join(got.Args, " ") != "upper -" {
		t.Error(out, err)
	}
	for program, want := range map[string]string{"missing": "not installed", "fails": "status 2: no such page", "broken": "no connection", "talks": "too large"} {
		if _, err := convert.Program(ws, program)(t.Context(), f); err == nil || !strings.Contains(err.Error(), want) || len(err.Error()) > 3000 {
			t.Errorf("%s: %.100v", program, err)
		}
	}
	if _, err := convert.Program(ws)(t.Context(), f); err == nil {
		t.Error("no program")
	}
}

func TestSpec(t *testing.T) {
	ws := &workspace.Memory{Exec: func(_ context.Context, c *workspace.Command) (int, error) {
		_, err := io.WriteString(c.Stdout, "from the program")
		return 0, err
	}}
	build := func(config string, ws workspace.Workspace) (agent.Option, error) {
		r := spec.New()
		convert.Register(r, ws, &store.Memory{})
		s, err := spec.Parse([]byte(`{"use":[{"convert_files":` + config + `}]}`))
		if err != nil {
			t.Fatal(err)
		}
		opts, err := r.Options(t.Context(), s)
		return agent.Options(opts...), err
	}
	opt, err := build(`{"programs":{"application/pdf":["pdftotext","-","-"]},"text_limit":4}`, ws)
	if err != nil {
		t.Fatal(err)
	}
	m := reader([]string{"text/"}, agenttest.Text("ok"))
	if _, err := agent.Must(agent.New[string](m, opt)).Run(t.Context(), "Go.", agent.Attach(llm.Data([]byte("%PDF"), "application/pdf"))); err != nil {
		t.Fatal(err)
	}
	if got := text(seen(m.Prompts()[0])[1]); !strings.Contains(got, "\n\nfrom\n\n[The rest") {
		t.Error(got)
	}
	if _, err := build(`{"programs":{"application/pdf":["x"]}}`, nil); err == nil {
		t.Error("programs without a workspace")
	}
	if _, err := build(`{"programs":{"application/pdf":[]}}`, ws); err == nil {
		t.Error("no program")
	}
}
