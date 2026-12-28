package computer_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"io"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/computer"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/workspace"
)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// desktop is a workspace that only pretends to have a screen. No test uses a
// real one.
type desktop struct {
	workspace.Memory
	screen image.Image
	data   []byte   // the screen as a file
	ran    []string // the calls of xdotool
	shots  int
	answer func(ctx context.Context, c *workspace.Command) (int, error) // instead of the usual
}

func newDesktop(w, h int) *desktop {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := range img.Pix {
		img.Pix[i] = 255
	}
	d := &desktop{screen: img}
	d.Exec = func(ctx context.Context, c *workspace.Command) (int, error) {
		if d.answer != nil {
			if exit, err := d.answer(ctx, c); exit != -2 {
				return exit, err
			}
		}
		if c.Env["DISPLAY"] != ":7" {
			return 1, fmt.Errorf("DISPLAY is %q", c.Env["DISPLAY"])
		}
		switch {
		case c.Args[0] == "xdotool":
			d.ran = append(d.ran, strings.Join(c.Args[1:], " "))
		case c.Args[0] == "/bin/sh" && strings.Contains(c.Args[2], "maim"):
			if d.shots++; d.data == nil {
				var b bytes.Buffer
				png.Encode(&b, d.screen)
				d.data = b.Bytes()
			}
			c.Stdout.Write(d.data)
		default:
			return 127, nil
		}
		return 0, nil
	}
	return d
}

func seeing(m *agenttest.Model) *agenttest.Model {
	m.ModelInfo.Profile = agenttest.Profile()
	m.ModelInfo.Profile.InputTypes = []string{"image/"}
	return m
}

// play has a model make some calls and returns what it was told. The time that
// passes is not real.
func play(t *testing.T, d *desktop, o computer.Options, calls []agenttest.Step, opts ...agent.Option) (list []*llm.ToolResultPart, err error) {
	t.Helper()
	synctest.Test(t, func(t *testing.T) {
		if o.Display == "" {
			o.Display = ":7"
		}
		var a *agent.Agent[string]
		a, err = agent.New[string](seeing(agenttest.Script(append(calls, agenttest.Text("done"))...)), append(opts, computer.New(d, o))...)
		if err != nil {
			return
		}
		var res *agent.Result[string]
		if res, err = a.Run(t.Context(), "go"); err != nil {
			return
		}
		for _, m := range res.Conversation.Messages {
			if r, ok := m.(*llm.Request); ok {
				for _, p := range r.Parts {
					if res, ok := p.(*llm.ToolResultPart); ok {
						list = append(list, res)
					}
				}
			}
		}
	})
	return list, err
}

func act(actions string) agenttest.Step {
	return agenttest.Call("computer_act", `{"actions":[`+actions+`]}`)
}

func look(args string) agenttest.Step { return agenttest.Call("computer_screenshot", args) }

func size(t *testing.T, r *llm.ToolResultPart) string {
	t.Helper()
	if len(r.Files) != 1 {
		t.Fatalf("%d files: %s", len(r.Files), r.Text)
	}
	c, format, err := image.DecodeConfig(bytes.NewReader(r.Files[0].Data))
	must(t, err)
	if r.Files[0].MediaType != "image/"+format {
		t.Errorf("%s is a %s", r.Files[0].MediaType, format)
	}
	return fmt.Sprintf("%dx%d", c.Width, c.Height)
}

func TestActions(t *testing.T) {
	for _, c := range []struct {
		action string
		want   []string
	}{
		{`{"do":"click","at":{"x":10,"y":20}}`, []string{"mousemove 10 20 click --repeat 1 1"}},
		{`{"do":"click","at":{"x":0,"y":0},"button":"right","count":2,"hold":["ctrl","shift"]}`, []string{"keydown ctrl shift mousemove 0 0 click --repeat 2 3 keyup ctrl shift"}},
		{`{"do":"move","at":{"x":199,"y":99}}`, []string{"mousemove 199 99"}},
		{`{"do":"scroll","at":{"x":1,"y":2}}`, []string{"mousemove 1 2 click --repeat 5 --delay 20 5"}},
		{`{"do":"scroll","at":{"x":1,"y":2},"direction":"up","count":3}`, []string{"mousemove 1 2 click --repeat 3 --delay 20 4"}},
		{`{"do":"drag","at":{"x":0,"y":0},"to":{"x":150,"y":30}}`, []string{"mousemove 0 0 mousedown 1 sleep 0.05 mousemove 50 10 sleep 0.05 mousemove 100 20 sleep 0.05 mousemove 150 30 " +
			"sleep 0.05 mousemove 149 30 sleep 0.05 mousemove 150 30 sleep 0.05 mouseup 1"}},
		{`{"do":"type","text":"a B;-é\n\t9€"}`, []string{"key -- a U0020 B U003B U002D U00E9 Return Tab 9 U20AC"}},
		{`{"do":"press","key":"Ctrl+Shift+t"}`, []string{"key --repeat 1 -- ctrl+shift+t"}},
		{`{"do":"press","key":"ctrl++","count":3}`, []string{"key --repeat 3 -- ctrl+U002B"}},
		{`{"do":"press","key":"page_down"}`, []string{"key --repeat 1 -- Next"}},
		{`{"do":"press","key":"+"}`, []string{"key --repeat 1 -- U002B"}},
		{`{"do":"wait","seconds":2.5}`, nil},
		{`{"do":"press","key":"a"},{"do":"wait"},{"do":"press","key":"b"}`, []string{"key --repeat 1 -- a", "key --repeat 1 -- b"}},
	} {
		d := newDesktop(200, 100)
		got, err := play(t, d, computer.Options{}, []agenttest.Step{look(`{}`), act(c.action)})
		must(t, err)
		if !slices.Equal(d.ran, c.want) {
			t.Errorf("%s\n%q\n%q", c.action, d.ran, c.want)
		}
		if got[1].Text != "Done. The screen, 200x100:" || size(t, got[1]) != "200x100" || d.shots != 2 {
			t.Errorf("%s: %s, %d pictures", c.action, got[1].Text, d.shots)
		}
	}
}

func TestMistakes(t *testing.T) {
	for actions, want := range map[string]string{
		`{"do":"press","key":"a"},{"do":"click"}`:                    "Nothing was done, because action 2 (click) is wrong: it needs a position",
		`{"do":"drag","at":{"x":1,"y":1}}`:                           "it needs the end",
		`{"do":"type"}`:                                              "between 1 and 5000 characters",
		`{"do":"type","text":"` + strings.Repeat("x", 5001) + `"}`:   "between 1 and 5000 characters",
		`{"do":"press","key":"hyper+a"}`:                             `there is no key "hyper"`,
		`{"do":"press"}`:                                             `there is no key ""`,
		`{"do":"press","key":"; rm -rf /"}`:                          `there is no key "; rm -rf /"`,
		`{"do":"click","at":{"x":1,"y":1},"hold":["getwindowname"]}`: `there is no key "getwindowname"`,
		`{"do":"dance"}`:                                             "",
	} {
		d := newDesktop(80, 60)
		got, err := play(t, d, computer.Options{}, []agenttest.Step{act(actions)})
		must(t, err)
		if !strings.Contains(got[0].Text, want) || len(d.ran) > 0 {
			t.Errorf("%s: %s, %q", actions, got[0].Text, d.ran)
		}
	}
	// These show only with the size of the screen.
	for _, a := range []string{`{"do":"click","at":{"x":80,"y":1}}`, `{"do":"move","at":{"x":-1,"y":1}}`, `{"do":"drag","at":{"x":1,"y":1},"to":{"x":1,"y":60}}`} {
		d := newDesktop(80, 60)
		got, err := play(t, d, computer.Options{}, []agenttest.Step{act(`{"do":"press","key":"a"},` + a + `,{"do":"press","key":"b"}`)})
		must(t, err)
		if !strings.Contains(got[0].Text, "Action 2") || !strings.Contains(got[0].Text, "is outside of the picture, which is 80x60. The ones after it were not done. The screen, 80x60:") || len(d.ran) != 1 {
			t.Errorf("%s: %s, %q", a, got[0].Text, d.ran)
		}
	}
}

func TestLargeScreen(t *testing.T) {
	d := newDesktop(2560, 144)
	got, err := play(t, d, computer.Options{}, []agenttest.Step{
		act(`{"do":"click","at":{"x":0,"y":0}},{"do":"click","at":{"x":640,"y":36}},{"do":"click","at":{"x":1279,"y":71}}`),
		look(`{"from":{"x":100,"y":10},"to":{"x":300,"y":60}}`),
		look(`{"from":{"x":0,"y":0},"to":{"x":1280,"y":72}}`),
		look(`{"from":{"x":0,"y":0},"to":{"x":1281,"y":72}}`),
		look(`{"from":{"x":5,"y":5},"to":{"x":5,"y":9}}`),
		look(`{"from":{"x":5,"y":5}}`),
	})
	must(t, err)
	want := []string{"mousemove 1 1 click --repeat 1 1", "mousemove 1281 73 click --repeat 1 1", "mousemove 2559 143 click --repeat 1 1"}
	if !slices.Equal(d.ran, want) {
		t.Errorf("%q", d.ran)
	}
	for i, want := range []string{"1280x72", "400x100", "1280x72"} {
		if s := size(t, got[i]); s != want || !strings.Contains(got[i].Text, s) {
			t.Errorf("%d: %s, %s", i, s, got[i].Text)
		}
	}
	for _, r := range got[3:] {
		if len(r.Files) > 0 || !strings.Contains(r.Text, "not a part of the picture, which is 1280x72") && !strings.Contains(r.Text, "both corners") {
			t.Error(r.Text)
		}
	}
	d = newDesktop(1000, 3)
	got, err = play(t, d, computer.Options{MaxSize: 100}, []agenttest.Step{look(`{}`)})
	must(t, err)
	if s := size(t, got[0]); s != "100x1" {
		t.Error(s)
	}
}

// TestShrink checks that small things stay visible, and where they are.
func TestShrink(t *testing.T) {
	d := newDesktop(1500, 90)
	img := d.screen.(*image.RGBA)
	for y := range 90 {
		img.Set(301, y, color.Black) // a line that is one pixel wide
	}
	got, err := play(t, d, computer.Options{MaxSize: 1000}, []agenttest.Step{look(`{}`)})
	must(t, err)
	small, err := png.Decode(bytes.NewReader(got[0].Files[0].Data))
	must(t, err)
	var row []uint32
	for x := 198; x < 204; x++ {
		r, _, _, a := small.At(x, 30).RGBA()
		row = append(row, r>>8)
		if a != 0xffff {
			t.Error("not opaque")
		}
	}
	// Pixel 200 stands for 300 to 301.5 and 201 for 301.5 to 303, so the line is
	// a third of both.
	if !slices.Equal(row, []uint32{255, 255, 170, 170, 255, 255}) {
		t.Error(row)
	}
}

func TestNoisyPicture(t *testing.T) {
	d := newDesktop(1200, 1200)
	img, n := d.screen.(*image.RGBA), uint32(1)
	for i := range img.Pix {
		if n = n*1664525 + 1013904223; i%4 != 3 {
			img.Pix[i] = byte(n >> 24)
		}
	}
	got, err := play(t, d, computer.Options{}, []agenttest.Step{look(`{}`)})
	must(t, err)
	if f := got[0].Files[0]; f.MediaType != "image/jpeg" || len(f.Data) > 4<<20 || size(t, got[0]) != "1200x1200" {
		t.Errorf("%s, %d bytes", f.MediaType, len(f.Data))
	}
}

func TestApproval(t *testing.T) {
	d := newDesktop(100, 100)
	var asked []any
	o := computer.Options{Approve: func(_ context.Context, actions []computer.Action) bool {
		return slices.ContainsFunc(actions, func(a computer.Action) bool { return a.Do != "move" })
	}}
	got, err := play(t, d, o, []agenttest.Step{act(`{"do":"move","at":{"x":1,"y":1}}`), act(`{"do":"press","key":"a"}`), act(`{"do":"press","key":"b"}`), act(`{"do":"press","key":"nope"}`)},
		agent.OnPaused(func(_ context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
			asked = append(asked, calls[0].Meta["actions"])
			if len(asked) == 1 {
				return agent.Decisions{calls[0].CallID: agent.Approve()}, nil
			}
			return agent.Decisions{calls[0].CallID: agent.Deny("No.")}, nil
		}))
	must(t, err)
	if !slices.Equal(d.ran, []string{"mousemove 1 1", "key --repeat 1 -- a"}) || len(asked) != 2 || !strings.Contains(got[2].Text, "No.") {
		t.Errorf("%q, %v, %s", d.ran, asked, got[2].Text)
	}
}

func TestFailures(t *testing.T) {
	// What was pressed is released if xdotool fails.
	d := newDesktop(100, 100)
	d.answer = func(_ context.Context, c *workspace.Command) (int, error) {
		if c.Args[0] == "xdotool" && c.Args[1] == "keydown" {
			io.WriteString(c.Stderr, "bad luck\n")
			return 1, nil
		}
		return -2, nil
	}
	got, err := play(t, d, computer.Options{}, []agenttest.Step{act(`{"do":"drag","at":{"x":1,"y":1},"to":{"x":2,"y":2},"hold":["alt"]}`)})
	must(t, err)
	if !strings.Contains(got[0].Text, "Action 1 (drag) has failed: xdotool has failed: bad luck.") || !slices.Equal(d.ran, []string{"mouseup 1", "keyup alt"}) {
		t.Errorf("%s, %q", got[0].Text, d.ran)
	}

	// The same if the run is cancelled.
	d = newDesktop(100, 100)
	broken := errors.New("enough")
	d.answer = func(ctx context.Context, c *workspace.Command) (int, error) {
		if c.Args[0] == "xdotool" && c.Args[1] == "key" {
			<-ctx.Done()
			return -1, context.Cause(ctx)
		}
		return -2, nil
	}
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancelCause(t.Context())
		time.AfterFunc(time.Second, func() { cancel(broken) })
		a := agent.Must(agent.New[string](seeing(agenttest.Script(act(`{"do":"type","text":"ab"}`))), computer.New(d, computer.Options{Display: ":7"})))
		if _, err := a.Run(ctx, "go"); !errors.Is(err, broken) {
			t.Error(err)
		}
	})
	if !slices.Equal(d.ran, []string{"keyup Shift_L a b"}) {
		t.Errorf("%q", d.ran)
	}

	// It does not wait for ever.
	got, err = play(t, d, computer.Options{}, []agenttest.Step{act(`{"do":"type","text":"ab"}`)})
	must(t, err)
	if !strings.Contains(got[0].Text, "xdotool has taken too long") {
		t.Error(got[0].Text)
	}

	for want, answer := range map[string]func(c *workspace.Command) (int, error){
		"the workspace is gone": func(*workspace.Command) (int, error) { return -1, errors.New("the workspace is gone") },
		"it cannot be run":      func(*workspace.Command) (int, error) { return 127, nil },
		"no picture of the display :7: /bin/sh has failed: exit status 3": func(*workspace.Command) (int, error) { return 3, nil },
		"is not a PNG file": func(c *workspace.Command) (int, error) { io.WriteString(c.Stdout, "GIF89a"); return 0, nil },
		"the screenshot: ":  func(c *workspace.Command) (int, error) { c.Stdout.Write(header(10, 10)); return 0, nil },
		"has written more than": func(c *workspace.Command) (int, error) {
			_, err := io.Copy(c.Stdout, bytes.NewReader(make([]byte, 65<<20)))
			return 0, err
		},
		// A small file can stand for a picture that does not fit into memory.
		"100000x100000 pixels cannot be used": func(c *workspace.Command) (int, error) { c.Stdout.Write(header(100_000, 100_000)); return 0, nil },
	} {
		d.answer = func(_ context.Context, c *workspace.Command) (int, error) { return answer(c) }
		for _, step := range []agenttest.Step{look(`{}`), act(`{"do":"wait"}`)} {
			if _, err := play(t, d, computer.Options{}, []agenttest.Step{step}); err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("%v instead of %q", err, want)
			}
		}
	}
	if _, err := play(t, &desktop{}, computer.Options{}, []agenttest.Step{look(`{}`)}); !errors.Is(err, errors.ErrUnsupported) {
		t.Error(err)
	}
}

// header returns the start of a PNG file.
func header(w, h int) []byte {
	var b bytes.Buffer
	png.Encode(&b, image.NewGray(image.Rect(0, 0, 1, 1)))
	data := b.Bytes()[:33]
	chunk := data[12:29]
	chunk[4], chunk[5], chunk[6], chunk[7] = byte(w>>24), byte(w>>16), byte(w>>8), byte(w)
	chunk[8], chunk[9], chunk[10], chunk[11] = byte(h>>24), byte(h>>16), byte(h>>8), byte(h)
	sum := crc32.ChecksumIEEE(chunk)
	return append(data[:29:29], byte(sum>>24), byte(sum>>16), byte(sum>>8), byte(sum))
}

func TestNew(t *testing.T) {
	d := newDesktop(10, 10)
	if _, err := agent.New[string](agenttest.Script(), computer.New(d, computer.Options{})); err == nil || !strings.Contains(err.Error(), "Display is missing") {
		t.Error(err)
	}
	blind := agenttest.Script(agenttest.Text("x"))
	blind.ModelInfo.Profile.InputTypes = nil
	a, err := agent.New[string](blind, computer.New(d, computer.Options{Display: ":7"}))
	if err == nil {
		_, err = a.Run(t.Context(), "x")
	}
	if !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}

func TestSpec(t *testing.T) {
	d := newDesktop(500, 300)
	r := spec.New()
	computer.Register(r, d, ":7")
	s, err := spec.Parse([]byte(`{"use": [{"computer": {"approve": true, "max_size": 250, "pause": "1ms"}}]}`))
	must(t, err)
	opts, err := r.Options(t.Context(), s)
	must(t, err)
	m := seeing(agenttest.Script(look(`{}`), act(`{"do":"press","key":"a"}`)))
	a, err := agent.New[string](m, opts...)
	must(t, err)
	_, err = a.Run(t.Context(), "x")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || p.Calls[0].Tool != "computer_act" || len(d.ran) > 0 {
		t.Fatal(err)
	}
	prompt := m.Prompts()[1]
	res := prompt.Messages[len(prompt.Messages)-1].(*llm.Request).Parts[0].(*llm.ToolResultPart)
	if size(t, res) != "250x150" {
		t.Error(res.Text)
	}
}
