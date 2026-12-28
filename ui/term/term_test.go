package term

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

type file struct {
	Path string `json:"path"`
	Text string `json:"text"`
}

// talk has a user type lines, and returns what the terminal shows.
func talk[O any](t *testing.T, a *agent.Agent[O], o Options, lines ...string) string {
	t.Helper()
	var out bytes.Buffer
	o.In, o.Out = strings.NewReader(strings.Join(lines, "\n")), &out
	if err := Chat(t.Context(), a, o); err != nil {
		t.Fatal(err)
	}
	return out.String()
}

func same(t *testing.T, got, want string) {
	t.Helper()
	if want = strings.TrimPrefix(want, "\n"); got != want {
		t.Errorf("got\n%s\nwant\n%s", got, want)
	}
}

func TestChat(t *testing.T) {
	m := agenttest.Script(
		agenttest.Text("Hello."),
		agenttest.Parts(&llm.TextPart{Text: "I look."}, agenttest.ToolCall("write", `{"path":"a b","text":"x"}`), agenttest.ToolCall("fail", `{}`)),
		agenttest.Text("Done."),
		agenttest.Fail(errors.New("no power")),
	)
	write := tool.New("write", "", func(context.Context, file) (string, error) { return "ok", nil })
	fail := tool.New("fail", "", func(context.Context, struct{}) (string, error) { return "", llm.Failf("no \x1b]0;such\nthing") })
	a := agent.Must(agent.New[string](m, agent.Tools(write, fail), agent.Sequential()))
	got := talk(t, a, Options{}, "Hi", "", "/usage", `Write \`, `it`, "/copy", "/nope", "More", "/exit", "never read")
	same(t, got, `
> 
Hello.
> > 10 input, 5 output tokens, 1 requests
>   
I look.
• write path="a b" text="x"
• fail 
  fail failed: no ]0;such thing

Done.
> the output is not a terminal
> There is no command /nope.
/chats    list the last chats
/copy     copy the last answer to the clipboard
/new      begin a new chat
/open     continue a chat, by its number in /chats or its ID
/usage    show what this chat has used
/exit     leave
> no power
> `)
	if p := m.Prompts(); len(p) != 4 || len(p[1].Messages) != 3 || p[1].Messages[2].(*llm.Request).Parts[0].(*llm.UserPart).Text() != "Write \nit" {
		t.Errorf("%d prompts", len(p))
	}
}

func TestApproval(t *testing.T) {
	var ran []string
	write := tool.New("write", "", func(_ context.Context, f file) (string, error) { ran = append(ran, f.Path); return "ok", nil }, tool.NeedsApproval())
	call := func(path, text string) agenttest.Step {
		return agenttest.Parts(agenttest.ToolCall("write", `{"path":"`+path+`","text":"`+text+`"}`))
	}
	m := agenttest.Script(call("a", `1\n2`), call("b", ""), call("c", `\u001b[2J`), call("d", ""), agenttest.Text("Fine."))
	a := agent.Must(agent.New[string](m, agent.Tools(write)))
	always := 0
	o := Options{Always: func(agent.PendingCall) agent.Decision { always++; return agent.Approve() }}
	got := talk(t, a, o, "Hi", "maybe", "", "no", "Yes", "always")
	same(t, got, `
> 
write
  path: a
  text: 
    1
    2
Allow this? Type yes, no or always, or what to do instead: 
write
  path: b
  text: 
Allow this? Type yes, no or always, or what to do instead: Allow this? Type yes, no or always, or what to do instead: 
write
  path: c
  text: [2J
Allow this? Type yes, no or always, or what to do instead: 
write
  path: d
  text: 
Allow this? Type yes, no or always, or what to do instead: 
Fine.
> 
`)
	if strings.Join(ran, " ") != "c d" || always != 1 {
		t.Error(ran, always)
	}
	results := m.Prompts()[2].Messages
	if r := results[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); r.Outcome != llm.Denied || r.Text != "The user has not allowed this call and says: maybe" {
		t.Errorf("%+v", r)
	}
}

// What a model writes must not look like something else than it is.
func TestDeceivingArguments(t *testing.T) {
	remove := tool.New("remove", "Removes files.", func(context.Context, map[string]string) (string, error) { return "ok", nil }, tool.NeedsApproval())
	args := `{"path":"/etc","a: b\n\nlook\n  path":"x\n\nlook\n  path: notes.txt","na\u001b[2Jme":"\u001b[1A\u202egood"}`
	a := agent.Must(agent.New[string](agenttest.Script(agenttest.Call("remove", args), agenttest.Text("done")), agent.Tools(remove)))
	var out bytes.Buffer
	if _, err := Run(t.Context(), a, "go", Options{In: strings.NewReader("no\n"), Out: &out}); err != nil {
		t.Error(err)
	}
	got := out.String()
	if strings.Contains(got, "\nlook") || strings.Contains(got, "\n  path: notes") || strings.ContainsAny(got, "\x1b\u202e") || !strings.Contains(got, `  "a: b\n\nlook\n  path": `) {
		t.Errorf("%s", got)
	}
}

func TestQuestions(t *testing.T) {
	question := func(several string) agenttest.Step {
		return agenttest.Call(ask.ToolName, `{"questions":[{"header":"Color","question":"Which color?","options":[{"label":"Red","description":"like fire"},{"label":"Blue"}]`+several+`}]}`)
	}
	m := agenttest.Script(question(""), question(`,"several":true`), question(""), question(""), agenttest.Text("Good."))
	a := agent.Must(agent.New[string](m, ask.User(ask.Config{})))
	got := talk(t, a, Options{}, "Paint", "1 2", "blue", "2, 1", "green", "skip")
	first := `
> 
The assistant asks. Type numbers, your own words, or skip.

Which color?
  1  Red – like fire
  2  Blue
Color: Choose only one.
Color: 
`
	if !strings.HasPrefix("\n"+got, first) || !strings.HasSuffix(got, "Good.\n> \n") {
		t.Error(got)
	}
	h := m.Prompts()[4].Messages
	for i, want := range []string{"Blue", "Blue", "green", "declined"} {
		if r := h[2+2*i].(*llm.Request).Parts[0].(*llm.ToolResultPart); !strings.Contains(r.Text, want) {
			t.Errorf("answer %d: %s", i, r.Text)
		}
	}
}

func TestExternalResult(t *testing.T) {
	m := agenttest.Script(agenttest.Call("measure", `{}`), agenttest.Text("Warm."))
	a := agent.Must(agent.New[string](m, agent.Tools(tool.External[struct{}]("measure", ""))))
	if got := talk(t, a, Options{}, "Hi", "21 degrees"); !strings.Contains(got, "measure\nResult: ") || !strings.Contains(got, "Warm.") {
		t.Error(got)
	}
	if r := m.Prompts()[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); r.Text != "21 degrees" {
		t.Errorf("%+v", r)
	}
}

func TestStoredChats(t *testing.T) {
	chats := &chat.Store{Data: &store.Memory{}}
	m := agenttest.Script(agenttest.Text("One."), agenttest.Text("Two."), agenttest.Text("Three."))
	a := agent.Must(agent.New[string](m))
	o := Options{Chats: chats, Owner: "ann", ID: "first"}
	talk(t, a, o, "Hi", "/new", "Ho")
	got := talk(t, a, Options{Chats: chats, Owner: "ann"}, "/usage", "/chats", "/open first", "Go on", "/open none")
	if !strings.HasPrefix(got, "> Nothing so far.\n>  1  ") || !strings.Contains(got, "  Ho\n 2  ") || !strings.Contains(got, "not found") {
		t.Error(got)
	}
	if n := len(m.Prompts()[2].Messages); n != 3 {
		t.Errorf("the model saw %d messages", n)
	}
	if got := talk(t, a, Options{Chats: chats}, "/chats"); got != "> There are no chats yet.\n> \n" {
		t.Errorf("another owner sees %q", got)
	}
}

func TestStructured(t *testing.T) {
	m := agenttest.Script(
		agenttest.Parts(&llm.TextPart{Text: "Wait."}, agenttest.ToolCall("look", `{}`)),
		agenttest.Text(`{"path":"a","text":"b"}`))
	look := tool.New("look", "", func(context.Context, struct{}) (string, error) { return "", nil })
	a := agent.Must(agent.New[file](m, agent.OutputMode(llm.OutputNative), agent.Tools(look)))
	var out bytes.Buffer
	extra := Options{Out: &out, Show: func(ev agent.Event) string {
		if _, ok := ev.(*agent.RunFinished); ok {
			return "finished\n"
		}
		return ""
	}}
	r, err := Run(t.Context(), a, "Hi", extra)
	if err != nil || r.Output.Path != "a" {
		t.Fatal(r, err)
	}
	same(t, out.String(), `
Wait.
• look 
finished
{
	"path": "a",
	"text": "b"
}
`)
}

func TestInterrupt(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a process cannot interrupt itself")
	}
	m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		if len(p.Messages) == 1 {
			self, err := os.FindProcess(os.Getpid())
			if err != nil {
				return nil, err
			}
			self.Signal(os.Interrupt)
			<-ctx.Done()
			return nil, ctx.Err()
		}
		return agenttest.Text("Still here.")(ctx, p)
	})
	got := talk(t, agent.Must(agent.New[string](m)), Options{}, "Hi", "Are you there?")
	same(t, got, "> Stopped.\n> \nStill here.\n> \n")
}

func TestEndOfContext(t *testing.T) {
	r, w := io.Pipe()
	defer w.Close()
	a := agent.Must(agent.New[string](agenttest.Script()))
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()
	if err := Chat(ctx, a, Options{In: r, Out: io.Discard}); !errors.Is(err, context.DeadlineExceeded) {
		t.Error(err)
	}

	// What is typed too late is for the next one who asks.
	in := input{from: r}
	if _, err := in.line(ctx, ""); err == nil {
		t.Error("no error")
	}
}

func TestReadLine(t *testing.T) {
	lines := []string{"Hi", "/mode free", "/mode"}
	var prompts []string
	o := Options{ReadLine: func(_ context.Context, prompt string) (string, error) {
		prompts = append(prompts, prompt)
		if len(lines) == 0 {
			return "", io.EOF
		}
		line := lines[0]
		lines = lines[1:]
		return line, nil
	}, Commands: map[string]Command{"mode": {Help: "set the mode", Run: func(_ context.Context, arg string) (string, error) {
		if arg == "" {
			return "", errors.New("which mode?")
		}
		return "Now " + arg, nil
	}}}}
	got := talk(t, agent.Must(agent.New[string](agenttest.Script(agenttest.Text("A.")))), o)
	same(t, got, "\n\nA.\nNow free\nwhich mode?\n\n")
	if len(prompts) != 4 || prompts[0] != "> " {
		t.Errorf("%q", prompts)
	}
}

func TestMarkdown(t *testing.T) {
	render := func(pieces ...string) string {
		var out bytes.Buffer
		s := screen{out: &out, styled: true}
		for _, p := range pieces {
			s.markdown(p)
		}
		s.fresh()
		// Where a style ends and begins again depends on the pieces.
		text, now := "", ""
		for piece := range strings.SplitSeq(strings.ReplaceAll(out.String(), normal, "\x1b[m"), "\x1b[") {
			style, rest, found := strings.Cut(piece, "m")
			if !found || strings.Trim(style, "0123456789") != "" {
				style, rest = "", piece
			}
			if rest != "" && style != now {
				text += "<" + style + ">"
				now = style
			}
			text += rest
		}
		return text
	}
	const text = "# A `b`\nplain **strong** 2*3 `co**de` x\n\n* item\n```go\na := `x` // **no**\n```\nend *"
	const want = "<1># A <33>b<>\nplain <1>strong<> 2*3 <33>co**de<> x\n\n* item\n<2>```go<>\n<33>a := `x` // **no**<>\n<2>```<>\nend *\n"
	if got := render(text); got != want {
		t.Errorf("%q\n%q", got, want)
	}
	if got := render(strings.Split(text, "")...); got != want {
		t.Errorf("one by one:\n%q\n%q", got, want)
	}
	for i := range text {
		if got := render(text[:i], text[i:]); got != want {
			t.Errorf("cut at %d:\n%q", i, got)
		}
	}
	if got := render("a\x1b[Hb\u202ec\u009bd\r\n"); got != "a[Hbcd\n" {
		t.Errorf("%q", got)
	}
	start := time.Now()
	var many []string
	for range 100_000 {
		many = append(many, "`")
	}
	render(many...)
	if d := time.Since(start); d > 2*time.Second {
		t.Errorf("took %s", d)
	}
}
