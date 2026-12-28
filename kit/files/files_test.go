package files_test

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

type args map[string]any

// step is a call the model makes. Text that the result has to contain can
// follow; with a ! in front it must not be there. An outcome comes first.
type step struct {
	tool string
	args args
	want []string
	// before runs before the call, like another program.
	before func()
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func put(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for name, data := range files {
		name = filepath.Join(dir, name)
		must(t, os.MkdirAll(filepath.Dir(name), 0o755))
		must(t, os.WriteFile(name, []byte(data), 0o644))
	}
}

func get(t *testing.T, dir, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(dir, name))
	must(t, err)
	return string(data)
}

// play has a model make some calls, one after the other, and checks what it is
// told. It returns the texts, and the conversation.
func play(t *testing.T, ws workspace.Workspace, o files.Options, steps []step, opts ...agent.Option) ([]string, llm.History) {
	t.Helper()
	next, results := 0, []string{}
	check := func(p *llm.Prompt) {
		t.Helper()
		r := result(p)
		text := cmp.Or(string(r.Outcome), "success") + " " + r.Text
		results = append(results, text)
		for _, want := range steps[next-1].want {
			unwanted, not := strings.CutPrefix(want, "!")
			if not && strings.Contains(text, unwanted) || !not && !strings.Contains(text, want) {
				t.Errorf("step %d, %s %v:\n%s\nwant: %q", next, steps[next-1].tool, steps[next-1].args, text, want)
			}
		}
	}
	m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		if next > 0 {
			check(p)
		}
		if next == len(steps) {
			return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "done"}}}, nil
		}
		s := steps[next]
		next++
		if s.before != nil {
			s.before()
		}
		data, err := json.Marshal(s.args)
		if err != nil {
			return nil, err
		}
		call := agenttest.ToolCall(s.tool, string(data))
		call.CallID = fmt.Sprint("call", next)
		return &llm.Response{Parts: []llm.ResponsePart{call}}, nil
	})
	m.ModelInfo.Profile = agenttest.Profile()
	m.ModelInfo.Profile.InputTypes = []string{"image/", "application/pdf"}
	a, err := agent.New[string](m, append([]agent.Option{files.New(ws, o), agent.Limit(agent.Limits{Requests: 1000})}, opts...)...)
	must(t, err)
	r, err := a.Run(t.Context(), "Go.")
	if err != nil {
		t.Fatalf("after step %d: %v", next, err)
	}
	return results, r.Conversation.Messages
}

// result returns the last tool result of a prompt.
func result(p *llm.Prompt) *llm.ToolResultPart {
	for i := len(p.Messages) - 1; i >= 0; i-- {
		if r, ok := p.Messages[i].(*llm.Request); ok {
			for _, part := range r.Parts {
				if r, ok := part.(*llm.ToolResultPart); ok {
					return r
				}
			}
		}
	}
	return &llm.ToolResultPart{}
}

func TestRead(t *testing.T) {
	dir := t.TempDir()
	long := strings.Repeat("ü", 3000)
	put(t, dir, map[string]string{
		"a.txt": "one\ntwo\nthree\nfour\n", "empty": "", "crlf": "a\r\nb\r\n", "bom": "\uFEFFx\n", "long": long + "\nend", "many": strings.Repeat("line\n", 3000),
		"bin": "\x7fELF\x00\x01\x02", "latin": "gr\xfc\xdfe\n", "sub/x": "", "pic.png": "\x89PNG\r\n\x1a\nxxxx", "doc.pdf": "%PDF-1.7 x", "w.webp": "RIFFxxxxWEBPxx", "big.png": "\x89PNG\r\n\x1a\n" + strings.Repeat("x", 5<<20),
	})
	must(t, os.WriteFile(dir+"/huge", bytes.Repeat([]byte("0123456789\n"), 1_100_000), 0o644))
	must(t, os.WriteFile(dir+"/hugebin", make([]byte, 11<<20), 0o644))
	exec.Command("mkfifo", dir+"/fifo").Run() // opening it would block
	_, h := play(t, &workspace.Local{Dir: dir}, files.Options{}, []step{
		{"read_file", args{"path": "a.txt"}, []string{"success      1\tone\n     2\ttwo\n     3\tthree\n     4\tfour\n", "!Lines"}, nil},
		{"read_file", args{"path": "a.txt", "offset": 2, "limit": 2}, []string{"     2\ttwo\n     3\tthree\n\n(Lines 2 to 3 of 4. Read on with offset 4.)", "!one", "!four\n"}, nil},
		{"read_file", args{"path": "a.txt", "offset": 4, "limit": 9223372036854775807}, []string{"     4\tfour\n\n(Lines 4 to 4, the end of the file.)"}, nil},
		{"read_file", args{"path": "a.txt", "offset": 5}, []string{"failed", "only 4 lines"}, nil},
		{"read_file", args{"path": "a.txt", "offset": -5, "limit": -1}, []string{"     1\tone"}, nil},
		{"read_file", args{"path": "empty"}, []string{"file is empty"}, nil},
		{"read_file", args{"path": "crlf"}, []string{"     1\ta\n     2\tb\n", "CRLF"}, nil},
		{"read_file", args{"path": "bom"}, []string{"     1\tx\n"}, nil},
		{"read_file", args{"path": "latin"}, []string{"gr\uFFFDe"}, nil},
		{"read_file", args{"path": "long"}, []string{"ü… (this line has 3000 characters", "     2\tend"}, nil},
		{"read_file", args{"path": "many"}, []string{"  2000\tline\n\n(Lines 1 to 2000 of 3000. Read on with offset 2001.)"}, nil},
		{"read_file", args{"path": "huge"}, []string{"not shown", "12.1 MB", "offset and limit"}, nil},
		{"read_file", args{"path": "huge", "offset": 1_000_000, "limit": 2}, []string{"1000000\t0123456789\n1000001\t0123456789\n\n(Lines 1000000 to 1000001 of a file of 12.1 MB. Read on with offset 1000002.)"}, nil},
		{"read_file", args{"path": "huge", "offset": 1_099_999}, []string{"1100000\t0123456789\n\n(Lines 1099999 to 1100000, the end of the file.)"}, nil},
		{"read_file", args{"path": "huge", "offset": 1_100_001}, []string{"failed", "fewer than 1100001 lines"}, nil},
		{"read_file", args{"path": "huge", "offset": 1}, []string{"  2000\t0123456789\n", "offset 2001"}, nil},
		{"read_file", args{"path": "hugebin", "offset": 1}, []string{"binary, 11.5 MB"}, nil},
		{"read_file", args{"path": "bin"}, []string{"bin is not shown (binary, 7 bytes)", "7f454c46000102"}, nil},
		{"read_file", args{"path": "pic.png"}, []string{"pic.png (image/png, 12 bytes)"}, nil},
		{"read_file", args{"path": "doc.pdf"}, []string{"application/pdf"}, nil},
		{"read_file", args{"path": "w.webp"}, []string{"image/webp"}, nil},
		{"read_file", args{"path": "big.png"}, []string{"big.png is not shown (image/png, 5.2 MB)"}, nil},
		{"read_file", args{"path": "sub"}, []string{"failed", "Use list_files"}, nil},
		{"read_file", args{"path": "none"}, []string{"failed none does not exist."}, nil},
		{"read_file", args{"path": "/etc/passwd"}, []string{"failed", "outside of the workspace"}, nil},
		{"read_file", args{"path": "../x"}, []string{"failed", "outside of the workspace"}, nil},
		{"read_file", args{"path": "a\x00b"}, []string{"failed", `"a\x00b"`}, nil},
		{"read_file", args{"path": "fifo"}, []string{"failed", "fifo"}, nil},
		{"read_file", args{"path": ""}, []string{"failed"}, nil},
	})
	media := 0
	for _, m := range h {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				if r, ok := p.(*llm.ToolResultPart); ok && len(r.Files) == 1 && len(r.Files[0].Data) > 0 && r.Files[0].Name != "" {
					media++
				}
			}
		}
	}
	if media != 3 {
		t.Errorf("%d files for the model", media)
	}
}

// A model that does not see images is not sent any.
func TestReadMediaTextModel(t *testing.T) {
	ws := &workspace.Memory{}
	must(t, ws.WriteFile(t.Context(), "a.gif", []byte("GIF89a..."), 0o644))
	m := agenttest.Script(agenttest.Call("read_file", `{"path":"a.gif"}`), agenttest.Text("ok"))
	m.ModelInfo.Profile = agenttest.Profile()
	m.ModelInfo.Profile.InputTypes = []string{"audio/"}
	a, err := agent.New[string](m, files.New(ws, files.Options{}))
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	must(t, err)
	if r := result(m.Prompts()[1]); len(r.Files) > 0 || !strings.Contains(r.Text, "a.gif is not shown (image/gif, 9 bytes)") {
		t.Errorf("%+v", r)
	}
}

func TestWrite(t *testing.T) {
	dir := t.TempDir()
	put(t, dir, map[string]string{"old": "old\n", "many": strings.Repeat("line\n", 3000), "crlf": "a\r\n", "empty": "", "bin": "\x00", "d/x": ""})
	must(t, os.WriteFile(dir+"/huge", make([]byte, 11<<20), 0o644))
	must(t, os.Chmod(dir+"/old", 0o755))
	var events []string
	play(t, &workspace.Local{Dir: dir}, files.Options{NoReminders: true}, []step{
		{"write_file", args{"path": "new/dir/file", "content": "a\nb"}, []string{"success Created new/dir/file (lines: 2)."}, nil},
		{"write_file", args{"path": "new/dir/file", "content": "c\n"}, []string{"success Changed new/dir/file (lines: 1)."}, nil},
		{"write_file", args{"path": "new/dir/file", "content": "c\n"}, []string{"already has these contents"}, nil},
		{"write_file", args{"path": "old", "content": "new"}, []string{"failed", "have not read it"}, nil},
		{"read_file", args{"path": "old"}, nil, nil},
		{"write_file", args{"path": "old", "content": "new"}, []string{"failed", "old has changed since you read it"}, func() { put(t, dir, map[string]string{"old": "theirs"}) }},
		{"read_file", args{"path": "old"}, nil, nil},
		{"write_file", args{"path": "./d/../old", "content": "mine"}, []string{"success"}, nil},
		{"read_file", args{"path": "many"}, nil, nil},
		{"write_file", args{"path": "many", "content": "x"}, []string{"failed", "read only a part"}, nil},
		{"read_file", args{"path": "many", "offset": 2500}, nil, nil},
		{"write_file", args{"path": "many", "content": "x"}, []string{"failed", "read only a part"}, nil},
		{"read_file", args{"path": "many", "offset": 2001}, nil, nil},
		{"write_file", args{"path": "many", "content": "x"}, []string{"success"}, nil},
		{"read_file", args{"path": "crlf"}, nil, nil},
		{"write_file", args{"path": "crlf", "content": "a\nb\n"}, []string{"success", "ended with CRLF before"}, nil},
		{"write_file", args{"path": "empty", "content": "x"}, []string{"success"}, nil},
		{"write_file", args{"path": "d", "content": "x"}, []string{"failed", "not a regular file"}, nil},
		{"write_file", args{"path": "old/x", "content": "x"}, []string{"failed"}, nil},
		{"write_file", args{"path": "huge", "content": "x"}, []string{"failed", "larger than 10.5 MB"}, nil},
		{"write_file", args{"path": "../x", "content": "x"}, []string{"failed", "outside"}, nil},
	}, agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if c, ok := ev.(*files.Changed); ok {
			events = append(events, c.EventKind()+" "+c.Action+" "+c.Path+"\n"+c.Diff)
		}
	}))
	if s := get(t, dir, "old"); s != "mine" {
		t.Errorf("old: %q", s)
	}
	if info, _ := os.Stat(dir + "/old"); info.Mode().Perm() != 0o755 {
		t.Errorf("mode: %v", info.Mode())
	}
	if len(events) != 6 || events[0] != "file_changed created new/dir/file\n--- /dev/null\n+++ new/dir/file\n@@ -0,0 +1,2 @@\n+a\n+b\n\\ No newline at end of file\n" ||
		events[1] != "file_changed changed new/dir/file\n--- new/dir/file\n+++ new/dir/file\n@@ -1,2 +1,1 @@\n-a\n-b\n\\ No newline at end of file\n+c\n" {
		t.Errorf("%d events: %.300q", len(events), events)
	}
}

func TestEdit(t *testing.T) {
	dir := t.TempDir()
	code := "func a() {\n\treturn 1\n}\n\nfunc b() {\n\treturn 1\n}\n// “quoted” – text\n"
	put(t, dir, map[string]string{"a.go": code, "crlf": "one\r\ntwo\r\nthree\r\n", "mixed": "one\r\ntwo\r\nthree\n", "latin": "gr\xfc\xdfe\nx\n", "bin": "a\x00b", "stale": "a\nb\nc\n", "many": strings.Repeat("x\n", 10), "bom": "\uFEFFa\nb\n"})
	one := func(old, new string) args {
		return args{"path": "a.go", "edits": []any{args{"old_text": old, "new_text": new}}}
	}
	in := func(path, old, new string) args { a := one(old, new); a["path"] = path; return a }
	play(t, &workspace.Local{Dir: dir}, files.Options{NoReminders: true}, []step{
		{"edit_file", one("func a() {\n\treturn 1", "func a() {\n\treturn 2"), []string{"success Replaced a passage of a.go."}, nil},
		{"edit_file", one("\treturn 3", "x"), []string{"failed old_text was not found. Read the file again. a.go was not changed."}, nil},
		{"edit_file", one("}\n", "x"), []string{"failed", "occurs 2 times, in the lines 3, 7.", "replace_all"}, nil},
		{"edit_file", one("func a() {\n    return 2\n}", "x"), []string{"failed", "only differs in white space", "     1\tfunc a() {\n     2\t\treturn 2\n     3\t}\n"}, nil},
		{"edit_file", one("// \"quoted\" - text", "x"), []string{"failed", "quotation marks", "     8\t// “quoted” – text"}, nil},
		{"edit_file", one("     1\tfunc a() {\n     2\t\treturn 2", "x"), []string{"failed", "contains the line numbers"}, nil},
		{"edit_file", one("func b() {\n\treturn 7\n}", "x"), []string{"failed", "Its first 1 lines are there", "     6\t\treturn 1\n"}, nil},
		{"edit_file", one("nothing like it", "func a() {\n\treturn 2"), []string{"failed", "new_text is already there"}, nil},
		{"edit_file", one("\n\n\n\n\n", "x"), []string{"failed old_text was not found."}, nil},
		{"edit_file", one("", "x"), []string{"retried", "edit 1: old_text is empty"}, nil},
		{"edit_file", one("a", "a"), []string{"retried", "are the same"}, nil},
		{"edit_file", args{"path": "a.go", "edits": []any{}}, []string{"retried", "edits is empty"}, nil},
		{"edit_file", args{"path": "a.go", "edits": []any{args{"old_text": "func b", "new_text": "func c"}, args{"old_text": "func b", "new_text": "x"}}}, []string{"failed Edit 2: "}, nil},
		{"edit_file", args{"path": "a.go", "edits": []any{args{"old_text": "func b", "new_text": "func c"}, args{"old_text": "func c", "new_text": "func b"}}}, []string{"failed", "cancel each other out"}, nil},
		{"edit_file", args{"path": "a.go", "edits": []any{args{"old_text": "func b", "new_text": "func c"}, args{"old_text": "func c()", "new_text": "func d()"}, args{"old_text": "return", "new_text": "yield", "replace_all": true}}}, []string{"success Replaced 4 passages"}, nil},
		{"edit_file", in("crlf", "one\ntwo", "1\n2\n2b"), []string{"success"}, nil},
		{"edit_file", in("mixed", "one\ntwo\n", "1\n"), []string{"success"}, nil},
		{"edit_file", in("mixed", "three\n", "3\n"), []string{"success"}, nil},
		{"edit_file", in("bom", "a\n", "c\n"), []string{"success"}, nil},
		{"edit_file", in("latin", "x\n", "y\n"), []string{"success"}, nil},
		{"edit_file", in("latin", "gr\uFFFDe", "y"), []string{"failed", "stands for bytes"}, nil},
		{"edit_file", in("bin", "a", "b"), []string{"failed", "not a text file"}, nil},
		{"edit_file", in("none", "a", "b"), []string{"failed none does not exist."}, nil},
		{"edit_file", in("many", "x", "y"), []string{"failed", "occurs 10 times, in the lines 1, 2, 3, 4, 5 and others"}, nil},
		{"read_file", args{"path": "stale"}, nil, nil},
		{"edit_file", in("stale", "b", "x"), []string{"failed", "The file has changed since you read it. stale was not changed."}, func() { put(t, dir, map[string]string{"stale": "a\nc\n"}) }},
		{"edit_file", in("stale", "c", "d"), []string{"success", "Something else in the file has changed"}, nil},
		{"write_file", args{"path": "stale", "content": "x"}, []string{"failed", "changed since you read it"}, nil},
		{"read_file", args{"path": "stale", "limit": 1}, nil, nil},
		{"edit_file", in("stale", "d", "e"), []string{"success", "!Something"}, nil},
		{"write_file", args{"path": "stale", "content": "x"}, []string{"failed", "only a part"}, nil},
		{"read_file", args{"path": "stale"}, nil, nil},
		{"edit_file", in("stale", "e", "f"), []string{"success"}, nil},
		{"write_file", args{"path": "stale", "content": "x"}, []string{"success"}, nil},
	}, agent.ToolRetries(5))
	for name, want := range map[string]string{
		"a.go": "func a() {\n\tyield 2\n}\n\nfunc d() {\n\tyield 1\n}\n// “quoted” – text\n",
		"crlf": "1\r\n2\r\n2b\r\nthree\r\n", "mixed": "1\r\n3\n", "latin": "gr\xfc\xdfe\ny\n", "bom": "\uFEFFc\nb\n",
	} {
		if got := get(t, dir, name); got != want {
			t.Errorf("%s: %q", name, got)
		}
	}
}

func TestMoveAndDelete(t *testing.T) {
	dir := t.TempDir()
	put(t, dir, map[string]string{"a": "a\n", "d/b": "b", "d/e/c": "c", "conf/app/.env": "", "conf/.git/x": "", "p/key.txt": "", "stale": "1", "target": "t"})
	must(t, os.Symlink("target", dir+"/link"))
	must(t, os.Symlink("p/key.txt", dir+"/keylink"))
	must(t, os.MkdirAll(dir+"/empty", 0o755))
	play(t, &workspace.Local{Dir: dir}, files.Options{Protected: []string{".env", ".git", "/q/key.txt"}, NoReminders: true}, []step{
		{"read_file", args{"path": "a"}, nil, nil},
		{"read_file", args{"path": "d/b"}, nil, nil},
		{"move_file", args{"from": "a", "to": "x/y"}, []string{"success Moved a to x/y."}, nil},
		{"write_file", args{"path": "x/y", "content": "z"}, []string{"success"}, nil},
		{"move_file", args{"from": "x/y", "to": "d/b"}, []string{"failed d/b already exists."}, nil},
		{"move_file", args{"from": "d", "to": "f"}, []string{"success"}, nil},
		{"write_file", args{"path": "f/b", "content": "z"}, []string{"success"}, nil},
		{"write_file", args{"path": "f/e/c", "content": "z"}, []string{"failed"}, nil},
		{"move_file", args{"from": "none", "to": "g"}, []string{"failed none does not exist."}, nil},
		{"move_file", args{"from": "f", "to": "f/g"}, []string{"failed"}, nil},
		{"move_file", args{"from": "conf", "to": "g"}, []string{"failed", "contains protected files"}, nil},
		{"move_file", args{"from": "p", "to": "q"}, []string{"failed", "contains protected files"}, nil},
		{"move_file", args{"from": "f/b", "to": ".git/hooks/b"}, []string{"failed", "protected"}, nil},
		{"move_file", args{"from": "conf/app/.env", "to": "env"}, []string{"failed", "protected"}, nil},
		{"move_file", args{"from": ".", "to": "env"}, []string{"failed", "cannot be moved"}, nil},
		{"move_file", args{"from": "f", "to": "../f"}, []string{"failed", "outside"}, nil},
		{"delete_file", args{"path": "link"}, []string{"success Deleted link."}, nil},
		{"delete_file", args{"path": "empty/"}, []string{"success"}, nil},
		{"delete_file", args{"path": "f"}, []string{"failed f is not empty."}, nil},
		{"delete_file", args{"path": "conf/app/.ENV"}, []string{"failed", "protected"}, nil},
		{"delete_file", args{"path": ".."}, []string{"failed", "cannot be"}, nil},
		{"delete_file", args{"path": "nothing"}, []string{"failed nothing does not exist."}, nil},
		{"read_file", args{"path": "stale"}, nil, nil},
		{"delete_file", args{"path": "stale"}, []string{"failed", "changed since"}, func() { put(t, dir, map[string]string{"stale": "2"}) }},
		{"read_file", args{"path": "stale"}, nil, nil},
		{"delete_file", args{"path": "stale"}, []string{"success"}, nil},
	})
	if s := get(t, dir, "target"); s != "t" {
		t.Errorf("the target of the link: %q", s)
	}
	for _, gone := range []string{"link", "empty", "stale", "a", "d"} {
		if _, err := os.Lstat(dir + "/" + gone); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("%s: %v", gone, err)
		}
	}
}

// Protection must not depend on how a file is named.
func TestProtected(t *testing.T) {
	dir := t.TempDir()
	put(t, dir, map[string]string{".git/config": "g", ".env": "s", ".env.example": "e", "sub/.git/HEAD": "h", "keys/a.pem": "k", "hidden/x": "h", "a/hidden.txt": "h", "ok": "ok"})
	for link, target := range map[string]string{"g": ".git", "e": ".env", "h": "hidden", "loop": "loop"} {
		must(t, os.Symlink(target, dir+"/"+link))
	}
	var steps []step
	for _, path := range []string{".git/config", ".git/hooks/pre-commit", ".GIT/config", "g/config", "g/new", ".env", "e", "./sub/../.env", dir + "/.env", ".Env", ".env.local", "sub/.git/HEAD", "keys/a.pem", "secrets.json"} {
		steps = append(steps,
			step{"write_file", args{"path": path, "content": "x"}, []string{"failed", "protected"}, nil},
			step{"edit_file", args{"path": path, "edits": []any{args{"old_text": "g", "new_text": "x"}}}, []string{"failed", "protected"}, nil})
	}
	for _, path := range []string{"hidden/x", "h/x", "hidden", "a/hidden.txt", "a/HIDDEN.txt", "hidden/new"} {
		steps = append(steps,
			step{"read_file", args{"path": path}, []string{"failed", "not available"}, nil},
			step{"write_file", args{"path": path, "content": "x"}, []string{"failed", "not available"}, nil},
			step{"delete_file", args{"path": path}, []string{"failed", "not available"}, nil})
	}
	steps = append(steps,
		step{"read_file", args{"path": ".env"}, []string{"success"}, nil},
		step{"read_file", args{"path": "loop"}, []string{"failed"}, nil},
		step{"list_files", args{}, []string{"!hidden", ".git/", "e (symbolic link)", "ok (2 bytes)"}, nil},
		step{"list_files", args{"path": "hidden"}, []string{"failed", "not available"}, nil},
		step{"list_files", args{"depth": 5}, []string{"!hidden", "!.git/"}, nil},
		step{"find_files", args{"pattern": "**", "include_ignored": true}, []string{"!hidden", "!HEAD"}, nil},
		step{"grep", args{"pattern": "^h$", "include_ignored": true}, []string{"Nothing matches"}, nil},
		step{"write_file", args{"path": ".env.example", "content": "x"}, []string{"failed", "not read"}, nil},
	)
	play(t, &workspace.Local{Dir: dir}, files.Options{Hidden: []string{"hidden", "hidden.txt"}}, steps)
	play(t, &workspace.Local{Dir: dir}, files.Options{Protected: []string{}}, []step{
		{"edit_file", args{"path": ".env", "edits": []any{args{"old_text": "s", "new_text": "x"}}}, []string{"success"}, nil},
	})
}

func TestList(t *testing.T) {
	ws := &workspace.Memory{}
	for name, data := range map[string]string{"b.txt": "123", "a/x/deep": "", "a/y": "", "a-b": "", "node_modules/m/index.js": "", ".gitignore": "node_modules/\n", "odd\nname": ""} {
		must(t, ws.WriteFile(t.Context(), name, []byte(data), 0o644))
	}
	must(t, ws.Mkdir(t.Context(), "none"))
	many := &workspace.Memory{}
	for i := range 1005 {
		must(t, many.WriteFile(t.Context(), fmt.Sprintf("f%04d", i), nil, 0o644))
	}
	play(t, ws, files.Options{}, []step{
		{"list_files", args{}, []string{"success .gitignore (14 bytes)\na/\na-b (0 bytes)\nb.txt (3 bytes)\nnode_modules/\nnone/\n\"odd\\nname\" (0 bytes)\n"}, nil},
		{"list_files", args{"path": "a", "depth": 2}, []string{"success a/x/\na/x/deep (0 bytes)\na/y (0 bytes)\n"}, nil},
		{"list_files", args{"depth": 2}, []string{"a/x/\n", "!deep", "!node_modules"}, nil},
		{"list_files", args{"path": "none"}, []string{"is empty"}, nil},
		{"list_files", args{"path": "b.txt"}, []string{"failed b.txt is not a directory."}, nil},
		{"list_files", args{"path": "x"}, []string{"failed x does not exist."}, nil},
		{"list_files", args{"path": "/etc"}, []string{"failed", "outside"}, nil},
	})
	play(t, many, files.Options{}, []step{
		{"list_files", args{}, []string{"f0999", "!f1000", "There are more entries. Be more specific, or read on with skip 1000."}, nil},
		{"list_files", args{"skip": 1000}, []string{"!f0999", "f1000", "f1004", "!more"}, nil},
		{"list_files", args{"skip": 2000}, []string{"There are only 1005 entries."}, nil},
	})
}

func TestFind(t *testing.T) {
	ws := &workspace.Memory{}
	for name, data := range map[string]string{
		"main.go": "", "src/a.go": "", "src/a_test.go": "", "src/deep/b.go": "", "src/gen/c.go": "", "vendor/v.go": "", "src/.gitignore": "gen/\n!keep.log\n", ".gitignore": "vendor\n*.log\n",
		"x.log": "", "src/keep.log": "", "src/deep/keep.log": "", ".github/ci.yml": "", ".git/x.go": "",
	} {
		must(t, ws.WriteFile(t.Context(), name, []byte(data), 0o644))
	}
	play(t, ws, files.Options{}, []step{
		{"find_files", args{"pattern": "*.go"}, []string{"success main.go\nsrc/a.go\nsrc/a_test.go\nsrc/deep/b.go\n", "!vendor", "!gen", "!.git/"}, nil},
		{"find_files", args{"pattern": "src/*.go"}, []string{"success src/a.go\nsrc/a_test.go\n", "!deep"}, nil},
		{"find_files", args{"pattern": "./src/**/*.go"}, []string{"src/a.go", "src/deep/b.go"}, nil},
		{"find_files", args{"pattern": "deep/"}, []string{"success src/deep/\n"}, nil},
		{"find_files", args{"pattern": "*.go", "path": "src/deep"}, []string{"success src/deep/b.go\n"}, nil},
		{"find_files", args{"pattern": "*.log"}, []string{"success src/deep/keep.log\nsrc/keep.log\n"}, nil},
		{"find_files", args{"pattern": "*.log", "path": "src/deep"}, []string{"src/deep/keep.log"}, nil},
		{"find_files", args{"pattern": "v.go"}, []string{"No files match. Files that git ignores were left out"}, nil},
		{"find_files", args{"pattern": "v.go", "include_ignored": true}, []string{"success vendor/v.go\n"}, nil},
		{"find_files", args{"pattern": "*.go", "path": "vendor"}, []string{"success vendor/v.go\n"}, nil},
		{"find_files", args{"pattern": "*.yml"}, []string{".github/ci.yml"}, nil},
		{"find_files", args{"pattern": "*.{yml,log}", "include_ignored": true, "skip": 2}, []string{"success src/keep.log\nx.log\n"}, nil},
		{"find_files", args{"pattern": "[a"}, []string{"retried", "not a valid glob"}, nil},
		{"find_files", args{"pattern": "/"}, []string{"retried", "not a valid glob"}, nil},
	})
}

func TestGrep(t *testing.T) {
	dir := t.TempDir()
	put(t, dir, map[string]string{
		"a.go": "one\ntwo func x\nthree\nfour\nfive func y\nsix\r\nseven\n", "sub/b.txt": "FUNC z\nend func", "bin": "func\x00", "ignored.txt": "func", ".gitignore": "ignored.txt\n", ".git/x": "func",
		"long": strings.Repeat("ä", 1000) + "func" + strings.Repeat("ö", 1000),
	})
	must(t, os.Symlink("a.go", dir+"/link"))
	must(t, os.WriteFile(dir+"/huge", bytes.Repeat([]byte("func\n"), 2_200_000), 0o644))
	must(t, os.WriteFile(dir+"/locked", []byte("func"), 0o000))
	must(t, os.Mkdir(dir+"/nodir", 0o000))
	many := t.TempDir()
	put(t, many, map[string]string{"m": strings.Repeat("func\n", 205)})
	steps := []step{
		{"grep", args{"pattern": "func"}, []string{"success a.go:2:two func x\na.go:5:five func y\n", "sub/b.txt:2:end func\n", "!FUNC", "!bin", "!ignored", "!link", "!.git", "huge: was not searched because it is larger than 10.5 MB"}, nil},
		{"grep", args{"pattern": "^func", "ignore_case": true, "glob": "*.txt"}, []string{"success sub/b.txt:1:FUNC z\n", "!a.go"}, nil},
		{"grep", args{"pattern": "func x$|seven", "context": 1, "path": "a.go"}, []string{"success a.go-1-one\na.go:2:two func x\na.go-3-three\n--\na.go-6-six\na.go:7:seven\n"}, nil},
		{"grep", args{"pattern": "one|three", "context": 1, "path": "a.go"}, []string{"success a.go:1:one\na.go-2-two func x\na.go:3:three\na.go-4-four\n", "!--"}, nil},
		{"grep", args{"pattern": "func", "names_only": true}, []string{"a.go (2)\n", "sub/b.txt (1)\n"}, nil},
		{"grep", args{"pattern": "six$"}, []string{"a.go:6:six\n"}, nil},
		{"grep", args{"pattern": "func", "path": "long"}, []string{"long:1:…ä", "func", "ö…", "!\uFFFD"}, nil},
		{"grep", args{"pattern": "func", "path": "ignored.txt"}, []string{"ignored.txt:1:func"}, nil},
		{"grep", args{"pattern": "xyz"}, []string{"success Nothing matches.", "Files that git ignores were left out"}, nil},
		{"grep", args{"pattern": "(func"}, []string{"retried", "RE2"}, nil},
		{"grep", args{"pattern": "a", "glob": "[a"}, []string{"retried", "glob"}, nil},
		{"grep", args{"pattern": "a", "path": "none"}, []string{"failed none does not exist."}, nil},
		{"grep", args{"pattern": "a", "path": ".."}, []string{"failed", "outside"}, nil},
	}
	if os.Getuid() != 0 {
		steps[0].want = append(steps[0].want, "locked: could not be read", "nodir")
		steps = append(steps, step{"grep", args{"pattern": "a", "path": "nodir"}, []string{"failed nodir"}, nil},
			step{"grep", args{"pattern": "a", "path": "locked"}, []string{"Nothing matches.", "locked: could not be read"}, nil})
	}
	texts, _ := play(t, &workspace.Local{Dir: dir}, files.Options{}, steps, agent.ToolRetries(3))
	if len(texts[6]) > 1000 {
		t.Errorf("a long line has %d bytes", len(texts[6]))
	}
	play(t, &workspace.Local{Dir: many}, files.Options{}, []step{
		{"grep", args{"pattern": "func"}, []string{"m:200:func\n\n(There are more matching lines. Be more specific, or read on with skip 200.)"}, nil},
		{"grep", args{"pattern": "func", "skip": 200}, []string{"success m:201:func\n", "m:205:func", "!more"}, nil},
	})
	play(t, &workspace.Local{Dir: many}, files.Options{MaxBytes: 100, MaxLines: 3}, []step{
		{"grep", args{"pattern": "func"}, []string{"read on with skip 11"}, nil},
		{"read_file", args{"path": "m"}, []string{"Lines 1 to 3 of 205"}, nil},
	})
}

func TestReadOnly(t *testing.T) {
	m := agenttest.Script(agenttest.Text("ok"))
	a, err := agent.New[string](m, files.New(&workspace.Memory{}, files.Options{ReadOnly: true}))
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	must(t, err)
	var names []string
	for _, s := range m.Prompts()[0].Tools {
		names = append(names, s.Name)
	}
	if s := strings.Join(names, " "); s != "read_file list_files find_files grep" {
		t.Error(s)
	}
}

func TestKinds(t *testing.T) {
	want := map[string]tool.Kind{"read_file": tool.Reads, "list_files": tool.Reads, "find_files": tool.Searches, "grep": tool.Searches, "write_file": tool.Edits, "edit_file": tool.Edits, "move_file": tool.Edits, "delete_file": tool.Edits}
	m := agenttest.Script(agenttest.Text("ok"))
	a, err := agent.New[string](m, files.New(&workspace.Memory{}, files.Options{}), agent.Use(agent.Hooks{Tools: func(_ context.Context, tools []tool.Tool) ([]tool.Tool, error) {
		for _, x := range tools {
			if x.Kind != want[x.Name] {
				t.Errorf("%s: %q", x.Name, x.Kind)
			}
			delete(want, x.Name)
		}
		return tools, nil
	}}))
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	if err != nil || len(want) > 0 {
		t.Error(err, want)
	}
}

func TestReminder(t *testing.T) {
	dir := t.TempDir()
	put(t, dir, map[string]string{"a": "1", "b": "1", "c": "1"})
	edit := func(files map[string]string) func() { return func() { put(t, dir, files) } }
	_, h := play(t, &workspace.Local{Dir: dir}, files.Options{}, []step{
		{"read_file", args{"path": "a"}, nil, nil},
		{"read_file", args{"path": "b"}, nil, nil},
		{"read_file", args{"path": "c"}, nil, edit(map[string]string{"a": "2"})},
		{"read_file", args{"path": "a"}, nil, func() { os.Remove(dir + "/b") }},
		{"write_file", args{"path": "c", "content": "2"}, nil, nil},
		{"write_file", args{"path": "b", "content": "2"}, nil, nil},
		{"read_file", args{"path": "a"}, nil, nil},
	})
	var told []string
	for _, m := range h {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				if c, ok := p.(*llm.ContextPart); ok {
					_, files, _ := strings.Cut(c.Text, ":\n")
					told = append(told, files)
				}
			}
		}
	}
	if want := []string{"- a", "- b (deleted)", ""}; fmt.Sprintf("%q", told) != fmt.Sprintf("%q", want) {
		t.Errorf("%q", told)
	}
}

// What the model has read counts in later runs too, also when the conversation
// has been stored.
func TestLaterRun(t *testing.T) {
	ws := &workspace.Memory{}
	must(t, ws.WriteFile(t.Context(), "a", []byte("1"), 0o644))
	must(t, ws.WriteFile(t.Context(), "b", []byte("1"), 0o644))
	read := step{"read_file", args{"path": "a"}, nil, nil}
	_, h := play(t, ws, files.Options{}, []step{read, {"move_file", args{"from": "a", "to": "c"}, []string{"success"}, nil}})
	data, err := json.Marshal(h)
	must(t, err)
	var stored llm.History
	must(t, json.Unmarshal(data, &stored))
	play(t, ws, files.Options{}, []step{
		{"write_file", args{"path": "c", "content": "2"}, []string{"success"}, nil},
		{"write_file", args{"path": "b", "content": "2"}, []string{"failed", "not read"}, nil},
	}, agent.History(stored))
}

// A workflow that is repeated does not call the tools again, but still knows
// what the model has read.
func TestInWorkflow(t *testing.T) {
	ws := &workspace.Memory{}
	must(t, ws.WriteFile(t.Context(), "a", []byte("1"), 0o644))
	m := agenttest.Script(
		agenttest.Call("read_file", `{"path":"a"}`),
		func(context.Context, *llm.Prompt) (*llm.Response, error) { return nil, errors.New("crash") },
		agenttest.Call("write_file", `{"path":"a","content":"2"}`),
		agenttest.Call("write_file", `{"path":"a","content":"3"}`),
		agenttest.Text("ok"),
	)
	a, err := agent.New[string](m, files.New(ws, files.Options{}), durable.Agent())
	must(t, err)
	e := &durable.Engine{Store: &store.Memory{}}
	flow := e.Workflow("work", func(ctx context.Context, in string) (string, error) {
		_, err := a.Run(ctx, in)
		return "", err
	})
	if _, err := flow.Run(t.Context(), "1", "Go."); err == nil {
		t.Fatal("expected a crash")
	}
	must(t, e.Restart(t.Context(), "1"))
	_, err = flow.Run(t.Context(), "1", "Go.")
	must(t, err)
	if data, _ := workspace.ReadFile(t.Context(), ws, "a", 10); string(data) != "3" {
		t.Errorf("%q", data)
	}
	for _, p := range m.Prompts() {
		data, _ := json.Marshal(p.Messages)
		if strings.Contains(string(data), "have changed since") {
			t.Errorf("a reminder: %s", data)
		}
	}
}

func TestApprove(t *testing.T) {
	dir := t.TempDir()
	put(t, dir, map[string]string{"a": "1\n2\n"})
	ws := &workspace.Local{Dir: dir}
	m := agenttest.Script(
		agenttest.Call("read_file", `{"path":"a"}`),
		agenttest.Call("edit_file", `{"path":"a","edits":[{"old_text":"9","new_text":"3"}]}`),
		agenttest.Call("edit_file", `{"path":"a","edits":[{"old_text":"2","new_text":"3"}]}`),
		agenttest.Text("ok"),
	)
	a, err := agent.New[string](m, files.New(ws, files.Options{Approve: files.Changes}))
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(p.Calls) != 1 || p.Calls[0].Meta["path"] != "a" || p.Calls[0].Meta["diff"] != "--- a\n+++ a\n@@ -1,2 +1,2 @@\n 1\n-2\n+3\n" {
		t.Fatalf("%v %+v", err, p)
	}
	if s := get(t, dir, "a"); s != "1\n2\n" {
		t.Errorf("changed without consent: %q", s)
	}
	_, err = a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	must(t, err)
	if s := get(t, dir, "a"); s != "1\n3\n" {
		t.Errorf("not changed after the approval: %q", s)
	}

	// Reading can need consent as well.
	m = agenttest.Script(agenttest.Call("read_file", `{"path":"a"}`))
	always := func(context.Context, tool.Tool, jsontext.Value) bool { return true }
	a, err = agent.New[string](m, files.New(ws, files.Options{Approve: always}))
	must(t, err)
	if _, err = a.Run(t.Context(), "Go."); err == nil {
		t.Error("read without consent")
	}

	for call, meta := range map[string]string{
		`write_file {"path":"n","content":"x\n"}`: "--- /dev/null\n+++ n\n@@ -0,0 +1,1 @@\n+x\n",
		`delete_file {"path":"a"}`:                "--- a\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-1\n-3\n",
		`move_file {"from":"a","to":"b"}`:         "rename from a\nrename to b\n",
	} {
		name, in, _ := strings.Cut(call, " ")
		a, err := agent.New[string](agenttest.Script(agenttest.Call(name, in)), files.New(ws, files.Options{Approve: files.Changes}))
		must(t, err)
		_, err = a.Run(t.Context(), "Go.")
		if p, ok := errors.AsType[*agent.Paused](err); !ok || p.Calls[0].Meta["diff"] != meta {
			t.Errorf("%s: %v %+v", call, err, p)
		}
	}
}

// The run ends when the workspace is gone. The model could do nothing about it.
func TestUnavailable(t *testing.T) {
	for _, call := range []string{`read_file {"path":"a"}`, `grep {"pattern":"a"}`, `write_file {"path":"a","content":""}`, `list_files {}`, `delete_file {"path":"a"}`} {
		name, in, _ := strings.Cut(call, " ")
		a, err := agent.New[string](agenttest.Script(agenttest.Call(name, in)), files.New(&workspace.Local{Dir: t.TempDir() + "/none"}, files.Options{}))
		must(t, err)
		if _, err := a.Run(t.Context(), "Go."); !errors.Is(err, workspace.ErrUnavailable) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestParallelCalls(t *testing.T) {
	ws := &workspace.Memory{}
	must(t, ws.WriteFile(t.Context(), "a", []byte(strings.Repeat("x\n", 0)+"0\n1\n2\n3\n4\n5\n6\n7\n8\n9\n"), 0o644))
	var parts []llm.ResponsePart
	for i := range 10 {
		call := agenttest.ToolCall("edit_file", fmt.Sprintf(`{"path":"a","edits":[{"old_text":"%d\n","new_text":"x\n"}]}`, i))
		call.CallID = fmt.Sprint(i)
		parts = append(parts, call)
	}
	a, err := agent.New[string](agenttest.Script(agenttest.Parts(parts...), agenttest.Text("ok")), files.New(ws, files.Options{}))
	must(t, err)
	_, err = a.Run(t.Context(), "Go.")
	must(t, err)
	if data, _ := workspace.ReadFile(t.Context(), ws, "a", 100); string(data) != strings.Repeat("x\n", 10) {
		t.Errorf("%q", data)
	}
}

func TestRegister(t *testing.T) {
	ws := &workspace.Memory{}
	must(t, ws.WriteFile(t.Context(), "a", []byte("1"), 0o644))
	reg := spec.New()
	files.Register(reg, ws)
	run := func(config string) error {
		s, err := spec.Parse([]byte(`{"use":[` + config + `]}`))
		must(t, err)
		opts, err := reg.Options(t.Context(), s)
		must(t, err)
		a, err := agent.New[string](agenttest.Script(agenttest.Call("delete_file", `{"path":"a"}`), agenttest.Text("ok")), opts...)
		must(t, err)
		_, err = a.Run(t.Context(), "Go.")
		return err
	}
	if _, ok := errors.AsType[*agent.Paused](run(`{"files":{"approve_changes":true}}`)); !ok {
		t.Error("no question")
	}
	must(t, run(`"files"`))
	if _, err := ws.Stat(t.Context(), "a"); !errors.Is(err, fs.ErrNotExist) {
		t.Error(err)
	}
}

// git must be able to apply what the diffs say.
func TestDiffApplies(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip(err)
	}
	line := func(n int) string { return fmt.Sprintf("line %d\n", n) }
	var base []string
	for i := range 60 {
		base = append(base, line(i))
	}
	change := func(edit func(lines []string) []string) string {
		return strings.Join(edit(append([]string{}, base...)), "")
	}
	before := strings.Join(base, "")
	for name, after := range map[string]string{
		"two hunks":     change(func(l []string) []string { l[5], l[50] = "a\n", "b\n"; return l }),
		"near":          change(func(l []string) []string { l[5], l[12] = "a\n", "b\n"; return l }),
		"seven between": change(func(l []string) []string { l[5], l[13] = "a\n", "b\n"; return l }),
		"start and end": change(func(l []string) []string { l[0], l[59] = "a\n", "b"; return l }),
		"inserted":      change(func(l []string) []string { return append(l[:20:20], append([]string{"x\n", "y\n"}, l[20:]...)...) }),
		"removed":       change(func(l []string) []string { return append(l[:20:20], l[30:]...) }),
		"appended":      before + "end",
		"moved":         change(func(l []string) []string { return append(l[10:20:20], append(l[:10:10], l[20:]...)...) }),
	} {
		dir := t.TempDir()
		put(t, dir, map[string]string{"f": before})
		_, err := exec.Command("git", "-C", dir, "init", "-q").CombinedOutput()
		must(t, err)
		var diff string
		play(t, &workspace.Local{Dir: dir}, files.Options{NoReminders: true}, []step{
			{"read_file", args{"path": "f"}, nil, nil}, {"write_file", args{"path": "f", "content": after}, []string{"success"}, nil},
		}, agent.OnEvent(func(_ context.Context, ev agent.Event) {
			if c, ok := ev.(*files.Changed); ok {
				diff = c.Diff
			}
		}))
		put(t, dir, map[string]string{"f": before})
		c := exec.Command("git", "apply", "-p0", "-")
		c.Dir, c.Stdin = dir, strings.NewReader(diff)
		if out, err := c.CombinedOutput(); err != nil || get(t, dir, "f") != after {
			t.Errorf("%s: %v %s\n%s", name, err, out, diff)
		}
	}
}
