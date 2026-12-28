// Package workspacetest checks implementations of [workspace.Workspace]:
//
//	func TestMine(t *testing.T) {
//		workspacetest.Run(t, func(t *testing.T) workspace.Workspace {
//			return &mine{dir: t.TempDir()}
//		})
//	}
package workspacetest

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"slices"
	"strings"
	"testing"
	"testing/fstest"
	"time"

	"github.com/ventrion/dachs/workspace"
)

// secret is an environment variable of the test that commands must not see.
const secret = "DACHS_TEST_SECRET"

// Run tests a workspace. open returns an empty one that can be written to. It
// is called for every subtest, also concurrently, and may clean up with
// t.Cleanup. Tests of commands are skipped if there are none.
func Run(t *testing.T, open func(t *testing.T) workspace.Workspace) {
	os.Setenv(secret, "secret") // t.Setenv would not let the caller run in parallel
	// The group makes Run wait for the subtests, which run in parallel because
	// every call can be slow.
	t.Run("Workspace", func(t *testing.T) { runAll(t, open) })
}

func runAll(t *testing.T, open func(t *testing.T) workspace.Workspace) {
	run := func(name string, test func(*testing.T, *space)) {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
			t.Cleanup(cancel)
			test(t, &space{t, open(t), ctx})
		})
	}
	command := func(name string, test func(*testing.T, *space)) {
		run(name, func(t *testing.T, s *space) {
			if info := s.info(); len(info.Shell) == 0 {
				if _, err := s.ws.Run(s.ctx, &workspace.Command{Args: []string{"true"}}); !errors.Is(err, errors.ErrUnsupported) {
					t.Errorf("Info names no shell, but Run returns %v instead of errors.ErrUnsupported", err)
				}
				t.Skip("no commands")
			}
			test(t, s)
		})
	}

	run("Files", files)
	run("Names", names)
	run("Errors", failures)
	run("Outside", outside)
	run("Remove", remove)
	run("Rename", rename)
	run("Large", large)
	run("Batch", batch)
	run("FS", asFS)
	run("Cancelled", cancelled)
	command("Links", links)
	command("SpecialFiles", specialFiles)
	command("Permissions", permissions)
	command("Commands", commands)
	command("Arguments", arguments)
	command("Environment", environment)
	command("Input", input)
	command("Conversation", conversation)
	command("Timeout", timeout)
	command("Grace", grace)
	command("NothingLeft", nothingLeft)
	command("Flood", flood)
	command("Concurrent", concurrent)
}

// space is a workspace whose methods fail the test when something goes wrong
// that is not what is tested.
type space struct {
	t   *testing.T
	ws  workspace.Workspace
	ctx context.Context
}

func (s *space) must(err error) {
	s.t.Helper()
	if err != nil {
		s.t.Fatal(err)
	}
}

func (s *space) info() *workspace.Info {
	s.t.Helper()
	info, err := s.ws.Info(s.ctx)
	s.must(err)
	return info
}

func (s *space) write(name, data string) {
	s.t.Helper()
	s.must(s.ws.WriteFile(s.ctx, name, []byte(data), 0o644))
}

func (s *space) read(name string) string {
	s.t.Helper()
	data, err := workspace.ReadFile(s.ctx, s.ws, name, 100<<20)
	s.must(err)
	return string(data)
}

func (s *space) list(name string) []string {
	s.t.Helper()
	entries, err := s.ws.ReadDir(s.ctx, name)
	s.must(err)
	out := []string{}
	for _, e := range entries {
		if e.IsDir() {
			out = append(out, e.Name()+"/")
		} else {
			out = append(out, e.Name())
		}
	}
	return out
}

// sh runs a line of shell code that has to succeed.
func (s *space) sh(line string) string {
	s.t.Helper()
	out, exit := s.try(&workspace.Command{Args: []string{"/bin/sh", "-c", line}})
	if exit != 0 {
		s.t.Fatalf("%s: status %d: %s", line, exit, out)
	}
	return out
}

func (s *space) try(c *workspace.Command) (string, int) {
	s.t.Helper()
	var out bytes.Buffer
	if c.Stdout == nil && c.Stderr == nil {
		c.Stdout, c.Stderr = &out, &out
	}
	exit, err := s.ws.Run(s.ctx, c)
	s.must(err)
	return out.String(), exit
}

func (s *space) equal(what string, got, want any) {
	s.t.Helper()
	if fmt.Sprintf("%#v", got) != fmt.Sprintf("%#v", want) {
		s.t.Errorf("%s: %.500q, want %.500q", what, fmt.Sprint(got), fmt.Sprint(want))
	}
}

func (s *space) fails(what string, err, want error) {
	s.t.Helper()
	if !errors.Is(err, want) {
		s.t.Errorf("%s: %v, want %v", what, err, want)
	}
}

func files(t *testing.T, s *space) {
	s.equal("an empty directory", s.list("."), []string{})
	s.write("a.txt", "one\n")
	s.write("a.txt", "two\r\n\x00\xff")
	s.equal("contents", s.read("a.txt"), "two\r\n\x00\xff")
	s.write("deep/er/b.txt", "")
	s.equal("an empty file", s.read("deep/er/b.txt"), "")
	// A file of the same name further up must not be taken for a new one.
	s.write("other/a.txt", "three")
	s.equal("the first file", s.read("a.txt"), "two\r\n\x00\xff")
	s.equal("list", s.list("."), []string{"a.txt", "deep/", "other/"})
	s.equal("list", s.list("deep"), []string{"er/"})

	info, err := s.ws.Stat(s.ctx, "a.txt")
	s.must(err)
	if info.Name() != "a.txt" || info.Size() != 7 || !info.Mode().IsRegular() || time.Since(info.ModTime()).Abs() > time.Hour {
		t.Errorf("Stat: %v %v %v %v", info.Name(), info.Size(), info.Mode(), info.ModTime())
	}
	info, err = s.ws.Stat(s.ctx, "deep")
	s.must(err)
	if !info.IsDir() {
		t.Error("Stat of a directory: it is none")
	}

	s.must(s.ws.Mkdir(s.ctx, "x/y/z"))
	s.must(s.ws.Mkdir(s.ctx, "x/y/z"))
	s.must(s.ws.Mkdir(s.ctx, "."))
	s.equal("list", s.list("x/y"), []string{"z/"})

	dir := s.info().Dir
	s.write(dir+"/abs.txt", "absolute")
	s.equal("an absolute name", s.read(dir+"/abs.txt"), "absolute")
	for name, want := range map[string]string{
		"a.txt": "a.txt", dir + "/a.txt": "a.txt", dir: ".", ".": ".", "deep/../a.txt": "a.txt",
		"./deep//er/": "deep/er", "not/there": "not/there", "a.txt/": "a.txt",
	} {
		got, err := s.ws.Resolve(s.ctx, name)
		s.must(err)
		s.equal("Resolve "+name, got, want)
	}
}

// oddNames are names that something between here and the file could
// misunderstand.
var oddNames = []string{
	" space around ", "-rf", "--help", "-", "~", "*", "[a]?", "a;b&c|d>e<f", "$HOME `id` $(id)", `back\slash\n`,
	`"double" 'single' ''`, "line\nfeeds\n", "\n", "ümläut 日本語", "#!hash", "a=b,%s%n", "...", "a\x1db\t\r",
}

func names(t *testing.T, s *space) {
	var want, dirs, nested []string
	for i, name := range oddNames {
		s.must(s.ws.WriteFile(s.ctx, "sub"+name+"/"+name, fmt.Append(nil, i), 0o644))
		dirs, nested, want = append(dirs, "sub"+name), append(nested, "sub"+name+"/"+name), append(want, "sub"+name+"/")
	}
	got := s.list(".")
	slices.Sort(got)
	slices.Sort(want)
	s.equal("list", got, want)
	i := 0
	for c, err := range workspace.ReadFiles(s.ctx, s.ws, nested, 10) {
		s.must(errors.Join(err, c.Err))
		s.equal(c.Name, string(c.Data), fmt.Sprint(i))
		i++
	}
	listings, err := workspace.ReadDirs(s.ctx, s.ws, dirs)
	s.must(err)
	for i, l := range listings {
		if l.Err != nil || len(l.Entries) != 1 || l.Entries[0].Name() != oddNames[i] {
			t.Errorf("ReadDirs %q: %q, %v", l.Name, l.Entries, l.Err)
		}
	}
	for i, name := range oddNames {
		s.must(s.ws.Rename(s.ctx, nested[i], name))
		real, err := s.ws.Resolve(s.ctx, name)
		s.must(err)
		s.equal("Resolve", real, name)
		s.equal(name, s.read(name), fmt.Sprint(i))
		s.must(s.ws.Remove(s.ctx, name))
		s.must(s.ws.Remove(s.ctx, dirs[i]))
	}
	s.equal("list", s.list("."), []string{})
}

func failures(t *testing.T, s *space) {
	s.write("file", "x")
	s.write("dir/file", "x")
	open := func(name string) error {
		f, err := s.ws.Open(s.ctx, name)
		if err == nil {
			f.Close()
		}
		return err
	}
	stat := func(name string) error { _, err := s.ws.Stat(s.ctx, name); return err }
	list := func(name string) error { _, err := s.ws.ReadDir(s.ctx, name); return err }
	write := func(name string) error { return s.ws.WriteFile(s.ctx, name, []byte("y"), 0o644) }
	for what, err := range map[string]error{
		"Open": open("none"), "Open below nothing": open("none/none"), "Stat": stat("none"), "ReadDir": list("none"),
		"Remove": s.ws.Remove(s.ctx, "none"), "Rename": s.ws.Rename(s.ctx, "none", "new"),
	} {
		s.fails(what+" of a missing file", err, fs.ErrNotExist)
	}
	for what, err := range map[string]error{
		"Open a directory": open("dir"), "ReadDir of a file": list("file"), "WriteFile to a directory": write("dir"),
		"WriteFile to the workspace": write("."), "WriteFile below a file": write("file/x"), "Mkdir at a file": s.ws.Mkdir(s.ctx, "file"),
		"Mkdir below a file": s.ws.Mkdir(s.ctx, "file/x"), "Remove a directory with files": s.ws.Remove(s.ctx, "dir"),
		"Remove the workspace": s.ws.Remove(s.ctx, "."), "Rename the workspace": s.ws.Rename(s.ctx, ".", "x"),
	} {
		if err == nil {
			t.Errorf("%s: no error", what)
		}
		if errors.Is(err, workspace.ErrUnavailable) {
			t.Errorf("%s: %v", what, err)
		}
	}
	for _, name := range []string{"", "a\x00b", "file\x00"} {
		resolve := func() error { _, err := s.ws.Resolve(s.ctx, name); return err }
		for what, err := range map[string]error{
			"Open": open(name), "Stat": stat(name), "ReadDir": list(name), "WriteFile": write(name), "Mkdir": s.ws.Mkdir(s.ctx, name),
			"Remove": s.ws.Remove(s.ctx, name), "Rename": s.ws.Rename(s.ctx, "file", name), "Rename from": s.ws.Rename(s.ctx, name, "x"), "Resolve": resolve(),
		} {
			s.fails(fmt.Sprintf("%s %q", what, name), err, fs.ErrInvalid)
		}
	}
	s.equal("list", s.list("."), []string{"dir/", "file"})
}

func outside(t *testing.T, s *space) {
	s.write("file", "x")
	for _, name := range []string{"..", "../x", "a/../../x", "/", "/../etc/passwd", s.info().Dir + "x"} {
		s.refuses(name)
	}
}

// refuses checks that no method can use name.
func (s *space) refuses(name string) {
	s.t.Helper()
	_, err := s.ws.Resolve(s.ctx, name)
	s.fails("Resolve "+name, err, workspace.ErrOutside)
	_, err = s.ws.Open(s.ctx, name)
	s.fails("Open "+name, err, workspace.ErrOutside)
	_, err = s.ws.Stat(s.ctx, name)
	s.fails("Stat "+name, err, workspace.ErrOutside)
	_, err = s.ws.ReadDir(s.ctx, name)
	s.fails("ReadDir "+name, err, workspace.ErrOutside)
	s.fails("WriteFile "+name, s.ws.WriteFile(s.ctx, name, []byte("bad"), 0o644), workspace.ErrOutside)
	s.fails("Mkdir "+name, s.ws.Mkdir(s.ctx, name), workspace.ErrOutside)
	if len(s.info().Shell) > 0 {
		_, err = s.ws.Run(s.ctx, &workspace.Command{Args: []string{"true"}, Dir: name})
		s.fails("Run in "+name, err, workspace.ErrOutside)
	}
}

func remove(t *testing.T, s *space) {
	s.write("a", "x")
	s.write("d/e/f", "x")
	s.must(s.ws.Remove(s.ctx, "a"))
	s.must(s.ws.Remove(s.ctx, "d/e/f"))
	s.must(s.ws.Remove(s.ctx, "d/e"))
	s.equal("list", s.list("."), []string{"d/"})
	s.equal("list", s.list("d"), []string{})
}

func rename(t *testing.T, s *space) {
	s.write("a", "1")
	s.write("b", "2")
	s.write("d/c", "3")
	s.fails("Rename to a file", s.ws.Rename(s.ctx, "a", "b"), fs.ErrExist)
	s.fails("Rename to a directory", s.ws.Rename(s.ctx, "a", "d"), fs.ErrExist)
	s.equal("the file that was there", s.read("b"), "2")
	s.must(s.ws.Rename(s.ctx, "a", "new/dir/b"))
	s.equal("the moved file", s.read("new/dir/b"), "1")
	s.must(s.ws.Rename(s.ctx, "d", "e"))
	s.equal("a file in a moved directory", s.read("e/c"), "3")
	s.equal("list", s.list("."), []string{"b", "e/", "new/"})
}

func large(t *testing.T, s *space) {
	data := bytes.Repeat([]byte("0123456789abcde\n"), 3<<16) // 3 MiB
	s.must(s.ws.WriteFile(s.ctx, "large", data, 0o644))
	if s.read("large") != string(data) {
		t.Error("a large file has changed")
	}
	if _, err := workspace.ReadFile(s.ctx, s.ws, "large", 1<<20); err == nil || !strings.Contains(err.Error(), "larger") {
		t.Errorf("ReadFile with a limit: %v", err)
	}
	// Reading can stop anywhere.
	f, err := s.ws.Open(s.ctx, "large")
	s.must(err)
	head := make([]byte, 100)
	_, err = io.ReadFull(f, head)
	s.must(err)
	s.equal("the beginning", string(head), string(data[:100]))
	s.must(f.Close())
}

func batch(t *testing.T, s *space) {
	s.write("a", "1\n")
	s.write("d/b", strings.Repeat("x", 100))
	s.write("d/empty", "")
	s.write("d/c", "no line feed")
	want := []string{"a", "d/c", "none", "d", "../x", "a\x00", "d/b", "d/empty"}
	var got []string
	for c, err := range workspace.ReadFiles(s.ctx, s.ws, want, 50) {
		s.must(err)
		got = append(got, c.Name)
		switch c.Name {
		case "a":
			s.equal("a", string(c.Data), "1\n")
		case "d/c":
			s.equal("d/c", string(c.Data), "no line feed")
		case "d/empty":
			if c.Err != nil || len(c.Data) != 0 {
				t.Errorf("an empty file: %q, %v", c.Data, c.Err)
			}
		case "d/b":
			if !c.TooLarge || c.Data != nil {
				t.Errorf("a file above the limit: %+v", c)
			}
		case "none":
			s.fails("a missing file", c.Err, fs.ErrNotExist)
		case "../x":
			s.fails("a file outside", c.Err, workspace.ErrOutside)
		default:
			if c.Err == nil {
				t.Errorf("%q: no error", c.Name)
			}
		}
	}
	s.equal("the order", got, want)
	for range workspace.ReadFiles(s.ctx, s.ws, want, 50) {
		break
	}

	dirs, err := workspace.ReadDirs(s.ctx, s.ws, []string{"d", "none", "a", "."})
	s.must(err)
	if len(dirs) != 4 {
		t.Fatalf("ReadDirs: %d results", len(dirs))
	}
	if len(dirs[0].Entries) != 3 || dirs[0].Entries[0].Name() != "b" || len(dirs[3].Entries) != 2 {
		t.Errorf("ReadDirs: %v", dirs)
	}
	info, err := dirs[0].Entries[0].Info()
	s.must(err)
	s.equal("the size of an entry", info.Size(), int64(100))
	s.fails("ReadDirs of nothing", dirs[1].Err, fs.ErrNotExist)
	if dirs[2].Err == nil {
		t.Error("ReadDirs of a file: no error")
	}
}

func asFS(t *testing.T, s *space) {
	s.write("a.txt", "one")
	s.write("d/b.txt", "two")
	s.must(fstest.TestFS(workspace.FS(s.ctx, s.ws), "a.txt", "d/b.txt"))
}

func cancelled(t *testing.T, s *space) {
	ctx, cancel := context.WithCancelCause(s.ctx)
	reason := errors.New("the reason")
	cancel(reason)
	s.fails("WriteFile", s.ws.WriteFile(ctx, "a", nil, 0o644), reason)
	if len(s.info().Shell) > 0 {
		_, err := s.ws.Run(ctx, &workspace.Command{Args: []string{"true"}})
		s.fails("Run", err, reason)
	}
	s.equal("list", s.list("."), []string{})
}

func links(t *testing.T, s *space) {
	s.write("d/file", "x")
	s.sh(`ln -s file d/link; ln -s d dir; ln -s "$PWD/d/file" absolute; ln -s loop loop; ln -s nowhere dangling; ln -s d/../d/link chain
		ln -s /etc/passwd out; ln -s .. up; ln -s /etc outdir; ln -s ../../../../../../../../../../etc/passwd far; ln -s "$(pwd)-sibling" sibling`)
	for _, name := range []string{"d/link", "dir/file", "dir/link", "absolute", "chain"} {
		s.equal(name, s.read(name), "x")
		got, err := s.ws.Resolve(s.ctx, name)
		s.must(err)
		s.equal("Resolve "+name, got, "d/file")
	}
	for _, name := range []string{"out", "up/x", "outdir/passwd", "far", "sibling"} {
		s.refuses(name)
	}
	if _, err := s.ws.Open(s.ctx, "loop"); err == nil {
		t.Error("Open of a loop: no error")
	}
	_, err := s.ws.Stat(s.ctx, "dangling")
	s.fails("Stat of a link to nothing", err, fs.ErrNotExist)

	// Writing changes the file, not the link.
	s.write("d/link", "y")
	s.equal("the target", s.read("d/file"), "y")
	s.equal("the link", strings.TrimSpace(s.sh("readlink d/link")), "file")
	s.write("dir/new", "z")
	s.equal("a file behind a link", s.read("d/new"), "z")
	s.write("dangling", "born")
	s.equal("a new target", s.read("nowhere"), "born")

	entries, err := s.ws.ReadDir(s.ctx, ".")
	s.must(err)
	for _, e := range entries {
		if e.Name() == "dir" && e.Type()&fs.ModeSymlink == 0 {
			t.Error("ReadDir has followed a link")
		}
	}
	// Removing and renaming change the link, wherever it leads.
	s.must(s.ws.Remove(s.ctx, "dir"))
	s.must(s.ws.Remove(s.ctx, "out"))
	s.must(s.ws.Rename(s.ctx, "outdir", "renamed"))
	s.equal("the target", s.list("d"), []string{"file", "link", "new"})
	s.equal("the renamed link", strings.TrimSpace(s.sh("readlink renamed")), "/etc")
}

func specialFiles(t *testing.T, s *space) {
	if _, exit := s.try(&workspace.Command{Args: []string{"mkfifo", "pipe"}}); exit != 0 {
		t.Skip("no mkfifo")
	}
	s.sh("ln -s pipe link")
	ctx, cancel := context.WithTimeout(s.ctx, time.Minute)
	defer cancel()
	for _, name := range []string{"pipe", "link"} {
		if _, err := s.ws.Open(ctx, name); err == nil || ctx.Err() != nil {
			t.Errorf("Open of a pipe: %v", err)
		}
		if err := s.ws.WriteFile(ctx, name, []byte("x"), 0o644); err == nil || ctx.Err() != nil {
			t.Errorf("WriteFile to a pipe: %v", err)
		}
		if _, err := s.ws.ReadDir(ctx, name); err == nil || ctx.Err() != nil {
			t.Errorf("ReadDir of a pipe: %v", err)
		}
		for c := range workspace.ReadFiles(ctx, s.ws, []string{name}, 10) {
			if c.Err == nil || ctx.Err() != nil {
				t.Errorf("ReadFiles of a pipe: %v", c.Err)
			}
		}
	}
}

func permissions(t *testing.T, s *space) {
	mode := func(name string) string { return s.sh("ls -l " + name)[:10] }
	s.sh("umask 022")
	s.must(s.ws.WriteFile(s.ctx, "script", []byte("#!/bin/sh\necho ran\n"), 0o755))
	s.must(s.ws.WriteFile(s.ctx, "private", nil, 0o600))
	s.must(s.ws.WriteFile(s.ctx, "own", nil, 0o700))
	s.equal("the script", s.sh("./script"), "ran\n")
	s.equal("the mode of a private file", mode("private"), "-rw-------")
	s.equal("the mode of a private script", mode("own"), "-rwx------")
	s.write("private", "secret")
	s.write("script", "#!/bin/sh\necho still\n")
	s.equal("the mode after a change", mode("private"), "-rw-------")
	s.equal("the script after a change", s.sh("./script"), "still\n")
	s.sh("chmod 444 script")
	if s.sh("[ -w script ] && echo yes || echo no") == "no\n" { // root can write everything
		s.fails("WriteFile to a protected file", s.ws.WriteFile(s.ctx, "script", nil, 0o644), fs.ErrPermission)
	}
	s.equal("no temporary files", s.list("."), []string{"own", "private", "script"})
}

func commands(t *testing.T, s *space) {
	var stdout, stderr bytes.Buffer
	exit, err := s.ws.Run(s.ctx, &workspace.Command{Args: []string{"/bin/sh", "-c", "echo out; echo err >&2; exit 3"}, Stdout: &stdout, Stderr: &stderr})
	s.must(err)
	s.equal("status", exit, 3)
	s.equal("stdout", stdout.String(), "out\n")
	s.equal("stderr", stderr.String(), "err\n")

	s.equal("the order", s.sh("for i in 1 2 3; do echo out$i; echo err$i >&2; done"), "out1\nerr1\nout2\nerr2\nout3\nerr3\n")
	s.equal("binary output", s.sh(`printf 'a\000b\035c\r\n\035'`), "a\x00b\x1dc\r\n\x1d")
	for _, status := range []int{0, 1, 13, 126, 127, 255} {
		_, exit := s.try(&workspace.Command{Args: []string{"/bin/sh", "-c", fmt.Sprint("exit ", status)}})
		s.equal("status", exit, status)
	}
	_, exit = s.try(&workspace.Command{Args: []string{"/bin/sh", "-c", "kill -9 $$"}})
	s.equal("status after a signal", exit, 137)

	out, exit := s.try(&workspace.Command{Args: []string{"dachs-no-such-program"}})
	s.equal("status of a missing program", exit, 127)
	if !strings.Contains(out, "dachs-no-such-program") {
		t.Errorf("output of a missing program: %q", out)
	}
	s.write("data", "text")
	_, exit = s.try(&workspace.Command{Args: []string{"./data"}})
	s.equal("status of a file that is no program", exit, 126)

	s.equal("directory", s.sh("pwd"), s.info().Dir+"\n")
	s.must(s.ws.Mkdir(s.ctx, "sub dir"))
	out, _ = s.try(&workspace.Command{Args: []string{"pwd"}, Dir: "sub dir"})
	s.equal("another directory", out, s.info().Dir+"/sub dir\n")
	_, err = s.ws.Run(s.ctx, &workspace.Command{Args: []string{"pwd"}, Dir: "none"})
	s.fails("a missing directory", err, fs.ErrNotExist)
	if _, err = s.ws.Run(s.ctx, &workspace.Command{Args: []string{"pwd"}, Dir: "data"}); err == nil {
		t.Error("a file as directory: no error")
	}
	for _, args := range [][]string{nil, {""}, {"a\x00b"}, {"echo", "\x00"}} {
		if _, err := s.ws.Run(s.ctx, &workspace.Command{Args: args}); err == nil {
			t.Errorf("%q: no error", args)
		}
	}
	shell := s.info().Shell
	out, _ = s.try(&workspace.Command{Args: append(slices.Clone(shell), "echo hello")})
	s.equal("the shell", out, "hello\n")
}

func arguments(t *testing.T, s *space) {
	args := append([]string{"printf", `%s\000`}, oddNames...)
	args = append(args, "", "\r\n", strings.Repeat("long ", 20_000), "\xff\xfe", "a'b\"c$d`e\\f")
	var out bytes.Buffer
	_, err := s.ws.Run(s.ctx, &workspace.Command{Args: args, Stdout: &out})
	s.must(err)
	got := strings.Split(strings.TrimSuffix(out.String(), "\x00"), "\x00")
	if !slices.Equal(got, args[2:]) {
		t.Errorf("arguments have changed: %.1000q", got)
	}
}

func environment(t *testing.T, s *space) {
	values := map[string]string{"A": "", "B_2": "with space\nand 'quotes' $HOME `id`\\", "C": " x ", "PATH_X": "/a:/b"}
	c := &workspace.Command{Args: []string{"/bin/sh", "-c", `printf '%s|%s|%s|%s|%s' "$A" "$B_2" "$C" "$PATH_X" "$` + secret + `"`}, Env: values}
	out, _ := s.try(c)
	s.equal("variables", out, "|"+values["B_2"]+"| x |/a:/b|")
	for _, name := range []string{"", "A=B", "A B", "1A", "A\x00", "A;id", "ä"} {
		if _, err := s.ws.Run(s.ctx, &workspace.Command{Args: []string{"true"}, Env: map[string]string{name: "x"}}); err == nil {
			t.Errorf("variable %q: no error", name)
		}
	}
	if _, err := s.ws.Run(s.ctx, &workspace.Command{Args: []string{"true"}, Env: map[string]string{"A": "\x00"}}); err == nil {
		t.Error("NUL in a variable: no error")
	}
	out, _ = s.try(&workspace.Command{Args: []string{"/bin/sh", "-c", "PATH=/dachs-none; export PATH; exec ls"}})
	if !strings.Contains(out, "ls") {
		t.Errorf("without a PATH: %q", out)
	}
}

func input(t *testing.T, s *space) {
	s.equal("no input", s.sh("cat; echo end"), "end\n")
	data := strings.Repeat("line of input\n", 100_000)
	out, _ := s.try(&workspace.Command{Args: []string{"cat"}, Stdin: strings.NewReader(data)})
	if out != data {
		t.Errorf("%d bytes of input have become %d", len(data), len(out))
	}
	// A command need not read its input.
	_, exit := s.try(&workspace.Command{Args: []string{"true"}, Stdin: strings.NewReader(data)})
	s.equal("status", exit, 0)
	_, exit = s.try(&workspace.Command{Args: []string{"true"}, Stdin: endless{}})
	s.equal("status", exit, 0)
}

type endless struct{}

func (endless) Read(p []byte) (int, error) { return len(p), nil }

// conversation exchanges lines with a command, and ends it while Stdin is still
// open.
func conversation(t *testing.T, s *space) {
	in, send := io.Pipe()
	receive, out := io.Pipe()
	defer send.Close()
	done := make(chan error, 1)
	go func() {
		_, err := s.ws.Run(s.ctx, &workspace.Command{
			Args:  []string{"/bin/sh", "-c", `while read -r x; do [ "$x" = quit ] && exit; echo "got $x"; done`},
			Stdin: in, Stdout: out,
		})
		out.Close()
		done <- err
	}()
	lines := bufio.NewReader(receive)
	for i := range 3 {
		fmt.Fprintf(send, "%d\n", i)
		line, err := lines.ReadString('\n')
		s.must(err)
		s.equal("answer", line, fmt.Sprintf("got %d\n", i))
	}
	fmt.Fprintln(send, "quit")
	select {
	case err := <-done:
		s.must(err)
	case <-time.After(30 * time.Second):
		t.Fatal("Run waits for input that nobody needs")
	}
}

// beat is shell code that writes a line to file every 0.1 seconds, for a minute.
func beat(file string) string {
	return "i=0; while [ $i -lt 600 ]; do echo x >>" + file + "; sleep 0.1; i=$((i+1)); done"
}

// stopped checks that nobody writes to file any more.
func (s *space) stopped(file string) {
	s.t.Helper()
	before := s.read(file)
	time.Sleep(500 * time.Millisecond)
	if after := s.read(file); after != before {
		s.t.Errorf("%s: a process is still running", file)
	}
}

// awaits waits until a command that runs has created file.
func (s *space) awaits(file string) {
	s.t.Helper()
	for range 1000 {
		if _, err := s.ws.Stat(s.ctx, file); err == nil {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	s.t.Fatalf("%s does not appear", file)
}

func timeout(t *testing.T, s *space) {
	reason := errors.New("too slow")
	ctx, cancel := context.WithCancelCause(s.ctx)
	var out bytes.Buffer
	done := make(chan error, 1)
	begin := time.Now()
	go func() {
		// The first one is a child, the second a grandchild in the background.
		_, err := s.ws.Run(ctx, &workspace.Command{Args: []string{"/bin/sh", "-c",
			"echo before; trap '' TERM; (" + beat("b") + ") & /bin/sh -c '" + beat("a") + "'"}, Stdout: &out, Stderr: &out})
		done <- err
	}()
	s.awaits("a")
	s.awaits("b")
	cancel(reason)
	err := <-done
	s.fails("Run", err, reason)
	if took := time.Since(begin); took > 40*time.Second {
		t.Errorf("Run has taken %v", took)
	}
	s.equal("output so far", out.String(), "before\n")
	s.stopped("a")
	s.stopped("b")
}

func grace(t *testing.T, s *space) {
	ctx, cancel := context.WithCancel(s.ctx)
	var out bytes.Buffer
	done := make(chan error, 1)
	go func() {
		_, err := s.ws.Run(ctx, &workspace.Command{
			Args:   []string{"/bin/sh", "-c", "trap 'echo cleaned up; exit' TERM; echo >ready; while :; do sleep 0.1; done"},
			Stdout: &out, Grace: 10 * time.Second,
		})
		done <- err
	}()
	s.awaits("ready")
	cancel()
	s.fails("Run", <-done, context.Canceled)
	s.equal("output", out.String(), "cleaned up\n")
}

// nothingLeft starts processes that try to outlive the command.
func nothingLeft(t *testing.T, s *space) {
	begin := time.Now()
	s.sh("(" + beat("plain") + ") & while ! [ -e plain ]; do sleep 0.1; done")
	s.stopped("plain")
	if took := time.Since(begin); took > 40*time.Second {
		t.Errorf("Run has waited %v for the background", took)
	}
	if _, exit := s.try(&workspace.Command{Args: []string{"/bin/sh", "-c", "command -v setsid"}}); exit == 0 {
		s.sh("setsid /bin/sh -c '(" + beat("daemon") + ") >/dev/null 2>&1 </dev/null &'; while ! [ -e daemon ]; do sleep 0.1; done")
		s.stopped("daemon")
	}
}

func flood(t *testing.T, s *space) {
	var n counter
	const size = 200 << 20
	_, err := s.ws.Run(s.ctx, &workspace.Command{Args: []string{"head", "-c", fmt.Sprint(size), "/dev/zero"}, Stdout: &n})
	s.must(err)
	s.equal("bytes", int(n), size)
	// A writer that fails does not stop the command.
	_, exit := s.try(&workspace.Command{Args: []string{"/bin/sh", "-c", "head -c 1000000 /dev/zero && echo >written"}, Stdout: broken{}})
	s.equal("status", exit, 0)
	s.equal("list", s.list("."), []string{"written"})
}

type counter int

func (c *counter) Write(p []byte) (int, error) {
	*c += counter(len(p))
	return len(p), nil
}

type broken struct{}

func (broken) Write([]byte) (int, error) { return 0, errors.New("broken") }

func concurrent(t *testing.T, s *space) {
	errs := make(chan error)
	for i := range 8 {
		go func() {
			var out bytes.Buffer
			name := fmt.Sprintf("dir/%d", i)
			err := s.ws.WriteFile(s.ctx, name, []byte(name), 0o644)
			if err == nil {
				_, err = s.ws.Run(s.ctx, &workspace.Command{Args: []string{"cat", name}, Stdout: &out})
			}
			if err == nil && out.String() != name {
				err = fmt.Errorf("%s: %q", name, out.String())
			}
			errs <- err
		}()
	}
	for range 8 {
		if err := <-errs; err != nil {
			t.Error(err)
		}
	}
}
