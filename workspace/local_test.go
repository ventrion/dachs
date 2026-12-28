package workspace_test

import (
	"bytes"
	"context"
	"errors"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/workspace"
)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func write(t *testing.T, name, data string) {
	t.Helper()
	must(t, os.MkdirAll(filepath.Dir(name), 0o755))
	must(t, os.WriteFile(name, []byte(data), 0o644))
}

// sh runs a line of shell code and returns its output and status.
func sh(t *testing.T, ws workspace.Workspace, line string) (string, int) {
	t.Helper()
	var out bytes.Buffer
	exit, err := ws.Run(t.Context(), &workspace.Command{Args: []string{"/bin/sh", "-c", line}, Stdout: &out, Stderr: &out})
	must(t, err)
	return strings.TrimSpace(out.String()), exit
}

func TestCurrentDirectory(t *testing.T) {
	t.Chdir(t.TempDir())
	write(t, "a", "1")
	ws := &workspace.Local{}
	data, err := workspace.ReadFile(t.Context(), ws, "a", 10)
	if err != nil || string(data) != "1" {
		t.Errorf("%q, %v", data, err)
	}
	info, err := ws.Info(t.Context())
	must(t, err)
	if info.OS != runtime.GOOS || info.Arch != runtime.GOARCH || len(info.Shell) != 2 {
		t.Errorf("Info: %+v", info)
	}
}

func TestMissingDirectory(t *testing.T) {
	ws := &workspace.Local{Dir: filepath.Join(t.TempDir(), "none")}
	_, err := ws.Stat(t.Context(), "a")
	if !errors.Is(err, workspace.ErrUnavailable) {
		t.Error(err)
	}
	for _, err := range workspace.ReadFiles(t.Context(), ws, []string{"a", "b"}, 10) {
		if !errors.Is(err, workspace.ErrUnavailable) {
			t.Error(err)
		}
	}
	if _, err := workspace.ReadDirs(t.Context(), ws, []string{"a"}); !errors.Is(err, workspace.ErrUnavailable) {
		t.Error(err)
	}
}

func TestFurtherDirectories(t *testing.T) {
	dir, docs, cache := t.TempDir(), t.TempDir(), t.TempDir()
	write(t, dir+"/.git/hooks/pre-commit", "hook")
	write(t, dir+"/.git/packed", "refs")
	write(t, dir+"/a", "a")
	write(t, docs+"/doc", "doc")
	must(t, os.Symlink(docs+"/doc", dir+"/link"))
	must(t, os.Symlink("/etc/passwd", docs+"/bad"))
	ws := &workspace.Local{Dir: dir, Readable: []string{docs, ".git/hooks", ".git/packed"}, Writable: []string{cache}}
	ctx := t.Context()

	data, err := workspace.ReadFile(ctx, ws, "link", 10)
	if err != nil || string(data) != "doc" {
		t.Errorf("a link to a readable directory: %q, %v", data, err)
	}
	if data, err := workspace.ReadFile(ctx, ws, ".git/packed", 10); err != nil || string(data) != "refs" {
		t.Errorf("a single file: %q, %v", data, err)
	}
	if name, err := ws.Resolve(ctx, "link"); name != docs+"/doc" {
		t.Errorf("Resolve: %q, %v", name, err)
	}
	if _, err := ws.Open(ctx, docs+"/bad"); !errors.Is(err, workspace.ErrOutside) {
		t.Errorf("a link out of a readable directory: %v", err)
	}
	for what, err := range map[string]error{
		"WriteFile": ws.WriteFile(ctx, docs+"/doc", nil, 0o644), "a link": ws.WriteFile(ctx, "link", nil, 0o644),
		"Mkdir": ws.Mkdir(ctx, docs+"/new"), "Remove": ws.Remove(ctx, docs+"/doc"), "Rename": ws.Rename(ctx, docs+"/doc", docs+"/x"),
		"a protected part": ws.WriteFile(ctx, ".git/hooks/pre-commit", nil, 0o644), "a new file there": ws.WriteFile(ctx, ".git/hooks/post-commit", nil, 0o644),
		"Rename into it": ws.Rename(ctx, "a", ".git/hooks/a"), "Remove it": ws.Remove(ctx, ".git/hooks"),
		"a protected file": ws.WriteFile(ctx, ".git/packed", nil, 0o644), "Rename that file": ws.Rename(ctx, ".git/packed", "x"),
		"Rename what is around it": ws.Rename(ctx, ".git", "x"),
	} {
		if !errors.Is(err, fs.ErrPermission) {
			t.Errorf("%s: %v", what, err)
		}
	}
	must(t, ws.WriteFile(ctx, cache+"/new/file", []byte("x"), 0o644))
	must(t, ws.WriteFile(ctx, ".git/config", []byte("x"), 0o644))
	if err := ws.Rename(ctx, "a", cache+"/a"); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("Rename to another directory: %v", err)
	}
	if err := ws.Rename(ctx, "none", cache+"/a"); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Rename of nothing: %v", err)
	}
}

// A command must not be able to choose what belongs to the workspace.
func TestDirectoryBecomesLink(t *testing.T) {
	dir, secret := t.TempDir(), t.TempDir()
	write(t, secret+"/key", "secret")
	write(t, dir+"/sub/assets/a", "a")
	ws := &workspace.Local{Dir: dir, Readable: []string{"sub/assets"}}
	if _, err := ws.Open(t.Context(), "sub/assets/a"); err != nil {
		t.Error(err)
	}
	must(t, os.Rename(dir+"/sub", dir+"/old"))
	must(t, os.Mkdir(dir+"/sub", 0o755))
	must(t, os.Symlink(secret, dir+"/sub/assets"))
	for _, name := range []string{"sub/assets/key", secret + "/key"} {
		if f, err := ws.Open(t.Context(), name); err == nil {
			f.Close()
			t.Errorf("%s can be read", name)
		}
	}
}

func TestReadOnly(t *testing.T) {
	dir, out := t.TempDir(), t.TempDir()
	write(t, dir+"/a", "a")
	ws := &workspace.Local{Dir: dir, ReadOnly: true, Writable: []string{out}}
	ctx := t.Context()
	for _, err := range []error{ws.WriteFile(ctx, "a", nil, 0o644), ws.WriteFile(ctx, "b", nil, 0o644), ws.Mkdir(ctx, "d"), ws.Remove(ctx, "a"), ws.Rename(ctx, "a", "b")} {
		if !errors.Is(err, fs.ErrPermission) || errors.Is(err, workspace.ErrOutside) {
			t.Error(err)
		}
	}
	must(t, ws.WriteFile(ctx, out+"/a", nil, 0o644))
	if _, err := ws.Run(ctx, justTrue); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("Run: %v", err)
	}
}

var justTrue = &workspace.Command{Args: []string{"true"}}

// Another process swaps a file and a directory for links to the outside, as
// fast as it can, while they are read and written.
// A process exchanges a directory for a link to one that must not be changed.
func TestLinkRaceIntoReadable(t *testing.T) {
	dir := t.TempDir()
	write(t, dir+"/hooks/file", "good")
	must(t, os.Mkdir(dir+"/real", 0o755))
	must(t, os.Symlink("hooks", dir+"/link"))
	stop := make(chan struct{})
	swapped := make(chan struct{})
	go func() {
		defer close(swapped)
		for {
			select {
			case <-stop:
				return
			default:
			}
			for _, step := range [][2]string{{"real", "d"}, {"d", "real"}, {"link", "d"}, {"d", "link"}} {
				os.Rename(filepath.Join(dir, step[0]), filepath.Join(dir, step[1]))
			}
		}
	}()
	ws := &workspace.Local{Dir: dir, Readable: []string{"hooks"}}
	write(t, dir+"/evil", "evil")
	written := 0
	for end := time.Now().Add(2 * time.Second); time.Now().Before(end); {
		if ws.WriteFile(t.Context(), "d/file", []byte("evil"), 0o644) == nil {
			written++
		}
		ws.Mkdir(t.Context(), "d/dir/in")
		ws.Rename(t.Context(), "evil", "d/evil")
		ws.Rename(t.Context(), "d/evil", "evil")
		ws.Remove(t.Context(), "d/file")
	}
	close(stop)
	<-swapped
	if written == 0 {
		t.Error("nothing could be written")
	}
	data, err := os.ReadFile(dir + "/hooks/file")
	if entries, _ := os.ReadDir(dir + "/hooks"); string(data) != "good" || len(entries) != 1 {
		t.Errorf("the protected directory has changed: %q, %v, %v", data, err, entries)
	}
}

func TestLinkRace(t *testing.T) {
	dir, outside := t.TempDir(), t.TempDir()
	write(t, outside+"/file", "secret")
	write(t, dir+"/real/file", "harmless")
	must(t, os.Symlink(outside, dir+"/link"))
	must(t, os.Rename(dir+"/real", dir+"/d"))
	write(t, dir+"/f", "harmless")
	must(t, os.Symlink(outside+"/file", dir+"/flink"))
	stop := make(chan struct{})
	swapped := make(chan struct{})
	go func() {
		defer close(swapped)
		for {
			select {
			case <-stop:
				return
			default:
			}
			for _, step := range [][2]string{{"d", "real"}, {"link", "d"}, {"d", "link"}, {"real", "d"}, {"f", "freal"}, {"flink", "f"}, {"f", "flink"}, {"freal", "f"}} {
				os.Rename(filepath.Join(dir, step[0]), filepath.Join(dir, step[1]))
			}
		}
	}()
	ws := &workspace.Local{Dir: dir}
	read := 0
	for end := time.Now().Add(2 * time.Second); time.Now().Before(end); {
		for _, name := range []string{"d/file", "f"} {
			data, err := workspace.ReadFile(t.Context(), ws, name, 100)
			if strings.Contains(string(data), "secret") {
				t.Fatal("read a file outside")
			}
			if err == nil {
				read++
			}
		}
		ws.WriteFile(t.Context(), "d/file", []byte("harmless"), 0o644)
		ws.WriteFile(t.Context(), "d/new", []byte("written"), 0o644)
		ws.Mkdir(t.Context(), "d/dir")
		ws.Remove(t.Context(), "d/new")
	}
	close(stop)
	<-swapped
	if read == 0 {
		t.Error("nothing could be read")
	}
	data, err := os.ReadFile(outside + "/file")
	if string(data) != "secret" {
		t.Errorf("the file outside has changed: %q %v", data, err)
	}
	if entries, _ := os.ReadDir(outside); len(entries) != 1 {
		t.Errorf("there are new files outside: %v", entries)
	}
}

func TestEnvironment(t *testing.T) {
	t.Setenv("DACHS_TEST_TOKEN", "secret")
	t.Setenv("DACHS_TEST_WANTED", "wanted")
	ws := &workspace.Local{Dir: t.TempDir(), Inherit: []string{"DACHS_TEST_WANTED", "DACHS_TEST_UNSET"}, Env: map[string]string{"A": "1", "B": "1"}}
	var out bytes.Buffer
	_, err := ws.Run(t.Context(), &workspace.Command{Args: []string{"env"}, Env: map[string]string{"B": "2"}, Stdout: &out})
	must(t, err)
	lines := strings.Split(out.String(), "\n")
	for _, want := range []string{"DACHS_TEST_WANTED=wanted", "A=1", "B=2", "PATH=" + os.Getenv("PATH")} {
		if !slices.Contains(lines, want) {
			t.Errorf("%s is missing", want)
		}
	}
	if strings.Contains(out.String(), "secret") || strings.Contains(out.String(), "DACHS_TEST_UNSET") {
		t.Errorf("environment: %s", out.String())
	}
	ws.Env = map[string]string{"A=": "1"}
	if _, err := ws.Run(t.Context(), justTrue); err == nil {
		t.Error("a bad variable: no error")
	}
}

func TestLookup(t *testing.T) {
	dir := t.TempDir()
	write(t, dir+"/bin/tool", "#!/bin/sh\necho tool\n")
	write(t, dir+"/other/tool", "#!/bin/sh\necho other\n")
	must(t, os.Chmod(dir+"/other/tool", 0o755))
	write(t, dir+"/text", "no program")
	must(t, os.Chmod(dir+"/text", 0o755))
	run := func(program, path string) (string, int) {
		var out bytes.Buffer
		ws := &workspace.Local{Dir: dir, Env: map[string]string{"PATH": path}}
		exit, err := ws.Run(t.Context(), &workspace.Command{Args: []string{program}, Stdout: &out, Stderr: &out})
		must(t, err)
		return out.String(), exit
	}
	for _, c := range []struct {
		program, path, out string
		exit               int
	}{
		{"tool", dir + "/bin:" + dir + "/other", "other\n", 0},
		{"tool", dir + "/bin", "tool: cannot be executed\n", 126},
		{"tool", "", "tool: command not found\n", 127},
		{"tool", "other", "other\n", 0},
		{"other/tool", "", "other\n", 0},
		{"./text", "", "./text: cannot be executed\n", 126},
		{"bin", dir, "bin: cannot be executed\n", 126},
	} {
		if out, exit := run(c.program, c.path); out != c.out || exit != c.exit {
			t.Errorf("%s in %q: %q, %d", c.program, c.path, out, exit)
		}
	}
}

// Files are passed to the command as they are.
func TestFileStreams(t *testing.T) {
	dir := t.TempDir()
	write(t, dir+"/in", "from a file")
	in, err := os.Open(dir + "/in")
	must(t, err)
	defer in.Close()
	var out bytes.Buffer
	_, err = (&workspace.Local{Dir: dir}).Run(t.Context(), &workspace.Command{Args: []string{"cat"}, Stdin: in, Stdout: &out})
	if err != nil || out.String() != "from a file" {
		t.Errorf("%q, %v", out.String(), err)
	}
}

// Processes that have left the group and closed everything are found as well.
func TestDaemonAfterTimeout(t *testing.T) {
	if _, err := exec.LookPath("setsid"); err != nil || runtime.GOOS != "linux" {
		t.Skip("needs setsid and Linux")
	}
	dir := t.TempDir()
	ctx, cancel := context.WithCancel(t.Context())
	go func() {
		for {
			if _, err := os.Stat(dir + "/pid"); err == nil {
				cancel()
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
	}()
	_, err := (&workspace.Local{Dir: dir}).Run(ctx, &workspace.Command{Args: []string{"/bin/sh", "-c",
		"setsid setsid sh -c 'echo $$ >tmp; mv tmp pid; exec sleep 300' >/dev/null 2>&1 </dev/null & sleep 300"}})
	if !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
	pid, err := os.ReadFile(dir + "/pid")
	must(t, err)
	state, err := os.ReadFile("/proc/" + strings.TrimSpace(string(pid)) + "/stat")
	if err == nil && !strings.Contains(string(state), ") Z ") {
		t.Errorf("the daemon is still there: %s", state)
	}
}

func TestLimitsOfFS(t *testing.T) {
	ws := &workspace.Memory{}
	must(t, ws.WriteFile(t.Context(), "d/a", []byte("x"), 0o644))
	fsys := workspace.FS(t.Context(), ws)
	if _, err := fs.Stat(fsys, "/etc"); !errors.Is(err, fs.ErrInvalid) {
		t.Error(err)
	}
	if _, err := fs.ReadDir(fsys, "../x"); !errors.Is(err, fs.ErrInvalid) {
		t.Error(err)
	}
	f, err := fsys.Open("d")
	must(t, err)
	if _, err := f.Read(nil); err == nil {
		t.Error("a directory can be read")
	}
	d := f.(fs.ReadDirFile)
	if some, err := d.ReadDir(1); len(some) != 1 || err != nil {
		t.Error(some, err)
	}
	if _, err := d.ReadDir(1); err != io.EOF {
		t.Error(err)
	}
}

func TestMemoryCommands(t *testing.T) {
	ws := &workspace.Memory{Exec: func(_ context.Context, c *workspace.Command) (int, error) {
		io.WriteString(c.Stdout, strings.Join(c.Args, " "))
		return 4, nil
	}}
	info, _ := ws.Info(t.Context())
	var out bytes.Buffer
	exit, err := ws.Run(t.Context(), &workspace.Command{Args: append(info.Shell, "x"), Stdout: &out})
	if exit != 4 || err != nil || out.String() != "/bin/sh -c x" {
		t.Error(exit, err, out.String())
	}
	if _, err := ws.Run(t.Context(), &workspace.Command{}); err == nil {
		t.Error("no command: no error")
	}
	must(t, ws.Mkdir(t.Context(), "d"))
	if err := ws.Rename(t.Context(), "d", "d/e"); err == nil {
		t.Error("a directory was moved into itself")
	}
}
