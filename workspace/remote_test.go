package workspace_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ventrion/dachs/workspace"
)

// here starts programs on this machine, the way the documentation of Remote
// proposes to do it.
func here(ctx context.Context, args []string, in io.Reader, out, errs io.Writer) error {
	c := exec.CommandContext(ctx, args[0], args[1:]...)
	c.Stdin, c.Stdout, c.Stderr, c.WaitDelay = in, out, errs, time.Second
	c.Env = []string{"PATH=" + os.Getenv("PATH")}
	ownGroup(c)
	return c.Run()
}

func remote(t *testing.T, ws *workspace.Remote) *workspace.Remote {
	t.Helper()
	if ws.Exec == nil {
		ws.Exec = here
	}
	if ws.Dir == "" {
		ws.Dir = t.TempDir()
	}
	t.Cleanup(func() { ws.Close() })
	return ws
}

func TestRemoteDirectories(t *testing.T) {
	dir, docs, cache := t.TempDir(), t.TempDir(), t.TempDir()
	write(t, dir+"/.git/hooks/pre-commit", "hook")
	write(t, dir+"/.git/packed", "refs")
	write(t, docs+"/doc", "doc")
	write(t, dir+"/a", "a")
	must(t, os.Symlink(docs+"/doc", dir+"/link"))
	ws := remote(t, &workspace.Remote{Dir: dir, Readable: []string{docs, ".git/hooks", ".git/packed"}, Writable: []string{cache}, Env: map[string]string{"A": "it's"}})
	ctx := t.Context()
	data, err := workspace.ReadFile(ctx, ws, "link", 10)
	if err != nil || string(data) != "doc" {
		t.Errorf("a link to a readable directory: %q, %v", data, err)
	}
	if name, err := ws.Resolve(ctx, "link"); name != docs+"/doc" {
		t.Errorf("Resolve: %q, %v", name, err)
	}
	for what, err := range map[string]error{
		"WriteFile": ws.WriteFile(ctx, docs+"/doc", nil, 0o644), "a link": ws.WriteFile(ctx, "link", nil, 0o644),
		"Mkdir": ws.Mkdir(ctx, docs+"/new"), "Remove": ws.Remove(ctx, docs+"/doc"), "Rename": ws.Rename(ctx, docs+"/doc", docs+"/x"),
		"a protected part": ws.WriteFile(ctx, ".git/hooks/pre-commit", nil, 0o644), "Rename into it": ws.Rename(ctx, "a", ".git/hooks/a"),
		"Remove it": ws.Remove(ctx, ".git/hooks"), "Remove another directory": ws.Remove(ctx, cache),
		"a protected file": ws.WriteFile(ctx, ".git/packed", nil, 0o644), "Rename that file": ws.Rename(ctx, ".git/packed", "x"),
		"Rename what is around it": ws.Rename(ctx, ".git", "x"),
	} {
		if !errors.Is(err, fs.ErrPermission) {
			t.Errorf("%s: %v", what, err)
		}
	}
	must(t, ws.WriteFile(ctx, cache+"/new/file", []byte("x"), 0o644))
	must(t, ws.WriteFile(ctx, ".git/index", []byte("x"), 0o644))
	must(t, ws.Rename(ctx, ".git/index", ".git/old"))
	if data, err := workspace.ReadFile(ctx, ws, ".git/packed", 10); err != nil || string(data) != "refs" {
		t.Errorf("a single file: %q, %v", data, err)
	}
	if out, _ := sh(t, ws, `echo "$A"`); out != "it's" {
		t.Errorf("Env: %q", out)
	}

	readOnly := remote(t, &workspace.Remote{Dir: dir, ReadOnly: true})
	if err := readOnly.WriteFile(ctx, "a", nil, 0o644); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("read-only: %v", err)
	}
	if _, err := readOnly.Run(ctx, justTrue); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("read-only: %v", err)
	}
	if info, err := readOnly.Info(ctx); err != nil || info.Shell != nil {
		t.Errorf("read-only: %+v, %v", info, err)
	}
	root := remote(t, &workspace.Remote{Dir: "/"})
	if info, err := root.Stat(ctx, "/etc/passwd"); err != nil || info.Size() == 0 {
		t.Errorf("a file below /: %v", err)
	}
	if name, err := root.Resolve(ctx, "/"); name != "." {
		t.Errorf("Resolve /: %q, %v", name, err)
	}
}

func TestRemoteUnavailable(t *testing.T) {
	ctx := t.Context()
	broken := func(message string, err error) func(context.Context, []string, io.Reader, io.Writer, io.Writer) error {
		return func(_ context.Context, _ []string, _ io.Reader, out, errs io.Writer) error {
			io.WriteString(errs, message)
			return err
		}
	}
	for name, ws := range map[string]*workspace.Remote{
		"no route":      {Exec: broken("no route to host\n", errors.New("exit status 255"))},
		"no such":       {Dir: "/dachs/none", Exec: here},
		"connection":    {Exec: broken("", nil)},
		"exit status 3": {Exec: broken("", errors.New("exit status 3"))},
	} {
		_, err := ws.Stat(ctx, "a")
		if !errors.Is(err, workspace.ErrUnavailable) || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: %v", name, err)
		}
		if _, err := ws.Run(ctx, justTrue); !errors.Is(err, workspace.ErrUnavailable) {
			t.Errorf("%s: %v", name, err)
		}
		for _, err := range workspace.ReadFiles(ctx, ws, []string{"a"}, 1) {
			if !errors.Is(err, workspace.ErrUnavailable) {
				t.Errorf("%s: %v", name, err)
			}
		}
		if _, err := ws.Info(ctx); !errors.Is(err, workspace.ErrUnavailable) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := (&workspace.Remote{}).Stat(ctx, "a"); err == nil {
		t.Error("without Exec: no error")
	}
}

// Shells are used again, but not after they have ended.
func TestRemoteReuse(t *testing.T) {
	var started atomic.Int32
	cancels := make(chan context.CancelFunc, 100)
	ws := remote(t, &workspace.Remote{Exec: func(ctx context.Context, args []string, in io.Reader, out, errs io.Writer) error {
		started.Add(1)
		ctx, cancel := context.WithCancel(ctx)
		cancels <- cancel
		return here(ctx, args, in, out, errs)
	}})
	for i := range 10 {
		must(t, ws.WriteFile(t.Context(), fmt.Sprint(i), []byte("x"), 0o644))
		sh(t, ws, "cat "+fmt.Sprint(i))
	}
	if n := started.Load(); n != 1 {
		t.Errorf("%d shells for 20 calls", n)
	}
	// The connection breaks while nobody uses it.
	(<-cancels)()
	time.Sleep(1500 * time.Millisecond) // after a second it has to answer first
	if out, _ := sh(t, ws, "cat 1"); out != "x" {
		t.Errorf("after the connection was lost: %q", out)
	}
	time.Sleep(1100 * time.Millisecond)
	if out, _ := sh(t, ws, "cat 1"); out != "x" || started.Load() != 2 {
		t.Errorf("after a second: %q, %d shells", out, started.Load())
	}
	must(t, ws.Close())
	if out, _ := sh(t, ws, "cat 1"); out != "x" || started.Load() != 3 {
		t.Errorf("after Close: %q, %d shells", out, started.Load())
	}

	// The connection breaks during a command.
	go func() {
		for len(cancels) < 2 {
			time.Sleep(10 * time.Millisecond)
		}
		<-cancels
		cancel := <-cancels
		time.Sleep(200 * time.Millisecond)
		cancel()
	}()
	_, err := ws.Run(t.Context(), &workspace.Command{Args: []string{"/bin/sh", "-c", "echo $$ >pid; exec sleep 60"}})
	if !errors.Is(err, workspace.ErrUnavailable) || strings.Contains(err.Error(), "running") {
		t.Errorf("a broken connection: %v", err)
	}
	if out, exit := sh(t, ws, "kill -0 $(cat pid)"); exit == 0 {
		t.Errorf("the command is still running: %s", out)
	}
}

// If the data does not arrive completely, the file stays as it was. And what is
// left of the data must not be executed.
func TestRemoteBrokenWrite(t *testing.T) {
	dir := t.TempDir()
	write(t, dir+"/file", "old")
	limit := func(n int64) func(context.Context, []string, io.Reader, io.Writer, io.Writer) error {
		return func(ctx context.Context, args []string, in io.Reader, out, errs io.Writer) error {
			return here(ctx, args, io.LimitReader(in, n), out, errs)
		}
	}
	data := []byte("\x00" + strings.Repeat("echo hacked >hacked\n", 10_000))
	ws := remote(t, &workspace.Remote{Dir: dir, Exec: limit(50_000)})
	if err := ws.WriteFile(t.Context(), "file", data, 0o644); err == nil {
		t.Error("half of the data: no error")
	}
	// Refused before the data is read.
	ws = remote(t, &workspace.Remote{Dir: dir, ReadOnly: true})
	if err := ws.WriteFile(t.Context(), "file", data, 0o644); !errors.Is(err, fs.ErrPermission) {
		t.Error(err)
	}
	time.Sleep(100 * time.Millisecond)
	entries, err := os.ReadDir(dir)
	must(t, err)
	if len(entries) != 1 {
		t.Errorf("files: %v", entries)
	}
	if old, _ := os.ReadFile(dir + "/file"); string(old) != "old" {
		t.Errorf("the file has changed: %.100q", old)
	}
}

// noProc is a reader that hides the environment of processes, as on systems
// without /proc.
type noProc struct{ io.Reader }

func (r noProc) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	copy(p, bytes.ReplaceAll(p[:n], []byte("/proc/self/environ"), []byte("/none/self/environ")))
	return n, err
}

func TestRemoteWithoutProc(t *testing.T) {
	ws := remote(t, &workspace.Remote{Exec: func(ctx context.Context, args []string, in io.Reader, out, errs io.Writer) error {
		return here(ctx, args, noProc{in}, out, errs)
	}})
	beat := "while :; do echo x >>beat; sleep 0.05; done"
	check := func() {
		t.Helper()
		before, err := workspace.ReadFile(t.Context(), ws, "beat", 1<<20)
		must(t, err)
		time.Sleep(300 * time.Millisecond)
		after, _ := workspace.ReadFile(t.Context(), ws, "beat", 1<<20)
		if !bytes.Equal(before, after) {
			t.Error("a process is still running")
		}
	}
	sh(t, ws, "("+beat+") & sleep 0.2")
	check()
	ctx, cancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer cancel()
	if _, err := ws.Run(ctx, &workspace.Command{Args: []string{"/bin/sh", "-c", "(" + beat + ") & " + beat}, Grace: time.Second}); !errors.Is(err, context.DeadlineExceeded) {
		t.Error(err)
	}
	check()
}

func TestSSHArguments(t *testing.T) {
	home := t.TempDir()
	program := fakeSSH(t, home)
	ws := remote(t, &workspace.Remote{Exec: (&workspace.SSH{Host: "test@host", Program: program, Args: []string{"-p", "2222"}}).Exec, Dir: home, Env: map[string]string{"TOKEN": "secret-value"}})
	if out, _ := sh(t, ws, "echo $TOKEN"); out != "secret-value" {
		t.Errorf("output: %q", out)
	}
	args, err := os.ReadFile(program + ".args")
	must(t, err)
	if want := "-a\n-x\n-T\n-p\n2222\n-o\nBatchMode=yes\n-o\nClearAllForwardings=yes\n-o\nServerAliveInterval=15\n-o\nServerAliveCountMax=4\n"; string(args) != want {
		t.Errorf("arguments: %q", args)
	}
	for _, host := range []string{"", "-oProxyCommand=id", "a b", "a\nb", "\x00"} {
		if err := (&workspace.SSH{Host: host, Program: program}).Exec(t.Context(), []string{"true"}, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "not a host") {
			t.Errorf("host %q: %v", host, err)
		}
	}
	if err := (&workspace.SSH{Host: "test@host", Program: program}).Exec(t.Context(), []string{"a\x00"}, nil, nil, nil); err == nil {
		t.Error("NUL: no error")
	}
	if err := (&workspace.SSH{Host: "x", Program: "dachs-no-ssh"}).Exec(t.Context(), []string{"a"}, nil, nil, nil); err == nil {
		t.Error("no program: no error")
	}
	_, err = (&workspace.Remote{Exec: (&workspace.SSH{Host: "other", Program: program}).Exec}).Stat(t.Context(), "a")
	if !errors.Is(err, workspace.ErrUnavailable) || !strings.Contains(err.Error(), "Could not resolve hostname other") {
		t.Errorf("an unknown host: %v", err)
	}
}

// fakeDocker is a program that records its arguments and behaves like a
// container that has started.
func fakeDocker(t *testing.T, script string) (program, log string) {
	t.Helper()
	program = filepath.Join(t.TempDir(), "docker")
	log = program + ".log"
	must(t, os.WriteFile(program, []byte("#!/bin/sh\nprintf '%s\\n' \"$@\" \"\" >>"+log+"\n"+script), 0o755))
	return program, log
}

func TestContainerArguments(t *testing.T) {
	program, log := fakeDocker(t, "case $1 in run) echo ready; cat ;; rm) echo 'Error: No such container: x' >&2; exit 1 ;; esac")
	dir := t.TempDir()
	c, err := workspace.Image{
		Name: "img", Program: program, Container: "name", Memory: 1 << 20, CPUs: 1.5, Processes: 10, User: "u", Network: "bridge", Args: []string{"--label=x"},
		Mounts: []workspace.Mount{{Host: dir + `/a,b"c`, Path: "/x"}, {Host: dir, Path: "/y", Write: true}},
	}.Start(t.Context())
	must(t, err)
	must(t, c.Close())
	must(t, c.Close())
	got, err := os.ReadFile(log)
	must(t, err)
	want := strings.Join([]string{
		"run", "--rm", "--interactive", "--init", "--name=name", "--entrypoint=/bin/sh", "--network=bridge", "--security-opt=no-new-privileges",
		"--pids-limit=10", "--memory=1048576", "--memory-swap=1048576", "--cpus=1.5", "--user=u",
		`--mount=type=bind,"source=` + dir + `/a,b""c",target=/x,readonly`, "--mount=type=bind,source=" + dir + ",target=/y",
		"--label=x", "img", "-c", "echo ready; exec cat >/dev/null", "", "rm", "--force", "name", "", "",
	}, "\n")
	if string(got) != want {
		t.Errorf("arguments:\n%s\nwant:\n%s", got, want)
	}

	must(t, os.Remove(log))
	attached := &workspace.Container{ID: "dev", User: "me", Program: program}
	must(t, attached.Exec(t.Context(), []string{"a b", "c"}, nil, nil, nil))
	must(t, attached.Close())
	if got, _ := os.ReadFile(log); string(got) != "exec\n--interactive\n--user=me\ndev\na b\nc\n\n" {
		t.Errorf("arguments of exec: %q", got)
	}
	if err := (&workspace.Container{ID: "--privileged"}).Exec(t.Context(), nil, nil, nil, nil); err == nil {
		t.Error("a bad ID: no error")
	}
	for _, i := range []workspace.Image{{}, {Name: "-v"}, {Name: "a", Container: "a b"}} {
		if _, err := i.Start(t.Context()); err == nil {
			t.Errorf("%+v: no error", i)
		}
	}
}

// What is on the way to a protected directory is mounted, too.
func TestContainerMounts(t *testing.T) {
	program, log := fakeDocker(t, "case $1 in run) echo ready; cat ;; esac")
	dir := t.TempDir()
	write(t, dir+"/a/b/ro/file", "x")
	c, err := workspace.Image{Name: "img", Program: program, Mounts: []workspace.Mount{
		{Host: dir + "/a/b/ro", Path: "/p/a/b/ro/"}, {Host: dir, Path: "/p", Write: true}, {Host: dir, Path: "/p/a/none/ro"}, {Host: dir, Path: "/q/x/ro"},
	}}.Start(t.Context())
	must(t, err)
	must(t, c.Close())
	got, err := os.ReadFile(log)
	must(t, err)
	var mounts []string
	for line := range strings.Lines(string(got)) {
		if m, ok := strings.CutPrefix(strings.TrimSpace(line), "--mount=type=bind,source="+dir); ok {
			mounts = append(mounts, m)
		}
	}
	if want := ",target=/p /a,target=/p/a /a/b,target=/p/a/b ,target=/q/x/ro,readonly /a/b/ro,target=/p/a/b/ro/,readonly ,target=/p/a/none/ro,readonly"; strings.Join(mounts, " ") != want {
		t.Errorf("%s\nwant\n%s", strings.Join(mounts, " "), want)
	}
}

func TestContainerFailures(t *testing.T) {
	program, _ := fakeDocker(t, "case $1 in run) echo 'no such image' >&2; exit 125 ;; rm) echo 'cannot connect' >&2; exit 1 ;; esac")
	if _, err := (workspace.Image{Name: "img", Program: program}).Start(t.Context()); !errors.Is(err, workspace.ErrUnavailable) || !strings.Contains(err.Error(), "no such image") {
		t.Errorf("a container that does not start: %v", err)
	}
	program, _ = fakeDocker(t, "case $1 in run) exec sleep 60 ;; esac")
	ctx, cancel := context.WithTimeout(t.Context(), 300*time.Millisecond)
	defer cancel()
	if _, err := (workspace.Image{Name: "img", Program: program}).Start(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("a container that takes too long: %v", err)
	}
	program, _ = fakeDocker(t, "case $1 in run) echo ready; cat ;; rm) echo 'cannot connect' >&2; exit 1 ;; esac")
	c, err := workspace.Image{Name: "img", Program: program}.Start(t.Context())
	must(t, err)
	if err := c.Close(); err == nil || !strings.Contains(err.Error(), "cannot connect") {
		t.Errorf("a container that cannot be removed: %v", err)
	}
}

func TestContainerIsolation(t *testing.T) {
	dir := t.TempDir()
	write(t, dir+"/ro/a", "a")
	must(t, os.Mkdir(dir+"/r,w", 0o777))
	write(t, dir+"/r,w/in/ro/a", "a")
	must(t, os.Chmod(dir+"/r,w/in", 0o777))
	image := containerImage(t, workspace.Mount{Host: dir + "/ro", Path: "/ro"}, workspace.Mount{Host: dir + "/r,w", Path: "/rw dir", Write: true}, workspace.Mount{Host: dir + "/r,w/in/ro", Path: "/rw dir/in/ro"})
	image.Memory, image.Processes = 256<<20, 50
	c, err := image.Start(t.Context())
	must(t, err)
	defer c.Close()
	ws := remote(t, &workspace.Remote{Exec: c.Exec, Dir: "/rw dir"})
	for line, ok := range map[string]bool{
		"cat /ro/a": true, "echo x >/ro/a": false, "echo x >b": true, "echo x >in/b": true, "echo x >in/ro/a": false, "mv in out": false, "nc -w 1 1.1.1.1 53 </dev/null": false,
		"test $(cat /sys/class/net/*/operstate | wc -l) = 1": true,
	} {
		if out, exit := sh(t, ws, line); (exit == 0) != ok {
			t.Errorf("%s: status %d: %s", line, exit, out)
		}
	}
	if data, _ := os.ReadFile(dir + "/r,w/b"); string(data) != "x\n" {
		t.Errorf("the file on this machine: %q", data)
	}
	info, err := ws.Info(t.Context())
	if err != nil || info.OS != "linux" || info.Dir != "/rw dir" {
		t.Errorf("Info: %+v, %v", info, err)
	}
	must(t, c.Close())
	if _, err := ws.Stat(t.Context(), "b"); !errors.Is(err, workspace.ErrUnavailable) {
		t.Errorf("after Close: %v", err)
	}
}
