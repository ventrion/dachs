package workspace

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
)

// Bubblewrap is a directory of this machine in which commands run in a sandbox,
// made by the program bwrap on Linux. They see the directories of the workspace
// and the system's programs in /usr, /etc and so on, but not the rest of the
// machine: neither home directories nor other processes, nor the network. Files
// they write elsewhere, for example in /tmp or the home directory, are gone when
// the command ends.
//
// Tools that are installed in a home directory have to be added to Readable, and
// caches that should stay to Writable.
//
// The sandbox does not limit memory, processor time or disk space, and it
// shares the kernel. Files that others execute later are a way out of it: with a
// repository as working directory, consider to protect its hooks with
// Readable: []string{".git/hooks", ".git/config"}.
type Bubblewrap struct {
	Local
	// Network lets commands use the network, including services of this machine.
	Network bool
	// Program is the path of bwrap if it is not in PATH.
	Program string
	// Args are further arguments for bwrap, such as "--disable-userns".
	Args []string
}

// systemDirs hold programs and what they need.
var systemDirs = []string{"/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt", "/nix/store", "/gnu/store"}

// secretFiles are readable in the sandbox if this process belongs to root.
var secretFiles = []string{"/etc/shadow", "/etc/shadow-", "/etc/gshadow", "/etc/gshadow-", "/etc/sudoers"}

// resolverDirs contain what /etc/resolv.conf links to.
var resolverDirs = []string{"/run/systemd/resolve", "/run/NetworkManager", "/run/resolvconf"}

// Info implements [Workspace].
func (b *Bubblewrap) Info(ctx context.Context) (*Info, error) {
	info, err := b.Local.Info(ctx)
	if err == nil {
		info.Shell = localShell()
	}
	return info, err
}

// Run implements [Workspace].
func (b *Bubblewrap) Run(ctx context.Context, c *Command) (int, error) {
	if err := c.check(); err != nil {
		return -1, err
	}
	dir, err := b.commandDir(c.Dir)
	if err != nil {
		return -1, err
	}
	env, err := b.environ(c)
	if err != nil {
		return -1, err
	}
	places, err := b.places()
	if err != nil {
		return -1, err
	}
	program, err := b.program(places)
	if err != nil {
		return -1, err
	}
	args, err := b.arguments(places, dir, env["HOME"])
	if err != nil {
		return -1, err
	}
	// bwrap itself reports a missing program like any other failure, a shell
	// does it with the usual status.
	args = append(append(args, "--", "/bin/sh", "-c", `exec "$@"`, "sh"), c.Args...)

	// bwrap writes the exit status there, but only if it got as far as to start
	// the command. Its own failures would look like those of the command.
	status, child, err := os.Pipe()
	if err != nil {
		return -1, err
	}
	defer status.Close()
	report := make(chan []byte, 1)
	go func() {
		data, _ := io.ReadAll(io.LimitReader(status, 4<<10))
		report <- data
	}()
	said := &tail{max: 2 << 10}
	stdout, stderr := c.Stdout, io.Writer(said)
	if c.Stderr != nil {
		stderr = &both{c.Stderr, said}
		if same(c.Stdout, c.Stderr) {
			stdout = stderr
		}
	}
	p := &process{
		path: program, args: append([]string{"bwrap"}, args...), dir: "/", env: list(env), extra: []*os.File{child},
		stdin: c.Stdin, stdout: stdout, stderr: stderr, grace: c.Grace, supervised: true,
	}
	exit, err := p.run(ctx)
	child.Close()
	if err != nil {
		return exit, err
	}
	if exit != 0 && !bytes.Contains(<-report, []byte(`"exit-code"`)) {
		return -1, fmt.Errorf("%w: the sandbox did not start: %s", ErrUnavailable, cmp.Or(said.String(), fmt.Sprintf("bwrap: exit status %d", exit)))
	}
	return exit, nil
}

func (b *Bubblewrap) program(places []place) (string, error) {
	path, err := exec.LookPath(cmp.Or(b.Program, "bwrap"))
	if err == nil {
		path, err = filepath.Abs(path)
	}
	if err != nil {
		return "", fmt.Errorf("%w: commands need the program bwrap (bubblewrap), which exists for Linux only: %w", ErrUnavailable, err)
	}
	for _, p := range places {
		if _, ok := within(p.dir, path); ok && p.write {
			return "", fmt.Errorf("workspace: %s can be changed by commands", path)
		}
	}
	return path, nil
}

func (b *Bubblewrap) arguments(places []place, dir, home string) ([]string, error) {
	args := []string{
		"--die-with-parent", "--new-session", "--cap-drop", "ALL", "--json-status-fd", "3",
		"--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-uts", "--unshare-cgroup-try",
	}
	if !b.Network {
		args = append(args, "--unshare-net")
	}
	for _, d := range systemDirs {
		args = append(args, "--ro-bind-try", d, d)
	}
	for _, f := range secretFiles {
		if _, err := os.Stat(f); err == nil {
			args = append(args, "--ro-bind", "/dev/null", f)
		}
	}
	args = append(args, "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/run", "--tmpfs", "/var/tmp")
	if b.Network {
		for _, d := range resolverDirs {
			args = append(args, "--ro-bind-try", d, d)
		}
	}
	if filepath.IsAbs(home) {
		args = append(args, "--dir", home)
	}
	mounts, err := b.mounts(places)
	if err != nil {
		return nil, err
	}
	for _, p := range mounts {
		option := "--ro-bind"
		if p.write {
			option = "--bind"
		}
		args = append(args, option, p.dir, p.dir)
	}
	return append(append(args, b.Args...), "--chdir", dir), nil
}

// mounts returns the places in the order in which they have to be mounted: each
// one before those in it. Only mounted directories cannot be renamed, so those
// on the way from a writable place to one that is not are mounted as well.
func (b *Bubblewrap) mounts(places []place) ([]place, error) {
	depth := func(a, b place) int { return len(a.dir) - len(b.dir) }
	places = slices.Clone(places)
	slices.SortStableFunc(places, depth)
	all := slices.Clone(places)
	for i, p := range places {
		if p.dir == "/" && p.write {
			return nil, errors.New("workspace: a sandbox cannot have / as a writable directory")
		}
		for _, outer := range slices.Backward(places[:i]) {
			if _, ok := within(outer.dir, p.dir); !ok {
				continue
			}
			if outer.write && !p.write {
				for _, d := range between(outer.dir, p.dir) {
					if !slices.ContainsFunc(all, func(p place) bool { return p.dir == d }) {
						all = append(all, place{dir: d, write: true})
					}
				}
			}
			break
		}
	}
	slices.SortStableFunc(all, depth)
	return all, nil
}

// tail keeps the end of what is written to it.
type tail struct {
	max  int
	data []byte
}

func (t *tail) Write(p []byte) (int, error) {
	t.data = append(t.data, p[max(0, len(p)-t.max):]...)
	t.data = t.data[max(0, len(t.data)-t.max):]
	return len(p), nil
}

func (t *tail) String() string { return strings.TrimSpace(string(t.data)) }

// both writes to two writers. Unlike [io.MultiWriter] it is comparable, and the
// second one gets everything.
type both struct{ first, second io.Writer }

func (b *both) Write(p []byte) (int, error) {
	b.second.Write(p)
	return b.first.Write(p)
}
