package workspace

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Image describes a container to start with docker or podman:
//
//	c, err := workspace.Image{
//		Name:   "golang:1.27",
//		Mounts: []workspace.Mount{{Host: ".", Path: "/project", Write: true}},
//		Memory: 2 << 30,
//	}.Start(ctx)
//	if err != nil {
//		return err
//	}
//	defer c.Close()
//	ws := &workspace.Remote{Exec: c.Exec, Dir: "/project"}
//
// Everything in the container belongs to the agent. What it cannot do is to use
// the network, unless Network is set, to get more privileges than it has, and to
// see files of this machine other than the Mounts. Files that others execute
// later are a way out of it, so consider to mount the hooks of a repository
// without Write.
type Image struct {
	// Name of the image. It must contain a POSIX shell.
	Name string
	// Mounts are directories and files of this machine for the container.
	Mounts []Mount
	// Network is a network of docker, such as "bridge". The default is "none".
	Network string
	// Memory in bytes, CPUs and Processes limit what the container uses. By
	// default it can have all of the machine but no more than 2048 processes.
	Memory    int64
	CPUs      float64
	Processes int
	// User is whose name programs run under. The default is up to the image. With
	// docker, which often runs as root, files written to Mounts belong to this
	// user.
	User string
	// Args are further arguments for "docker run", such as "--pull=never".
	Args []string
	// Program is docker or podman, or the path of one. By default the first one
	// that is installed is used.
	Program string
	// Container is the name for the container. The default is a random one that
	// begins with "dachs-".
	Container string
}

// Mount is a directory or file of this machine that a container can use.
type Mount struct {
	Host string // on this machine
	Path string // in the container
	// Write lets the container change it.
	Write bool
}

// Container is a running container. One that was not started by [Image.Start]
// only needs an ID.
type Container struct {
	// ID is the name or ID.
	ID string
	// User is whose name programs run under, if not that of the container.
	User string
	// Program is docker or podman, see [Image].
	Program string

	stop func() error
}

// Exec runs a program in the container. It is meant for [Remote.Exec].
func (c *Container) Exec(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	if err := checkWord("container", c.ID); err != nil {
		return err
	}
	argv := []string{"exec", "--interactive"}
	if c.User != "" {
		argv = append(argv, "--user="+c.User)
	}
	return client(ctx, containerProgram(c.Program), append(append(argv, c.ID), args...), stdin, stdout, stderr)
}

// Close stops and removes a container started by [Image.Start], with everything
// in it. Others are left alone.
func (c *Container) Close() error {
	if c.stop == nil {
		return nil
	}
	return c.stop()
}

func containerProgram(name string) string {
	if name != "" {
		return name
	}
	if _, err := exec.LookPath("docker"); err != nil {
		return "podman"
	}
	return "docker"
}

func checkWord(what, s string) error {
	if s == "" || s[0] == '-' || strings.ContainsAny(s, " \t\r\n\x00") {
		return fmt.Errorf("workspace: %q is not a name for a %s", s, what)
	}
	return nil
}

// mounts returns the Mounts and with them the directories on the way from one
// that can be written to one that cannot, since only mounted directories cannot
// be renamed.
func (i Image) mounts() ([]Mount, error) {
	all := slices.Clone(i.Mounts)
	for _, inner := range i.Mounts {
		if inner.Write {
			continue
		}
		target := path.Clean(inner.Path)
		var outer *Mount
		for _, m := range i.Mounts {
			dir := path.Clean(m.Path)
			if _, ok := within(dir, target); ok && dir != target && (outer == nil || len(dir) > len(path.Clean(outer.Path))) {
				outer = &m
			}
		}
		if outer == nil || !outer.Write {
			continue
		}
		dir := path.Clean(outer.Path)
		for d := path.Dir(target); len(d) > len(dir); d = path.Dir(d) {
			rest, _ := within(dir, d)
			host := filepath.Join(outer.Host, filepath.FromSlash(rest))
			if info, err := os.Lstat(host); err != nil || !info.IsDir() || slices.ContainsFunc(all, func(m Mount) bool { return path.Clean(m.Path) == d }) {
				continue
			}
			all = append(all, Mount{Host: host, Path: d, Write: true})
		}
	}
	slices.SortStableFunc(all, func(a, b Mount) int { return len(path.Clean(a.Path)) - len(path.Clean(b.Path)) })
	return all, nil
}

// Start starts a container. ctx is only for the start. The container runs until
// Close is called or this program ends, even if it crashes.
func (i Image) Start(ctx context.Context) (*Container, error) {
	name := cmp.Or(i.Container, "dachs-"+strings.ToLower(rand.Text()))
	if err := errors.Join(checkWord("image", i.Name), checkWord("container", name)); err != nil {
		return nil, err
	}
	program := containerProgram(i.Program)
	args := []string{
		"run", "--rm", "--interactive", "--init", "--name=" + name, "--entrypoint=/bin/sh",
		"--network=" + cmp.Or(i.Network, "none"), "--security-opt=no-new-privileges",
		"--pids-limit=" + strconv.Itoa(cmp.Or(i.Processes, 2048)),
	}
	if i.Memory > 0 {
		// Without the second one the container can use as much swap space again.
		args = append(args, fmt.Sprintf("--memory=%d", i.Memory), fmt.Sprintf("--memory-swap=%d", i.Memory))
	}
	if i.CPUs > 0 {
		args = append(args, "--cpus="+strconv.FormatFloat(i.CPUs, 'f', -1, 64))
	}
	if i.User != "" {
		args = append(args, "--user="+i.User)
	}
	mounts, err := i.mounts()
	if err != nil {
		return nil, err
	}
	for _, m := range mounts {
		host, err := filepath.Abs(m.Host)
		if err != nil {
			return nil, err
		}
		mount := []string{"type=bind", "source=" + host, "target=" + m.Path}
		if !m.Write {
			mount = append(mount, "readonly")
		}
		args = append(args, "--mount="+csvLine(mount))
	}
	args = append(args, i.Args...)
	// The container lives as long as something holds its input, which this
	// process does. So it cannot be left behind.
	args = append(args, i.Name, "-c", "echo ready; exec cat >/dev/null")

	life, end := context.WithCancel(context.WithoutCancel(ctx))
	in, hold := io.Pipe()
	out, said := io.Pipe()
	errs := &tail{max: 4 << 10}
	ended := make(chan struct{})
	var failure error
	go func() {
		defer close(ended)
		failure = client(life, program, args, in, said, errs)
		in.Close()
		said.CloseWithError(io.EOF)
	}()
	c := &Container{ID: name, Program: program}
	c.stop = sync.OnceValue(func() error {
		defer end()
		hold.Close()
		select {
		case <-ended:
			// The container has been removed, or there never was one.
		case <-time.After(drainTime):
		}
		ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), time.Minute)
		defer cancel()
		var answer tail
		answer.max = 1 << 10
		err := client(ctx, program, []string{"rm", "--force", name}, nil, nil, &answer)
		if err != nil && strings.Contains(strings.ToLower(answer.String()), "no such container") {
			err = nil
		}
		if err != nil {
			err = fmt.Errorf("workspace: removing container %s: %w: %s", name, err, answer.String())
		}
		end()
		<-ended
		return err
	})

	ready := make(chan bool, 1)
	go func() {
		r := bufio.NewReader(out)
		line, _ := r.ReadString('\n')
		ready <- line == "ready\n"
		io.Copy(io.Discard, r)
	}()
	select {
	case ok := <-ready:
		if ok {
			return c, nil
		}
	case <-ctx.Done():
		return nil, errors.Join(context.Cause(ctx), c.Close())
	}
	<-ended
	c.Close()
	return nil, fmt.Errorf("%w: the container did not start: %s (%v)", ErrUnavailable, bytes.TrimSpace(errs.data), failure)
}

// csvLine joins the fields of a --mount option, which is read as CSV.
func csvLine(fields []string) string {
	for i, f := range fields {
		if strings.ContainsAny(f, ",\"\n") {
			fields[i] = `"` + strings.ReplaceAll(f, `"`, `""`) + `"`
		}
	}
	return strings.Join(fields, ",")
}
