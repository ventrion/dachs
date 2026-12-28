package workspace

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// marker is an environment variable that every command gets and passes on to its
// children. It finds processes that have left the process group.
const marker = "DACHS_COMMAND_ID"

// process is a program on this machine that is about to run.
type process struct {
	path   string // absolute
	args   []string
	dir    string
	env    []string
	stdin  io.Reader
	stdout io.Writer
	stderr io.Writer
	extra  []*os.File // for the child, from descriptor 3
	grace  time.Duration

	// client marks a trusted program that serves as a connection, like ssh and
	// docker. It can start helpers that have to stay when it ends, so only the
	// program itself is stopped.
	client bool
	// supervised says that the program is a supervisor, which must not get the
	// signal to end but passes on the status of the program in it.
	supervised bool

	id string // the value of the marker
}

// drainTime is how long output is awaited, after the program has ended, from
// something that still holds its end of the pipe.
const drainTime = 2 * time.Second

// run starts the program, and returns once it has ended, all processes it
// started are gone and all its output has been written.
func (p *process) run(ctx context.Context) (int, error) {
	if ctx.Err() != nil {
		return -1, context.Cause(ctx)
	}
	idle := drainTime
	if p.client {
		idle = drainTime / 10
	} else {
		p.id = rand.Text()
		p.env = append(p.env, marker+"="+p.id)
	}

	var ours, theirs []*os.File
	closeAll := func(files []*os.File) {
		for _, f := range files {
			f.Close()
		}
	}
	defer func() { closeAll(ours) }()
	files := make([]*os.File, 3, 3+len(p.extra))

	var stdin *os.File // our end, if there is something to copy
	switch in := p.stdin.(type) {
	case nil:
		null, err := os.Open(os.DevNull)
		if err != nil {
			return -1, err
		}
		theirs = append(theirs, null)
		files[0] = null
	case *os.File:
		files[0] = in
	default:
		r, w, err := os.Pipe()
		if err != nil {
			return -1, err
		}
		theirs, ours = append(theirs, r), append(ours, w)
		files[0], stdin = r, w
	}

	var outputs []*output
	attach := func(w io.Writer) (*os.File, error) {
		if w == nil {
			null, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
			if err == nil {
				theirs = append(theirs, null)
			}
			return null, err
		}
		r, child, err := os.Pipe()
		if err != nil {
			return nil, err
		}
		theirs, ours = append(theirs, child), append(ours, r)
		outputs = append(outputs, &output{r: r, w: w, idle: idle})
		return child, nil
	}
	var err error
	if files[1], err = attach(p.stdout); err == nil {
		if p.stderr != nil && same(p.stdout, p.stderr) {
			files[2] = files[1]
		} else {
			files[2], err = attach(p.stderr)
		}
	}
	if err != nil {
		closeAll(theirs)
		return -1, err
	}

	child, err := os.StartProcess(p.path, p.args, &os.ProcAttr{Dir: p.dir, Env: p.env, Files: append(files, p.extra...), Sys: newSession()})
	closeAll(theirs)
	if err != nil {
		return -1, err
	}
	if stdin != nil {
		go func() {
			io.Copy(stdin, p.stdin)
			stdin.Close()
		}()
	}
	var copying sync.WaitGroup
	for _, o := range outputs {
		copying.Go(o.copy)
	}

	var mu sync.Mutex // guards against signals to a process ID that is no longer ours
	var stopped, reaped bool
	exited := make(chan struct{})
	signal := func(kill bool) {
		mu.Lock()
		defer mu.Unlock()
		if !reaped {
			stopped = true
			p.signal(child, kill)
		}
	}
	unhook := context.AfterFunc(ctx, func() {
		if p.grace > 0 {
			signal(false)
			select {
			case <-exited:
				return
			case <-time.After(p.grace):
			}
		}
		signal(true)
	})
	// While the program has not been reaped, its group cannot belong to anybody
	// else. Where the system does not offer to wait without reaping, that is
	// only very likely.
	var state *os.ProcessState
	waited := !awaitExit(child)
	if waited {
		state, err = child.Wait()
	}
	close(exited)
	mu.Lock()
	if !p.client {
		p.killRest(child.Pid)
	}
	if !waited {
		state, err = child.Wait()
	}
	reaped = true
	mu.Unlock()
	unhook()

	for _, o := range outputs {
		o.finish()
	}
	copying.Wait()
	switch {
	case stopped:
		return -1, fmt.Errorf("%s was stopped: %w", filepath.Base(p.args[0]), context.Cause(ctx))
	case err != nil:
		return -1, err
	}
	return exitStatus(state), nil
}

// output copies what a program writes. It never stops reading before the end,
// because the program would block.
type output struct {
	r     *os.File
	w     io.Writer
	idle  time.Duration
	ended atomic.Bool
}

func (o *output) copy() {
	buf := make([]byte, 32<<10)
	broken := false
	for {
		if o.ended.Load() {
			o.r.SetReadDeadline(time.Now().Add(o.idle))
		}
		n, err := o.r.Read(buf)
		if n > 0 && !broken {
			_, werr := o.w.Write(buf[:n])
			broken = werr != nil
		}
		if err != nil {
			return
		}
	}
}

// finish makes copy end when nothing more arrives. The program has ended, but
// something it started may have the pipe.
func (o *output) finish() {
	o.ended.Store(true)
	o.r.SetReadDeadline(time.Now().Add(o.idle))
}

// same reports whether two writers are the same. Comparing can panic if their
// type is not comparable.
func same(a, b io.Writer) (equal bool) {
	defer func() { _ = recover() }()
	return a == b
}

// lookPath finds a program the way a shell in directory dir does. The status is
// 127 if there is none and 126 if it is not executable.
func lookPath(program, dir, path string) (string, int) {
	status := 127
	try := func(file string) bool {
		if !filepath.IsAbs(file) {
			file = filepath.Join(dir, file)
		}
		info, err := os.Stat(file)
		switch {
		case err != nil:
			return false
		case !info.Mode().IsRegular() || !executable(info):
			status = 126
			return false
		}
		program = file
		return true
	}
	if strings.ContainsRune(program, '/') || filepath.IsAbs(program) {
		if try(program) {
			return program, 0
		}
		return "", status
	}
	for _, d := range filepath.SplitList(path) {
		if d == "" {
			d = "."
		}
		for _, ext := range extensions {
			if try(filepath.Join(d, program+ext)) {
				return program, 0
			}
		}
	}
	return "", status
}

// notRun reports a program that could not be started like a shell does.
func notRun(c *Command, status int) int {
	reason := "command not found"
	if status == 126 {
		reason = "cannot be executed"
	}
	if c.Stderr != nil {
		fmt.Fprintf(c.Stderr, "%s: %s\n", c.Args[0], reason)
	}
	return status
}

// startFailure returns the exit status for an error of starting a program that
// exists, or 0 if it is not the program's fault.
func startFailure(err error) int {
	if pe, ok := errors.AsType[*os.PathError](err); ok && (errors.Is(pe, fs.ErrPermission) || badFormat(pe)) {
		return 126
	}
	return 0
}
