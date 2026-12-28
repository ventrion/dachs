package workspace

import (
	"bytes"
	"context"
	"crypto/rand"
	_ "embed"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math"
	"path"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Remote is a workspace in any place in which a program can be started, such as
// another machine or a container. All it needs there is a POSIX shell with the
// usual programs, which even BusyBox has. [SSH] and [Container] start programs in
// two such places. For another one a function like this is enough:
//
//	pod := func(ctx context.Context, args []string, in io.Reader, out, errs io.Writer) error {
//		c := exec.CommandContext(ctx, "kubectl", append([]string{"exec", "-i", "my-pod", "--"}, args...)...)
//		c.Stdin, c.Stdout, c.Stderr, c.WaitDelay = in, out, errs, time.Second
//		return c.Run()
//	}
//	ws := &workspace.Remote{Exec: pod, Dir: "/app"}
//
// The program is always a shell that gets its orders through its input, so
// commands, their environment and the contents of files do not appear in a list
// of processes. As starting one can take a while, shells are used again. They
// end when they have had nothing to do for a minute, and with Close.
//
// The file methods check on the other side that they stay in the directories of
// the workspace. That prevents mistakes, but a process there which exchanges a
// file for a link at the right moment can deceive it. What confines the commands
// has to confine the files as well.
//
// If the connection breaks for good while a command runs, nobody stops the
// command. On systems other than Linux this is also true for processes that a
// command has moved to a session of their own.
type Remote struct {
	// Exec runs a program and returns when it has ended, even if nothing comes
	// from stdin, with an error if it failed or could not be started. args are
	// always the same few words. stdin has to be passed on as it arrives; stdout
	// and stderr are separate. When ctx is done Exec should give up the
	// connection.
	Exec func(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) error
	// Dir is the working directory. By default it is the one Exec starts in.
	Dir string
	// Readable and Writable are further directories that belong to the
	// workspace, see [Local].
	Readable, Writable []string
	// ReadOnly protects Dir. There are no commands then, because nothing would
	// keep them from writing.
	ReadOnly bool
	// Env is set for all commands, in addition to what Exec provides.
	Env map[string]string

	mu   sync.Mutex
	idle []*line
}

// bootstrap executes every line it reads. Any login shell passes it on
// unchanged. It does not read more than a line at a time, because what follows
// can be the input of a command.
var bootstrap = []string{"/bin/sh", "-c", `while IFS= read -r l; do eval "$l"; done`}

//go:embed remote.sh
var library string

// script is a program for the shell on the other side. It calls ready when it
// has checked everything. What it writes before is not output, and if it fails
// before, run returns an error.
type script struct {
	body   string
	stdin  io.Reader
	stdout io.Writer
	stderr io.Writer
	grace  time.Duration
	// clean makes sure that nothing of the script goes on when it has ended.
	clean bool
	// loose scripts end by themselves when the connection is closed.
	loose bool
}

// quote returns a word that a POSIX shell reads as s.
func quote(s string) string { return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'" }

// text returns the script with everything it needs as a single line.
func (r *Remote) text(s *script, word, id string) string {
	var b strings.Builder
	rw := "w"
	if r.ReadOnly {
		rw = "r"
	}
	fmt.Fprintf(&b, "t=%s k=%s=%s dir=%s rw=%s\nplaces() {\n:\n", word, marker, id, quote(remoteDir(r.Dir)), rw)
	for _, d := range r.Readable {
		fmt.Fprintf(&b, "belongs %s r\n", quote(remoteDir(d)))
	}
	for _, d := range r.Writable {
		fmt.Fprintf(&b, "belongs %s w\n", quote(remoteDir(d)))
	}
	fmt.Fprintf(&b, "}\nsay $$; say $$ >&2\n(\nexport \"$k\"\n%s\n)", s.body)
	if s.stdin == nil {
		b.WriteString(" </dev/null")
	}
	if merged(s) {
		b.WriteString(" 2>&1")
	}
	b.WriteString("\ne=$?\n")
	if s.clean {
		b.WriteString("finish \"$k\" $$\n")
	}
	b.WriteString("say $e >&2; say $e")
	if s.stdin != nil {
		// The shell would execute what is left of the input.
		b.WriteString("\nexit")
	}
	return oneLine(b.String())
}

// oneLine makes a program fit into a line. Line feeds become the variable nl,
// which the greeting of a line sets.
func oneLine(program string) string {
	return "eval " + strings.ReplaceAll(quote(program), "\n", `'"$nl"'`) + "\n"
}

func merged(s *script) bool { return s.stdout != nil && same(s.stdout, s.stderr) }

// remoteDir keeps cd from searching a directory or taking it for the last one.
func remoteDir(dir string) string {
	if dir == "" || path.IsAbs(dir) {
		return dir
	}
	return "./" + dir
}

// scriptErrors are the statuses with which scripts fail. See also remote.sh.
var scriptErrors = map[int]error{
	3: fs.ErrNotExist, 4: fs.ErrPermission, 5: ErrOutside, 6: errIsDir, 7: errNotDir, 8: errNotFile,
	9: fs.ErrExist, 10: errNotEmpty, 11: errReadOnly, 12: errRoot, 14: errLinks, 15: errHolds,
}

// run executes a script and returns its status.
func (r *Remote) run(ctx context.Context, s *script) (int, error) {
	l, err := r.line(ctx, s.stdin == nil)
	if err != nil {
		return -1, err
	}
	word, id := rand.Text(), rand.Text()
	out, errs := newFrame(s.stdout, word), newFrame(s.stderr, word)
	if merged(s) {
		errs.w = nil
	}
	l.out.set(out)
	l.errs.set(errs)
	go func() {
		_, err := io.WriteString(l.feed, l.greeting()+r.text(s, word, id))
		if s.stdin != nil {
			if err == nil {
				io.Copy(l.feed, s.stdin)
			}
			l.feed.Close()
		}
	}()

	complete := l.await(out, errs, ctx.Done())
	var stopped, alive error // alive is set if the script may still be running
	switch {
	case complete:
	case ctx.Err() != nil:
		stopped = context.Cause(ctx)
		if !s.loose {
			if alive = r.stop(context.WithoutCancel(ctx), id, l, out, s.grace); alive == nil {
				late := make(chan struct{})
				defer time.AfterFunc(drainTime, func() { close(late) }).Stop()
				complete = l.await(out, errs, late)
			}
		}
	case !s.loose && out.pid != "" && out.status < 0:
		// The connection is lost, but the script goes on without it.
		alive = r.stop(ctx, id, l, out, 0)
	}
	l.out.set(nil)
	l.errs.set(nil)
	if complete && s.stdin == nil {
		r.release(l)
	} else {
		l.close(complete)
	}

	if stopped != nil {
		err = fmt.Errorf("stopped: %w", stopped)
	} else if out.status < 0 {
		err = l.failure(out, errs)
	}
	switch {
	case alive != nil:
		return -1, fmt.Errorf("%w; it may still be running: %w", err, alive)
	case err != nil:
		return -1, err
	case out.ready:
		return out.status, nil
	case scriptErrors[out.status] != nil:
		return -1, scriptErrors[out.status]
	case out.status == 13:
		return -1, fmt.Errorf("%w: %s", ErrUnavailable, out.failure)
	case out.failure != "":
		return -1, errors.New(out.failure)
	}
	return -1, fmt.Errorf("the script failed with status %d", out.status)
}

// stop ends a script by means of another one, because closing its connection
// would not stop what it has started.
func (r *Remote) stop(ctx context.Context, id string, l *line, out *frame, grace time.Duration) error {
	pid := ""
	select {
	case <-out.begun:
		pid = out.pid
	default:
		l.cancel() // before it begins, if possible
	}
	ctx, end := context.WithTimeout(ctx, grace+30*time.Second)
	defer end()
	tenths := int(math.Ceil(grace.Seconds() * 10))
	exit, err := r.run(ctx, &script{body: fmt.Sprintf("ready\nstop %s=%s %s %d", marker, id, quote(pid), tenths), loose: true})
	if err == nil && exit != 0 {
		err = errors.New("it does not react")
	}
	return err
}

// frame takes the output of a script out of everything that arrives. What comes
// before it, like the greeting of a login shell, is noise.
type frame struct {
	w     io.Writer
	start []byte // of a line the script says about itself
	held  []byte
	noise tail

	begun, ended chan struct{}
	pid          string // set when begun
	ready        bool
	failure      string
	status       int // negative until ended
}

// newFrame returns a frame for the output of the script that has the given
// word. The control character before the word is so rare that almost no output
// has to be held back until it is certain that it is not such a line.
func newFrame(w io.Writer, word string) *frame {
	return &frame{w: w, noise: tail{max: 4 << 10}, start: []byte("\x1d" + word + " "), begun: make(chan struct{}), ended: make(chan struct{}), status: -1}
}

func (f *frame) Write(p []byte) (int, error) {
	data := append(f.held, p...)
	f.held = nil
	for len(data) > 0 && f.status < 0 {
		i := bytes.Index(data, f.start)
		if i < 0 {
			// The end may be the beginning of such a line.
			if j := bytes.LastIndexByte(data, f.start[0]); j >= 0 && bytes.HasPrefix(f.start, data[j:]) {
				f.held, data = bytes.Clone(data[j:]), data[:j]
			}
			f.pass(data)
			break
		}
		f.pass(data[:i])
		word, rest, complete := bytes.Cut(data[i+len(f.start):], []byte("\n"))
		if !complete {
			f.held = bytes.Clone(data[i:])
			break
		}
		f.said(string(word))
		data = rest
	}
	return len(p), nil
}

func (f *frame) said(word string) {
	status, err := strconv.Atoi(word)
	switch {
	case f.pid == "":
		f.pid = word
		close(f.begun)
	case word == "ok":
		f.ready = true
	case word != "" && word[0] == '!':
		f.failure = strings.TrimSpace(word[1:])
	case err == nil:
		f.status = status
		close(f.ended)
	}
}

func (f *frame) pass(p []byte) {
	switch {
	case len(p) == 0:
	case f.pid == "":
		f.noise.Write(p)
	case f.w != nil:
		if _, err := f.w.Write(p); err != nil {
			f.w = nil // the script goes on without anybody listening
		}
	}
}

// Info implements [Workspace].
func (r *Remote) Info(ctx context.Context) (*Info, error) {
	out, err := r.output(ctx, `base; ready; printf '%s\n' "$(uname -s)" "$(uname -m)" "$(command -v bash || command -v sh)" "$root"`)
	if err != nil {
		return nil, fmt.Errorf("workspace: %w", err)
	}
	words := strings.SplitN(string(out), "\n", 4)
	if len(words) != 4 {
		return nil, fmt.Errorf("%w: unexpected answer %q", ErrUnavailable, out)
	}
	info := &Info{Dir: strings.TrimSuffix(words[3], "\n"), OS: strings.ToLower(words[0]), Arch: words[1]}
	if arch, ok := map[string]string{"x86_64": "amd64", "aarch64": "arm64", "i686": "386", "armv7l": "arm"}[words[1]]; ok {
		info.Arch = arch
	}
	if !r.ReadOnly {
		info.Shell = []string{words[2], "-c"}
	}
	return info, nil
}

// maxOutput is how much the scripts of the file methods may answer.
const maxOutput = 64 << 20

// output runs a script and returns what it writes.
func (r *Remote) output(ctx context.Context, body string) ([]byte, error) {
	out := &buffer{max: maxOutput}
	errs := &tail{max: 4 << 10}
	exit, err := r.run(ctx, &script{body: body, stdout: out, stderr: errs, loose: true})
	switch {
	case err != nil:
		return nil, err
	case out.full:
		return nil, fmt.Errorf("more than %d bytes", maxOutput)
	case exit != 0:
		return nil, fmt.Errorf("status %d: %s", exit, errs)
	}
	return out.data, nil
}

type buffer struct {
	max  int
	data []byte
	full bool
}

func (b *buffer) Write(p []byte) (int, error) {
	if len(b.data)+len(p) > b.max {
		b.full = true
		return 0, io.ErrShortBuffer
	}
	b.data = append(b.data, p...)
	return len(p), nil
}

// Run implements [Workspace].
func (r *Remote) Run(ctx context.Context, c *Command) (int, error) {
	if r.ReadOnly {
		return -1, fmt.Errorf("workspace: commands in a read-only directory: %w", errors.ErrUnsupported)
	}
	if err := c.check(); err != nil {
		return -1, err
	}
	dir := path.Clean(c.Dir) // "" becomes "."
	if err := checkName("chdir", dir); err != nil {
		return -1, err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "base; locate %s follow\n", quote(dir))
	b.WriteString("exists || fail 3; [ -d \"./$b\" ] || fail 7; cd -P -- \"./$b\" 2>/dev/null || fail 4; ready\n")
	for _, env := range []map[string]string{r.Env, c.Env} {
		if err := checkEnv(env); err != nil {
			return -1, err
		}
		for _, name := range slices.Sorted(maps.Keys(env)) {
			fmt.Fprintf(&b, "export %s=%s\n", name, quote(env[name]))
		}
	}
	b.WriteString("exec")
	for _, a := range c.Args {
		b.WriteString(" " + quote(a))
	}
	exit, err := r.run(ctx, &script{body: b.String(), stdin: c.Stdin, stdout: c.Stdout, stderr: c.Stderr, grace: c.Grace, clean: true})
	if err != nil {
		if !fatal(ctx, err) {
			err = pathError("chdir", c.Dir, err)
		}
		return -1, err
	}
	return exit, nil
}
