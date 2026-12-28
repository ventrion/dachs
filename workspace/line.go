package workspace

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"sync"
	"time"
)

const (
	idleTime = time.Minute // after which an unused shell ends
	maxIdle  = 4
	// A shell that has been idle for longer than this is asked whether it is
	// still there, before it gets something that must not be done twice.
	freshTime = time.Second
)

// line is a connection to a shell on the other side that executes one script
// after the other.
type line struct {
	feed      *os.File
	out, errs relay
	greeted   bool
	cancel    context.CancelFunc
	dead      chan struct{} // closed when Exec has returned
	err       error         // of Exec
	since     time.Time     // when it became idle
	timer     *time.Timer
}

// relay passes output on to the frame of the current script.
type relay struct {
	mu    sync.Mutex
	f     *frame
	other tail // what came when there was no script
}

func (r *relay) set(f *frame) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.f = f
}

func (r *relay) Write(p []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.f == nil {
		return r.other.Write(p)
	}
	return r.f.Write(p)
}

// line returns a shell with nothing to do. If again is set it can be one that
// has been used before.
func (r *Remote) line(ctx context.Context, again bool) (*line, error) {
	if ctx.Err() != nil {
		return nil, context.Cause(ctx)
	}
	if r.Exec == nil {
		return nil, errors.New("workspace: Remote.Exec is not set")
	}
	for again {
		l := r.take()
		if l == nil {
			break
		}
		if l.answers(ctx) {
			return l, nil
		}
		l.close(false)
	}
	// With a file as input, os/exec does not wait for it when the program has
	// ended. With any other reader it does, and there may be nothing to come.
	in, feed, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	// The shell can outlive the call it is started for.
	life, cancel := context.WithCancel(context.WithoutCancel(ctx))
	l := &line{feed: feed, cancel: cancel, dead: make(chan struct{})}
	l.out.other.max, l.errs.other.max = 4<<10, 4<<10
	go func() {
		defer close(l.dead)
		l.err = r.Exec(life, bootstrap, in, &l.out, &l.errs)
		in.Close()
	}()
	return l, nil
}

// greeting returns what a shell has to get before its first script.
func (l *line) greeting() string {
	if l.greeted {
		return ""
	}
	l.greeted = true
	return `nl=$(printf '\nx') nl=${nl%x}` + "\n" + oneLine(library)
}

// await waits for the end of a script and reports whether it has come.
func (l *line) await(out, errs *frame, giveUp <-chan struct{}) bool {
	select {
	case <-out.ended:
	case <-l.dead:
		return false
	case <-giveUp:
		return false
	}
	// What is left of the error output takes another way.
	select {
	case <-errs.ended:
		return true
	case <-l.dead:
	case <-giveUp:
	case <-time.After(drainTime):
	}
	return false
}

// answers reports whether the connection still works, as far as that is not
// certain. It must not turn out later, because then nobody knows whether the
// script was executed.
func (l *line) answers(ctx context.Context) bool {
	select {
	case <-l.dead:
		return false
	default:
	}
	if time.Since(l.since) < freshTime {
		return true
	}
	word := rand.Text()
	out, errs := newFrame(nil, word), newFrame(nil, word)
	l.out.set(out)
	l.errs.set(errs)
	go io.WriteString(l.feed, "t="+word+"; say 1; say 1 >&2; say 0 >&2; say 0\n")
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	return l.await(out, errs, ctx.Done())
}

// close ends the shell: in a friendly way if it has nothing to do.
func (l *line) close(friendly bool) {
	defer l.cancel()
	l.feed.Close()
	for _, patience := range []time.Duration{drainTime, drainTime} {
		if !friendly {
			l.cancel()
		}
		select {
		case <-l.dead:
			return
		case <-time.After(patience):
			friendly = false
		}
	}
}

// failure says why there is no answer. Its best guess is what the program that
// makes the connection has written.
func (l *line) failure(out, errs *frame) error {
	reason := "the connection was lost"
	for _, noise := range []*tail{&l.out.other, &out.noise, &l.errs.other, &errs.noise} {
		if text := noise.String(); text != "" {
			reason = text
		}
	}
	select {
	case <-l.dead:
		if l.err != nil {
			reason += fmt.Sprintf(" (%v)", l.err)
		}
	default:
	}
	return fmt.Errorf("%w: %s", ErrUnavailable, reason)
}

// take returns an idle shell, or nil.
func (r *Remote) take() *line {
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.idle) == 0 {
		return nil
	}
	l := r.idle[len(r.idle)-1]
	r.idle = r.idle[:len(r.idle)-1]
	l.timer.Stop()
	return l
}

// release puts a shell back.
func (r *Remote) release(l *line) {
	r.mu.Lock()
	if len(r.idle) == maxIdle {
		r.mu.Unlock()
		l.close(true)
		return
	}
	defer r.mu.Unlock()
	// Without the monotonic clock, which stops when the machine sleeps.
	l.since = time.Now().Round(0)
	r.idle = append(r.idle, l)
	l.timer = time.AfterFunc(idleTime, func() {
		r.mu.Lock()
		i := slices.Index(r.idle, l)
		if i >= 0 {
			r.idle = slices.Delete(r.idle, i, i+1)
		}
		r.mu.Unlock()
		if i >= 0 {
			l.close(true)
		}
	})
}

// Close ends the shells that are kept for later. The workspace can still be
// used.
func (r *Remote) Close() error {
	for l := r.take(); l != nil; l = r.take() {
		l.close(true)
	}
	return nil
}
