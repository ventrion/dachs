package shell

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// Background holds commands that go on while the model does something else. In
// [Options.Background] it keeps them running between the runs of a
// conversation:
//
//	bg := &shell.Background{}
//	defer bg.Close()
//	a := agent.New[string](model, shell.New(ws, shell.Options{Background: bg}))
//
// All agents that have the same Background can use its commands, so do not share
// it between users.
type Background struct {
	// Ended, if set, is called when a command has ended without having been
	// stopped. A program can use it to start another run. The model learns about
	// it by itself, with its next request.
	Ended func(Status)

	mu       sync.Mutex
	last     int
	commands map[string]*process
}

// Status describes a command in the background.
type Status struct {
	ID, Command    string
	Started, Ended time.Time // Ended is zero while it is running
	Exit           int
	// Err says why there is no exit status, for example because the command was
	// stopped.
	Err error
}

// Commands returns the commands that are running, and those that have ended but
// whose output the model has not read yet.
func (b *Background) Commands() []Status {
	b.mu.Lock()
	defer b.mu.Unlock()
	var all []Status
	for _, p := range b.commands {
		all = append(all, p.Status)
	}
	slices.SortFunc(all, func(a, b Status) int { return cmp.Compare(a.Started.UnixNano(), b.Started.UnixNano()) })
	return all
}

// Close stops all commands and waits until they have ended. The error says which
// of them may still be running, because the workspace could not be reached.
func (b *Background) Close() error {
	b.mu.Lock()
	all := maps.Clone(b.commands)
	b.mu.Unlock()
	for _, p := range all {
		p.stop(errStopped)
	}
	var errs []error
	for id, p := range all {
		<-p.done
		b.mu.Lock()
		delete(b.commands, id)
		b.mu.Unlock()
		if errors.Is(p.Err, workspace.ErrUnavailable) {
			errs = append(errs, fmt.Errorf("%s: %w", p.Command, p.Err))
		}
	}
	return errors.Join(errs...)
}

var errStopped = errors.New("it was stopped")

// process is a command. The Status is complete when done is closed.
type process struct {
	Status
	out   *output
	input *input
	stop  context.CancelCauseFunc
	done  chan struct{}

	reading sync.Mutex // held by the tool that reads the output
	read    int64      // how much of it the model has got
	told    bool       // that it has ended; guarded by the lock of Background
}

func (p *process) ended() bool {
	select {
	case <-p.done:
		return true
	default:
		return false
	}
}

func (s *shell) start(ctx context.Context, line string, c *workspace.Command) (tool.Result, error) {
	b := s.background
	// The command goes on when the tool has returned. Close waits for it.
	life, stop := context.WithCancelCause(context.WithoutCancel(ctx))
	b.mu.Lock()
	running := 0
	for _, p := range b.commands {
		if !p.ended() {
			running++
		}
	}
	if err := ctx.Err(); err != nil || running >= maxBackground {
		b.mu.Unlock()
		stop(nil)
		if err != nil {
			return tool.Result{}, err
		}
		return tool.Result{}, llm.Failf("There are %d commands in the background already. Stop some of them first.", running)
	}
	b.last++
	p := &process{Status: Status{ID: fmt.Sprintf("bg%d", b.last), Command: line, Started: time.Now()}, input: newInput(), stop: stop, done: make(chan struct{})}
	p.out = s.newOutput(ctx, p.ID, maxKeptBackground)
	c.Stdin, c.Stdout, c.Stderr = p.input, p.out, p.out
	if b.commands == nil {
		b.commands = map[string]*process{}
	}
	b.commands[p.ID] = p
	b.mu.Unlock()

	go func() {
		exit, err := s.ws.Run(life, c)
		stop(nil)
		p.out.flush()
		p.input.close()
		b.mu.Lock()
		p.Exit, p.Err, p.Ended = exit, err, time.Now()
		status := p.Status
		b.mu.Unlock()
		close(p.done)
		if b.Ended != nil && !errors.Is(err, errStopped) {
			b.Ended(status)
		}
	}()
	p.wait(ctx, firstLook, nil)
	r, err := s.report(ctx, p)
	if err == nil {
		r.Value = fmt.Sprintf("Started in the background with the ID %s. Until now:\n%s", p.ID, r.Value)
	}
	return r, err
}

// wait waits for the end of the command, for enough to be true, or for a time.
func (p *process) wait(ctx context.Context, d time.Duration, enough func() bool) {
	timer := time.NewTimer(d)
	defer timer.Stop()
	for {
		p.out.mu.Lock()
		changed := p.out.changed
		p.out.mu.Unlock()
		if enough == nil {
			changed = nil
		} else if enough() {
			return
		}
		select {
		case <-p.done:
			return
		case <-timer.C:
			return
		case <-ctx.Done():
			return
		case <-changed:
			// Not more often than necessary, if there is much of it.
			select {
			case <-p.done:
			case <-time.After(20 * time.Millisecond):
			}
		}
	}
}

// report returns the output that the model has not seen, and how the command is.
// One that has ended is forgotten then.
func (s *shell) report(ctx context.Context, p *process) (tool.Result, error) {
	p.reading.Lock()
	defer p.reading.Unlock()
	ended := p.ended() // before the output is read, or some of it could be missed
	text, total, err := s.text(ctx, p.out, p.read)
	if err != nil {
		return tool.Result{}, err
	}
	p.read = total
	if !ended {
		return tool.Result{Value: fmt.Sprintf("%s\n(running for %v)", text, time.Since(p.Started).Round(time.Second))}, nil
	}
	b := s.background
	b.mu.Lock()
	p.told = true
	delete(b.commands, p.ID)
	b.mu.Unlock()
	r := tool.Result{Value: text + "\n(ended with exit status 0)", Meta: map[string]any{"exit_code": p.Exit}}
	switch {
	case errors.Is(p.Err, errStopped):
		r.Value, r.Meta = text+"\n(stopped)", nil
	case p.Err != nil:
		r = tool.Result{Value: fmt.Sprintf("%s\n(failed: %s)", text, s.mask(p.Err.Error())), Failed: true}
	case p.Exit != 0:
		r.Value = text + status(p.Exit)
	}
	return r, nil
}

func (s *shell) find(id string) (*process, error) {
	b := s.background
	b.mu.Lock()
	defer b.mu.Unlock()
	if p := b.commands[id]; p != nil {
		return p, nil
	}
	var ids []string
	for id := range b.commands {
		ids = append(ids, id)
	}
	if slices.Sort(ids); len(ids) == 0 {
		return nil, llm.Failf("There is no command %q. No commands are running in the background; they are stopped when you have given your answer.", id)
	}
	return nil, llm.Failf("There is no command %q, only %s.", id, strings.Join(ids, ", "))
}

type readArgs struct {
	ID    string  `json:"id" description:"The ID of the command"`
	Wait  float64 `json:"wait,omitzero" description:"Wait up to this many seconds for the command to end"`
	Until string  `json:"until,omitzero" description:"With wait: return as soon as the output contains this text, such as 'listening on'"`
}

func (s *shell) read(ctx context.Context, in readArgs) (tool.Result, error) {
	p, err := s.find(in.ID)
	if err != nil {
		return tool.Result{}, err
	}
	if in.Wait > 0 {
		var enough func() bool
		if in.Until != "" {
			p.reading.Lock()
			from := p.read
			p.reading.Unlock()
			enough = func() bool {
				text, _, _ := s.kept(p.out, from)
				return strings.Contains(clean(text), in.Until)
			}
		}
		p.wait(ctx, time.Duration(min(in.Wait, maxWait.Seconds())*float64(time.Second)), enough)
		if err := ctx.Err(); err != nil {
			return tool.Result{}, context.Cause(ctx)
		}
	}
	return s.report(ctx, p)
}

type sendArgs struct {
	ID    string `json:"id" description:"The ID of the command"`
	Text  string `json:"text,omitzero" description:"What to write. If there is no line feed at the end one is added"`
	Close bool   `json:"close,omitzero" description:"Close the input afterwards. Programs that read all of it wait for that"`
}

func (s *shell) send(ctx context.Context, in sendArgs) (tool.Result, error) {
	p, err := s.find(in.ID)
	if err != nil {
		return tool.Result{}, err
	}
	if err := s.agree(ctx, in.Text, map[string]any{"command": p.Command, "input": in.Text}); err != nil {
		return tool.Result{}, err
	}
	text := in.Text
	if text != "" && !strings.HasSuffix(text, "\n") {
		text += "\n"
	}
	_, _, _, before := p.out.since(0)
	if err := p.input.add(text, in.Close); err != nil {
		return tool.Result{}, llm.Failf("Nothing was written: %v.", err)
	}
	p.wait(ctx, firstLook, func() bool {
		_, _, _, now := p.out.since(0)
		return now > before
	})
	return s.report(ctx, p)
}

type stopArgs struct {
	ID string `json:"id" description:"The ID of the command"`
}

func (s *shell) stop(ctx context.Context, in stopArgs) (tool.Result, error) {
	p, err := s.find(in.ID)
	if err != nil {
		return tool.Result{}, err
	}
	p.stop(errStopped)
	select {
	case <-p.done:
		return s.report(ctx, p)
	case <-ctx.Done():
		return tool.Result{}, context.Cause(ctx)
	}
}

// tell adds a remark to a request when commands have ended.
func (s *shell) tell(ctx context.Context, r *llm.Request) error {
	texts, err := durable.Step(ctx, "commands in the background", func(context.Context) ([]string, error) {
		b := s.background
		b.mu.Lock()
		defer b.mu.Unlock()
		var texts []string
		for _, p := range b.commands {
			if p.ended() && !p.told {
				p.told = true
				texts = append(texts, fmt.Sprintf("The command %s in the background has ended: %s\nUse read_output to see the result.", p.ID, firstLine(p.Command)))
			}
		}
		slices.Sort(texts)
		return texts, nil
	})
	for _, text := range texts {
		r.Parts = append(r.Parts, &llm.ContextPart{Source: "shell", Text: text, Authority: llm.OperatorAuthority, Time: agent.RunFrom(ctx).Runtime().Now()})
	}
	return err
}

func firstLine(s string) string {
	line, _, more := strings.Cut(strings.TrimSpace(s), "\n")
	if more || len(line) > 200 {
		line = strings.ToValidUTF8(line[:min(len(line), 200)], "") + " …"
	}
	return line
}

// input is what the model writes to a command. A pipe would block the tool as
// long as the command does not read.
type input struct {
	mu     sync.Mutex
	more   *sync.Cond
	data   []byte
	closed bool
}

const maxInput = 1 << 20

func newInput() *input {
	i := &input{}
	i.more = sync.NewCond(&i.mu)
	return i
}

func (i *input) add(text string, last bool) error {
	i.mu.Lock()
	defer i.mu.Unlock()
	switch {
	case i.closed:
		return errors.New("the input is closed")
	case len(i.data)+len(text) > maxInput:
		return errors.New("the command does not read its input")
	}
	i.data = append(i.data, text...)
	i.closed = last
	i.more.Broadcast()
	return nil
}

func (i *input) close() {
	i.mu.Lock()
	i.closed = true
	i.more.Broadcast()
	i.mu.Unlock()
}

func (i *input) Read(p []byte) (int, error) {
	i.mu.Lock()
	defer i.mu.Unlock()
	for len(i.data) == 0 {
		if i.closed {
			return 0, io.EOF
		}
		i.more.Wait()
	}
	n := copy(p, i.data)
	i.data = i.data[n:]
	return n, nil
}
