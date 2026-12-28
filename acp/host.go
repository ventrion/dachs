package acp

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"io/fs"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/ventrion/dachs/internal/jsonrpc"
	"github.com/ventrion/dachs/workspace"
)

const (
	maxFile      = 16 << 20 // that an agent can read
	maxTerminals = 32       // that a thread can have at a time
)

// handle takes notifications and requests of the agent.
func (l *link) handle(ctx context.Context, m *jsonrpc.Message) func() (any, error) {
	if m.ID == nil {
		var in struct {
			sessionID
			Update sessionUpdate `json:"update"`
		}
		if m.Method == "session/update" && m.Decode(&in) == nil {
			if t, err := l.thread(in.ID); err == nil {
				t.push(len(m.Params), &in.Update)
			}
		}
		return nil
	}
	if m.Method == "session/request_permission" {
		return hosted(l, m, func(t *Thread, in *struct {
			sessionID
			Call    sessionUpdate      `json:"toolCall"`
			Options []PermissionOption `json:"options"`
		}) (any, error) {
			return t.permit(ctx, &in.Call, in.Options), nil
		})
	}
	ws := l.agent.Workspace
	if ws == nil {
		return nil
	}
	switch m.Method {
	case "fs/read_text_file":
		return hosted(l, m, func(t *Thread, in *struct {
			sessionID
			Path  string `json:"path"`
			Line  *int   `json:"line"`
			Limit *int   `json:"limit"`
		}) (any, error) {
			data, err := workspace.ReadFile(ctx, ws, in.Path, maxFile)
			if err != nil {
				return nil, fileError(in.Path, err)
			}
			if !utf8.Valid(data) {
				return nil, invalid("%s is not a text", in.Path)
			}
			return map[string]string{"content": lines(string(data), in.Line, in.Limit)}, nil
		})
	case "fs/write_text_file":
		return hosted(l, m, func(t *Thread, in *struct {
			sessionID
			Path    string `json:"path"`
			Content string `json:"content"`
		}) (any, error) {
			if err := ws.WriteFile(ctx, in.Path, []byte(in.Content), 0o644); err != nil {
				return nil, fileError(in.Path, err)
			}
			return yes{}, nil
		})
	case "terminal/create":
		return hosted(l, m, func(t *Thread, in *terminalRequest) (any, error) {
			id, err := t.create(ctx, ws, in)
			return map[string]string{"terminalId": id}, err
		})
	case "terminal/output":
		return withTerminal(l, m, func(t *Thread, x *terminal) (any, error) { return x.state(), nil })
	case "terminal/wait_for_exit":
		return withTerminal(l, m, func(t *Thread, x *terminal) (any, error) {
			select {
			case <-x.done:
				return x.state().Exit, nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		})
	case "terminal/kill":
		return withTerminal(l, m, func(t *Thread, x *terminal) (any, error) {
			x.cancel()
			<-x.done
			return yes{}, nil
		})
	case "terminal/release":
		return withTerminal(l, m, func(t *Thread, x *terminal) (any, error) {
			x.cancel()
			t.mu.Lock()
			delete(t.terminals, x.id)
			t.mu.Unlock()
			return yes{}, nil
		})
	}
	return nil
}

func (l *link) thread(id string) (*Thread, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if t := l.threads[id]; t != nil {
		return t, nil
	}
	return nil, noSession(id)
}

// hosted returns the function that answers a request for a thread.
func hosted[In any, P interface {
	*In
	session() string
}](l *link, m *jsonrpc.Message, answer func(t *Thread, in *In) (any, error)) func() (any, error) {
	in := new(In)
	err := m.Decode(in)
	var t *Thread
	if err == nil {
		t, err = l.thread(P(in).session())
	}
	if err != nil {
		return fail(err)
	}
	return func() (any, error) { return answer(t, in) }
}

func (s *sessionID) session() string { return s.ID }

func (r *terminalRequest) session() string { return r.Session }

func withTerminal(l *link, m *jsonrpc.Message, answer func(t *Thread, x *terminal) (any, error)) func() (any, error) {
	return hosted(l, m, func(t *Thread, in *struct {
		sessionID
		Terminal string `json:"terminalId"`
	}) (any, error) {
		t.mu.Lock()
		x := t.terminals[in.Terminal]
		t.mu.Unlock()
		if x == nil {
			return nil, jsonrpc.Errorf(codeNotFound, "There is no terminal %s", in.Terminal)
		}
		return answer(t, x)
	})
}

func fileError(name string, err error) error {
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return jsonrpc.Errorf(codeNotFound, "There is no file %s", name)
	case errors.Is(err, fs.ErrPermission):
		return invalid("%s cannot be accessed", name)
	}
	return jsonrpc.Errorf(jsonrpc.CodeInternal, "%s", err)
}

// lines returns limit lines beginning with line, which is counted from 1.
func lines(text string, line, limit *int) string {
	if line != nil {
		for n := 1; n < *line && text != ""; n++ {
			_, rest, _ := strings.Cut(text, "\n")
			text = rest
		}
	}
	if limit != nil {
		end := 0
		for range max(*limit, 0) {
			i := strings.IndexByte(text[end:], '\n')
			if i < 0 {
				return text
			}
			end += i + 1
		}
		text = text[:end]
	}
	return text
}

// permit asks the application for a permission.
func (t *Thread) permit(ctx context.Context, m *sessionUpdate, options []PermissionOption) permissionResponse {
	var out permissionResponse
	out.Outcome.Outcome = "cancelled"
	t.mu.Lock()
	turn := t.turn
	if turn == nil {
		t.mu.Unlock()
		return out
	}
	p := &Permission{Thread: t, Call: *turn.call(m.toolCall()), Options: options}
	t.mu.Unlock()

	id := ""
	if t.agent.Permit != nil {
		both, cancel := context.WithCancel(turn.ctx)
		defer cancel()
		defer context.AfterFunc(ctx, cancel)()
		var err error
		if id, err = t.agent.Permit(both, p); both.Err() != nil {
			return out
		} else if err != nil {
			turn.cancel(err)
			return out
		}
	}
	if id = cmp.Or(id, p.option(RejectOnce), p.option(RejectAlways)); id == "" {
		turn.cancel(errors.New("the agent does not take no for an answer"))
		return out
	}
	out.Outcome.Outcome, out.Outcome.Option = "selected", id
	return out
}

// terminal is a command that the agent runs in the workspace.
type terminal struct {
	id     string
	cancel context.CancelFunc
	out    tail
	done   chan struct{} // closed when exit is known
	exit   exitStatus
}

func (t *Thread) create(ctx context.Context, ws workspace.Workspace, in *terminalRequest) (string, error) {
	info, err := ws.Info(ctx)
	if err != nil {
		return "", err
	}
	if len(info.Shell) == 0 {
		return "", jsonrpc.Errorf(jsonrpc.CodeUnknownMethod, "There are no terminals")
	}
	if in.Command == "" {
		return "", invalid("There is no command")
	}
	c := &workspace.Command{Args: append([]string{in.Command}, in.Args...), Dir: in.Dir, Env: toMap(&in.Env)}
	if len(in.Args) == 0 {
		// Some agents send a whole line. For the name of a program it is the same.
		c.Args = append(info.Shell[:len(info.Shell):len(info.Shell)], in.Command)
	}
	x := &terminal{done: make(chan struct{}), out: tail{limit: maxOutput}}
	if in.Limit != nil {
		x.out.limit = min(max(*in.Limit, 0), maxOutput)
	}
	c.Stdout, c.Stderr = &x.out, &x.out
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.err != nil || t.link.ctx.Err() != nil {
		return "", noSession(t.ID)
	}
	if len(t.terminals) >= maxTerminals {
		return "", jsonrpc.Errorf(jsonrpc.CodeInternal, "There are too many terminals; release those that are not needed")
	}
	ctx, x.cancel = context.WithCancel(t.link.ctx)
	t.next++
	x.id = "terminal-" + strconv.Itoa(t.next)
	t.terminals[x.id] = x
	t.link.work.Go(func() {
		defer close(x.done)
		defer x.cancel()
		code, err := ws.Run(ctx, c)
		switch {
		case err == nil:
			x.exit.Code = &code
		case ctx.Err() != nil:
			x.exit.Signal = new("SIGKILL")
		default:
			x.exit.Code = new(126)
			x.out.Write([]byte(err.Error()))
		}
	})
	return x.id, nil
}

// release ends all terminals.
func (t *Thread) release() {
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, x := range t.terminals {
		x.cancel()
	}
	clear(t.terminals)
}

func (x *terminal) state() *terminalOutput {
	out := &terminalOutput{}
	select {
	case <-x.done: // first, so that all of the output is there
		out.Exit = &x.exit
	default:
	}
	out.Output, out.Truncated = x.out.text(), x.out.truncated()
	return out
}

// tail keeps the end of what is written to it.
type tail struct {
	limit int

	mu   sync.Mutex
	data []byte
	cut  bool
}

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.data = append(t.data, p[max(0, len(p)-t.limit):]...)
	t.cut = t.cut || len(p) > t.limit || len(t.data) > t.limit
	if len(t.data) > 2*t.limit { // not every time, since it has to be moved
		t.data = append(t.data[:0], t.data[len(t.data)-t.limit:]...)
	}
	return len(p), nil
}

// text returns the end as text that begins with a whole character.
func (t *tail) text() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	data := t.data[max(0, len(t.data)-t.limit):]
	for t.cut && len(data) > 0 && !utf8.RuneStart(data[0]) {
		data = data[1:]
	}
	return string(bytes.ToValidUTF8(data, []byte("�")))
}

func (t *tail) truncated() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.cut
}
