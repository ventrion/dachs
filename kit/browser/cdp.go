package browser

import (
	"bufio"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
)

// maxMessage is the largest message a browser may send. Screenshots are the
// largest that are useful.
const maxMessage = 64 << 20

// transport carries the messages of the Chrome DevTools Protocol.
type transport interface {
	read() ([]byte, error)
	write([]byte) error
	close() error
}

// conn is a connection to a browser.
type conn struct {
	t transport
	// event is called for what the browser reports. It runs in the goroutine that
	// reads, so it can post commands, but not wait for an answer.
	event func(c *conn, session, method string, params jsontext.Value)

	mu    sync.Mutex
	last  int
	calls map[int]pending
	queue [][]byte
	err   error // why the connection has ended

	wake chan struct{}
	done chan struct{} // closed when it has ended
	wg   sync.WaitGroup
}

// pending is a command that waits for its answer.
type pending struct {
	session string
	reply   chan message
}

type message struct {
	ID      int            `json:"id,omitzero"`
	Session string         `json:"sessionId,omitzero"`
	Method  string         `json:"method,omitzero"`
	Params  any            `json:"params,omitempty"`
	Result  jsontext.Value `json:"result,omitzero"`
	Error   *cdpError      `json:"error,omitzero"`
}

// cdpError is what the browser answers if it cannot carry out a command.
type cdpError struct {
	Method  string `json:"-"`
	Message string `json:"message"`
}

func (e *cdpError) Error() string { return e.Method + ": " + e.Message }

var errClosed = errors.New("the connection to the browser was closed")

func newConn(t transport, event func(c *conn, session, method string, params jsontext.Value)) *conn {
	c := &conn{t: t, event: event, calls: map[int]pending{}, wake: make(chan struct{}, 1), done: make(chan struct{})}
	c.wg.Go(c.read)
	// Writing has a goroutine of its own, since a browser may not read any
	// further before it has written what it has to say.
	c.wg.Go(c.write)
	return c
}

func (c *conn) read() {
	for {
		data, err := c.t.read()
		if err != nil {
			c.fail(err)
			return
		}
		var m struct {
			message
			Params jsontext.Value `json:"params"`
		}
		if err := jsonx.Unmarshal(data, &m); err != nil {
			c.fail(fmt.Errorf("the browser has sent something that is not JSON: %w", err))
			return
		}
		if m.ID == 0 {
			c.event(c, m.Session, m.Method, m.Params)
			continue
		}
		c.mu.Lock()
		p, ok := c.calls[m.ID]
		delete(c.calls, m.ID)
		c.mu.Unlock()
		if ok {
			p.reply <- m.message
		}
	}
}

func (c *conn) write() {
	for {
		select {
		case <-c.wake:
		case <-c.done:
			return
		}
		c.mu.Lock()
		queue := c.queue
		c.queue = nil
		c.mu.Unlock()
		for _, data := range queue {
			if err := c.t.write(data); err != nil {
				c.fail(err)
				return
			}
		}
	}
}

// fail ends the connection.
func (c *conn) fail(err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.err == nil {
		c.err = err
		close(c.done)
		c.t.close()
	}
}

func (c *conn) close() {
	c.fail(errClosed)
	c.wg.Wait()
}

func (c *conn) alive() bool {
	select {
	case <-c.done:
		return false
	default:
		return true
	}
}

// drop answers the commands to a tab that is gone, since the browser does not.
func (c *conn) drop(session string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for id, p := range c.calls {
		if p.session == session {
			delete(c.calls, id)
			p.reply <- message{Error: &cdpError{Message: "the tab was closed"}}
		}
	}
}

// post sends a command. The answer is delivered to reply, if there is one.
func (c *conn) post(session, method string, params any, reply chan message) (id int, err error) {
	if params == nil {
		params = struct{}{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.err != nil {
		return 0, c.err
	}
	c.last++
	data, err := jsonx.Marshal(message{ID: c.last, Session: session, Method: method, Params: params})
	if err != nil {
		return 0, err
	}
	if reply != nil {
		c.calls[c.last] = pending{session, reply}
	}
	c.queue = append(c.queue, data)
	select {
	case c.wake <- struct{}{}:
	default:
	}
	return c.last, nil
}

// call sends a command and waits for the answer, which is decoded into out. It
// does not wait for longer than half a minute.
func (c *conn) call(ctx context.Context, session, method string, params, out any) error {
	ctx, cancel := context.WithTimeoutCause(ctx, 30*time.Second, fmt.Errorf("the browser does not answer to %s", method))
	defer cancel()
	reply := make(chan message, 1)
	id, err := c.post(session, method, params, reply)
	if err != nil {
		return err
	}
	var m message
	select {
	case m = <-reply:
	case <-c.done:
		return c.err
	case <-ctx.Done():
		c.mu.Lock()
		delete(c.calls, id)
		c.mu.Unlock()
		return context.Cause(ctx)
	}
	if m.Error != nil {
		m.Error.Method = method
		return m.Error
	}
	if out == nil {
		return nil
	}
	if err := jsonx.Unmarshal(m.Result, out); err != nil {
		return fmt.Errorf("%s: %w", method, err)
	}
	return nil
}

// pipe is the transport of a browser that was started with
// --remote-debugging-pipe. Messages end with a zero byte.
type pipe struct {
	in   *bufio.Reader
	r, w io.Closer
	out  io.Writer
}

func newPipe(r io.ReadCloser, w io.WriteCloser) *pipe {
	return &pipe{in: bufio.NewReaderSize(r, 64<<10), r: r, w: w, out: w}
}

func (p *pipe) read() ([]byte, error) {
	var data []byte
	for {
		part, err := p.in.ReadSlice(0)
		data = append(data, part...)
		switch {
		case err == nil:
			return data[:len(data)-1], nil
		case err != bufio.ErrBufferFull:
			return nil, err
		case len(data) > maxMessage:
			return nil, errTooLarge
		}
	}
}

func (p *pipe) write(data []byte) error {
	_, err := p.out.Write(append(data, 0))
	return err
}

func (p *pipe) close() error { return errors.Join(p.w.Close(), p.r.Close()) }

var errTooLarge = errors.New("the browser has sent a message that is too large")
