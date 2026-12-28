package jsonrpc

import (
	"bufio"
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"strconv"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
)

// ErrClosed means that the connection has ended.
var ErrClosed = errors.New("connection closed")

const (
	defaultMaxBytes = 64 << 20
	maxRequests     = 256             // of the other side that are answered at a time
	flushTime       = 5 * time.Second // for the last messages, if nobody reads them
	cancelMethod    = "$/cancel_request"
)

// Handler answers requests and takes notifications, which have no ID. It is
// called for one message after the other, in the order in which they arrive, and
// nothing else is received meanwhile. So it must not wait for the other side.
// What takes time belongs into the function it returns, which runs at the same
// time as others and whose result is sent. Without one, the method is unknown.
//
// The context ends when the request is cancelled or the connection closed.
type Handler func(ctx context.Context, m *Message) func() (any, error)

// Reply is a result of a request after which something else is to be done.
type Reply struct {
	Result any
	Then   func() // called when the response is on its way
}

// Conn is a connection. Make one with [New]; all methods can be used
// concurrently.
type Conn struct {
	// MaxBytes limits the size of a message, by default to 64 MiB. A larger one
	// ends the connection. Set it before calling Serve.
	MaxBytes int

	r      io.Reader
	w      io.Writer
	handle Handler
	out    chan []byte
	done   chan struct{} // closed when the connection has ended
	slots  chan struct{} // taken by requests of the other side

	mu      sync.Mutex
	err     error // why it has ended
	next    int64
	calls   map[int64]chan *Message       // requests of this side
	serving map[string]context.CancelFunc // requests of the other side, by ID
}

// New returns a connection that works once Serve is called.
func New(r io.Reader, w io.Writer, handle Handler) *Conn {
	return &Conn{
		r: r, w: w, handle: handle, out: make(chan []byte, 64), done: make(chan struct{}), slots: make(chan struct{}, maxRequests),
		calls: map[int64]chan *Message{}, serving: map[string]context.CancelFunc{},
	}
}

// Done is closed when the connection has ended.
func (c *Conn) Done() <-chan struct{} { return c.done }

// Serve receives messages until the other side ends the connection, which is not
// an error, or ctx is done. It returns when all requests have been answered.
//
// A read that is blocked when ctx is done can only be interrupted if the reader
// is an [io.Closer], and a write that nobody accepts only if the writer is one.
// They are closed then, but not otherwise.
func (c *Conn) Serve(ctx context.Context) error {
	parent := ctx
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	type line struct {
		data []byte
		err  error
	}
	lines := make(chan line)
	go func() { // it ends with the reader, which Serve cannot wait for
		r := bufio.NewReader(c.r)
		for {
			data, err := readLine(r, cmp.Or(c.MaxBytes, defaultMaxBytes))
			select {
			case lines <- line{data, err}:
			case <-c.done:
				return
			}
			if err != nil {
				return
			}
		}
	}()

	written := make(chan struct{})
	flush := make(chan struct{})
	write := func(data []byte) bool {
		_, err := c.w.Write(data)
		if err != nil {
			c.end(fmt.Errorf("%w: %w", ErrClosed, cmp.Or(context.Cause(parent), err)))
			cancel()
		}
		return err == nil
	}
	go func() { // so that a side which does not read cannot block a Call whose context is done
		defer close(written)
		for {
			select {
			case data := <-c.out:
				if !write(data) {
					return
				}
			case <-flush:
				for {
					select {
					case data := <-c.out:
						if !write(data) {
							return
						}
					default:
						return
					}
				}
			}
		}
	}()

	var requests sync.WaitGroup
	var err error
	for err == nil {
		select {
		case l := <-lines:
			if err = l.err; err == nil && len(l.data) > 0 {
				c.receive(ctx, l.data, &requests)
			}
		case <-ctx.Done():
			if err = context.Cause(parent); err == nil {
				err = c.reason() // writing has failed
			}
			if closer, ok := c.r.(io.Closer); ok {
				closer.Close()
			}
		}
	}
	cancel()
	giveUp := time.AfterFunc(flushTime, func() {
		c.end(ErrClosed)
		if closer, ok := c.w.(io.Closer); ok {
			closer.Close()
		}
	})
	requests.Wait()
	close(flush)
	select {
	case <-written:
	case <-c.done:
	}
	giveUp.Stop()
	if err == io.EOF {
		c.end(ErrClosed)
		return nil
	}
	c.end(fmt.Errorf("%w: %w", ErrClosed, err))
	return err
}

// readLine returns the next line without its end.
func readLine(r *bufio.Reader, limit int) ([]byte, error) {
	var line []byte
	for {
		part, err := r.ReadSlice('\n')
		if len(line)+len(part) > limit {
			return nil, fmt.Errorf("a message is larger than %d bytes", limit)
		}
		line = append(line, part...)
		if err == nil || err == io.EOF && len(line) > 0 {
			return trim(line), nil
		}
		if err != bufio.ErrBufferFull {
			return nil, err
		}
	}
}

func trim(line []byte) []byte {
	for len(line) > 0 && (line[len(line)-1] == '\n' || line[len(line)-1] == '\r') {
		line = line[:len(line)-1]
	}
	return line
}

func (c *Conn) end(err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.err == nil {
		c.err = err
		close(c.done)
	}
}

func (c *Conn) reason() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.err
}

func (c *Conn) receive(ctx context.Context, data []byte, requests *sync.WaitGroup) {
	m, invalid := Parse(data)
	switch {
	case invalid != nil:
		c.send(ctx, Respond(m.ID, nil, invalid))
	case m.Method == "":
		id, err := strconv.ParseInt(string(m.ID), 10, 64)
		if err != nil {
			return
		}
		c.mu.Lock()
		if reply := c.calls[id]; reply != nil {
			delete(c.calls, id)
			reply <- m
		}
		c.mu.Unlock()
	case m.ID == nil && m.Method == cancelMethod:
		var in struct {
			ID jsontext.Value `json:"requestId"`
		}
		if m.Decode(&in) == nil {
			c.mu.Lock()
			if cancel := c.serving[string(in.ID)]; cancel != nil {
				cancel()
			}
			c.mu.Unlock()
		}
	case m.ID == nil:
		c.handle(ctx, m)
	default:
		select {
		case c.slots <- struct{}{}:
		default:
			c.send(ctx, Respond(m.ID, nil, Errorf(CodeInternal, "Too many requests at the same time")))
			return
		}
		c.serve(ctx, m, requests)
	}
}

// serve answers a request, which has taken a slot.
func (c *Conn) serve(ctx context.Context, m *Message, requests *sync.WaitGroup) {
	id := string(m.ID)
	ctx, cancel := context.WithCancel(ctx)
	c.mu.Lock()
	used := c.serving[id] != nil
	if !used {
		c.serving[id] = cancel
	}
	c.mu.Unlock()
	if used {
		c.send(ctx, Respond(m.ID, nil, Errorf(CodeInvalidRequest, "Invalid request: the ID %s is in use", id)))
		cancel()
		<-c.slots
		return
	}
	work := c.handle(ctx, m)
	requests.Go(func() {
		defer func() { <-c.slots }()
		defer cancel()
		var result any
		err := error(Errorf(CodeUnknownMethod, "Method not found: %s", m.Method))
		if work != nil {
			result, err = work()
		}
		c.mu.Lock()
		delete(c.serving, id)
		c.mu.Unlock()
		reply, _ := result.(Reply)
		if reply.Then != nil {
			result = reply.Result
		}
		c.send(context.WithoutCancel(ctx), Respond(m.ID, result, err)) // a cancelled request needs an answer too
		if reply.Then != nil {
			reply.Then()
		}
	})
}

func (c *Conn) send(ctx context.Context, m *Message) error {
	data, err := jsonx.Marshal(m)
	if err != nil {
		return err
	}
	if err := cmp.Or(c.reason(), context.Cause(ctx)); err != nil {
		return err
	}
	select {
	case c.out <- append(data, '\n'):
		return nil
	case <-c.done:
		return c.reason()
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}

// Notify sends a notification. It returns before the other side has read it, but
// waits if there are already too many of them.
func (c *Conn) Notify(ctx context.Context, method string, params any) error {
	data, err := jsonx.Marshal(params)
	if err != nil {
		return err
	}
	return c.send(ctx, &Message{Version: "2.0", Method: method, Params: data})
}

// Call sends a request and decodes the result into result, unless that is nil.
// Errors of the other side are of type [*Error]. When ctx is done the other side
// is told, but Call does not wait for its answer.
func (c *Conn) Call(ctx context.Context, method string, params, result any) error {
	data, err := jsonx.Marshal(params)
	if err != nil {
		return err
	}
	reply := make(chan *Message, 1)
	c.mu.Lock()
	c.next++
	id := c.next
	c.calls[id] = reply
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		delete(c.calls, id)
		c.mu.Unlock()
	}()
	if err := c.send(ctx, &Message{Version: "2.0", ID: jsontext.Value(strconv.FormatInt(id, 10)), Method: method, Params: data}); err != nil {
		return err
	}
	select {
	case m := <-reply:
		return m.result(method, result)
	case <-ctx.Done():
		cancel := &Message{Version: "2.0", Method: cancelMethod, Params: jsonx.MustMarshal(map[string]int64{"requestId": id})}
		if data, err := jsonx.Marshal(cancel); err == nil {
			select {
			case c.out <- append(data, '\n'):
			default: // nobody reads anyway
			}
		}
		return context.Cause(ctx)
	case <-c.done:
		select {
		case m := <-reply: // it has arrived before the end
			return m.result(method, result)
		default:
			return c.reason()
		}
	}
}

func (m *Message) result(method string, v any) error {
	switch {
	case m.Error != nil:
		return m.Error
	case m.Result == nil:
		return fmt.Errorf("the response to %s has neither a result nor an error", method)
	case v == nil:
		return nil
	}
	if err := jsonx.Unmarshal(m.Result, v); err != nil {
		return fmt.Errorf("the response to %s is malformed: %w", method, err)
	}
	return nil
}
