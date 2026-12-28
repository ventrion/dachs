package jsonrpc

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

// wire is the other side of a connection, by hand.
type wire struct {
	t     *testing.T
	conn  net.Conn
	lines *bufio.Reader
	err   chan error // what Serve has returned
}

func serve(t *testing.T, ctx context.Context, handle Handler) (*Conn, *wire) {
	t.Helper()
	here, there := net.Pipe()
	c := New(here, here, handle)
	w := &wire{t: t, conn: there, lines: bufio.NewReader(there), err: make(chan error, 1)}
	go func() { w.err <- c.Serve(ctx) }()
	t.Cleanup(func() { there.Close(); <-c.Done() })
	return c, w
}

func (w *wire) send(lines ...string) {
	w.t.Helper()
	if _, err := io.WriteString(w.conn, strings.Join(lines, "\n")+"\n"); err != nil {
		w.t.Error(err)
	}
}

func (w *wire) expect(want ...string) {
	w.t.Helper()
	for _, line := range want {
		got, err := w.lines.ReadString('\n')
		if err != nil {
			w.t.Fatalf("got the error %v, want %s", err, line)
		}
		if got != line+"\n" {
			w.t.Fatalf("got  %swant %s", got, line)
		}
	}
}

func echo(ctx context.Context, m *Message) func() (any, error) {
	switch m.Method {
	case "echo":
		return func() (any, error) {
			var in struct {
				Text string `json:"text"`
			}
			if err := m.Decode(&in); err != nil {
				return nil, err
			}
			return in, nil
		}
	case "wait":
		return func() (any, error) {
			<-ctx.Done()
			return nil, context.Cause(ctx)
		}
	case "secret":
		return func() (any, error) { return nil, errors.New("the password is 1234") }
	case "wrapped":
		return func() (any, error) {
			return nil, fmt.Errorf("outer: %w", Errorf(-32002, "Not found").With(map[string]string{"id": "x"}))
		}
	case "odd":
		return func() (any, error) { return make(chan int), nil }
	}
	return nil
}

func TestRequests(t *testing.T) {
	_, w := serve(t, t.Context(), echo)
	for _, c := range [][2]string{
		{`{"jsonrpc":"2.0","id":1,"method":"echo","params":{"text":"hi"}}`, `{"jsonrpc":"2.0","id":1,"result":{"text":"hi"}}`},
		{`{"jsonrpc":"2.0","id":"a","method":"echo"}` + "\r", `{"jsonrpc":"2.0","id":"a","result":{"text":""}}`},
		{`{"jsonrpc":"2.0","id":2,"method":"echo","params":null}`, `{"jsonrpc":"2.0","id":2,"result":{"text":""}}`},
		{`{"jsonrpc":"2.0","id":3,"method":"nope"}`, `{"jsonrpc":"2.0","id":3,"error":{"code":-32601,"message":"Method not found: nope"}}`},
		{`{"jsonrpc":"2.0","id":4,"method":"secret"}`, `{"jsonrpc":"2.0","id":4,"error":{"code":-32603,"message":"Internal error"}}`},
		{`{"jsonrpc":"2.0","id":5,"method":"odd"}`, `{"jsonrpc":"2.0","id":5,"error":{"code":-32603,"message":"Internal error"}}`},
		{`{"jsonrpc":"2.0","id":6,"method":"wrapped"}`, `{"jsonrpc":"2.0","id":6,"error":{"code":-32002,"message":"Not found","data":{"id":"x"}}}`},
		{`{"jsonrpc":`, `{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}`},
		{`[]`, `{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid request: not an object"}}`},
		{`{"jsonrpc":"2.0","id":{},"method":"echo"}`, `{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid request: an ID is a string or a number"}}`},
		{`{"jsonrpc":"1.0","id":7,"method":"echo"}`, `{"jsonrpc":"2.0","id":7,"error":{"code":-32600,"message":"Invalid request: not JSON-RPC 2.0"}}`},
		{`{"id":7,"result":{}}`, `{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Invalid request: not JSON-RPC 2.0"}}`},
	} {
		w.send("", c[0]) // empty lines do not matter
		w.expect(c[1])
	}
	w.send(`{"jsonrpc":"2.0","id":8,"method":"echo","params":[1]}`)
	if line, _ := w.lines.ReadString('\n'); !strings.Contains(line, `"id":8,"error":{"code":-32602,`) {
		t.Errorf("got %s", line)
	}
	w.send(`{"jsonrpc":"2.0","id":8,"method":3}`)
	if line, _ := w.lines.ReadString('\n'); !strings.Contains(line, `"id":null,"error":{"code":-32600,`) {
		t.Errorf("got %s", line)
	}
	// Answers to questions nobody has asked, and notifications nobody knows.
	w.send(`{"jsonrpc":"2.0","id":99,"result":{}}`, `{"jsonrpc":"2.0","id":"x","result":{}}`, `{"jsonrpc":"2.0","method":"nope"}`,
		`{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":77}}`, `{"jsonrpc":"2.0","method":"$/cancel_request","params":3}`)
	w.conn.Close()
	if err := <-w.err; err != nil {
		t.Errorf("Serve returned %v", err)
	}
}

func TestCancelIncoming(t *testing.T) {
	_, w := serve(t, t.Context(), echo)
	w.send(`{"jsonrpc":"2.0","id":1,"method":"wait"}`, `{"jsonrpc":"2.0","id":1,"method":"echo"}`)
	w.expect(`{"jsonrpc":"2.0","id":1,"error":{"code":-32600,"message":"Invalid request: the ID 1 is in use"}}`)
	w.send(`{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":1}}`)
	w.expect(`{"jsonrpc":"2.0","id":1,"error":{"code":-32800,"message":"Request cancelled"}}`)
	w.send(`{"jsonrpc":"2.0","id":1,"method":"echo"}`) // the ID is free again
	w.expect(`{"jsonrpc":"2.0","id":1,"result":{"text":""}}`)
}

func TestTooManyRequests(t *testing.T) {
	_, w := serve(t, t.Context(), echo)
	go func() {
		for i := range maxRequests + 1 {
			w.send(fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"method":"wait"}`, i))
		}
	}()
	w.expect(fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"error":{"code":-32603,"message":"Too many requests at the same time"}}`, maxRequests))
}

func TestCall(t *testing.T) {
	c, w := serve(t, t.Context(), echo)
	call := func(ctx context.Context, result any) chan error {
		done := make(chan error, 1)
		go func() { done <- c.Call(ctx, "ask", map[string]int{"n": 1}, result) }()
		return done
	}

	var out struct{ Answer string }
	done := call(t.Context(), &out)
	w.expect(`{"jsonrpc":"2.0","id":1,"method":"ask","params":{"n":1}}`)
	w.send(`{"jsonrpc":"2.0","id":1,"result":{"Answer":"yes"}}`)
	if err := <-done; err != nil || out.Answer != "yes" {
		t.Errorf("got %v, %v", out, err)
	}

	for i, test := range []struct {
		response string
		result   any
		want     string
	}{
		{`"result":null`, nil, ""},
		{`"error":{"code":-32002,"message":"Not found"}`, nil, "Not found (code -32002)"},
		{`"result":{"Answer":3}`, &out, "the response to ask is malformed"},
		{`"extra":1`, nil, "the response to ask has neither a result nor an error"},
	} {
		done := call(t.Context(), test.result)
		w.expect(fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"method":"ask","params":{"n":1}}`, i+2))
		w.send(fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,%s}`, i+2, test.response))
		err := <-done
		if (err == nil) != (test.want == "") || err != nil && !strings.Contains(err.Error(), test.want) {
			t.Errorf("%s: got %v, want %s", test.response, err, test.want)
		}
	}

	ctx, cancel := context.WithCancel(t.Context())
	done = call(ctx, nil)
	w.expect(`{"jsonrpc":"2.0","id":6,"method":"ask","params":{"n":1}}`)
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Errorf("got %v", err)
	}
	w.expect(`{"jsonrpc":"2.0","method":"$/cancel_request","params":{"requestId":6}}`)

	done = call(t.Context(), nil)
	w.expect(`{"jsonrpc":"2.0","id":7,"method":"ask","params":{"n":1}}`)
	w.conn.Close()
	if err := <-done; !errors.Is(err, ErrClosed) {
		t.Errorf("got %v", err)
	}
	if err := c.Notify(t.Context(), "late", nil); !errors.Is(err, ErrClosed) {
		t.Errorf("got %v", err)
	}
	if err := c.Notify(t.Context(), "odd", make(chan int)); err == nil {
		t.Error("a channel was sent")
	}
	if err := c.Call(t.Context(), "odd", make(chan int), nil); err == nil {
		t.Error("a channel was sent")
	}
	if err := c.Call(t.Context(), "late", nil, nil); !errors.Is(err, ErrClosed) {
		t.Errorf("got %v", err)
	}
}

func TestReply(t *testing.T) {
	var c *Conn
	c, w := serve(t, t.Context(), func(ctx context.Context, m *Message) func() (any, error) {
		return func() (any, error) {
			return Reply{"first", func() { c.Notify(ctx, "second", nil) }}, nil
		}
	})
	w.send(`{"jsonrpc":"2.0","id":1,"method":"x"}`)
	w.expect(`{"jsonrpc":"2.0","id":1,"result":"first"}`, `{"jsonrpc":"2.0","method":"second","params":null}`)
}

// What was sent before a response is handled before the caller gets it.
func TestOrder(t *testing.T) {
	var seen atomic.Int32
	c, w := serve(t, t.Context(), func(context.Context, *Message) func() (any, error) { seen.Add(1); return nil })
	done := make(chan error, 1)
	go func() {
		err := c.Call(t.Context(), "ask", nil, nil)
		if n := seen.Load(); n != 100 {
			t.Errorf("%d notifications before the response", n)
		}
		done <- err
	}()
	w.expect(`{"jsonrpc":"2.0","id":1,"method":"ask","params":null}`)
	for range 100 {
		w.send(`{"jsonrpc":"2.0","method":"update"}`)
	}
	w.send(`{"jsonrpc":"2.0","id":1,"result":{}}`)
	if err := <-done; err != nil {
		t.Error(err)
	}
}

func TestContextEnds(t *testing.T) {
	ctx, cancel := context.WithCancelCause(t.Context())
	reason := errors.New("closing time")
	c, w := serve(t, ctx, echo)
	w.send(`{"jsonrpc":"2.0","id":1,"method":"wait"}`)
	cancel(reason)
	if err := <-w.err; !errors.Is(err, reason) {
		t.Errorf("got %v", err)
	}
	if err := c.Notify(t.Context(), "late", nil); !errors.Is(err, ErrClosed) || !errors.Is(err, reason) {
		t.Errorf("got %v", err)
	}
}

func TestSizeLimit(t *testing.T) {
	var out bytes.Buffer
	c := New(strings.NewReader(strings.Repeat("x", 10_000)), &out, echo)
	c.MaxBytes = 5000
	if err := c.Serve(t.Context()); err == nil || !strings.Contains(err.Error(), "larger than 5000 bytes") {
		t.Errorf("got %v", err)
	}
}

func TestLongLinesAndNoFinalNewline(t *testing.T) {
	text := strings.Repeat("long ", 10_000)
	c, w := serve(t, t.Context(), echo)
	_ = c
	w.send(`{"jsonrpc":"2.0","id":1,"method":"echo","params":{"text":"` + text + `"}}`)
	w.expect(`{"jsonrpc":"2.0","id":1,"result":{"text":"` + text + `"}}`)

	line, err := readLine(bufio.NewReader(strings.NewReader("last")), 10)
	if string(line) != "last" || err != nil {
		t.Errorf("got %q, %v", line, err)
	}
}

type brokenWriter struct{}

func (brokenWriter) Write([]byte) (int, error) { return 0, errors.New("broken") }

func TestWriteFails(t *testing.T) {
	r, w := io.Pipe()
	defer w.Close()
	c := New(r, brokenWriter{}, echo)
	done := make(chan error, 1)
	go func() { done <- c.Serve(t.Context()) }()
	if err := c.Notify(t.Context(), "x", nil); err != nil {
		t.Error(err)
	}
	if err := <-done; err == nil || !strings.Contains(err.Error(), "broken") {
		t.Errorf("got %v", err)
	}
}

// A side that does not read cannot keep the other from giving up.
func TestNobodyReads(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		here, there := net.Pipe()
		defer there.Close()
		c := New(here, here, echo)
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() { done <- c.Serve(ctx) }()

		var err error
		short, stop := context.WithTimeout(t.Context(), time.Second)
		defer stop()
		for range 100 {
			if err = c.Notify(short, "x", nil); err != nil {
				break
			}
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("got %v", err)
		}
		if err := c.Call(short, "x", nil, nil); !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("got %v", err)
		}
		cancel()
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Errorf("got %v", err)
		}
	})
}

func TestTwoConns(t *testing.T) {
	here, there := net.Pipe()
	a, b := New(here, here, echo), New(there, there, echo)
	ctx, cancel := context.WithCancel(t.Context())
	var sides, calls sync.WaitGroup
	for _, c := range []*Conn{a, b} {
		sides.Go(func() { c.Serve(ctx) })
		for i := range 50 {
			calls.Go(func() {
				in := map[string]string{"text": fmt.Sprint(i)}
				var out map[string]string
				if err := c.Call(ctx, "echo", in, &out); err != nil || out["text"] != in["text"] {
					t.Errorf("got %v, %v", out, err)
				}
			})
		}
	}
	calls.Wait()
	cancel()
	sides.Wait()
}

func TestParseKeepsValues(t *testing.T) {
	m, err := Parse([]byte(`{"jsonrpc":"2.0","id":1,"result":null}`))
	if err != nil || string(m.Result) != "null" {
		t.Errorf("got %+v, %v", m, err)
	}
	if e := AsError(context.Canceled); e.Code != CodeCancelled {
		t.Errorf("got %v", e)
	}
	if r := Respond(jsontext.Value("1"), nil, nil); string(r.Result) != "null" {
		t.Errorf("got %s", r.Result)
	}
}
