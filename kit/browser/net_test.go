package browser_test

import (
	"bufio"
	"bytes"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ventrion/dachs/kit/browser"
	"github.com/ventrion/dachs/kit/web"
)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// site serves pages by their path.
func site(t *testing.T, pages map[string]string) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		page, ok := pages[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		fmt.Fprint(w, page)
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

// socket serves one WebSocket after the other.
func socket(t *testing.T, serve func(c io.ReadWriter)) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sum := sha1.Sum([]byte(r.Header.Get("Sec-WebSocket-Key") + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
		c, rw, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Error(err)
			return
		}
		defer c.Close()
		accept := base64.StdEncoding.EncodeToString(sum[:])
		if r.URL.Path == "/wrong" {
			accept = "x"
		}
		fmt.Fprintf(c, "HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Accept: %s\r\n\r\n", accept)
		serve(struct {
			io.Reader
			io.Writer
		}{rw, c})
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http")
}

// frame reads one from a client.
func frame(t *testing.T, r io.Reader) (kind byte, data []byte) {
	head := make([]byte, 2)
	if _, err := io.ReadFull(r, head); err != nil {
		return 0, nil
	}
	size := int(head[1] & 0x7f)
	if head[1]&0x80 == 0 {
		t.Error("the frame is not masked")
	}
	switch size {
	case 126:
		b := make([]byte, 2)
		io.ReadFull(r, b)
		size = int(binary.BigEndian.Uint16(b))
	case 127:
		b := make([]byte, 8)
		io.ReadFull(r, b)
		size = int(binary.BigEndian.Uint64(b))
	}
	mask, data := make([]byte, 4), make([]byte, size)
	io.ReadFull(r, mask)
	io.ReadFull(r, data)
	for i := range data {
		data[i] ^= mask[i%4]
	}
	return head[0], data
}

func TestWebSocket(t *testing.T) {
	long, huge := bytes.Repeat([]byte("ab"), 200), bytes.Repeat([]byte("x"), 100_000)
	address := socket(t, func(c io.ReadWriter) {
		c.Write([]byte("\x01\x02he"))   // a message in three parts
		c.Write([]byte("\x89\x04ping")) // with a question between them
		c.Write([]byte("\x00\x01l\x8a\x00\x80\x02lo"))
		if kind, data := frame(t, c); kind != 0x8a || string(data) != "ping" {
			t.Errorf("%x %q", kind, data)
		}
		c.Write(append([]byte{0x81, 126, 1, 144}, long...))
		c.Write(append([]byte{0x82, 127, 0, 0, 0, 0, 0, 1, 0x86, 0xa0}, huge...))
		for _, want := range [][]byte{[]byte("small"), long, huge} {
			if kind, data := frame(t, c); kind != 0x81 || !bytes.Equal(data, want) {
				t.Errorf("%x, %d bytes instead of %d", kind, len(data), len(want))
			}
		}
		c.Write([]byte("\x88\x05\x03\xe8bye"))
		if kind, data := frame(t, c); kind != 0x88 || string(data) != "\x03\xe8" {
			t.Errorf("%x %q", kind, data)
		}
	})
	read, write, end, err := browser.Dial(t.Context(), address)
	must(t, err)
	defer end()
	for _, want := range [][]byte{[]byte("hello"), long, huge} {
		if data, err := read(); err != nil || !bytes.Equal(data, want) {
			t.Errorf("%d bytes instead of %d, %v", len(data), len(want), err)
		}
	}
	for _, data := range [][]byte{[]byte("small"), long, huge} {
		must(t, write(data))
	}
	if _, err := read(); err != io.EOF {
		t.Error(err)
	}
}

func TestWebSocketErrors(t *testing.T) {
	for sent, want := range map[string]string{
		"":                         "EOF",
		"\x81":                     "unexpected EOF",
		"\x81\x05ab":               "unexpected EOF",
		"\x81\x7e\x00":             "unexpected EOF",
		"\x81\x7f\x00":             "unexpected EOF",
		"\xc1\x00":                 "malformed", // compressed, which was not agreed on
		"\x81\x80\x00\x00\x00\x00": "malformed", // masked
		"\x09\x00":                 "malformed", // a ping in parts
		"\x89\x7e\x00\x80":         "malformed", // a long ping
		"\x80\x01a":                "not started",
		"\x01\x01a\x81\x01b":       "before the last one was complete",
		"\x83\x00":                 "unknown kind 3",
		"\x81\x7f\xff\xff\xff\xff\xff\xff\xff\xff": "too large",
		"\x81\x7f\x00\x00\x00\x00\x04\x00\x00\x01": "too large",
	} {
		read, _, end, err := browser.Dial(t.Context(), socket(t, func(c io.ReadWriter) { io.WriteString(c, sent) }))
		must(t, err)
		if _, err := read(); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: %v instead of %q", sent, err, want)
		}
		end()
	}
	address := socket(t, func(io.ReadWriter) {})
	for _, a := range []string{address + "/wrong", "http://127.0.0.1", "ws://127.0.0.1:1", "ws://\x00", "ws" + strings.TrimPrefix(site(t, nil), "http")} {
		if _, _, _, err := browser.Dial(t.Context(), a); err == nil {
			t.Errorf("%q: no error", a)
		}
	}
}

func TestProxy(t *testing.T) {
	echo, err := net.Listen("tcp", "127.0.0.1:0")
	must(t, err)
	defer echo.Close()
	go func() {
		for {
			c, err := echo.Accept()
			if err != nil {
				return
			}
			go func() {
				defer c.Close()
				line, _ := bufio.NewReader(c).ReadString('\n')
				io.WriteString(c, "echo "+line)
			}()
		}
	}()
	port := binary.BigEndian.AppendUint16(nil, uint16(echo.Addr().(*net.TCPAddr).Port))
	refused := make(chan string, 10)
	start := func(d web.Domains) string {
		address, end, err := browser.StartProxy(d, func(host string, err error) { refused <- fmt.Sprintf("%s: %v", host, err) })
		must(t, err)
		t.Cleanup(end)
		return address
	}
	// ask sends requests to a proxy and returns the last answer.
	ask := func(address string, parts ...string) (string, error) {
		c, err := net.Dial("tcp", address)
		must(t, err)
		defer c.Close()
		for _, p := range parts {
			io.WriteString(c, p)
		}
		data, err := io.ReadAll(c)
		return string(data), err
	}
	const hello, ok, no = "\x05\x01\x00", "\x05\x00\x05\x00\x00\x01\x00\x00\x00\x00\x00\x00", "\x05\x00\x05\x02\x00\x01\x00\x00\x00\x00\x00\x00"
	v4, localhost := "\x05\x01\x00\x01\x7f\x00\x00\x01"+string(port), "\x05\x01\x00\x03\x09localhost"+string(port)
	v6 := "\x05\x01\x00\x04" + strings.Repeat("\x00", 15) + "\x01" + string(port)

	open := start(web.Domains{Private: true})
	for _, to := range []string{v4, localhost} {
		if got, err := ask(open, hello, to, "hi\n"); got != ok+"echo hi\n" {
			t.Errorf("%q, %v", got, err)
		}
	}
	closed := start(web.Domains{})
	for to, want := range map[string]string{
		v4: "127.0.0.1: 127.0.0.1 is not a public address", localhost: "localhost: localhost is not a public address", v6: "::1: ::1 is not a public address",
	} {
		if got, _ := ask(closed, hello, to, "hi\n"); got != no {
			t.Errorf("%q", got)
		}
		if got := <-refused; got != want {
			t.Error(got)
		}
	}
	for _, parts := range [][]string{{"GET / HTTP/1.1\r\n\r\n"}, {hello, "\x05\x02\x00\x01\x7f\x00\x00\x01" + string(port)}, {hello, "\x05\x01\x00\x09\x7f\x00\x00\x01" + string(port)}} {
		if got, _ := ask(open, parts...); strings.Contains(got, ok) || strings.Contains(got, "echo") {
			t.Errorf("%q: %q", parts, got)
		}
	}
	select {
	case r := <-refused:
		t.Error(r)
	default:
	}
	if _, err := net.Dial("tcp", "127.0.0.1:1"); err != nil { // nobody is there
		if got, _ := ask(open, hello, "\x05\x01\x00\x01\x7f\x00\x00\x01\x00\x01"); got != no {
			t.Errorf("%q", got)
		}
	}
}
