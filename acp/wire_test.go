package acp

import (
	"bufio"
	"io"
	"maps"
	"net"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// wire is one side of a connection, with messages written by hand.
type wire struct {
	t     *testing.T
	conn  net.Conn
	lines *bufio.Reader
	names map[string]string
	done  chan error // what the other side has returned at the end
}

// serve runs an agent for a hand-written editor.
func serve(t *testing.T, a *agent.Agent[string], o Options) *wire {
	t.Helper()
	here, there := net.Pipe()
	o.In, o.Out = there, there
	w := newWire(t, here)
	go func() { w.done <- Serve(t.Context(), a, o); there.Close() }()
	return w
}

func newWire(t *testing.T, conn net.Conn) *wire {
	w := &wire{t: t, conn: conn, lines: bufio.NewReader(conn), names: map[string]string{}, done: make(chan error, 1)}
	t.Cleanup(func() { conn.Close(); <-w.done })
	return w
}

var name = regexp.MustCompile(`\$[a-z]+`)

// send sends messages, one per line. Names such as $session stand for what they
// have matched in expect.
func (w *wire) send(lines string) {
	w.t.Helper()
	for line := range strings.Lines(strings.TrimSpace(lines) + "\n") {
		line = name.ReplaceAllStringFunc(expand(line), func(n string) string {
			if v, ok := w.names[n]; ok {
				return v
			}
			return n
		})
		if _, err := io.WriteString(w.conn, line+"\n"); err != nil {
			w.t.Fatal(err)
		}
	}
}

// expand writes out abbreviations:
//
//	update {…}          a session/update
//	1 method {…}        a request
//	1 = {…}             a response
//	1 ! code message    an error
func expand(line string) string {
	line = strings.TrimSpace(line)
	if u, ok := strings.CutPrefix(line, "update "); ok {
		return `{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"$session","update":` + u + `}}`
	}
	f := strings.SplitN(line, " ", 3)
	switch {
	case strings.HasPrefix(line, "{"):
		return line
	case f[1] == "=":
		return `{"jsonrpc":"2.0","id":` + f[0] + `,"result":` + f[2] + `}`
	case f[1] == "!":
		code, message, _ := strings.Cut(f[2], " ")
		return `{"jsonrpc":"2.0","id":` + f[0] + `,"error":{"code":` + code + `,"message":"` + message + `"}}`
	}
	return `{"jsonrpc":"2.0","id":` + f[0] + `,"method":"` + f[1] + `","params":` + f[2] + `}`
}

// expect compares the next messages with JSON objects, one per line. "$x" stands
// for any string, which has to be the same wherever $x occurs, and "*" for any
// value. Reports of the usage are left out unless they are wanted.
func (w *wire) expect(want string) {
	w.t.Helper()
	for line := range strings.Lines(want) {
		if line = strings.TrimSpace(line); line == "" {
			continue
		}
		line = expand(line)
		got, err := w.lines.ReadString('\n')
		for err == nil && strings.Contains(got, `"usage_update"`) && !strings.Contains(line, `"usage_update"`) {
			got, err = w.lines.ReadString('\n')
		}
		if err != nil {
			w.t.Fatalf("%v\nwant %s", err, line)
		}
		var g, x any
		if err := jsonx.Unmarshal([]byte(line), &x); err != nil {
			w.t.Fatalf("%s: %v", line, err)
		}
		if jsonx.Unmarshal([]byte(got), &g) != nil || !matches(g, x, w.names) {
			w.t.Fatalf("\n got %swant %s", got, line)
		}
	}
}

// expectAnyOrder is like expect for messages whose order does not matter.
func (w *wire) expectAnyOrder(want string) {
	w.t.Helper()
	var left []string
	for line := range strings.Lines(want) {
		if line = strings.TrimSpace(line); line != "" {
			left = append(left, line)
		}
	}
	for len(left) > 0 {
		var got any
		line := w.skip()
		if err := jsonx.Unmarshal([]byte(line), &got); err != nil {
			w.t.Fatal(err)
		}
		i := slices.IndexFunc(left, func(l string) bool {
			var x any
			return jsonx.Unmarshal([]byte(expand(l)), &x) == nil && matches(got, x, w.names)
		})
		if i < 0 {
			w.t.Fatalf("\n got %swant one of %s", line, strings.Join(left, "\n"))
		}
		left = slices.Delete(left, i, i+1)
	}
}

func matches(got, want any, names map[string]string) bool {
	switch want := want.(type) {
	case map[string]any:
		g, ok := got.(map[string]any)
		if !ok || len(g) != len(want) {
			return false
		}
		for _, k := range slices.Sorted(maps.Keys(want)) {
			if x, ok := g[k]; !ok || !matches(x, want[k], names) {
				return false
			}
		}
		return true
	case []any:
		g, ok := got.([]any)
		return ok && slices.EqualFunc(g, want, func(x, y any) bool { return matches(x, y, names) })
	case string:
		s, isString := got.(string)
		switch {
		case want == "*":
			return got != nil
		case !isString:
			return false
		case !strings.HasPrefix(want, "$"):
			return s == want
		case names[want] == "":
			names[want] = s
		}
		return s != "" && names[want] == s
	}
	return got == want
}

// begin initializes a connection and opens a session.
func (w *wire) begin(capabilities, state string) {
	w.t.Helper()
	w.send(`0 initialize {"protocolVersion":1,"clientCapabilities":` + capabilities + `}`)
	w.expect(`0 = "*"`)
	w.send(`1 session/new {"cwd":"/work","mcpServers":[]}`)
	w.expect(`1 = {"sessionId":"$session"` + state + `}`)
}

// say sends a prompt with the ID n.
func (w *wire) say(n, text string) {
	w.t.Helper()
	w.send(n + ` session/prompt {"sessionId":"$session","prompt":[{"type":"text","text":"` + text + `"}]}`)
}

func text(s string) string {
	return `update {"sessionUpdate":"agent_message_chunk","messageId":"*","content":{"type":"text","text":"` + s + `"}}` + "\n"
}

func build(t *testing.T, m llm.Model, opts ...agent.Option) *agent.Agent[string] {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func model(steps ...agenttest.Step) *agenttest.Model {
	m := agenttest.Script(steps...)
	m.Chunk = 1000
	return m
}
