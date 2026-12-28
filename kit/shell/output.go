package shell

import (
	"bytes"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"path"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// Output is the event for something that a command has written, while it runs.
// There are none any more after the first 200 kB.
type Output struct {
	CallID string `json:"call_id,omitzero"`
	// ID is that of a command in the background.
	ID   string `json:"id,omitzero"`
	Text string `json:"text"`
}

// EventKind implements [agent.Event].
func (*Output) EventKind() string { return "command_output" }

const (
	maxEvents = 200_000
	maxPiece  = 4096 // bytes of a line without an end that are held back
)

// output keeps what a command writes. Of a flood it keeps the beginning and the
// end.
type output struct {
	mu         sync.Mutex
	max        int // bytes, a third of them for the beginning
	head, tail []byte
	total      int64
	changed    chan struct{} // closed when something arrives
	file       string        // where all of it is

	emit func(text string)
	line []byte // the part that has not been emitted
	sent int
}

func (s *shell) newOutput(ctx context.Context, id string, limit int) *output {
	o := &output{max: limit, changed: make(chan struct{})}
	if run := agent.RunFrom(ctx); run != nil {
		call := tool.CallFrom(ctx).ID
		o.emit = func(text string) { run.Emit(&Output{CallID: call, ID: id, Text: s.mask(text)}) }
	}
	return o
}

func (o *output) Write(p []byte) (int, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.total += int64(len(p))
	third, rest := o.max/3, p
	if n := min(len(rest), third-len(o.head)); n > 0 {
		o.head, rest = append(o.head, rest[:n]...), rest[n:]
	}
	rest = rest[max(0, len(rest)-third):]
	if len(o.tail)+len(rest) > 2*third {
		o.tail = append(o.tail[:0], o.tail[max(0, len(o.tail)+len(rest)-third):]...)
	}
	o.tail = append(o.tail, rest...)
	close(o.changed)
	o.changed = make(chan struct{})

	// Whole lines are emitted, so that a secret is not cut into pieces.
	if o.emit != nil && o.sent < maxEvents {
		o.line = append(o.line, p[:min(len(p), maxEvents)]...)
		if n := bytes.LastIndexByte(o.line, '\n') + 1; n > 0 || len(o.line) > maxPiece {
			if n == 0 {
				n = len(o.line)
			}
			o.sent += n
			o.emit(strings.ToValidUTF8(string(o.line[:n]), "\uFFFD"))
			o.line = slices.Delete(o.line, 0, n)
		}
	}
	return len(p), nil
}

// flush emits the rest at the end of the command.
func (o *output) flush() {
	o.mu.Lock()
	defer o.mu.Unlock()
	if len(o.line) > 0 {
		o.emit(strings.ToValidUTF8(string(o.line), "\uFFFD"))
		o.line = nil
	}
}

// since returns what was written after the first from bytes, in two parts if
// something between them has been dropped.
func (o *output) since(from int64) (before, after []byte, dropped, total int64) {
	o.mu.Lock()
	defer o.mu.Unlock()
	begins := o.total - int64(len(o.tail))
	if from < int64(len(o.head)) {
		before = slices.Clone(o.head[from:])
	}
	after = slices.Clone(o.tail[max(0, min(int64(len(o.tail)), from-begins)):])
	if dropped = begins - max(from, int64(len(o.head))); dropped <= 0 {
		return append(before, after...), nil, 0, o.total
	}
	return before, after, dropped, o.total
}

// text returns what was written after the first from bytes in a form for the
// model. If that is too long all of the output goes to a file.
func (s *shell) text(ctx context.Context, o *output, from int64) (string, int64, error) {
	raw, dropped, total := s.kept(o, from)
	text := clean(raw)
	if len(text) <= s.MaxBytes {
		if strings.TrimSpace(text) == "" {
			text = "(no output)"
		}
		return text, total, nil
	}
	where, err := s.save(ctx, o)
	if err != nil {
		return "", 0, err
	}
	// The end is usually more interesting: errors, totals.
	first, last := text[:s.MaxBytes*3/10], text[len(text)-s.MaxBytes*7/10:]
	for !utf8.ValidString(first) {
		first = first[:len(first)-1]
	}
	for !utf8.RuneStart(last[0]) {
		last = last[1:]
	}
	if i := strings.LastIndexByte(first, '\n'); i > len(first)/2 {
		first = first[:i]
	}
	if i := strings.IndexByte(last, '\n'); i >= 0 && i < len(last)/2 {
		last = last[i+1:]
	}
	return fmt.Sprintf("%s\n\n[… %d bytes are left out here. %s …]\n\n%s", first, int64(len(text)-len(first)-len(last))+dropped, where, last), total, nil
}

// kept joins the parts of an output.
func (s *shell) kept(o *output, from int64) (text string, dropped, total int64) {
	before, after, dropped, total := o.since(from)
	text = s.mask(string(before))
	if dropped > 0 {
		text += fmt.Sprintf("\n[… %d bytes were not kept …]\n", dropped) + s.mask(string(after))
	}
	return text, dropped, total
}

// save writes an output to a file and says where it is. That it is not possible,
// for example because the workspace is full, does not make the result useless.
func (s *shell) save(ctx context.Context, o *output) (string, error) {
	all, dropped, _ := s.kept(o, 0)
	o.mu.Lock()
	if o.file == "" {
		o.file = path.Join(s.OutputDir, time.Now().UTC().Format("20060102-150405-")+strings.ToLower(rand.Text()[:6])+".txt")
	}
	name := o.file
	o.mu.Unlock()
	err := s.ws.WriteFile(ctx, path.Join(s.OutputDir, ".gitignore"), []byte("*\n"), 0o644)
	if err == nil {
		err = s.ws.WriteFile(ctx, name, []byte(all), 0o600)
	}
	switch {
	case ctx.Err() != nil || errors.Is(err, workspace.ErrUnavailable):
		return "", err
	case err != nil:
		return "The output could not be saved: " + s.mask(err.Error()), nil
	}
	if dropped > 0 {
		return fmt.Sprintf("The output, without %d bytes from the middle, is in the file %s", dropped, name), nil
	}
	return "All of the output is in the file " + name, nil
}

// mask replaces secrets by their names.
func (s *shell) mask(text string) string {
	for _, m := range s.masked {
		text = strings.ReplaceAll(text, m.value, "["+m.name+"]")
	}
	return text
}

// escapes are the sequences with which programs talk to a terminal.
var escapes = regexp.MustCompile("\x1b(?:\\[[0-?]*[ -/]*[@-~]|[\\]PX^_][^\x07\x1b]*(?:\x07|\x1b\\\\)?|[ -/]*[0-~])")

// clean removes what is only of use for a terminal: colors, and all but the
// last state of a line that is written again and again.
func clean(text string) string {
	text = escapes.ReplaceAllString(strings.ToValidUTF8(text, "\uFFFD"), "")
	if strings.ContainsFunc(text, func(r rune) bool { return r < ' ' && r != '\n' && r != '\t' }) {
		var b strings.Builder
		for line := range strings.Lines(text) {
			line, feed := strings.CutSuffix(line, "\n")
			line = strings.TrimRight(line, "\r")
			line = line[strings.LastIndexByte(line, '\r')+1:]
			b.WriteString(strings.Map(func(r rune) rune {
				if r < ' ' && r != '\t' {
					return -1
				}
				return r
			}, line))
			if feed {
				b.WriteByte('\n')
			}
		}
		text = b.String()
	}
	return strings.TrimRight(text, "\n")
}
