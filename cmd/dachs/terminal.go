package main

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	xterm "golang.org/x/term"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/ui/term"
)

// editor returns a function that reads lines with the usual keys for editing
// them, the arrow keys for earlier ones, and texts of several lines that are
// pasted. It returns nil if in and out are not a terminal.
func editor(in, out *os.File) func(ctx context.Context, prompt string) (string, error) {
	fd := int(in.Fd())
	if !xterm.IsTerminal(fd) || !xterm.IsTerminal(int(out.Fd())) {
		return nil
	}
	t := xterm.NewTerminal(struct {
		io.Reader
		io.Writer
	}{in, out}, "")
	return func(_ context.Context, prompt string) (string, error) {
		// Only while something is typed: Ctrl+C has to stop the agent otherwise.
		before, err := xterm.MakeRaw(fd)
		if err != nil {
			return "", err
		}
		defer xterm.Restore(fd, before)
		if width, height, err := xterm.GetSize(int(out.Fd())); err == nil && width > 0 {
			t.SetSize(width, height)
		}
		t.SetBracketedPasteMode(true)
		defer t.SetBracketedPasteMode(false)
		return lines(t, prompt)
	}
}

// lines reads a message. Pasted lines belong together, up to one that ends with
// the key.
func lines(t *xterm.Terminal, prompt string) (string, error) {
	t.SetPrompt(prompt)
	var all []string
	for {
		line, err := t.ReadLine()
		if err != nil && !errors.Is(err, xterm.ErrPasteIndicator) {
			return "", err
		}
		all = append(all, line)
		if err == nil {
			return strings.Join(all, "\n"), nil
		}
		t.SetPrompt("")
	}
}

// printed runs the agent and prints nothing but the answer.
func printed[O any](ctx context.Context, out io.Writer, a *agent.Agent[O], message string, o term.Options) error {
	opts := []agent.Option{}
	if o.ID != "" {
		opts = append(opts, o.Chats.Session(o.Owner, o.ID))
	}
	r, err := a.Run(ctx, message, opts...)
	if err != nil {
		return err
	}
	text, ok := any(r.Output).(string)
	if !ok {
		data, err := jsonx.Marshal(r.Output)
		if err != nil {
			return err
		}
		value := jsontext.Value(data)
		if err := value.Indent(); err != nil {
			return err
		}
		text = string(value)
	}
	if f, ok := out.(*os.File); ok && xterm.IsTerminal(int(f.Fd())) {
		text = term.Printable(text)
	}
	_, err = fmt.Fprintln(out, text)
	return err
}
