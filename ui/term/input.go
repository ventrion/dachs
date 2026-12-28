package term

import (
	"bufio"
	"context"
	"io"
	"strings"
)

// input reads lines. Reading cannot be interrupted, so when a context ends
// while somebody could still type, the line is kept for whoever asks next.
type input struct {
	read func(ctx context.Context, prompt string) (string, error)
	from io.Reader

	buffer  *bufio.Reader
	pending chan typed
}

type typed struct {
	line string
	err  error
}

func (in *input) line(ctx context.Context, prompt string) (string, error) {
	if in.read != nil {
		return in.read(ctx, prompt)
	}
	if in.buffer == nil {
		in.buffer = bufio.NewReader(in.from)
	}
	if in.pending == nil {
		ch := make(chan typed, 1)
		in.pending = ch
		go func() {
			line, err := in.buffer.ReadString('\n')
			if err == io.EOF && line != "" {
				err = nil // a last line without an end
			}
			ch <- typed{strings.TrimRight(line, "\r\n"), err}
		}()
	}
	select {
	case t := <-in.pending:
		in.pending = nil
		return t.line, t.err
	case <-ctx.Done():
		return "", ctx.Err()
	}
}
