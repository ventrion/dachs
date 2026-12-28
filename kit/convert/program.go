package convert

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net/http"
	"time"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/workspace"
)

const (
	programTime = time.Minute
	programSize = 50 << 20
)

// Program returns a converter that runs a program in a workspace. The program
// reads the file from its standard input and writes the result, of any type, to
// its standard output. It has a minute for that.
//
//	convert.Program(ws, "pdftotext", "-layout", "-", "-")
//
// Files come from strangers and such programs have had many security holes, so
// prefer a workspace in a container.
func Program(ws workspace.Workspace, args ...string) Converter {
	return func(ctx context.Context, f *llm.File) (*llm.File, error) {
		if len(args) == 0 {
			return nil, errors.New("convert: no program is given")
		}
		ctx, cancel := context.WithTimeoutCause(ctx, programTime, fmt.Errorf("%s has not ended after %v", args[0], programTime))
		defer cancel()
		out, problems := limited{max: programSize}, limited{max: 2 << 10}
		status, err := ws.Run(ctx, &workspace.Command{Args: args, Stdin: bytes.NewReader(f.Data), Stdout: &out, Stderr: &problems})
		switch {
		case err != nil:
			return nil, err
		case status == 127:
			return nil, llm.Unsupportedf("%s, which is not installed,", args[0])
		case status != 0:
			return nil, fmt.Errorf("%s has failed with status %d: %s", args[0], status, bytes.TrimSpace(problems.data))
		case out.full:
			return nil, errTooLarge
		}
		return &llm.File{MediaType: baseType(http.DetectContentType(out.data)), Name: f.Name, Data: out.data}, nil
	}
}

// limited keeps the beginning of what is written to it.
type limited struct {
	data []byte
	max  int
	full bool
}

func (l *limited) Write(p []byte) (int, error) {
	room := l.max - len(l.data)
	l.full = l.full || len(p) > room
	l.data = append(l.data, p[:min(len(p), room)]...)
	return len(p), nil
}
