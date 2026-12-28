package files

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"path"
	"strings"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

func (f *files) reading() tool.List {
	return tool.List{
		tool.New("read_file", "Reads a file. A text comes with line numbers, which are not part of the file; an image or PDF is shown to you as it is.",
			f.read, tool.OfKind(tool.Reads)),
		tool.New("list_files", "Lists a directory. Directories end with a slash.", f.list, tool.OfKind(tool.Reads)),
		tool.New("find_files", "Finds files by their names. Files that git ignores are left out.", f.findFiles, tool.OfKind(tool.Searches)),
		tool.New("grep", "Finds lines in files with a regular expression. Files that git ignores and binary files are left out.", f.grep, tool.OfKind(tool.Searches)),
	}
}

type readArgs struct {
	Path   string `json:"path" description:"The file, relative to the working directory or absolute"`
	Offset int    `json:"offset,omitzero" description:"The first line to read, counted from 1"`
	Limit  int    `json:"limit,omitzero" description:"How many lines to read. By default as many as possible"`
}

func (f *files) read(ctx context.Context, in readArgs) (tool.Result, error) {
	none := tool.Result{}
	name, err := f.find(ctx, in.Path)
	if err != nil {
		return none, err
	}
	file, err := f.ws.Open(ctx, name)
	if err != nil {
		if info, serr := f.ws.Stat(ctx, name); serr == nil && info.IsDir() {
			return none, llm.Failf("%s is a directory. Use list_files.", show(in.Path))
		}
		return none, f.answer(ctx, in.Path, err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return none, f.answer(ctx, in.Path, err)
	}
	if info.Size() > maxText {
		head := make([]byte, 64)
		n, _ := io.ReadFull(file, head)
		if !binary(head[:n]) && in.Offset+in.Limit > 0 {
			return f.readPart(ctx, name, in, io.MultiReader(bytes.NewReader(head[:n]), file), info.Size())
		}
		return tool.Result{Value: describe(in.Path, head[:n], info.Size()) + " It is too large to be read as a whole; read a part of it with offset and limit if it is a text."}, nil
	}
	data, err := io.ReadAll(io.LimitReader(file, maxText+1))
	if err != nil {
		return none, f.answer(ctx, in.Path, err)
	}
	if kind := mediaType(data); kind != "" && f.accepts(ctx, kind) && len(data) <= maxMedia {
		media := llm.Data(data, kind)
		media.Name = path.Base(name)
		return tool.Result{
			Value: fmt.Sprintf("%s (%s, %s)", show(in.Path), kind, size(int64(len(data)))),
			Files: []*llm.File{media},
			Meta:  f.seen.remember(ctx, note(name, hashOf(data), 1, -1)),
		}, nil
	}
	if binary(data) {
		return tool.Result{
			Value: describe(in.Path, data[:min(64, len(data))], int64(len(data))),
			Meta:  f.seen.remember(ctx, note(name, hashOf(data), 1, -1)),
		}, nil
	}
	return f.show(ctx, name, in, data)
}

// show prints a text with line numbers.
func (f *files) show(ctx context.Context, name string, in readArgs, data []byte) (tool.Result, error) {
	lines, crlf := splitLines(data)
	total := len(lines)
	if total == 0 {
		return tool.Result{Value: "(The file is empty.)", Meta: f.seen.remember(ctx, note(name, hashOf(data), 1, -1))}, nil
	}
	first := max(in.Offset, 1)
	if first > total {
		return tool.Result{}, llm.Failf("%s has only %d lines.", show(in.Path), total)
	}
	last := total
	if in.Limit > 0 && in.Limit <= total-first {
		last = first + in.Limit - 1
	}
	var b strings.Builder
	shown := f.number(&b, lines[first-1:last], first)
	if shown < total {
		fmt.Fprintf(&b, "\n(Lines %d to %d of %d. Read on with offset %d.)", first, shown, total, shown+1)
	} else if first > 1 {
		fmt.Fprintf(&b, "\n(Lines %d to %d, the end of the file.)", first, shown)
	}
	if crlf {
		b.WriteString("\n(The lines end with CRLF. edit_file takes care of that.)")
	}
	to := shown
	if first == 1 && shown == total {
		to = -1
	}
	return tool.Result{Value: b.String(), Meta: f.seen.remember(ctx, note(name, hashOf(data), first, to))}, nil
}

// number prints lines until a limit is reached. It returns the number of the
// last one.
func (f *files) number(b *strings.Builder, lines []string, first int) int {
	n := first
	for i, line := range lines[:min(len(lines), f.MaxLines)] {
		if short := cut(line, maxLine); len(short) < len(line) {
			line = fmt.Sprintf("%s… (this line has %d characters; grep shows what is around a match)", short, utf8.RuneCountInString(line))
		}
		if i > 0 && b.Len()+len(line) > f.MaxBytes {
			break
		}
		n = first + i
		fmt.Fprintf(b, "%6d\t%s\n", n, strings.ToValidUTF8(line, "\uFFFD"))
	}
	return n
}

// readPart reads lines of a file that is too large for memory.
func (f *files) readPart(ctx context.Context, name string, in readArgs, r io.Reader, total int64) (tool.Result, error) {
	first, limit := max(in.Offset, 1), f.MaxLines
	if in.Limit > 0 {
		limit = min(limit, in.Limit)
	}
	lines, more, err := pick(r, first, limit, f.MaxBytes)
	if err != nil {
		return tool.Result{}, f.answer(ctx, in.Path, err)
	}
	if len(lines) == 0 {
		return tool.Result{}, llm.Failf("%s has fewer than %d lines.", show(in.Path), first)
	}
	var b strings.Builder
	last := f.number(&b, lines, first)
	if more || last < first+len(lines)-1 {
		fmt.Fprintf(&b, "\n(Lines %d to %d of a file of %s. Read on with offset %d.)", first, last, size(total), last+1)
	} else {
		fmt.Fprintf(&b, "\n(Lines %d to %d, the end of the file.)", first, last)
	}
	return tool.Result{Value: b.String()}, nil
}

// pick returns up to limit lines of about maxBytes together, and whether there
// are more. Of a long line it keeps the beginning.
func pick(r io.Reader, first, limit, maxBytes int) (lines []string, more bool, err error) {
	buf := make([]byte, 64<<10)
	number, taken := 1, 0
	var line []byte
	open := false // the current line has begun
	for {
		n, err := r.Read(buf)
		for chunk := buf[:n]; len(chunk) > 0; {
			if len(lines) == limit || taken > maxBytes {
				return lines, true, nil
			}
			part, rest, ended := bytes.Cut(chunk, []byte("\n"))
			if open = true; number >= first {
				line = append(line, part[:min(len(part), max(0, maxLine*4+1-len(line)))]...)
			}
			if chunk = rest; ended {
				if number >= first {
					lines, taken = append(lines, string(bytes.TrimSuffix(line, []byte("\r")))), taken+len(line)
				}
				number, line, open = number+1, line[:0], false
			}
		}
		if errors.Is(err, io.EOF) {
			if open && number >= first {
				lines = append(lines, string(line))
			}
			return lines, false, nil
		}
		if err != nil {
			return nil, false, err
		}
	}
}

// accepts reports whether the model can see files of a type. If the model is
// not known the answer is yes.
func (f *files) accepts(ctx context.Context, mediaType string) bool {
	run := agent.RunFrom(ctx)
	if run == nil || run.Model() == nil {
		return true
	}
	for _, prefix := range run.Model().Info().Profile.InputTypes {
		if strings.HasPrefix(mediaType, prefix) {
			return true
		}
	}
	return false
}

// mediaType recognizes files that models can see by how they begin.
func mediaType(data []byte) string {
	for _, m := range []struct{ prefix, mediaType string }{
		{"\x89PNG\r\n\x1a\n", "image/png"}, {"\xff\xd8\xff", "image/jpeg"}, {"GIF87a", "image/gif"}, {"GIF89a", "image/gif"}, {"%PDF-", "application/pdf"},
	} {
		if bytes.HasPrefix(data, []byte(m.prefix)) {
			return m.mediaType
		}
	}
	if len(data) > 12 && string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP" {
		return "image/webp"
	}
	return ""
}

// binary guesses, like git, whether data is something other than text.
func binary(data []byte) bool {
	return bytes.IndexByte(data[:min(len(data), 8<<10)], 0) >= 0 || mediaType(data) != ""
}

func describe(name string, head []byte, n int64) string {
	kind := mediaType(head)
	if kind == "" {
		kind = "binary"
	}
	return fmt.Sprintf("%s is not shown (%s, %s). It begins with the bytes %s.", show(name), kind, size(n), hex.EncodeToString(head))
}

func size(n int64) string {
	switch {
	case n < 1000:
		return fmt.Sprintf("%d bytes", n)
	case n < 1000_000:
		return fmt.Sprintf("%.1f kB", float64(n)/1000)
	}
	return fmt.Sprintf("%.1f MB", float64(n)/1000_000)
}

// splitLines returns the lines of a text without their ends, and whether these
// are CRLF.
func splitLines(data []byte) (lines []string, crlf bool) {
	text := strings.TrimPrefix(string(data), "\uFEFF")
	crlf = usesCRLF(text)
	for line := range strings.Lines(text) {
		line = strings.TrimSuffix(line, "\n")
		lines = append(lines, strings.TrimSuffix(line, "\r"))
	}
	return lines, crlf
}

// usesCRLF reports whether all lines end with CRLF.
func usesCRLF(text string) bool {
	n := strings.Count(text, "\n")
	return n > 0 && n == strings.Count(text, "\r\n")
}

// cut shortens a text to n characters.
func cut(s string, n int) string {
	if len(s) <= n {
		return s
	}
	for i := range s {
		if n == 0 {
			return s[:i]
		}
		n--
	}
	return s
}
