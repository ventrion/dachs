package workspace

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"iter"
	"path"
	"slices"
	"strconv"
	"strings"
	"time"
)

// file runs a script for one file. The script starts with b, h and w set, see
// remote.sh.
func (r *Remote) file(ctx context.Context, op, name, mode, body string) ([]byte, error) {
	if err := checkName(op, name); err != nil {
		return nil, err
	}
	out, err := r.output(ctx, fmt.Sprintf("base; locate %s %s\n%s", quote(path.Clean(name)), mode, body))
	if err != nil && !fatal(ctx, err) {
		err = pathError(op, name, err)
	}
	return out, err
}

// Resolve implements [Workspace].
func (r *Remote) Resolve(ctx context.Context, name string) (string, error) {
	out, err := r.file(ctx, "resolve", name, "follow", `ready; printf '%s\000%s' "$root" "$h"`)
	if err != nil {
		return "", err
	}
	root, file, _ := strings.Cut(string(out), "\x00")
	if inside, ok := within(root, file); ok {
		return inside, nil
	}
	return file, nil
}

// Stat implements [Workspace].
func (r *Remote) Stat(ctx context.Context, name string) (fs.FileInfo, error) {
	out, err := r.file(ctx, "stat", name, "follow", `exists || fail 3; ready; describe '' "./$b"`)
	if err != nil {
		return nil, err
	}
	info, err := parseInfo(strings.TrimSuffix(string(out), "\n"))
	if err != nil {
		return nil, pathError("stat", name, err)
	}
	info.name = path.Base(name)
	return info, nil
}

// parseInfo reads what describe has written: mode, size, time, name.
func parseInfo(line string) (*fileInfo, error) {
	words := strings.SplitN(line, " ", 4)
	if len(words) != 4 {
		return nil, fmt.Errorf("unexpected answer %q", line)
	}
	mode, err := strconv.ParseUint(words[0], 16, 32)
	size, serr := strconv.ParseInt(words[1], 10, 64)
	seconds, terr := strconv.ParseInt(words[2], 10, 64)
	if err := errors.Join(err, serr, terr); err != nil {
		return nil, err
	}
	return &fileInfo{path.Base(words[3]), size, unixMode(uint32(mode)), time.Unix(seconds, 0)}, nil
}

// ReadDir implements [Workspace].
func (r *Remote) ReadDir(ctx context.Context, name string) ([]fs.DirEntry, error) {
	all, err := r.ReadDirs(ctx, []string{name})
	if err != nil {
		return nil, err
	}
	return all[0].Entries, all[0].Err
}

// ReadDirs implements [Batch].
func (r *Remote) ReadDirs(ctx context.Context, names []string) ([]Listing, error) {
	const body = `exists || fail 3; [ -d "./$b" ] || fail 7; cd -P -- "./$b" 2>/dev/null && [ -r . ] || fail 4; entries`
	var all []Listing
	for item, err := range r.each(ctx, names, body, maxOutput) {
		if err != nil {
			return nil, err
		}
		if item.Err != nil {
			all = append(all, Listing{Name: item.Name, Err: pathError("readdir", item.Name, item.Err)})
			continue
		}
		listing, err := parseEntries(item.Data)
		if item.TooLarge || len(listing) > maxEntries {
			err = fmt.Errorf("more than %d entries", maxEntries)
		}
		if err != nil {
			listing, err = nil, pathError("readdir", item.Name, err)
		}
		all = append(all, Listing{item.Name, listing, err})
	}
	return all, nil
}

// parseEntries splits what entries has written. A line feed can be part of a
// name; an entry only ends with one in front of the word all of them begin with.
func parseEntries(data []byte) ([]fs.DirEntry, error) {
	entries := []fs.DirEntry{}
	word, _, ok := bytes.Cut(data, []byte(" "))
	if !ok {
		return entries, nil
	}
	for record := range bytes.SplitSeq(append([]byte("\n"), bytes.TrimSuffix(data, []byte("\n"))...), append([]byte("\n"), append(word, ' ')...)) {
		if len(record) == 0 {
			continue
		}
		info, err := parseInfo(string(record))
		if err != nil {
			return nil, err
		}
		entries = append(entries, fs.FileInfoToDirEntry(info))
	}
	return sortEntries(entries), nil
}

// ReadFiles implements [Batch].
func (r *Remote) ReadFiles(ctx context.Context, names []string, limit int64) iter.Seq2[Content, error] {
	body := fmt.Sprintf(`exists || fail 3; [ ! -d "./$b" ] || fail 6; [ -f "./$b" ] || fail 8; [ -r "./$b" ] || fail 4; head -c %d <"./$b"`, limit+1)
	return func(yield func(Content, error) bool) {
		for c, err := range r.each(ctx, names, body, limit) {
			if c.Err != nil {
				c.Err = pathError("open", c.Name, c.Err)
			}
			if !yield(c, err) {
				return
			}
		}
	}
}

// each runs body for every file and yields the output, up to limit bytes.
func (r *Remote) each(ctx context.Context, names []string, body string, limit int64) iter.Seq2[Content, error] {
	const atOnce = 500 // keeps the script small, as the shell reads it byte by byte
	return func(yield func(Content, error) bool) {
		for some := range slices.Chunk(names, atOnce) {
			if !r.eachOf(ctx, some, body, limit, yield) {
				return
			}
		}
	}
}

func (r *Remote) eachOf(ctx context.Context, names []string, body string, limit int64, yield func(Content, error) bool) bool {
	var b strings.Builder
	// The status of a file comes after its content.
	fmt.Fprintf(&b, "base; ready\nfail() { exit \"$1\"; }\nitem() {\n(\nlocate \"$1\" follow\n%s\n)\nprintf '\\n%%s %%s\\n' \"$t\" $?\n}\nprintf '%%s\\n' \"$t\"\n", body)
	bad := map[int]error{}
	for i, name := range names {
		if bad[i] = checkName("open", name); bad[i] != nil {
			name = "."
		}
		fmt.Fprintf(&b, "item %s\n", quote(path.Clean(name)))
	}
	in, end := r.stream(ctx, &script{body: b.String(), loose: true})
	defer end()
	failed := func(err error) bool {
		if err == io.EOF || err == nil {
			err = fmt.Errorf("%w: the answer is not complete", ErrUnavailable)
		}
		yield(Content{}, err)
		return false
	}
	word, err := in.ReadString('\n')
	if err != nil {
		return failed(err)
	}
	mark := []byte(strings.TrimSuffix(word, "\n") + " ")
	for i, name := range names {
		data, status, err := readItem(in, mark, limit)
		if err != nil {
			return failed(err)
		}
		c := Content{Name: name, Err: bad[i]}
		switch {
		case c.Err != nil:
		case scriptErrors[status] != nil:
			c.Err = scriptErrors[status]
		case status != 0:
			c.Err = fmt.Errorf("status %d", status)
		case int64(len(data)) > limit:
			c.TooLarge = true
		default:
			c.Data = data
		}
		if !yield(c, nil) {
			return false
		}
	}
	return true
}

// readItem reads up to a line that starts with mark. Of the data before it, it
// returns little more than limit bytes.
func readItem(in *bufio.Reader, mark []byte, limit int64) ([]byte, int, error) {
	data, start := []byte{}, true
	for {
		line, err := in.ReadSlice('\n')
		if err != nil && err != bufio.ErrBufferFull {
			return nil, 0, err
		}
		if start && bytes.HasPrefix(line, mark) {
			status, err := strconv.Atoi(strings.TrimSpace(string(line[len(mark):])))
			return bytes.TrimSuffix(data, []byte("\n")), status, err
		}
		if int64(len(data)) <= limit+1 {
			data = append(data, line...)
		} else {
			data[len(data)-1] = line[len(line)-1]
		}
		start = err == nil
	}
}

// stream runs a script in the background. The caller reads its output, and has
// to call the function returned, which waits for the script to end.
func (r *Remote) stream(ctx context.Context, s *script) (*bufio.Reader, func()) {
	ctx, cancel := context.WithCancel(ctx)
	out, in := io.Pipe()
	errs := &tail{max: 4 << 10}
	s.stdout, s.stderr = in, errs
	ended := make(chan struct{})
	go func() {
		defer close(ended)
		exit, err := r.run(ctx, s)
		if err == nil && exit != 0 {
			err = fmt.Errorf("status %d: %s", exit, errs)
		}
		in.CloseWithError(err)
	}()
	return bufio.NewReaderSize(out, 64<<10), func() {
		cancel()
		out.Close()
		<-ended
	}
}

// Open implements [Workspace].
func (r *Remote) Open(ctx context.Context, name string) (fs.File, error) {
	if err := checkName("open", name); err != nil {
		return nil, err
	}
	in, end := r.stream(ctx, &script{loose: true, body: fmt.Sprintf("base; locate %s follow\n", quote(path.Clean(name))) +
		`exists || fail 3; [ ! -d "./$b" ] || fail 6; [ -f "./$b" ] || fail 8; [ -r "./$b" ] || fail 4; ready; describe '' "./$b" | head -n 1; exec cat <"./$b"`})
	line, err := in.ReadString('\n')
	if err == nil {
		var info *fileInfo
		if info, err = parseInfo(line); err == nil {
			info.name = path.Base(name)
			return &remoteFile{in, info, end}, nil
		}
	}
	end()
	if !fatal(ctx, err) {
		err = pathError("open", name, err)
	}
	return nil, err
}

type remoteFile struct {
	*bufio.Reader
	info *fileInfo
	end  func()
}

func (f *remoteFile) Stat() (fs.FileInfo, error) { return f.info, nil }

func (f *remoteFile) Close() error {
	f.end()
	return nil
}

// WriteFile implements [Workspace].
func (r *Remote) WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode) error {
	if err := checkName("write", name); err != nil {
		return err
	}
	// Input needs a shell of its own, see line, so a small text is a part of the
	// script instead.
	source, input := "cat", io.Reader(bytes.NewReader(data))
	if len(data) <= 64<<10 && !bytes.ContainsRune(data, 0) {
		source, input = "printf %s "+quote(string(data)), nil
	}
	// The size tells whether everything has arrived: a lost connection looks
	// like the end of the input.
	body := fmt.Sprintf(`base; locate %s follow
writable
if exists; then
	[ ! -d "./$b" ] || fail 6; [ -f "./$b" ] || fail 8; [ -w "./$b" ] || fail 4
else
	try mkdir -p "./$rest"
	cd -P "./$rest" || fail 4
	umask "$(printf %%o "$((0$(umask) | 0%o))")"
fi
temp=./.dachs-$t
trap 'rm -f "$temp"' EXIT
if [ -f "./$b" ]; then try cp -p "./$b" "$temp"; fi
r=$({ %s >"$temp"; } 2>&1) || fail 20 "$r"
[ "$(($(wc -c <"$temp")))" = %d ] || fail 20 "the data did not arrive"
%s
try mv -f "$temp" "./$b"
ready`, quote(path.Clean(name)), 0o777&^perm.Perm(), source, len(data), map[bool]string{true: `if ! [ -e "./$b" ]; then try chmod +x "$temp"; fi`, false: ":"}[perm&0o111 != 0])
	_, err := r.run(ctx, &script{body: body, stdin: input})
	if err != nil && !fatal(ctx, err) {
		err = pathError("write", name, err)
	}
	return err
}

// Mkdir implements [Workspace].
func (r *Remote) Mkdir(ctx context.Context, name string) error {
	_, err := r.file(ctx, "mkdir", name, "follow", `if ! [ -d "./$b" ] || [ -n "$rest" ]; then
	writable
	if exists; then fail 9; fi
	try mkdir -p "./$rest/$b"
fi
ready`)
	return err
}

// Remove implements [Workspace].
func (r *Remote) Remove(ctx context.Context, name string) error {
	_, err := r.file(ctx, "remove", name, "last", `movable
exists || fail 3
if [ -d "./$b" ] && ! [ -L "./$b" ]; then
	[ -z "$(ls -A "./$b" 2>/dev/null)" ] || fail 10
	try rmdir "./$b"
else
	try rm -f "./$b"
fi
ready`)
	return err
}

// Rename implements [Workspace].
func (r *Remote) Rename(ctx context.Context, from, to string) error {
	if err := checkName("rename", to); err != nil {
		return err
	}
	_, err := r.file(ctx, "rename", from, "last", fmt.Sprintf(`movable
exists || fail 3
from=$h
locate %s last
movable
if exists; then fail 9; fi
try mkdir -p "./$rest"
try mv "$from" "./$rest/$b"
ready`, quote(path.Clean(to))))
	return err
}
