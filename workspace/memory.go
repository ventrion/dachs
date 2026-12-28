package workspace

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path"
	"strings"
	"sync"
	"time"
)

// Memory keeps its files in memory. It is meant for tests. The zero value is an
// empty workspace with the working directory /workspace.
type Memory struct {
	// Exec stands in for commands. Without it there are none.
	Exec func(ctx context.Context, c *Command) (exit int, err error)

	mu    sync.Mutex
	files map[string]*memoryFile // by clean name relative to the root
}

type memoryFile struct {
	fileInfo
	data []byte
}

const memoryDir = "/workspace"

// Info implements [Workspace].
func (m *Memory) Info(context.Context) (*Info, error) {
	info := &Info{Dir: memoryDir, OS: "linux", Arch: "amd64"}
	if m.Exec != nil {
		info.Shell = []string{"/bin/sh", "-c"}
	}
	return info, nil
}

// Run implements [Workspace].
func (m *Memory) Run(ctx context.Context, c *Command) (int, error) {
	if m.Exec == nil {
		return -1, fmt.Errorf("workspace: commands in memory: %w", errors.ErrUnsupported)
	}
	if err := c.check(); err != nil {
		return -1, err
	}
	return m.Exec(ctx, c)
}

// find returns the clean name of a file, and the file if it exists. The caller
// holds the lock.
func (m *Memory) find(op, name string) (string, *memoryFile, error) {
	if err := checkName(op, name); err != nil {
		return "", nil, err
	}
	abs := name
	if !path.IsAbs(name) {
		abs = memoryDir + "/" + name
	}
	rel, ok := within(memoryDir, path.Clean(abs))
	if !ok {
		return "", nil, pathError(op, name, ErrOutside)
	}
	if m.files == nil {
		m.files = map[string]*memoryFile{".": {fileInfo: fileInfo{".", 0, fs.ModeDir | 0o755, time.Now()}}}
	}
	for dir := path.Dir(rel); dir != "."; dir = path.Dir(dir) {
		if f := m.files[dir]; f != nil && !f.IsDir() {
			return "", nil, pathError(op, name, errNotDir)
		}
	}
	return rel, m.files[rel], nil
}

// makeDirs creates a directory and those above it.
func (m *Memory) makeDirs(dir string) {
	for ; m.files[dir] == nil; dir = path.Dir(dir) {
		m.files[dir] = &memoryFile{fileInfo: fileInfo{path.Base(dir), 0, fs.ModeDir | 0o755, time.Now()}}
	}
}

// Resolve implements [Workspace].
func (m *Memory) Resolve(_ context.Context, name string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rel, _, err := m.find("resolve", name)
	return rel, err
}

// Stat implements [Workspace].
func (m *Memory) Stat(_ context.Context, name string) (fs.FileInfo, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	_, f, err := m.find("stat", name)
	if err != nil {
		return nil, err
	}
	if f == nil {
		return nil, pathError("stat", name, fs.ErrNotExist)
	}
	info := f.fileInfo
	return &info, nil
}

// Open implements [Workspace].
func (m *Memory) Open(_ context.Context, name string) (fs.File, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	_, f, err := m.find("open", name)
	switch {
	case err != nil:
		return nil, err
	case f == nil:
		return nil, pathError("open", name, fs.ErrNotExist)
	case f.IsDir():
		return nil, pathError("open", name, errIsDir)
	}
	info := f.fileInfo
	return &openMemory{bytes.NewReader(f.data), &info}, nil
}

type openMemory struct {
	*bytes.Reader
	info *fileInfo
}

func (f *openMemory) Stat() (fs.FileInfo, error) { return f.info, nil }
func (f *openMemory) Close() error               { return nil }

// ReadDir implements [Workspace].
func (m *Memory) ReadDir(_ context.Context, name string) ([]fs.DirEntry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	rel, f, err := m.find("readdir", name)
	switch {
	case err != nil:
		return nil, err
	case f == nil:
		return nil, pathError("readdir", name, fs.ErrNotExist)
	case !f.IsDir():
		return nil, pathError("readdir", name, errNotDir)
	}
	entries := []fs.DirEntry{}
	for file, f := range m.files {
		if file != "." && path.Dir(file) == rel {
			info := f.fileInfo
			entries = append(entries, fs.FileInfoToDirEntry(&info))
		}
	}
	return sortEntries(entries), nil
}

// WriteFile implements [Workspace].
func (m *Memory) WriteFile(ctx context.Context, name string, data []byte, perm fs.FileMode) error {
	if ctx.Err() != nil {
		return context.Cause(ctx)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	rel, f, err := m.find("write", name)
	switch {
	case err != nil:
		return err
	case f != nil && f.IsDir():
		return pathError("write", name, errIsDir)
	case f != nil:
		perm = f.mode
	}
	m.makeDirs(path.Dir(rel))
	m.files[rel] = &memoryFile{fileInfo{path.Base(rel), int64(len(data)), perm.Perm(), time.Now()}, bytes.Clone(data)}
	return nil
}

// Mkdir implements [Workspace].
func (m *Memory) Mkdir(_ context.Context, name string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rel, f, err := m.find("mkdir", name)
	switch {
	case err != nil:
		return err
	case f != nil && !f.IsDir():
		return pathError("mkdir", name, fs.ErrExist)
	}
	m.makeDirs(rel)
	return nil
}

// Remove implements [Workspace].
func (m *Memory) Remove(_ context.Context, name string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rel, f, err := m.find("remove", name)
	switch {
	case err != nil:
		return err
	case rel == ".":
		return pathError("remove", name, errRoot)
	case f == nil:
		return pathError("remove", name, fs.ErrNotExist)
	}
	for file := range m.files {
		if strings.HasPrefix(file, rel+"/") {
			return pathError("remove", name, errNotEmpty)
		}
	}
	delete(m.files, rel)
	return nil
}

// Rename implements [Workspace].
func (m *Memory) Rename(_ context.Context, from, to string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	src, f, err := m.find("rename", from)
	if err != nil {
		return err
	}
	dst, there, err := m.find("rename", to)
	switch {
	case err != nil:
		return err
	case src == "." || dst == ".":
		return pathError("rename", from, errRoot)
	case f == nil:
		return pathError("rename", from, fs.ErrNotExist)
	case there != nil:
		return pathError("rename", to, fs.ErrExist)
	case strings.HasPrefix(dst, src+"/"):
		return pathError("rename", to, fmt.Errorf("below the directory itself: %w", fs.ErrInvalid))
	}
	m.makeDirs(path.Dir(dst))
	for file, f := range m.files {
		if rest, ok := strings.CutPrefix(file, src+"/"); ok {
			delete(m.files, file)
			m.files[dst+"/"+rest] = f
		}
	}
	delete(m.files, src)
	f.name = path.Base(dst)
	m.files[dst] = f
	return nil
}
