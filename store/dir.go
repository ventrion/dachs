package store

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Dir keeps items as files below a directory, which is created if needed.
// Several processes on one computer can share it. It suits tools and small
// services; listing reads all files whose names match.
type Dir string

// Every file starts with a line of JSON that has the key and revision. File
// names are only derived from keys, since not every key can be a file name.
type header struct {
	Key      string `json:"key"`
	Revision string `json:"rev"`
}

const suffix = ".item"

func (d Dir) path(key string) string {
	names := strings.Split(key, "/")
	for i, n := range names {
		names[i] = fileName(n)
	}
	return filepath.Join(string(d), filepath.Join(names...)) + suffix
}

// fileName returns a name that works on all systems, also on those that
// ignore case or have reserved names.
func fileName(s string) string {
	var b strings.Builder
	for _, c := range []byte(s) {
		switch {
		case 'a' <= c && c <= 'z', '0' <= c && c <= '9', c == '-', c == '_':
			b.WriteByte(c)
		default:
			fmt.Fprintf(&b, "=%02x", c)
		}
	}
	name := b.String()
	if len(name) > 150 {
		sum := sha256.Sum256([]byte(s))
		return name[:100] + "=" + hex.EncodeToString(sum[:16])
	}
	if name == "" || reserved[strings.TrimRight(name, "0123456789")] {
		return "=" + name
	}
	return name
}

var reserved = map[string]bool{"con": true, "prn": true, "aux": true, "nul": true, "com": true, "lpt": true}

func readItem(path string, valueToo bool) (Item, error) {
	f, err := os.Open(path)
	if err != nil {
		return Item{}, err
	}
	defer f.Close()
	r := bufio.NewReader(f)
	line, err := r.ReadBytes('\n')
	if err != nil {
		return Item{}, fmt.Errorf("store: %s is damaged: %w", path, err)
	}
	var h header
	if err := jsonx.Unmarshal(line, &h); err != nil {
		return Item{}, fmt.Errorf("store: %s is damaged: %w", path, err)
	}
	info, err := f.Stat()
	if err != nil {
		return Item{}, err
	}
	item := Item{Key: h.Key, Revision: h.Revision, Updated: info.ModTime()}
	if valueToo {
		item.Value, err = io.ReadAll(r)
	}
	return item, err
}

// Get implements [Store].
func (d Dir) Get(_ context.Context, key string) (Item, error) {
	item, err := readItem(d.path(key), true)
	if errors.Is(err, fs.ErrNotExist) {
		return Item{}, ErrNotFound
	}
	return item, err
}

var dirLocks sync.Map // of *sync.Mutex by directory

// lock keeps other goroutines and processes from writing.
func (d Dir) lock() (unlock func(), err error) {
	abs, err := filepath.Abs(string(d))
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(abs, 0o700); err != nil {
		return nil, err
	}
	m, _ := dirLocks.LoadOrStore(abs, &sync.Mutex{})
	mu := m.(*sync.Mutex)
	mu.Lock()
	release, err := lockFile(filepath.Join(abs, ".lock"))
	if err != nil {
		mu.Unlock()
		return nil, fmt.Errorf("store: locking %s: %w", abs, err)
	}
	return func() { release(); mu.Unlock() }, nil
}

// check returns ErrConflict if the file does not have the revision.
func check(path, revision string) error {
	if revision == Any {
		return nil
	}
	item, err := readItem(path, false)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	if item.Revision != revision {
		return ErrConflict
	}
	return nil
}

// Put implements [Store].
func (d Dir) Put(_ context.Context, key string, value []byte, revision string) (string, error) {
	path := d.path(key)
	h := header{key, NewRevision()}
	var b bytes.Buffer
	line, err := jsonx.Marshal(h)
	if err != nil {
		return "", err
	}
	b.Write(line)
	b.WriteByte('\n')
	b.Write(value)

	unlock, err := d.lock()
	if err != nil {
		return "", err
	}
	defer unlock()
	if err := check(path, revision); err != nil {
		return "", err
	}
	return h.Revision, WriteFile(path, b.Bytes(), 0o600)
}

// WriteFile writes a file such that readers, and a crash, see either the old
// or the new content. It creates the directory if needed.
func WriteFile(path string, data []byte, mode os.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name()) // fails after the rename
	_, err = f.Write(data)
	err = errors.Join(err, f.Chmod(mode), f.Sync(), f.Close())
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

// Delete implements [Store].
func (d Dir) Delete(_ context.Context, key, revision string) error {
	path := d.path(key)
	unlock, err := d.lock()
	if err != nil {
		return err
	}
	defer unlock()
	if err := check(path, revision); err != nil {
		if _, serr := os.Stat(path); errors.Is(serr, fs.ErrNotExist) {
			return nil
		}
		return err
	}
	if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	for dir := filepath.Dir(path); len(dir) > len(string(d)); dir = filepath.Dir(dir) {
		if os.Remove(dir) != nil { // not empty
			break
		}
	}
	return nil
}

// List implements [Store].
func (d Dir) List(ctx context.Context, q Query) iter.Seq2[Item, error] {
	return func(yield func(Item, error) bool) {
		root := string(d)
		if i := strings.LastIndexByte(q.Prefix, '/'); i >= 0 {
			root = strings.TrimSuffix(d.path(q.Prefix[:i]), suffix)
		}
		var list []Item
		err := filepath.WalkDir(root, func(path string, e fs.DirEntry, err error) error {
			if errors.Is(err, fs.ErrNotExist) {
				return nil
			}
			if err != nil || e.IsDir() || !strings.HasSuffix(path, suffix) {
				return errors.Join(err, ctx.Err())
			}
			item, err := readItem(path, false)
			if errors.Is(err, fs.ErrNotExist) { // deleted in the meantime
				return nil
			}
			if err == nil && strings.HasPrefix(item.Key, q.Prefix) && item.Key > q.After {
				list = append(list, item)
			}
			return err
		})
		if err != nil {
			yield(Item{}, err)
			return
		}
		yieldSorted(list, q, func(item Item, _ error) bool {
			if q.KeysOnly {
				return yield(item, nil)
			}
			item, err := d.Get(ctx, item.Key)
			if errors.Is(err, ErrNotFound) {
				return true
			}
			return yield(item, err)
		})
	}
}

// age is how old a lock file has to be to be considered abandoned, on systems
// without real file locks.
const age = 30 * time.Second
