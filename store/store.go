// Package store defines the storage that the parts of this module share which
// have something to remember: chats, workflows, notes, files.
//
// A [Store] keeps values under keys and can replace a value only if nobody
// else has changed it. That is little enough to be implemented on top of
// nearly every database in an hour; package storetest checks the result.
// [Memory] and [Dir] are in this package, SQL databases and S3 in the packages
// below it.
package store

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"
	"time"
	"uuid"

	"github.com/ventrion/dachs/internal/jsonx"
)

var (
	// ErrNotFound means that there is no value with the key.
	ErrNotFound = errors.New("store: not found")
	// ErrConflict means that a value has changed since it was read, or that
	// there already is one.
	ErrConflict = errors.New("store: changed by someone else")
)

// Item is a value with its key.
type Item struct {
	// Key is a path of one or more names joined by slashes. See [Key].
	Key   string
	Value []byte
	// Revision changes whenever the value does.
	Revision string
	Updated  time.Time
}

// Special revisions for [Store.Put].
const (
	// New means that there must not be a value yet.
	New = ""
	// Any replaces whatever is there.
	Any = "*"
)

// Store keeps items. Implementations are safe for concurrent use.
type Store interface {
	// Get returns the item with a key, or [ErrNotFound].
	Get(ctx context.Context, key string) (Item, error)
	// Put stores a value and returns its new revision. The revision passed is
	// the one that is replaced, or [New] or [Any]. If there is another one, Put
	// returns [ErrConflict].
	Put(ctx context.Context, key string, value []byte, revision string) (string, error)
	// Delete removes an item, given its revision or [Any]. It is not an error
	// if there is none.
	Delete(ctx context.Context, key, revision string) error
	// List returns the items whose keys start with q.Prefix in the order of
	// their keys, compared byte by byte.
	List(ctx context.Context, q Query) iter.Seq2[Item, error]
}

// Query selects items.
type Query struct {
	Prefix string
	// After skips all keys up to this one, to continue a listing.
	After string
	// Limit is the maximum number of items. Zero means all.
	Limit int
	// KeysOnly leaves out the values if that is cheaper.
	KeysOnly bool
}

var escaper = strings.NewReplacer("%", "%25", "/", "%2F")

// Key joins names to a key. Slashes in names are escaped, so that names from
// outside cannot reach into other parts of the store.
func Key(names ...string) string {
	escaped := make([]string, len(names))
	for i, n := range names {
		escaped[i] = escaper.Replace(n)
	}
	return strings.Join(escaped, "/")
}

// Names is the reverse of [Key].
func Names(key string) []string {
	names := strings.Split(key, "/")
	for i, n := range names {
		names[i] = strings.ReplaceAll(strings.ReplaceAll(n, "%2F", "/"), "%25", "%")
	}
	return names
}

// NewRevision returns a revision for use by implementations.
func NewRevision() string { return uuid.NewV7().String() }

// Load reads a JSON value.
func Load[T any](ctx context.Context, s Store, key string) (value T, revision string, err error) {
	item, err := s.Get(ctx, key)
	if err != nil {
		return value, "", err
	}
	if err := jsonx.Unmarshal(item.Value, &value); err != nil {
		return value, "", fmt.Errorf("store: decoding %s: %w", key, err)
	}
	return value, item.Revision, nil
}

// Save writes a value as JSON.
func Save[T any](ctx context.Context, s Store, key string, value T, revision string) (string, error) {
	data, err := jsonx.Marshal(value)
	if err != nil {
		return "", fmt.Errorf("store: encoding %s: %w", key, err)
	}
	return s.Put(ctx, key, data, revision)
}

// Update changes a JSON value, trying again if others change it at the same
// time. If there is none, change gets the zero value and exists is false. An
// error returned by change is passed on, and nothing is written.
func Update[T any](ctx context.Context, s Store, key string, change func(value *T, exists bool) error) (T, error) {
	for try := 0; ; try++ {
		value, revision, err := Load[T](ctx, s, key)
		exists := err == nil
		if err != nil && !errors.Is(err, ErrNotFound) {
			return value, err
		}
		if err := change(&value, exists); err != nil {
			return value, err
		}
		_, err = Save(ctx, s, key, value, revision)
		if !errors.Is(err, ErrConflict) || try == 100 {
			return value, err
		}
		select { // let the others finish
		case <-time.After(time.Duration(try) * time.Millisecond):
		case <-ctx.Done():
			return value, context.Cause(ctx)
		}
	}
}

// Sub returns the part of a store whose keys start with prefix and a slash,
// without that prefix. It keeps applications or tenants apart that share one.
func Sub(s Store, prefix string) Store { return sub{s, strings.TrimSuffix(prefix, "/") + "/"} }

type sub struct {
	Store
	prefix string
}

func (s sub) Get(ctx context.Context, key string) (Item, error) {
	item, err := s.Store.Get(ctx, s.prefix+key)
	item.Key = key
	return item, err
}

func (s sub) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	return s.Store.Put(ctx, s.prefix+key, value, revision)
}

func (s sub) Delete(ctx context.Context, key, revision string) error {
	return s.Store.Delete(ctx, s.prefix+key, revision)
}

func (s sub) List(ctx context.Context, q Query) iter.Seq2[Item, error] {
	q.Prefix = s.prefix + q.Prefix
	if q.After != "" {
		q.After = s.prefix + q.After
	}
	return func(yield func(Item, error) bool) {
		for item, err := range s.Store.List(ctx, q) {
			item.Key = strings.TrimPrefix(item.Key, s.prefix)
			if !yield(item, err) {
				return
			}
		}
	}
}

// Memory is a store that lasts as long as the process. The zero value is ready
// for use.
type Memory struct {
	mu    sync.Mutex
	items map[string]Item
}

// Get implements [Store].
func (m *Memory) Get(_ context.Context, key string) (Item, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	item, ok := m.items[key]
	if !ok {
		return Item{}, ErrNotFound
	}
	item.Value = slices.Clone(item.Value)
	return item, nil
}

// Put implements [Store].
func (m *Memory) Put(_ context.Context, key string, value []byte, revision string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if revision != Any && m.items[key].Revision != revision {
		return "", ErrConflict
	}
	if m.items == nil {
		m.items = map[string]Item{}
	}
	item := Item{key, slices.Clone(value), NewRevision(), time.Now()}
	m.items[key] = item
	return item.Revision, nil
}

// Delete implements [Store].
func (m *Memory) Delete(_ context.Context, key, revision string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if item, ok := m.items[key]; ok && revision != Any && item.Revision != revision {
		return ErrConflict
	}
	delete(m.items, key)
	return nil
}

// List implements [Store].
func (m *Memory) List(_ context.Context, q Query) iter.Seq2[Item, error] {
	return func(yield func(Item, error) bool) {
		m.mu.Lock()
		var list []Item
		for key, item := range m.items {
			if strings.HasPrefix(key, q.Prefix) && key > q.After {
				item.Value = slices.Clone(item.Value)
				list = append(list, item)
			}
		}
		m.mu.Unlock()
		yieldSorted(list, q, yield)
	}
}

func yieldSorted(list []Item, q Query, yield func(Item, error) bool) {
	slices.SortFunc(list, func(a, b Item) int { return strings.Compare(a.Key, b.Key) })
	if q.Limit > 0 && len(list) > q.Limit {
		list = list[:q.Limit]
	}
	for _, item := range list {
		if !yield(item, nil) {
			return
		}
	}
}
