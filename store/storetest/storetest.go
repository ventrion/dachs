// Package storetest checks implementations of [store.Store].
package storetest

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/ventrion/dachs/store"
)

// Run tests a store. Each call of open returns an empty one.
func Run(t *testing.T, open func(t *testing.T) store.Store) {
	t.Run("Values", func(t *testing.T) { values(t, open(t)) })
	t.Run("Keys", func(t *testing.T) { keys(t, open(t)) })
	t.Run("List", func(t *testing.T) { list(t, open(t)) })
	t.Run("Concurrent", func(t *testing.T) { concurrent(t, open(t)) })
	t.Run("Sub", func(t *testing.T) { list(t, store.Sub(open(t), "below/here")) })
}

func values(t *testing.T, s store.Store) {
	ctx := t.Context()
	if _, err := s.Get(ctx, "a"); !errors.Is(err, store.ErrNotFound) {
		t.Errorf("Get of a missing key: %v", err)
	}
	if err := s.Delete(ctx, "a", store.Any); err != nil {
		t.Errorf("Delete of a missing key: %v", err)
	}
	if err := s.Delete(ctx, "a", "some"); err != nil {
		t.Errorf("Delete of a missing key with a revision: %v", err)
	}
	if _, err := s.Put(ctx, "a", []byte("x"), "some"); !errors.Is(err, store.ErrConflict) {
		t.Errorf("Put with the revision of a missing key: %v", err)
	}
	binary := []byte{0, 1, 0xff, '\n', '\r', 0}
	r1, err := s.Put(ctx, "a", binary, store.New)
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Get(ctx, "a")
	if err != nil || !bytes.Equal(got.Value, binary) || got.Key != "a" || got.Revision != r1 || got.Updated.IsZero() {
		t.Errorf("got %+v, %v", got, err)
	}
	if _, err := s.Put(ctx, "a", nil, store.New); !errors.Is(err, store.ErrConflict) {
		t.Errorf("Put of an existing key as new: %v", err)
	}
	r2, err := s.Put(ctx, "a", binary, r1)
	if err != nil || r2 == r1 || r2 == store.New || r2 == store.Any {
		t.Errorf("Put with a revision: %q after %q, %v", r2, r1, err)
	}
	if _, err := s.Put(ctx, "a", nil, r1); !errors.Is(err, store.ErrConflict) {
		t.Errorf("Put with an old revision: %v", err)
	}
	if err := s.Delete(ctx, "a", r1); !errors.Is(err, store.ErrConflict) {
		t.Errorf("Delete with an old revision: %v", err)
	}
	r3, err := s.Put(ctx, "a", nil, store.Any)
	if err != nil {
		t.Error(err)
	}
	if got, err := s.Get(ctx, "a"); err != nil || len(got.Value) != 0 {
		t.Errorf("empty value: %+v, %v", got, err)
	}
	if err := s.Delete(ctx, "a", r3); err != nil {
		t.Error(err)
	}
	if _, err := s.Get(ctx, "a"); !errors.Is(err, store.ErrNotFound) {
		t.Errorf("Get after Delete: %v", err)
	}
	big := bytes.Repeat([]byte("0123456789abcdef"), 1<<16)
	if _, err := s.Put(ctx, "big", big, store.New); err != nil {
		t.Error(err)
	} else if got, err := s.Get(ctx, "big"); err != nil || !bytes.Equal(got.Value, big) {
		t.Errorf("1 MiB value: %d bytes, %v", len(got.Value), err)
	}
	if _, err := s.Put(ctx, "a", []byte("x"), store.Any); err != nil {
		t.Errorf("Put of a missing key with Any: %v", err)
	}
}

func keys(t *testing.T, s store.Store) {
	ctx := t.Context()
	all := []string{
		"a", "A", "a/b", "a/b/c", "ab", "a b", "ä", "a.b", "..", "../x", "a/../b", ".", "con", "a%2Fb", "a_b", "a%b", "aXb", `a\b`, "a'b", "a\"b", "a?b", "a*b", "日本",
		store.Key("x", "y/z", "%"), store.Key("x", "", "e"), "long/" + strings.Repeat("n", 300), "long/" + strings.Repeat("n", 300) + "m",
	}
	for _, k := range all {
		if _, err := s.Put(ctx, k, []byte(k), store.New); err != nil {
			t.Errorf("Put %q: %v", k, err)
		}
	}
	for _, k := range all {
		if got, err := s.Get(ctx, k); err != nil || string(got.Value) != k || got.Key != k {
			t.Errorf("Get %q: %q, %q, %v", k, got.Key, got.Value, err)
		}
	}
	want := slices.Clone(all)
	slices.Sort(want)
	if got := collect(t, s, store.Query{}); !slices.Equal(got, want) {
		t.Errorf("listed %q\nwant %q", got, want)
	}
	// Characters with a meaning in SQL patterns.
	if got := collect(t, s, store.Query{Prefix: "a_"}); !slices.Equal(got, []string{"a_b"}) {
		t.Errorf("listed %q", got)
	}
	if got := collect(t, s, store.Query{Prefix: "a%"}); !slices.Equal(got, []string{"a%2Fb", "a%b"}) {
		t.Errorf("listed %q", got)
	}
}

func collect(t *testing.T, s store.Store, q store.Query) []string {
	t.Helper()
	var got []string
	for item, err := range s.List(t.Context(), q) {
		if err != nil {
			t.Errorf("List %+v: %v", q, err)
			break
		}
		if !q.KeysOnly && len(item.Value) == 0 {
			t.Errorf("List %+v: %s has no value", q, item.Key)
		}
		got = append(got, item.Key)
	}
	return got
}

func list(t *testing.T, s store.Store) {
	ctx := t.Context()
	if got := collect(t, s, store.Query{Prefix: "p/"}); len(got) != 0 {
		t.Errorf("empty store: %q", got)
	}
	for i := range 25 {
		if _, err := s.Put(ctx, fmt.Sprintf("p/%02d", i), []byte("v"), store.New); err != nil {
			t.Fatal(err)
		}
	}
	for _, k := range []string{"o/1", "p", "q/1", "p0"} {
		if _, err := s.Put(ctx, k, []byte("v"), store.New); err != nil {
			t.Fatal(err)
		}
	}
	if got := collect(t, s, store.Query{Prefix: "p/"}); len(got) != 25 || got[0] != "p/00" || got[24] != "p/24" {
		t.Errorf("prefix: %q", got)
	}
	if got := collect(t, s, store.Query{Prefix: "p/1", KeysOnly: true}); len(got) != 10 {
		t.Errorf("part of a name: %q", got)
	}
	if got := collect(t, s, store.Query{Prefix: "p/", After: "p/09", Limit: 3}); !slices.Equal(got, []string{"p/10", "p/11", "p/12"}) {
		t.Errorf("page: %q", got)
	}
	for item, err := range s.List(ctx, store.Query{Prefix: "p/"}) { // writing while listing
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Delete(ctx, item.Key, item.Revision); err != nil {
			t.Fatal(err)
		}
	}
	if got := collect(t, s, store.Query{}); !slices.Equal(got, []string{"o/1", "p", "p0", "q/1"}) {
		t.Errorf("after deleting: %q", got)
	}
}

func concurrent(t *testing.T, s store.Store) {
	const workers, rounds = 8, 10
	var wg sync.WaitGroup
	var created sync.Map
	for w := range workers {
		wg.Go(func() {
			if _, err := s.Put(t.Context(), "once", []byte("x"), store.New); err == nil {
				created.Store(w, true)
			} else if !errors.Is(err, store.ErrConflict) {
				t.Error(err)
			}
			for range rounds {
				if _, err := store.Update(t.Context(), s, "counter", func(n *int, _ bool) error { *n++; return nil }); err != nil {
					t.Error(err)
					return
				}
			}
		})
	}
	wg.Wait()
	n := 0
	created.Range(func(any, any) bool { n++; return true })
	if n != 1 {
		t.Errorf("%d workers created the same key", n)
	}
	if n, _, err := store.Load[int](context.Background(), s, "counter"); err != nil || n != workers*rounds {
		t.Errorf("counter is %d instead of %d (%v)", n, workers*rounds, err)
	}
}
