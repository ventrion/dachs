package store_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/store/storetest"
)

func TestMemory(t *testing.T) {
	storetest.Run(t, func(*testing.T) store.Store { return &store.Memory{} })
}

func TestDir(t *testing.T) {
	storetest.Run(t, func(t *testing.T) store.Store { return store.Dir(filepath.Join(t.TempDir(), "s")) })
	d := t.TempDir()
	s := store.Dir(filepath.Join(d, "s"))
	if _, err := s.Put(t.Context(), "../../escape", []byte("x"), store.New); err != nil {
		t.Fatal(err)
	}
	entries, _ := os.ReadDir(d)
	if len(entries) != 1 {
		t.Error("wrote outside of the directory", entries)
	}
}

func TestKey(t *testing.T) {
	names := []string{"a/b", "%", "%2F", "", "x"}
	if got := store.Names(store.Key(names...)); !slices.Equal(got, names) {
		t.Errorf("%q", got)
	}
}

// TestDirProcesses counts in several processes at once.
func TestDirProcesses(t *testing.T) {
	const n = 50
	count := func(dir string) {
		for range n {
			if _, err := store.Update(t.Context(), store.Dir(dir), "n", func(n *int, _ bool) error { *n++; return nil }); err != nil {
				t.Fatal(err)
			}
		}
	}
	if dir := os.Getenv("STORE_TEST_DIR"); dir != "" {
		count(dir)
		return
	}
	dir := t.TempDir()
	var wg sync.WaitGroup
	for range 4 {
		cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestDirProcesses$")
		cmd.Env = append(os.Environ(), "STORE_TEST_DIR="+dir)
		wg.Go(func() {
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Errorf("%v\n%s", err, out)
			}
		})
	}
	wg.Wait()
	if got, _, err := store.Load[int](t.Context(), store.Dir(dir), "n"); got != 4*n {
		t.Error(got, err)
	}
}
