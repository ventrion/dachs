package registry

import (
	"errors"
	"slices"
	"strings"
	"testing"
)

func TestRegistry(t *testing.T) {
	r := Registry[string]{Package: "llm"}
	r.Register("b", func(name string) (string, error) { return "b says " + name, nil })
	r.Register("a", func(string) (string, error) { return "", errors.New("no key") })
	if got := r.Providers(); !slices.Equal(got, []string{"a", "b"}) {
		t.Error(got)
	}
	if got, err := r.Open("b:hi:there"); err != nil || got != "b says hi:there" {
		t.Error(got, err)
	}
	for id, want := range map[string]string{"a:x": "no key", "c:x": `unknown provider "c" in "c:x"; is its package imported? Known: a, b`, "b": "provider:model", "b:": "provider:model"} {
		if _, err := r.Open(id); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", id, err)
		}
	}
	defer func() {
		if recover() == nil {
			t.Error("no panic for a name that is taken")
		}
	}()
	r.Register("a", nil)
}
