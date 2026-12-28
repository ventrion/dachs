package imagegen_test

import (
	"errors"
	"slices"
	"testing"

	"github.com/ventrion/dachs/imagegen"
)

var broken = errors.New("no key")

func init() {
	imagegen.Register("test", func(name string) (imagegen.Model, error) { return nil, broken })
}

func TestOpen(t *testing.T) {
	if _, err := imagegen.Open("test:x"); !errors.Is(err, broken) {
		t.Error(err)
	}
	if !slices.Contains(imagegen.Providers(), "test") {
		t.Error(imagegen.Providers())
	}
}
