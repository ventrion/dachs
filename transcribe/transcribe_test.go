package transcribe_test

import (
	"errors"
	"slices"
	"testing"

	"github.com/ventrion/dachs/transcribe"
)

var broken = errors.New("no key")

func init() {
	transcribe.Register("test", func(name string) (transcribe.Model, error) { return nil, broken })
}

func TestOpen(t *testing.T) {
	if _, err := transcribe.Open("test:x"); !errors.Is(err, broken) {
		t.Error(err)
	}
	if !slices.Contains(transcribe.Providers(), "test") {
		t.Error(transcribe.Providers())
	}
}
