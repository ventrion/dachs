package durable_test

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

func TestErrorsSurvive(t *testing.T) {
	for _, want := range []error{
		&llm.APIError{Provider: "p", Model: "m", Status: 429, Code: "c", Message: "slow down", Body: []byte("{}"), RetryAfter: 3 * time.Second, Kind: llm.ErrRateLimited},
		&llm.RetryError{Message: "again"},
		&llm.FailureError{Message: "no"}, &llm.FailureError{Message: "never", Denied: true},
		&tool.PauseError{Kind: tool.ForApproval, Meta: map[string]any{"why": "money"}},
		&agent.LimitError{What: "requests", Limit: 3, Used: 4},
		&durable.Error{Message: "x"},
	} {
		got := durable.DecodeError(durable.EncodeError(fmt.Errorf("wrapped: %w", want)))
		if e, ok := want.(*durable.Error); ok {
			want = &durable.Error{Message: "wrapped: " + e.Message}
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("got %#v, want %#v", got, want)
		}
	}
	if err := durable.DecodeError(durable.EncodeError(fmt.Errorf("slow: %w", context.DeadlineExceeded))); !errors.Is(err, context.DeadlineExceeded) {
		t.Error(err)
	}
	if err := durable.DecodeError(durable.EncodeError(&tool.PauseError{Meta: map[string]any{"f": func() {}}})); err.Error() == "" {
		t.Error(err)
	}
}
