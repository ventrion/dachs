package deps_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"reflect"
	"strings"
	"testing"

	"github.com/ventrion/dachs/deps"
)

func TestLookup(t *testing.T) {
	ctx := deps.With(context.Background(), 1, "one", strings.NewReader("r"))
	ctx = deps.With(ctx, 2)
	if v := deps.From[int](ctx); v != 2 {
		t.Error(v)
	}
	if v := deps.From[string](ctx); v != "one" {
		t.Error(v)
	}
	if _, ok := deps.Lookup[io.Reader](ctx); !ok {
		t.Error("a dependency is found by an interface it implements")
	}
	if _, ok := deps.Lookup[fmt.Stringer](context.Background()); ok {
		t.Error("found something in an empty context")
	}
	if err := deps.Check(ctx, reflect.TypeFor[int](), reflect.TypeFor[io.Reader]()); err != nil {
		t.Error(err)
	}
	var missing *deps.MissingError
	if err := deps.Check(ctx, reflect.TypeFor[bool]()); !errors.As(err, &missing) || missing.Type != reflect.TypeFor[bool]() {
		t.Error(err)
	}
	defer func() {
		if recover() == nil {
			t.Error("From did not panic")
		}
	}()
	deps.From[bool](ctx)
}
