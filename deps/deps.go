// Package deps passes dependencies to tools and instructions through a context.
//
// Most tools need no such thing: a closure or a method value already carries
// what it was built with. This package is for values that change with every
// run, such as the current user or a transaction.
//
//	ctx = deps.With(ctx, Session{User: u})
//	...
//	s := deps.From[Session](ctx)
//
// Values are looked up by type. An interface type finds any value that
// implements it, which is how tests swap in fakes.
package deps

import (
	"context"
	"fmt"
	"reflect"
)

type key struct{}

type node struct {
	value  any
	parent *node
}

// With returns a context that carries values, each found by its type. A value
// hides an earlier one of the same type.
func With(ctx context.Context, values ...any) context.Context {
	n, _ := ctx.Value(key{}).(*node)
	for _, v := range values {
		if v == nil {
			panic("deps: nil dependency")
		}
		n = &node{v, n}
	}
	return context.WithValue(ctx, key{}, n)
}

// Lookup returns the most recently added value of type T.
func Lookup[T any](ctx context.Context) (T, bool) {
	n, _ := ctx.Value(key{}).(*node)
	for ; n != nil; n = n.parent {
		if v, ok := n.value.(T); ok {
			return v, true
		}
	}
	var zero T
	return zero, false
}

// From returns the most recently added value of type T. It panics if there is
// none: a missing dependency is a mistake in the program, and an agent reports
// it before the first request when the need is declared with tool.Inject or
// agent.Needs.
func From[T any](ctx context.Context) T {
	v, ok := Lookup[T](ctx)
	if !ok {
		panic((&MissingError{reflect.TypeFor[T]()}).Error())
	}
	return v
}

// Check returns a [*MissingError] if ctx has no value for one of the types.
func Check(ctx context.Context, types ...reflect.Type) error {
	n, _ := ctx.Value(key{}).(*node)
next:
	for _, t := range types {
		for n := n; n != nil; n = n.parent {
			if vt := reflect.TypeOf(n.value); vt == t || t.Kind() == reflect.Interface && vt.Implements(t) {
				continue next
			}
		}
		return &MissingError{t}
	}
	return nil
}

// MissingError reports that a dependency was needed but not provided.
type MissingError struct{ Type reflect.Type }

func (e *MissingError) Error() string {
	return fmt.Sprintf("deps: no dependency of type %s; add it with agent.Deps or deps.With", e.Type)
}
