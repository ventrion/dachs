// Package registry keeps the constructors that provider packages register.
package registry

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
)

// ErrUnknown is part of the errors for IDs that cannot work in any environment.
var ErrUnknown = errors.New("unknown model")

// Registry maps provider names to functions that open a model.
type Registry[T any] struct {
	Package string // named in messages

	mu   sync.RWMutex
	open map[string]func(name string) (T, error)
}

// Register adds a provider. It panics if the name is taken.
func (r *Registry[T]) Register(provider string, open func(name string) (T, error)) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.open == nil {
		r.open = map[string]func(string) (T, error){}
	}
	if _, dup := r.open[provider]; dup {
		panic(r.Package + ": provider " + provider + " registered twice")
	}
	r.open[provider] = open
}

// Providers returns the registered names in order.
func (r *Registry[T]) Providers() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return slices.Sorted(maps.Keys(r.open))
}

// Open opens the model with an ID of the form provider:model.
func (r *Registry[T]) Open(id string) (T, error) {
	var zero T
	provider, name, ok := strings.Cut(id, ":")
	if !ok || name == "" {
		return zero, unknown(fmt.Sprintf("%s: %q is not of the form provider:model", r.Package, id))
	}
	r.mu.RLock()
	open := r.open[provider]
	r.mu.RUnlock()
	if open == nil {
		return zero, unknown(fmt.Sprintf("%s: unknown provider %q in %q; is its package imported? Known: %s",
			r.Package, provider, id, strings.Join(r.Providers(), ", ")))
	}
	return open(name)
}

type unknown string

func (u unknown) Error() string { return string(u) }
func (unknown) Unwrap() error   { return ErrUnknown }

// First opens the first of several models that can be opened here. One that
// cannot be opened anywhere is a mistake, which is reported.
func First[T any](ids []string, open func(id string) (T, error)) (T, error) {
	var zero T
	var errs []error
	for _, id := range ids {
		m, err := open(id)
		if err == nil {
			return m, nil
		}
		if errors.Is(err, ErrUnknown) {
			return zero, err
		}
		errs = append(errs, fmt.Errorf("%s: %w", id, err))
	}
	if len(errs) == 0 {
		return zero, errors.New("no models to choose from")
	}
	return zero, errors.Join(errs...)
}
