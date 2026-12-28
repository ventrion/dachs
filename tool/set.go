package tool

import (
	"context"
	"encoding/json/jsontext"
	"maps"
)

// Set provides tools. It is asked before every request, so what it returns may
// change during a run. A single [Tool] is a Set, and so is a [List].
type Set interface {
	Tools(ctx context.Context) ([]Tool, error)
}

// Instructor is implemented by sets that come with instructions on how to use
// their tools.
type Instructor interface {
	Instructions(ctx context.Context) (string, error)
}

// List is a fixed set of tools.
type List []Tool

// Tools implements [Set].
func (l List) Tools(context.Context) ([]Tool, error) { return l, nil }

// Func is a set computed for every request.
type Func func(ctx context.Context) ([]Tool, error)

// Tools implements [Set].
func (f Func) Tools(ctx context.Context) ([]Tool, error) { return f(ctx) }

// Join combines sets into one.
func Join(sets ...Set) Set { return joined(sets) }

type joined []Set

func (j joined) Tools(ctx context.Context) ([]Tool, error) {
	var all []Tool
	for _, s := range j {
		tools, err := s.Tools(ctx)
		if err != nil {
			return nil, err
		}
		all = append(all, tools...)
	}
	return all, nil
}

func (j joined) Instructions(ctx context.Context) (string, error) {
	var text string
	for _, s := range j {
		if i, ok := s.(Instructor); ok {
			t, err := i.Instructions(ctx)
			if err != nil {
				return "", err
			}
			if t != "" && text != "" {
				text += "\n\n"
			}
			text += t
		}
	}
	return text, nil
}

// Map returns a set in which fn has changed every tool or, by returning false,
// removed it. fn gets a copy. The other functions in this file are uses of Map.
func Map(s Set, fn func(ctx context.Context, t *Tool) (bool, error)) Set { return &mapped{s, fn} }

type mapped struct {
	set Set
	fn  func(context.Context, *Tool) (bool, error)
}

func (m *mapped) Tools(ctx context.Context) ([]Tool, error) {
	tools, err := m.set.Tools(ctx)
	if err != nil {
		return nil, err
	}
	out := make([]Tool, 0, len(tools))
	for _, t := range tools {
		keep, err := m.fn(ctx, &t)
		if err != nil {
			return nil, err
		}
		if keep {
			out = append(out, t)
		}
	}
	return out, nil
}

func (m *mapped) Instructions(ctx context.Context) (string, error) {
	if i, ok := m.set.(Instructor); ok {
		return i.Instructions(ctx)
	}
	return "", nil
}

// Filter keeps the tools for which keep returns true.
func Filter(s Set, keep func(ctx context.Context, t Tool) bool) Set {
	return Map(s, func(ctx context.Context, t *Tool) (bool, error) { return keep(ctx, *t), nil })
}

// Only keeps the tools with the given names.
func Only(s Set, names ...string) Set {
	allowed := map[string]bool{}
	for _, n := range names {
		allowed[n] = true
	}
	return Filter(s, func(_ context.Context, t Tool) bool { return allowed[t.Name] })
}

// Prefix puts prefix in front of every name, to tell the tools of several sets
// apart.
func Prefix(s Set, prefix string) Set {
	return Map(s, func(_ context.Context, t *Tool) (bool, error) {
		t.Name = prefix + t.Name
		return true, nil
	})
}

// Rename changes the names that are keys of names to their values.
func Rename(s Set, names map[string]string) Set {
	return Map(s, func(_ context.Context, t *Tool) (bool, error) {
		if n, ok := names[t.Name]; ok {
			t.Name = n
		}
		return true, nil
	})
}

// Approve makes calls wait for a person's consent. With a nil condition every
// call does.
func Approve(s Set, condition func(ctx context.Context, t Tool, args jsontext.Value) bool) Set {
	return Map(s, func(_ context.Context, t *Tool) (bool, error) {
		if condition == nil {
			t.Approval = true
			return true, nil
		}
		def, next := *t, t.Handler
		t.Handler = func(ctx context.Context, args jsontext.Value) (any, error) {
			if !CallFrom(ctx).Approved && condition(ctx, def, args) {
				return nil, AskApproval(nil)
			}
			return next(ctx, args)
		}
		return true, nil
	})
}

// Defer leaves the tools out of the prompt until the model searches for them.
func Defer(s Set) Set { return Apply(s, Deferred()) }

// Apply applies options to every tool.
func Apply(s Set, opts ...Option) Set {
	return Map(s, func(_ context.Context, t *Tool) (bool, error) {
		t.Meta = maps.Clone(t.Meta)
		*t = t.With(opts...)
		return true, nil
	})
}

// Wrap puts middleware around the handler of every tool.
func Wrap(s Set, middleware func(t Tool, next Handler) Handler) Set {
	return Map(s, func(_ context.Context, t *Tool) (bool, error) {
		if t.Handler != nil {
			t.Handler = middleware(*t, t.Handler)
		}
		return true, nil
	})
}
