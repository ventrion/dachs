package agent

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

const (
	loadToolName = "load_capability"
	metaLoaded   = "dachs.loaded"
)

// bundle is a group of options the model can switch on.
type bundle struct {
	id, description string
	sub             *Setup
	loaded          func() bool
}

// Loaded returns the IDs of the capabilities that the model has loaded in h, in
// alphabetical order; see [OnDemand].
func Loaded(h llm.History) []string { return slices.Sorted(maps.Keys(discovered(h, metaLoaded))) }

// OnDemand holds options back until the model asks for them. The model sees
// only the ID and the description; when it loads the capability it is given the
// instructions among the options, and from then on their tools, settings and
// hooks are in effect. This keeps the prompt of an agent with many abilities
// short. Options other than those that add instructions, tools, native tools,
// settings and hooks take effect immediately, and Run hooks are not called.
func OnDemand(id, description string, opts ...Option) Option {
	return func(s *Setup) error {
		if slices.ContainsFunc(s.onDemand, func(b *bundle) bool { return b.id == id }) {
			return fmt.Errorf("agent.OnDemand: two capabilities have the ID %s", id)
		}
		// Apply the options to a copy that has none of what can be deferred.
		sub := *s
		sub.instructions, sub.settings, sub.sets, sub.native, sub.hooks, sub.after = nil, nil, nil, nil, nil, nil
		if err := sub.Apply(opts...); err != nil {
			return fmt.Errorf("capability %s: %w", id, err)
		}
		b := &bundle{id: id, description: description, sub: &sub}

		merged := sub
		merged.instructions, merged.settings, merged.sets, merged.native, merged.hooks = s.instructions, s.settings, s.sets, s.native, s.hooks
		merged.after = append(s.after, func(s *Setup) error {
			// Options that waited for the others belong to the bundle as well.
			for len(sub.after) > 0 {
				fn := sub.after[0]
				sub.after = sub.after[1:]
				if err := fn(&sub); err != nil {
					return fmt.Errorf("capability %s: %w", id, err)
				}
			}
			return nil
		})
		merged.onDemand = append(sub.onDemand, b)
		*s = merged
		return nil
	}
}

type loadArgs struct {
	ID string `json:"id" description:"The ID of the capability"`
}

// Load switches on a capability added with [OnDemand], without waiting for the
// model to do so. It takes effect with the next request.
func (r *Run) Load(id string) {
	r.Value(loadedKey{}, func() any { return map[string]bool{} })
	r.mu.Lock()
	defer r.mu.Unlock()
	r.values[loadedKey{}].(map[string]bool)[id] = true
}

type loadedKey struct{}

func (r *Run) isLoaded(id string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	m, _ := r.values[loadedKey{}].(map[string]bool)
	return m[id]
}

// finishOnDemand connects the bundles to the run once all options are known.
func (s *Setup) finishOnDemand() error {
	if len(s.onDemand) == 0 || s.run == nil {
		return nil
	}
	run, all := s.run, s.onDemand
	for id := range discovered(s.conversation.Messages, metaLoaded) {
		run.Load(id)
	}
	// When a workflow is repeated, tools are not called again, so what they have
	// loaded is found out from their results.
	s.hooks = append([]Hooks{{Compose: func(_ context.Context, r *llm.Request) error {
		for id := range discovered(llm.History{r}, metaLoaded) {
			run.Load(id)
		}
		return nil
	}}}, s.hooks...)
	var catalog strings.Builder
	catalog.WriteString("More capabilities are available. Call " + loadToolName + " with the ID of one before you do something it covers:\n")
	for _, b := range all {
		fmt.Fprintf(&catalog, "\n- %s: %s", b.id, b.description)
		b.loaded = func() bool { return run.isLoaded(b.id) }
	}
	s.instructions = append(s.instructions, instruction{text: func(context.Context) (string, error) { return catalog.String(), nil }})
	s.sets = append(s.sets, tool.New(loadToolName, "Loads a capability: its instructions and tools.", func(ctx context.Context, in loadArgs) (tool.Result, error) {
		i := slices.IndexFunc(all, func(b *bundle) bool { return b.id == in.ID })
		if i < 0 {
			return tool.Result{}, llm.Retryf("There is no capability %q.", in.ID)
		}
		text, err := all[i].guide(ctx)
		if err != nil {
			return tool.Result{}, err
		}
		RunFrom(ctx).Load(in.ID)
		return tool.Result{Value: cmp.Or(text, "Loaded."), Meta: map[string]any{metaLoaded: []string{in.ID}}}, nil
	}, tool.OfKind(tool.Thinks)))

	for _, b := range all {
		// The model reads the guide when it loads a capability. Remind it of the
		// guide if it has not, or the conversation was shortened since.
		s.instructions = append(s.instructions, instruction{dynamic: true, text: func(ctx context.Context) (string, error) {
			h := run.Messages()
			if !b.loaded() || discovered(h[h.InView(run.Model().Info().Provider):], metaLoaded)[b.id] {
				return "", nil
			}
			return b.guide(ctx)
		}})
		for _, set := range b.sub.sets {
			s.sets = append(s.sets, tool.Func(func(ctx context.Context) ([]tool.Tool, error) {
				if !b.loaded() {
					return nil, nil
				}
				return set.Tools(ctx)
			}))
		}
		for _, fn := range b.sub.settings {
			s.settings = append(s.settings, func(ctx context.Context) (llm.Settings, error) {
				if !b.loaded() {
					return llm.Settings{}, nil
				}
				return fn(ctx)
			})
		}
		for _, fn := range b.sub.native {
			s.native = append(s.native, func(ctx context.Context) ([]llm.NativeTool, error) {
				if !b.loaded() {
					return nil, nil
				}
				return fn(ctx)
			})
		}
		for _, h := range b.sub.hooks {
			s.hooks = append(s.hooks, h.onlyIf(b.loaded))
		}
	}
	return nil
}

// guide returns the instructions of a bundle, which the model reads as the
// result of loading it.
func (b *bundle) guide(ctx context.Context) (string, error) {
	var parts []string
	for _, i := range b.sub.instructions {
		text, err := i.text(ctx)
		if err != nil {
			return "", err
		}
		if text != "" {
			parts = append(parts, text)
		}
	}
	for _, set := range b.sub.sets {
		if i, ok := set.(tool.Instructor); ok {
			text, err := i.Instructions(ctx)
			if err != nil {
				return "", err
			}
			if text != "" {
				parts = append(parts, text)
			}
		}
	}
	return strings.Join(parts, "\n\n"), nil
}

// onlyIf returns hooks that do nothing while on returns false.
func (h Hooks) onlyIf(on func() bool) Hooks {
	g := h
	g.Run = nil // the run has started long before
	if f := h.Compose; f != nil {
		g.Compose = func(ctx context.Context, r *llm.Request) error {
			if !on() {
				return nil
			}
			return f(ctx, r)
		}
	}
	if f := h.History; f != nil {
		g.History = func(ctx context.Context, m llm.History) (llm.History, error) {
			if !on() {
				return m, nil
			}
			return f(ctx, m)
		}
	}
	if f := h.TooLong; f != nil {
		g.TooLong = func(ctx context.Context, m llm.History) (llm.History, error) {
			if !on() {
				return nil, nil
			}
			return f(ctx, m)
		}
	}
	if f := h.Inform; f != nil {
		g.Inform = func(ctx context.Context, known llm.History) ([]llm.RequestPart, error) {
			if !on() {
				return nil, nil
			}
			return f(ctx, known)
		}
	}
	if f := h.Tools; f != nil {
		g.Tools = func(ctx context.Context, t []tool.Tool) ([]tool.Tool, error) {
			if !on() {
				return t, nil
			}
			return f(ctx, t)
		}
	}
	if f := h.Request; f != nil {
		g.Request = func(ctx context.Context, p *llm.Prompt, next RequestFunc) (*llm.Response, error) {
			if !on() {
				return next(ctx, p)
			}
			return f(ctx, p, next)
		}
	}
	if f := h.Args; f != nil {
		g.Args = func(ctx context.Context, c *ToolCall) error {
			if !on() {
				return nil
			}
			return f(ctx, c)
		}
	}
	if f := h.Tool; f != nil {
		g.Tool = func(ctx context.Context, c *ToolCall, next ToolFunc) (any, error) {
			if !on() {
				return next(ctx, c)
			}
			return f(ctx, c, next)
		}
	}
	if f := h.Output; f != nil {
		g.Output = func(ctx context.Context, o *OutputCall, next OutputFunc) (any, error) {
			if !on() {
				return next(ctx, o)
			}
			return f(ctx, o, next)
		}
	}
	if f := h.Event; f != nil {
		g.Event = func(ctx context.Context, ev Event, next func(Event)) {
			if !on() {
				next(ev)
				return
			}
			f(ctx, ev, next)
		}
	}
	if f := h.Paused; f != nil {
		g.Paused = func(ctx context.Context, calls []PendingCall) (Decisions, error) {
			if !on() {
				return nil, nil
			}
			return f(ctx, calls)
		}
	}
	return g
}
