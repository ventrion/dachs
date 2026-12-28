// Package prompts keeps the prompts of agents outside of the program, so that
// they can be changed, tried out on some of the users, and taken back without a
// new release.
//
//	lib := &prompts.Library{Store: store}
//
//	a, err := agent.New[string](model,
//		prompts.Managed(prompts.Config{From: lib, Name: "support", Default: "You help customers of …"}))
//
// Whoever looks after the prompts saves versions and gives them labels:
//
//	v, err := lib.Save(ctx, "support", text, "Shorter answers")
//	err = lib.Point(ctx, "support", "candidate", v)
//	err = lib.Split(ctx, "support", prompts.Share{Label: "candidate", Percent: 10})
//	…
//	err = lib.Point(ctx, "support", prompts.Production, v)
//
// Somebody who can change a prompt can have the agent do whatever its tools
// allow. So protect the store like the program itself.
package prompts

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"maps"
	"slices"
	"strings"
	"text/template"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/store"
)

// Production is the label of the version that is used unless a [Query] or a
// split says otherwise.
const Production = "production"

// ErrNotFound means that there is no such prompt, version or label.
var ErrNotFound = errors.New("prompts: not found")

// Source has prompts. [Library] is one; implement it to use another system.
type Source interface {
	// Find returns a prompt, or [ErrNotFound].
	Find(ctx context.Context, q Query) (Prompt, error)
}

// Query says which prompt is wanted.
type Query struct {
	Name string
	// Label selects a version. If it is empty, the shares of [Library.Split]
	// decide, or else the label [Production].
	Label string
	// Key is what the choice between shares depends on, such as the ID of the
	// user: the same key always gets the same one. Without a key, all shares
	// are ignored.
	Key string
}

// Prompt is a version of a prompt.
type Prompt struct {
	Name string `json:"name"`
	// Version counts from 1. It is 0 for the default in the program.
	Version int    `json:"version"`
	Label   string `json:"label,omitzero"` // that led to it
	Text    string `json:"text"`
	Note    string `json:"note,omitzero"`

	Time time.Time `json:"time,omitzero"`
}

// Share is a part of the users.
type Share struct {
	Label   string  `json:"label"`
	Percent float64 `json:"percent"`
}

// Library keeps prompts in a store.
type Library struct {
	Store store.Store
}

// entry is what is stored of a prompt besides its versions.
type entry struct {
	Versions int            `json:"versions"`
	Labels   map[string]int `json:"labels,omitempty"`
	Shares   []Share        `json:"shares,omitempty"`
}

func entryKey(name string) string { return store.Key("prompts", name, "index") }

func versionKey(name string, version int) string {
	return store.Key("prompts", name, "versions", fmt.Sprintf("%08d", version))
}

// Save stores a new version of a prompt and returns its number. The first one
// gets the label [Production]; the others are not used until a label points to
// them.
func (l *Library) Save(ctx context.Context, name, text, note string) (int, error) {
	if name == "" || strings.TrimSpace(text) == "" {
		return 0, errors.New("prompts: a prompt needs a name and a text")
	}
	e, err := l.entry(ctx, name)
	if err != nil && !errors.Is(err, ErrNotFound) {
		return 0, err
	}
	// Versions never change, so the text can be stored first, under the first
	// number that nobody else has taken.
	n := e.Versions
	for err = store.ErrConflict; errors.Is(err, store.ErrConflict); {
		n++
		_, err = store.Save(ctx, l.Store, versionKey(name, n), Prompt{Name: name, Version: n, Text: text, Note: note, Time: time.Now()}, store.New)
	}
	if err != nil {
		return 0, err
	}
	_, err = store.Update(ctx, l.Store, entryKey(name), func(e *entry, _ bool) error {
		e.Versions = max(e.Versions, n)
		if e.Labels == nil {
			e.Labels = map[string]int{Production: n}
		}
		return nil
	})
	return n, err
}

// Point has a label mean a certain version. The label is created if necessary.
func (l *Library) Point(ctx context.Context, name, label string, version int) error {
	if label == "" {
		return errors.New("prompts: a label needs a name")
	}
	return l.update(ctx, name, func(e *entry) error {
		if version < 1 || version > e.Versions {
			return fmt.Errorf("%w: version %d of %s", ErrNotFound, version, name)
		}
		e.Labels[label] = version
		return nil
	})
}

// Split divides the users among labels. Those who are in none of the shares get
// [Production]. A call replaces the shares there were; without any, everybody
// gets the same again. If a share grows, those who were in it stay in it, as
// long as the shares in front of it do not change.
func (l *Library) Split(ctx context.Context, name string, shares ...Share) error {
	return l.update(ctx, name, func(e *entry) error {
		total := 0.0
		for _, s := range shares {
			if e.Labels[s.Label] == 0 {
				return fmt.Errorf("%w: label %q of %s", ErrNotFound, s.Label, name)
			}
			if !(s.Percent >= 0) {
				return fmt.Errorf("prompts: a share of %v%%", s.Percent)
			}
			total += s.Percent
		}
		if total > 100 {
			return fmt.Errorf("prompts: the shares add up to %v%%", total)
		}
		e.Shares = shares
		return nil
	})
}

func (l *Library) update(ctx context.Context, name string, change func(*entry) error) error {
	_, err := store.Update(ctx, l.Store, entryKey(name), func(e *entry, exists bool) error {
		if !exists {
			return fmt.Errorf("%w: %s", ErrNotFound, name)
		}
		return change(e)
	})
	return err
}

func (l *Library) entry(ctx context.Context, name string) (entry, error) {
	e, _, err := store.Load[entry](ctx, l.Store, entryKey(name))
	if errors.Is(err, store.ErrNotFound) {
		err = fmt.Errorf("%w: %s", ErrNotFound, name)
	}
	return e, err
}

// Find implements [Source].
func (l *Library) Find(ctx context.Context, q Query) (Prompt, error) {
	e, err := l.entry(ctx, q.Name)
	if err != nil {
		return Prompt{}, err
	}
	label := q.Label
	if label == "" {
		label = Production
		if q.Key != "" {
			at := position(q.Name, q.Key)
			for _, s := range e.Shares {
				if at < s.Percent {
					label = s.Label
					break
				}
				at -= s.Percent
			}
		}
	}
	n := e.Labels[label]
	if n == 0 {
		return Prompt{}, fmt.Errorf("%w: label %q of %s", ErrNotFound, label, q.Name)
	}
	p, err := l.Version(ctx, q.Name, n)
	p.Label = label
	return p, err
}

// position returns where a user is among all of them, from 0 up to 100. It
// differs from prompt to prompt, so that not always the same users get to try
// what is new.
func position(name, key string) float64 {
	h := fnv.New64a()
	fmt.Fprintf(h, "%d:%s%s", len(name), name, key)
	x := h.Sum64() // whose bits depend too little on the last bytes
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	return float64(x%10_000) / 100
}

// Version returns a version of a prompt.
func (l *Library) Version(ctx context.Context, name string, version int) (Prompt, error) {
	p, _, err := store.Load[Prompt](ctx, l.Store, versionKey(name, version))
	if errors.Is(err, store.ErrNotFound) {
		err = fmt.Errorf("%w: version %d of %s", ErrNotFound, version, name)
	}
	return p, err
}

// Overview has everything there is to know about a prompt.
type Overview struct {
	Name     string
	Versions []Prompt // the oldest first
	Labels   map[string]int
	Shares   []Share
}

// Overview returns the versions, labels and shares of a prompt.
func (l *Library) Overview(ctx context.Context, name string) (Overview, error) {
	e, err := l.entry(ctx, name)
	if err != nil {
		return Overview{}, err
	}
	o := Overview{Name: name, Labels: maps.Clone(e.Labels), Shares: e.Shares}
	for n := range e.Versions {
		p, err := l.Version(ctx, name, n+1)
		if err != nil {
			return Overview{}, err
		}
		o.Versions = append(o.Versions, p)
	}
	return o, nil
}

// Names returns the names of all prompts.
func (l *Library) Names(ctx context.Context) ([]string, error) {
	var names []string
	for it, err := range l.Store.List(ctx, store.Query{Prefix: "prompts/", KeysOnly: true}) {
		if err != nil {
			return nil, err
		}
		if parts := store.Names(it.Key); len(parts) == 3 && parts[2] == "index" {
			names = append(names, parts[1])
		}
	}
	slices.Sort(names)
	return names, nil
}

// Config configures [Managed].
type Config struct {
	From Source
	// Name is the name of the prompt.
	Name string
	// Default is used as long as there is no such prompt or label, or if
	// nothing can be found out about it.
	Default string
	// Label selects a version. See [Query].
	Label string
	// Key returns what the choice between shares depends on. The default is
	// the user of the run; see [agent.User].
	Key func(ctx context.Context) string
	// Data makes the prompt a template of package text/template, which is
	// executed with what it returns. Whoever can change the prompt can read
	// all of it and call its methods, so it should be a plain struct or map
	// with nothing secret in it.
	Data func(ctx context.Context) any
}

// Used is an event that says which version of a prompt a run uses. It is also
// in the metadata of the run, by "prompt:" and the name.
type Used struct {
	Prompt Prompt
	// Err is why it is not the one that was asked for.
	Err error
}

// EventKind implements [agent.Event].
func (*Used) EventKind() string { return "prompt" }

// Managed adds a prompt from a [Source] to the instructions. Each run looks it
// up once, so a change takes effect with the next run, also in conversations
// that have begun already. For these the prompt cache of the provider is then
// of no use once.
func Managed(c Config) agent.Option {
	return func(s *agent.Setup) error {
		if c.From == nil || c.Name == "" || c.Default == "" {
			return errors.New("prompts: a managed prompt needs From, Name and Default")
		}
		if _, err := c.parse(c.Default); err != nil {
			return fmt.Errorf("prompts: the default of %s: %w", c.Name, err)
		}
		var text string // set before the first request
		return s.Apply(
			agent.Use(agent.Hooks{Run: func(ctx context.Context, next func(context.Context) error) error {
				p, why, err := c.find(ctx)
				if err != nil {
					return err
				}
				if text, err = c.render(ctx, p.Text); err != nil && p.Version > 0 {
					p, why = Prompt{Name: c.Name, Text: c.Default}, fmt.Errorf("prompts: version %d of %s: %w", p.Version, c.Name, err)
					text, err = c.render(ctx, p.Text)
				}
				if err != nil {
					return fmt.Errorf("prompts: %s: %w", c.Name, err)
				}
				run := agent.RunFrom(ctx)
				run.SetMeta("prompt:"+c.Name, map[string]any{"version": p.Version, "label": p.Label})
				run.Emit(&Used{Prompt: p, Err: why})
				return next(ctx)
			}}),
			agent.InstructionsFunc(func(context.Context) (string, error) { return text, nil }),
		)
	}
}

// find returns the prompt to use and why it is not another one.
func (c Config) find(ctx context.Context) (p Prompt, why, err error) {
	key := ""
	if c.Key != nil {
		key = c.Key(ctx)
	} else {
		key = agent.RunFrom(ctx).UserID()
	}
	type found struct {
		Prompt  Prompt `json:"prompt"`
		Problem string `json:"problem,omitzero"`
	}
	// The default is recorded too: a workflow that is run again must not
	// change its prompt.
	f, err := durable.Step(ctx, "prompt "+c.Name, func(ctx context.Context) (found, error) {
		p, err := c.From.Find(ctx, Query{Name: c.Name, Label: c.Label, Key: key})
		if err != nil {
			if ctx.Err() != nil {
				return found{}, context.Cause(ctx)
			}
			return found{Prompt{Name: c.Name, Text: c.Default}, err.Error()}, nil
		}
		return found{Prompt: p}, nil
	})
	if f.Problem != "" {
		why = errors.New(f.Problem)
	}
	return f.Prompt, why, err
}

func (c Config) parse(text string) (*template.Template, error) {
	if c.Data == nil {
		return nil, nil
	}
	return template.New(c.Name).Option("missingkey=error").Parse(text)
}

func (c Config) render(ctx context.Context, text string) (string, error) {
	t, err := c.parse(text)
	if t == nil || err != nil {
		return text, err
	}
	var b bytes.Buffer
	if err := t.Execute(&b, c.Data(ctx)); err != nil {
		return "", err
	}
	return b.String(), nil
}
