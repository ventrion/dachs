package permit

import (
	"cmp"
	"context"
	"errors"
	"slices"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/store"
)

// Grants keeps rules that people have made by allowing calls for good. They
// answer questions, but do not allow what another rule denies.
type Grants struct {
	Store store.Store
	// Owner is whose grants they are. In an agent it can be empty; then it is the
	// user of the run, see [agent.UserID]. A program for a single person can use
	// any name.
	Owner string
}

var errOwner = errors.New("permit: whose grants are these? Set the Owner of the Grants, or use the option agent.UserID")

// Rules returns all grants, the oldest first.
func (g Grants) Rules(ctx context.Context) ([]Rule, error) {
	if g.Owner == "" {
		return nil, errOwner
	}
	rules, _, err := store.Load[[]Rule](ctx, g.Store, g.key())
	if errors.Is(err, store.ErrNotFound) {
		return nil, nil
	}
	return rules, err
}

// Add adds grants. Their Action becomes Allow.
func (g Grants) Add(ctx context.Context, rules ...Rule) error {
	rules = slices.Clone(rules)
	for i := range rules {
		rules[i].Action = Allow
	}
	if _, err := compile(rules); err != nil {
		return err
	}
	return g.update(ctx, func(old []Rule) []Rule {
		for _, r := range rules {
			if !slices.ContainsFunc(old, r.equal) {
				old = append(old, r)
			}
		}
		return old
	})
}

// Remove takes a grant back. It does nothing if there is none like it.
func (g Grants) Remove(ctx context.Context, r Rule) error {
	r.Action = Allow
	return g.update(ctx, func(old []Rule) []Rule { return slices.DeleteFunc(old, r.equal) })
}

func (g Grants) update(ctx context.Context, change func([]Rule) []Rule) error {
	if g.Owner == "" {
		return errOwner
	}
	_, err := store.Update(ctx, g.Store, g.key(), func(rules *[]Rule, _ bool) error {
		*rules = change(*rules)
		return nil
	})
	return err
}

func (g Grants) key() string { return store.Key("grants", g.Owner) }

func (r Rule) equal(other Rule) bool {
	return slices.Equal(jsonx.MustMarshal(r), jsonx.MustMarshal(other))
}

// owner returns whose grants count in the current run.
func (g *Grants) owner(ctx context.Context) string {
	return cmp.Or(g.Owner, agent.RunFrom(ctx).UserID())
}

// grants loads the grants for a call.
func (g *gate) grants(ctx context.Context) ([]*rule, error) {
	of := Grants{Store: g.Grants.Store, Owner: g.Grants.owner(ctx)}
	rules, err := durable.Step(ctx, "grants", of.Rules)
	if err != nil {
		return nil, err
	}
	return compile(rules)
}
