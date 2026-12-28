package limits

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/pricing"
	"github.com/ventrion/dachs/store"
)

// Period is the time a [Budget] is for.
type Period string

const (
	Day          Period = "day"
	Month        Period = "month"
	Conversation Period = "conversation"
	Total        Period = "total" // for ever
)

// Budget is an amount that may be spent in a period.
type Budget struct {
	// Name tells budgets for the same period apart.
	Name string
	// Per is the period. The default is Day.
	Per Period
	// Cost is in US dollars and Tokens counts input and output. Zero means that
	// there is no limit; without either, spending is only counted. With a
	// negative number nothing may be spent at all.
	Cost   float64
	Tokens int
	// Of says whose budget it is, for example the ID of a customer. Everybody has
	// a budget of their own. It is called once at the start of a run.
	Of func(ctx context.Context) (string, error)
	// Limits replaces Cost and Tokens, for example depending on the customer's
	// contract. It is called once at the start of a run.
	Limits func(ctx context.Context) (cost float64, tokens int, err error)
}

// Budgets limits what all runs of one or more agents spend together. For a
// limit on a single run use [agent.Limits].
//
// A request is not sent when a budget is used up. The one before it can have
// exceeded the budget, and so can requests that were made at the same time.
// Requests of agents called by tools count as well.
type Budgets struct {
	// Store keeps what was spent. Processes that share a budget must share the
	// store. By default it is lost when the program ends.
	Store store.Store
	List  []Budget
	// Location decides when a day starts. The default is UTC.
	Location *time.Location
	// Prices are used for responses whose cost is not known yet. The default is
	// [pricing.Default].
	Prices *pricing.Table
	// NeedPrices ends a run when the price of a response is not known. Otherwise
	// it is counted as free, and in Status.Unpriced.
	NeedPrices bool
	// Spent is called after every response with the budgets it was charged to.
	Spent func(ctx context.Context, s []Status)

	memory store.Memory
}

// Status says how much of a budget has been used.
type Status struct {
	Name string
	Per  Period
	Of   string

	Cost      float64
	MaxCost   float64 // zero if there is no limit
	Tokens    int
	MaxTokens int
	Requests  int
	Unpriced  int // requests whose cost is not known
}

// Exhausted reports whether nothing is left.
func (s Status) Exhausted() bool {
	return s.MaxCost != 0 && s.Cost >= s.MaxCost || s.MaxTokens != 0 && s.Tokens >= s.MaxTokens
}

// Used returns the share that has been used, 1 being all of it.
func (s Status) Used() float64 {
	used := 0.0
	if s.MaxCost > 0 {
		used = s.Cost / s.MaxCost
	}
	if s.MaxTokens > 0 {
		used = max(used, float64(s.Tokens)/float64(s.MaxTokens))
	}
	return used
}

func (s Status) where() string {
	w := map[Period]string{Day: "today", Month: "this month", Conversation: "in this conversation", Total: "in total"}[s.Per]
	if s.Name != "" {
		w += " (" + s.Name + ")"
	}
	return w
}

// BudgetError is returned by runs that would exceed a budget.
type BudgetError struct{ Status Status }

func (e *BudgetError) Error() string {
	s := e.Status
	amount := fmt.Sprintf("%d of %d tokens", s.Tokens, s.MaxTokens)
	if s.MaxCost != 0 && s.Cost >= s.MaxCost {
		amount = fmt.Sprintf("$%.2f of $%.2f", s.Cost, s.MaxCost)
	}
	return fmt.Sprintf("the budget is used up: %s spent %s", amount, s.where())
}

// counter is what the store keeps.
type counter struct {
	Cost     int64     `json:"cost"` // in billionths of a dollar, which add up without rounding
	Tokens   int       `json:"tokens"`
	Requests int       `json:"requests"`
	Unpriced int       `json:"unpriced,omitzero"`
	Updated  time.Time `json:"updated"`
	// Seen has the latest responses, so that none is counted twice when a
	// workflow repeats a step that was interrupted.
	Seen []string `json:"seen,omitempty"`
}

// account is a budget as it applies to a run.
type account struct {
	name, of, conversation string
	per                    Period
	cost                   float64
	tokens                 int
}

func (a account) key(now time.Time) string {
	when := ""
	switch a.per {
	case Day:
		when = now.Format(time.DateOnly)
	case Month:
		when = now.Format("2006-01")
	case Conversation:
		when = a.conversation
	}
	return store.Key("budgets", string(a.per), a.name, a.of, when)
}

type accountsKey struct{ *Budgets }

// Agent is an option that enforces the budgets.
func (b *Budgets) Agent() agent.Option {
	return func(s *agent.Setup) error {
		if err := b.check(); err != nil {
			return err
		}
		if run := s.Run(); run != nil {
			// Agents that this one calls get the option too.
			once := run.Value(accountsKey{b}, func() any { return new(sync.Once) }).(*sync.Once)
			added := true
			once.Do(func() { added = false })
			if added {
				return nil
			}
		}
		n := 0
		return s.Apply(agent.Use(agent.Hooks{
			Run: func(ctx context.Context, next func(context.Context) error) error {
				if ctx.Value(accountsKey{b}) == nil {
					list, err := b.accounts(ctx, agent.RunFrom(ctx).ConversationID(), "", true)
					if err != nil {
						return err
					}
					ctx = agent.Override(context.WithValue(ctx, accountsKey{b}, list), b.Agent())
				}
				return next(ctx)
			},
			Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
				list, err := b.status(ctx)
				if err != nil {
					return nil, err
				}
				for _, s := range list {
					if s.Exhausted() {
						return nil, &BudgetError{s}
					}
				}
				r, err := next(ctx, p)
				if r == nil {
					return nil, err
				}
				n++ // also if it broke off, for that costs too
				if failed := b.spend(context.WithoutCancel(ctx), r, n); failed != nil {
					agent.RunFrom(ctx).Record(r) // it has been paid for
					return nil, errors.Join(err, failed)
				}
				return r, err
			},
		}))
	}
}

func (b *Budgets) check() error {
	names := map[string]bool{}
	for _, x := range b.List {
		if !slices.Contains([]Period{"", Day, Month, Conversation, Total}, x.Per) {
			return fmt.Errorf("limits: unknown period %q", x.Per)
		}
		id := string(cmp.Or(x.Per, Day)) + x.Name
		if names[id] {
			return fmt.Errorf("limits: two budgets per %s with the same name %q", cmp.Or(x.Per, Day), x.Name)
		}
		names[id] = true
	}
	return nil
}

// accounts returns the budgets that apply. of is used if there is no run.
func (b *Budgets) accounts(ctx context.Context, conversation, of string, run bool) ([]account, error) {
	var list []account
	for _, x := range b.List {
		a := account{name: x.Name, per: cmp.Or(x.Per, Day), conversation: conversation, cost: x.Cost, tokens: x.Tokens}
		if !run && (a.per == Conversation && conversation == "" || x.Of != nil && of == "") {
			continue
		}
		var err error
		if x.Of != nil {
			if a.of = of; run {
				if a.of, err = x.Of(ctx); err != nil {
					return nil, fmt.Errorf("limits: whose budget %s: %w", x.Name, err)
				}
			}
		}
		if x.Limits != nil {
			if a.cost, a.tokens, err = x.Limits(ctx); err != nil {
				return nil, fmt.Errorf("limits: budget %s: %w", x.Name, err)
			}
		}
		list = append(list, a)
	}
	return list, nil
}

func (b *Budgets) store() store.Store {
	if b.Store != nil {
		return b.Store
	}
	return &b.memory
}

func (b *Budgets) now(t time.Time) time.Time { return t.In(cmp.Or(b.Location, time.UTC)) }

func (a account) status(c counter) Status {
	return Status{Name: a.name, Per: a.per, Of: a.of, Cost: float64(c.Cost) / 1e9, MaxCost: a.cost, Tokens: c.Tokens, MaxTokens: a.tokens, Requests: c.Requests, Unpriced: c.Unpriced}
}

// status returns the budgets of the run that ctx belongs to.
func (b *Budgets) status(ctx context.Context) ([]Status, error) {
	accounts, ok := ctx.Value(accountsKey{b}).([]account)
	if !ok {
		return nil, errors.New("limits: the agent does not have these budgets; add the option Budgets.Agent")
	}
	return durable.Step(ctx, "reading budgets", func(ctx context.Context) ([]Status, error) {
		return b.read(ctx, accounts, agent.RunFrom(ctx).Runtime().Now())
	})
}

func (b *Budgets) read(ctx context.Context, accounts []account, now time.Time) ([]Status, error) {
	var list []Status
	for _, a := range accounts {
		c, _, err := store.Load[counter](ctx, b.store(), a.key(b.now(now)))
		if err != nil && !errors.Is(err, store.ErrNotFound) {
			return nil, fmt.Errorf("limits: reading budget: %w", err)
		}
		list = append(list, a.status(c))
	}
	return list, nil
}

// Status returns how much of the budgets was used, for programs that want to
// show it. of is whose budgets to look at; those with Budget.Of are left out if
// it is empty. The budgets of conversations are always left out. Budget.Limits
// gets ctx.
func (b *Budgets) Status(ctx context.Context, of string) ([]Status, error) {
	accounts, err := b.accounts(ctx, "", of, false)
	if err != nil {
		return nil, err
	}
	return b.read(ctx, accounts, time.Now())
}

func (b *Budgets) spend(ctx context.Context, r *llm.Response, n int) error {
	run := agent.RunFrom(ctx)
	cost, unpriced := r.Usage.Cost, error(nil)
	if cost == 0 {
		prices := b.Prices
		if prices == nil {
			prices = pricing.Default()
		}
		c, err := prices.Of(r)
		if err != nil {
			unpriced = err
		}
		cost = c.Total
	}
	id := fmt.Sprintf("%s/%d/%d", run.ID(), run.Step(), n)
	accounts := ctx.Value(accountsKey{b}).([]account)
	list, err := durable.Step(ctx, "charging budgets", func(ctx context.Context) ([]Status, error) {
		now := b.now(run.Runtime().Now())
		var list []Status
		// The response has been paid for, whatever happens to the run.
		ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		defer cancel()
		for _, a := range accounts {
			c, err := store.Update(ctx, b.store(), a.key(now), func(c *counter, _ bool) error {
				if slices.Contains(c.Seen, id) {
					return nil
				}
				c.Cost += int64(math.Round(cost * 1e9))
				c.Tokens += r.Usage.TotalTokens()
				c.Requests += max(r.Usage.Requests, 1)
				if unpriced != nil {
					c.Unpriced++
				}
				c.Updated = now
				if durable.In(ctx) {
					c.Seen = append(c.Seen, id)
					c.Seen = c.Seen[max(0, len(c.Seen)-100):]
				}
				return nil
			})
			if err != nil {
				return nil, fmt.Errorf("limits: charging budget: %w", err)
			}
			list = append(list, a.status(c))
		}
		return list, nil
	})
	if err != nil {
		return err
	}
	if b.Spent != nil {
		b.Spent(ctx, list)
	}
	if unpriced != nil && b.NeedPrices {
		return unpriced
	}
	return nil
}

// Clean removes what is remembered about days and months that are over and
// about conversations that have not gone on since the given time.
func (b *Budgets) Clean(ctx context.Context, before time.Time) error {
	var old []store.Item
	for item, err := range b.store().List(ctx, store.Query{Prefix: "budgets/"}) {
		if err != nil {
			return err
		}
		if n := store.Names(item.Key); len(n) == 5 && Period(n[1]) != Total && item.Updated.Before(before) {
			old = append(old, item)
		}
	}
	for _, item := range old {
		if err := b.store().Delete(ctx, item.Key, item.Revision); err != nil && !errors.Is(err, store.ErrConflict) && !errors.Is(err, store.ErrNotFound) {
			return err
		}
	}
	return nil
}
