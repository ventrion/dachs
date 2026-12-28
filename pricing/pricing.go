// Package pricing knows what models cost.
//
// The option [Track] puts prices on the responses an agent gets, which makes
// agent.Limits.Cost work and fills in llm.Usage.Cost:
//
//	a, err := agent.New[string](model, pricing.Track(nil), agent.Limit(agent.Limits{Cost: 0.50}))
//
// The prices come from the genai-prices project (MIT license, see
// https://github.com/pydantic/genai-prices) and are part of the program, as of
// [Date]. [Fetch] gets the latest ones. They are list prices and an estimate:
// what counts is the provider's invoice.
package pricing

import (
	"bytes"
	"compress/gzip"
	"context"
	_ "embed"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// Date is when the built-in prices were taken from their source.
const Date = "2026-11-22"

// URL is where [Fetch] gets prices from.
const URL = "https://raw.githubusercontent.com/pydantic/genai-prices/refs/heads/main/prices/new_data/v2/data.json"

// ErrUnknown means that there is no price for a model.
var ErrUnknown = errors.New("pricing: no price known")

//go:embed prices.json.gz
var builtin []byte

// Default returns the built-in prices.
var Default = sync.OnceValue(func() *Table {
	r, err := gzip.NewReader(bytes.NewReader(builtin))
	if err != nil {
		panic(err)
	}
	data, err := io.ReadAll(r)
	if err != nil {
		panic(err)
	}
	t, err := Parse(data)
	if err != nil {
		panic(err)
	}
	return t
})

// Table is a list of prices. It is safe for concurrent use.
type Table struct {
	own       []own
	providers []*provider
}

type own struct {
	provider, model string
	prices          Prices
}

type provider struct {
	ID        string   `json:"id"`
	Match     *match   `json:"provider_match"`
	Models    match    `json:"model_match"`
	Fallbacks []string `json:"fallback_model_providers"`
	List      []*Model `json:"models"`
}

// Model describes an entry of a price list.
type Model struct {
	ID            string `json:"id"`
	ContextWindow int    `json:"context_window"`
	Deprecated    bool   `json:"deprecated"`

	Match    match         `json:"match"`
	Prices   conditions    `json:"prices"`
	Variants []conditional `json:"price_variants"`
}

// match is a condition for a name.
type match struct {
	Equals   *string `json:"equals"`
	Prefix   *string `json:"starts_with"`
	Suffix   *string `json:"ends_with"`
	Contains *string `json:"contains"`
	Regex    *string `json:"regex"`
	Or       []match `json:"or"`
	And      []match `json:"and"`

	compiled, not *regexp.Regexp
}

func (m *match) prepare() (err error) {
	if m.Regex != nil {
		pattern := *m.Regex
		if rest, ok := strings.CutPrefix(pattern, "^(?!"); ok {
			// Go has no negative lookahead, so "^(?!a)b" becomes "^b" and not "^a".
			end := closing(rest)
			if m.not, err = regexp.Compile("^(?:" + rest[:end] + ")"); err != nil {
				return err
			}
			pattern = "^(?:" + strings.TrimPrefix(rest[end:], ")") + ")"
		}
		if m.compiled, err = regexp.Compile(pattern); err != nil {
			return err
		}
	}
	for _, list := range [][]match{m.Or, m.And} {
		for i := range list {
			if err := list[i].prepare(); err != nil {
				return err
			}
		}
	}
	return nil
}

// closing returns the index of the parenthesis that closes a group.
func closing(pattern string) int {
	depth := 0
	for i := 0; i < len(pattern); i++ {
		switch pattern[i] {
		case '\\':
			i++
		case '(':
			depth++
		case ')':
			if depth == 0 {
				return i
			}
			depth--
		}
	}
	return len(pattern)
}

func (m *match) matches(s string) bool {
	switch {
	case m == nil:
		return false
	case m.Equals != nil:
		return strings.EqualFold(s, *m.Equals)
	case m.Prefix != nil:
		return strings.HasPrefix(s, *m.Prefix)
	case m.Suffix != nil:
		return strings.HasSuffix(s, *m.Suffix)
	case m.Contains != nil:
		return strings.Contains(s, *m.Contains)
	case m.compiled != nil:
		return m.compiled.MatchString(s) && (m.not == nil || !m.not.MatchString(s))
	case m.And != nil:
		return !slices.ContainsFunc(m.And, func(x match) bool { return !x.matches(s) })
	}
	return slices.ContainsFunc(m.Or, func(x match) bool { return x.matches(s) })
}

// conditions are prices, the last of which that applies counts.
type conditions []conditional

type conditional struct {
	When       map[string]string `json:"when"` // for variants
	Constraint *struct {
		StartDate string `json:"start_date"`
		StartTime string `json:"start_time"`
		EndTime   string `json:"end_time"`
	} `json:"constraint"`
	Prices map[string]price `json:"prices"`
}

// UnmarshalJSON accepts plain prices as well as a list of conditional ones.
func (c *conditions) UnmarshalJSON(data []byte) error {
	if len(data) > 0 && data[0] == '[' {
		return jsonx.Unmarshal(data, (*[]conditional)(c))
	}
	*c = conditions{{}}
	return jsonx.Unmarshal(data, &(*c)[0].Prices)
}

func (c conditional) active(at time.Time) bool {
	if c.Constraint == nil {
		return true
	}
	at = at.UTC()
	if c.Constraint.StartDate != "" {
		return at.Format(time.DateOnly) >= c.Constraint.StartDate
	}
	now, start, end := at.Format(time.TimeOnly), utc(c.Constraint.StartTime), utc(c.Constraint.EndTime)
	if end < start {
		return now >= start || now < end
	}
	return start <= now && now < end
}

// utc converts a time of day, which may have an offset, to hh:mm:ss in UTC.
func utc(s string) string {
	for _, layout := range []string{"15:04:05Z07:00", "15:04Z07:00", "15:04:05", "15:04"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.UTC().Format(time.TimeOnly)
		}
	}
	return s
}

// price is an amount that can depend on the length of the prompt.
type price struct {
	Base  float64 `json:"base"`
	Tiers []struct {
		Start int     `json:"start"`
		Price float64 `json:"price"`
	} `json:"tiers"`
}

// UnmarshalJSON accepts a number, also as a string, or tiers.
func (p *price) UnmarshalJSON(data []byte) error {
	switch jsontext.Value(data).Kind() {
	case '{':
		type plain price
		return jsonx.Unmarshal(data, (*plain)(p))
	case '"':
		data = bytes.Trim(data, `"`)
	}
	_, err := fmt.Sscan(string(data), &p.Base)
	return err
}

func (p price) at(inputTokens int) float64 {
	amount := p.Base
	for _, t := range p.Tiers {
		if inputTokens > t.Start {
			amount = t.Price
		}
	}
	return amount
}

// Parse reads a price list in the format of genai-prices.
func Parse(data []byte) (*Table, error) {
	t := &Table{}
	var err error
	if jsontext.Value(bytes.TrimSpace(data)).Kind() == '{' {
		var wrapped struct {
			Providers []*provider `json:"providers"`
		}
		err = jsonx.Unmarshal(data, &wrapped)
		t.providers = wrapped.Providers
	} else {
		err = jsonx.Unmarshal(data, &t.providers)
	}
	if err != nil {
		return nil, fmt.Errorf("pricing: reading prices: %w", err)
	}
	if len(t.providers) == 0 {
		return nil, errors.New("pricing: the price list is empty")
	}
	for _, p := range t.providers {
		err := p.Models.prepare()
		if p.Match != nil {
			err = errors.Join(err, p.Match.prepare())
		}
		for _, m := range p.List {
			err = errors.Join(err, m.Match.prepare())
		}
		if err != nil {
			return nil, fmt.Errorf("pricing: provider %s: %w", p.ID, err)
		}
	}
	return t, nil
}

// Fetch gets the latest prices from [URL]. The client may be nil.
func Fetch(ctx context.Context, client *http.Client) (*Table, error) {
	if client == nil {
		client = http.DefaultClient
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, URL, nil)
	if err != nil {
		return nil, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("pricing: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("pricing: fetching prices: %s", resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, fmt.Errorf("pricing: fetching prices: %w", err)
	}
	return Parse(data)
}

// Prices are your own prices in US dollars per million tokens. Without prices
// for cached tokens, those cost as much as others.
type Prices struct {
	Input, Output         float64
	CacheRead, CacheWrite *float64
}

// With returns a table in which a model has another price, for contracts with
// discounts and for models that you host. The name of the model may end with
// an asterisk to include all that begin with it.
func (t *Table) With(provider, model string, p Prices) *Table {
	c := *t
	c.own = append([]own{{provider, model, p}}, t.own...)
	return &c
}

// aliases are names of providers in this module that the price list does not
// know by themselves.
var aliases = map[string]string{
	"bedrock": "aws", "vertex": "google", "gemini": "google", "xai": "x-ai", "voyage": "voyageai", "moonshot": "moonshotai", "foundry": "azure", "huggingface": "huggingface_together",
}

func (t *Table) provider(id string) *provider {
	id = strings.ToLower(id)
	if a, ok := aliases[id]; ok {
		id = a
	}
	for _, p := range t.providers {
		if p.ID == id {
			return p
		}
	}
	for _, p := range t.providers {
		if p.Match.matches(id) {
			return p
		}
	}
	return nil
}

var compactDate = regexp.MustCompile(`-(20\d\d)(\d\d)(\d\d)\b`)

func (t *Table) find(p *provider, model string) *Model {
	for _, name := range []string{model, compactDate.ReplaceAllString(model, "-$1-$2-$3")} {
		for _, m := range p.List {
			if m.Match.matches(name) {
				return m
			}
		}
		for _, id := range p.Fallbacks {
			for _, q := range t.providers {
				if q.ID != id {
					continue
				}
				for _, m := range q.List {
					if m.Match.matches(name) {
						return m
					}
				}
			}
		}
	}
	return nil
}

// Find returns the entry for a model. If the provider is empty or unknown it
// is guessed from the model.
func (t *Table) Find(provider, model string) (*Model, error) {
	model = strings.ToLower(model)
	p := t.provider(provider)
	if p == nil {
		for _, q := range t.providers {
			if q.Models.matches(model) {
				p = q
				break
			}
		}
	}
	if p != nil {
		if m := t.find(p, model); m != nil {
			return m, nil
		}
	}
	return nil, fmt.Errorf("%w for %s %s", ErrUnknown, provider, model)
}

// Models returns the models of a provider that have a price, without those
// that are out of date.
func (t *Table) Models(provider string) []*Model {
	p := t.provider(provider)
	if p == nil {
		return nil
	}
	return slices.DeleteFunc(slices.Clone(p.List), func(m *Model) bool { return m.Deprecated })
}

// Cost is an amount in US dollars. Total includes what is neither input nor
// output, such as web searches.
type Cost struct{ Input, Output, Total float64 }

// Of returns what a response has cost.
func (t *Table) Of(r *llm.Response) (Cost, error) {
	context := map[string]string{}
	for k, v := range r.Details {
		if s, ok := v.(string); ok {
			context[k] = s
		}
	}
	return t.Cost(r.Provider, r.Model, r.Usage, r.Time, context)
}

// Cost returns the price of usage at a time, or now if that is zero. The
// conditions select other than the standard prices, for example
// {"service_tier": "flex"} or {"processing": "batch"}.
func (t *Table) Cost(provider, model string, u llm.Usage, at time.Time, conditions map[string]string) (Cost, error) {
	if at.IsZero() {
		at = time.Now()
	}
	for _, o := range t.own {
		prefix, isPrefix := strings.CutSuffix(o.model, "*")
		if o.provider == provider && (o.model == model || isPrefix && strings.HasPrefix(model, prefix)) {
			return o.prices.of(u), nil
		}
	}
	m, err := t.Find(provider, model)
	if err != nil {
		return Cost{}, err
	}
	return cost(m.at(at, conditions), u), nil
}

func (p Prices) of(u llm.Usage) Cost {
	list := map[string]price{"input_mtok": {Base: p.Input}, "output_mtok": {Base: p.Output}}
	if p.CacheRead != nil {
		list["cache_read_mtok"] = price{Base: *p.CacheRead}
	}
	if p.CacheWrite != nil {
		list["cache_write_mtok"] = price{Base: *p.CacheWrite}
	}
	return cost(list, u)
}

func (m *Model) at(at time.Time, context map[string]string) map[string]price {
	if len(m.Prices) == 0 {
		return nil
	}
	prices := m.Prices[0].Prices
	for _, c := range slices.Backward(m.Prices) {
		if c.active(at) {
			prices = c.Prices
			break
		}
	}
	prices = maps.Clone(prices)
	changed := map[string]bool{}
	for _, v := range m.Variants {
		applies := v.active(at)
		for k, want := range v.When {
			applies = applies && context[k] == want
		}
		if !applies {
			continue
		}
		for k, p := range v.Prices {
			if !changed[k] {
				prices[k], changed[k] = p, true
			}
		}
	}
	return prices
}

func count(u llm.Usage, name string) int {
	switch name {
	case "input_tokens":
		return u.InputTokens
	case "output_tokens":
		return u.OutputTokens
	case "cache_read_tokens":
		return u.CacheReadTokens
	case "cache_write_tokens":
		return u.CacheWriteTokens
	case "input_audio_tokens":
		return u.InputAudioTokens
	case "output_audio_tokens":
		return u.OutputAudioTokens
	case "output_reasoning_tokens":
		return u.ThinkingTokens
	case "requests":
		return max(u.Requests, 1)
	}
	return u.Details[name]
}

// cost adds up what is used times its price. What a more specific price covers
// is left out of the general one.
func cost(prices map[string]price, u llm.Usage) Cost {
	type item struct {
		unit
		price float64
	}
	var items []item
	for key, p := range prices {
		if un, ok := units[key]; ok {
			items = append(items, item{un, p.at(u.InputTokens)})
		}
	}
	slices.SortFunc(items, func(a, b item) int {
		if c := len(b.traits) - len(a.traits); c != 0 {
			return c
		}
		return strings.Compare(a.count, b.count)
	})
	var c Cost
	rest := make([]int, len(items))
	for i, it := range items {
		rest[i] = count(u, it.count)
		for j := range i {
			if !slices.ContainsFunc(it.traits, func(t string) bool { return !slices.Contains(items[j].traits, t) }) {
				rest[i] -= rest[j]
			}
		}
		rest[i] = max(rest[i], 0) // providers do not always count consistently
		amount := float64(rest[i]) * it.price / it.per
		c.Total += amount
		if slices.Contains(it.traits, "input") {
			c.Input += amount
		}
		if slices.Contains(it.traits, "output") {
			c.Output += amount
		}
	}
	return c
}

// Track is an agent option that puts prices on responses unless the provider
// has said what they cost. A nil table means [Default]. Responses of models
// whose price is not known cost nothing; see [Require].
func Track(t *Table) agent.Option { return track(t, false) }

// Require is like [Track], but fails if the price of a response is not known.
// Use it when a limit on the cost must hold.
func Require(t *Table) agent.Option { return track(t, true) }

func track(t *Table, strict bool) agent.Option {
	table := func() *Table {
		if t == nil {
			return Default()
		}
		return t
	}
	return agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
		run := agent.RunFrom(ctx)
		if strict {
			// Find out before spending money.
			info := run.Model().Info()
			if _, err := table().Cost(info.Provider, info.Name, llm.Usage{}, time.Time{}, nil); err != nil {
				return nil, err
			}
		}
		r, err := next(ctx, p)
		if err != nil || r.Usage.Cost != 0 {
			return r, err
		}
		c, err := table().Of(r)
		if err != nil {
			if !strict {
				return r, nil
			}
			return nil, err
		}
		r.Usage.Cost = c.Total
		// The run has already counted the rest of the usage.
		if err := run.Spend(llm.Usage{Cost: c.Total}); err != nil {
			run.Record(r)
			return nil, err
		}
		return r, nil
	}})
}
