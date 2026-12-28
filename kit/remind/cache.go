package remind

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
)

// CacheLost is the event for a request whose beginning should have been in the
// prompt cache of the provider, but had to be paid for again.
type CacheLost struct {
	Expected int // tokens in the cache after the request before
	Read     int // tokens that came from the cache
	Reason   CacheLoss
	// Changed says what is different from the request before, such as "the
	// tools", if Reason is [CacheChanged].
	Changed string
	// Idle is the time since the last request to the same model.
	Idle time.Duration
}

// CacheLoss is a reason for [CacheLost].
type CacheLoss string

// The reasons why a cache can be lost.
const (
	// CacheChanged means that the beginning of the prompt is not the same any
	// more. That is a mistake in the agent, unless it is done on purpose.
	CacheChanged CacheLoss = "changed"
	// CacheExpired means that too much time has passed. If that happens often,
	// llm.CacheLong may be worth its price.
	CacheExpired CacheLoss = "expired"
	// CacheUnexplained means neither, as far as can be seen in this run.
	CacheUnexplained CacheLoss = "unexplained"
)

// EventKind implements [agent.Event].
func (*CacheLost) EventKind() string { return "cache_lost" }

// CacheUnused is the event for large prompts that are sent again and again
// without any use of a cache, as far as the provider reports it.
type CacheUnused struct {
	Tokens int // in the last request
	// Requested says whether the run asks for caching, which some providers
	// need. See [agent.Caching].
	Requested bool
	// Changed says what is different in the beginning of the prompt from the
	// request before, if that is why it cannot be cached.
	Changed string
}

// EventKind implements [agent.Event].
func (*CacheUnused) EventKind() string { return "cache_unused" }

const (
	missedTokens = 2000 // fewer are not worth an event
	missedShare  = 20   // a twentieth
	worthCaching = 4096 // some providers do not cache smaller prompts
)

// WatchCache emits [CacheLost] and [CacheUnused] when the provider's prompt
// cache is not used as it could be. That is not visible otherwise, but can make
// an agent many times as expensive.
//
// Requests are compared with the one before to the same model, even if that
// was in an earlier run of the conversation. A cache that is lost because the
// conversation has been compacted is no reason for an event, nor is one that is
// switched off with llm.CacheOff. If a cache is lost with every request, there
// is only one event until it works again.
func WatchCache() agent.Option {
	return func(s *agent.Setup) error {
		type model struct{ provider, name string }
		before := map[model]*llm.Prompt{}
		lost := map[model]bool{}
		unused := false
		return s.Apply(agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
			run := agent.RunFrom(ctx)
			h, start := run.Messages(), run.Runtime().Now()
			r, err := next(ctx, p)
			if err != nil {
				return r, err
			}
			id := model{r.Provider, r.Model}
			var last *llm.Response // to the same model
			for _, m := range slices.Backward(h) {
				if o, ok := m.(*llm.Response); ok && o.Provider == id.provider && o.Model == id.name && !addsUp(o) {
					last = o
					break
				}
			}
			old := before[id]
			before[id] = new(*p)
			if last == nil || p.Settings.Cache == llm.CacheOff || compacted(p.Messages, last) {
				return r, nil
			}

			read, expected := r.Usage.CacheReadTokens, last.Usage.CacheReadTokens+last.Usage.CacheWriteTokens
			reported, change, idle := read+r.Usage.CacheWriteTokens > 0, changed(old, p), start.Sub(last.Time)
			expired := idle > retention(p)
			switch missed := expected - read; {
			case expected == 0 && !reported:
				if !unused && !expired && min(last.Usage.InputTokens, r.Usage.InputTokens) >= worthCaching {
					unused = true
					run.Emit(&CacheUnused{Tokens: r.Usage.InputTokens, Requested: p.Settings.Cache != llm.CacheDefault, Changed: change})
				}
			case missed < missedTokens || missed*missedShare <= expected:
				lost[id] = false
			case lost[id]:
			case !reported && change == "" && !expired:
				// Providers that cache by themselves do not promise to do it, and
				// some report nothing for a request without any use of the cache.
			default:
				lost[id] = true
				ev := &CacheLost{Expected: expected, Read: read, Reason: CacheUnexplained, Changed: change, Idle: idle}
				if change != "" {
					ev.Reason = CacheChanged
				} else if expired {
					ev.Reason = CacheExpired
				}
				run.Emit(ev)
			}
			return r, nil
		}}))
	}
}

// addsUp reports whether the usage of a response may be the sum of several
// requests that the provider has made for its own tools.
func addsUp(r *llm.Response) bool {
	return r.Usage.Requests > 1 || slices.ContainsFunc(r.Parts, func(p llm.ResponsePart) bool {
		_, ok := p.(*llm.NativeCallPart)
		return ok
	})
}

// compacted reports whether a summary has replaced messages since a response.
func compacted(h llm.History, since *llm.Response) bool {
	if len(h) == 0 {
		return false
	}
	r, ok := h[h.InView(since.Provider)].(*llm.Response)
	return ok && !r.Time.Before(since.Time) && slices.ContainsFunc(r.Parts, func(p llm.ResponsePart) bool {
		_, ok := p.(*llm.CompactionPart)
		return ok
	})
}

// retention returns how long a provider keeps the prompt at least.
func retention(p *llm.Prompt) time.Duration {
	long := p.Settings.Cache == llm.CacheLong
	for _, m := range p.Messages {
		if r, ok := m.(*llm.Request); ok {
			for _, part := range r.Parts {
				if u, ok := part.(*llm.UserPart); ok {
					long = long || slices.ContainsFunc(u.Content, func(c llm.Content) bool {
						point, ok := c.(llm.CachePoint)
						return ok && point.TTL >= time.Hour
					})
				}
			}
		}
	}
	if long {
		return time.Hour
	}
	return 5 * time.Minute
}

// changed says what of an old prompt is not the beginning of a new one, in the
// order in which providers put a prompt together.
func changed(old, p *llm.Prompt) string {
	switch {
	case old == nil:
		return ""
	case !reflect.DeepEqual(old.Tools, p.Tools) || !reflect.DeepEqual(old.NativeTools, p.NativeTools):
		return "the tools"
	case !reflect.DeepEqual(old.Instructions, p.Instructions):
		return "the instructions"
	case old.Settings.Thinking != p.Settings.Thinking ||
		!reflect.DeepEqual(old.ToolChoice, p.ToolChoice) || !reflect.DeepEqual(old.Output, p.Output):
		return "the settings"
	}
	for i, m := range old.Messages {
		if i >= len(p.Messages) || p.Messages[i] != m && !reflect.DeepEqual(parts(p.Messages[i]), parts(m)) {
			return fmt.Sprintf("message %d of %d", i+1, len(old.Messages))
		}
	}
	return ""
}

func parts(m llm.Message) any {
	if r, ok := m.(*llm.Request); ok {
		return r.Parts
	}
	return m.(*llm.Response).Parts
}
