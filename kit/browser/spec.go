package browser

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/kit/web"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability browser to a registry, for agents that are
// described by a spec.
func Register(r *spec.Registry) {
	r.Add("browser", "Uses a web browser: opens pages, reads them, clicks and types.", func(_ context.Context, c Config) (agent.Option, error) {
		return New(c.Options()), nil
	})
}

// Config is the part of [Options] that a spec can contain. It can neither open
// the network the program runs in nor say what program is started.
type Config struct {
	Allowed  []string `json:"allowed_domains,omitzero" description:"The only sites the browser may connect to, such as example.com, which covers its subdomains"`
	Blocked  []string `json:"blocked_domains,omitzero" description:"Sites the browser may not connect to"`
	ReadOnly bool     `json:"read_only,omitzero" description:"Only open and read pages, without clicking or typing"`
	Approve  bool     `json:"approve,omitzero" description:"Have a person agree to every click and all input"`
	MaxChars int      `json:"max_chars,omitzero" description:"How much of a page is shown at once. The default is 20000"`
}

// Options returns the options that a config stands for.
func (c Config) Options() Options {
	o := Options{Domains: web.Domains{Allowed: c.Allowed, Blocked: c.Blocked}, ReadOnly: c.ReadOnly, MaxChars: c.MaxChars}
	if c.Approve {
		o.Approve = Always
	}
	return o
}
