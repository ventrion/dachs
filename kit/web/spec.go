package web

import (
	"context"
	"fmt"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/spec"
)

// Register adds the ability web to a registry, for agents that are described by
// a spec. The services take their keys from the environment.
func Register(r *spec.Registry) {
	r.Add("web", "Searches the web and reads pages.", func(_ context.Context, c Config) (agent.Option, error) {
		o, err := c.Options()
		return New(o), err
	})
}

// Config is the part of [Options] that a spec can contain. It cannot open the
// network the program runs in.
type Config struct {
	Search     string   `json:"search,omitzero" enum:"exa,firecrawl,you,keenable,tavily,brave,duckduckgo" description:"The service to search with. Without one, the agent can only read pages"`
	Fetch      string   `json:"fetch,omitzero" enum:"exa,firecrawl,you,keenable" description:"The service that reads pages. By default they are downloaded directly"`
	Native     bool     `json:"native,omitzero" description:"Prefer the tools of the provider, if the model has them"`
	Allowed    []string `json:"allowed_domains,omitzero" description:"The only sites that may be used, such as example.com, which covers its subdomains"`
	Blocked    []string `json:"blocked_domains,omitzero" description:"Sites that may not be used"`
	Known      bool     `json:"known,omitzero" description:"Read only pages whose address was mentioned, found by a search or linked"`
	NoFetch    bool     `json:"no_fetch,omitzero" description:"Only search"`
	MaxResults int      `json:"max_results,omitzero" description:"How many pages a search returns. The default is 5"`
	MaxChars   int      `json:"max_chars,omitzero" description:"How much of a page is shown at once. The default is 20000"`
}

// keys has the variables without which a service does not work.
var keys = map[string]string{"exa": "EXA_API_KEY", "you": "YDC_API_KEY", "tavily": "TAVILY_API_KEY", "brave": "BRAVE_API_KEY"}

// Options returns the options that a config stands for. It fails if the key of
// a service is missing.
func (c Config) Options() (Options, error) {
	o := Options{
		Native: c.Native, Domains: Domains{Allowed: c.Allowed, Blocked: c.Blocked}, Known: c.Known,
		NoFetch: c.NoFetch, MaxResults: c.MaxResults, MaxChars: c.MaxChars,
	}
	for _, name := range []string{c.Search, c.Fetch} {
		if variable := keys[name]; variable != "" {
			if _, err := httpx.Key("", variable); err != nil {
				return o, fmt.Errorf("web: %w", err)
			}
		}
	}
	switch c.Search {
	case "":
	case "exa":
		o.Search = Exa{}.Search
	case "firecrawl":
		o.Search = Firecrawl{}.Search
	case "you":
		o.Search = You{}.Search
	case "keenable":
		o.Search = Keenable{}.Search
	case "tavily":
		o.Search = Tavily{}.Search
	case "brave":
		o.Search = Brave{}.Search
	case "duckduckgo":
		o.Search = DuckDuckGo{}.Search
	default:
		return o, fmt.Errorf("web: there is no search service %q", c.Search)
	}
	switch c.Fetch {
	case "":
	case "exa":
		o.Fetch = Exa{}.Fetch
	case "firecrawl":
		o.Fetch = Firecrawl{}.Fetch
	case "you":
		o.Fetch = You{}.Fetch
	case "keenable":
		o.Fetch = Keenable{}.Fetch
	default:
		return o, fmt.Errorf("web: the service %q does not read pages", c.Fetch)
	}
	return o, nil
}
