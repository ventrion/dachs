package mcp

import (
	"context"
	"net/netip"
	"net/url"
	"strings"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
)

// PreferNative lets the provider of the model use the server directly, which
// saves a round trip for every call, and otherwise adds the tools of local.
// That is the server itself if local is nil, or what the functions of package
// tool have made of it:
//
//	mcp.PreferNative(github, tool.Prefix(github, "github_"))
//
// The provider gets the token, and what it calls is not seen by hooks,
// approvals and limits of the agent. It is not asked if the model does not
// support this, if the server cannot be reached from the internet with https,
// and if s has fields that a provider would not respect: Header, HTTP, OAuth,
// Roots or any of the functions.
func PreferNative(s *Server, local tool.Set) agent.Option {
	if local == nil {
		local = s
	}
	return agent.Options(agent.Tools(&fallback{s, local}), s.native())
}

// native lets the provider use the server if it can.
func (s *Server) native() agent.Option {
	return agent.NativeFunc(func(ctx context.Context) ([]llm.NativeTool, error) {
		if !s.runByProvider(ctx) {
			return nil, nil
		}
		return []llm.NativeTool{&native.MCP{Name: legalName(s.name()), URL: s.URL, Token: s.Token, AllowedTools: s.AllowedTools}}, nil
	})
}

// fallback has the tools of a server that no provider connects to.
type fallback struct {
	server *Server
	local  tool.Set
}

func (f *fallback) Tools(ctx context.Context) ([]tool.Tool, error) {
	if f.server.runByProvider(ctx) {
		return nil, nil
	}
	return f.local.Tools(ctx)
}

func (f *fallback) Instructions(ctx context.Context) (string, error) {
	if i, ok := f.local.(tool.Instructor); ok && !f.server.runByProvider(ctx) {
		return i.Instructions(ctx)
	}
	return "", nil
}

func (s *Server) runByProvider(ctx context.Context) bool {
	run := agent.RunFrom(ctx)
	if run == nil || run.Model() == nil {
		return false
	}
	p := run.Model().Info().Profile
	special := s.Command != nil || s.Transport != nil || len(s.Header) > 0 || s.HTTP != nil || s.OAuth != nil || len(s.Roots) > 0 ||
		s.Call != nil || s.OnProgress != nil || s.OnLog != nil || s.Sampling != nil || s.Elicit != nil
	return p.Supports(native.KindMCP) && !p.NativeAlone && !special && public(s.URL)
}

// public reports whether an address looks as if everybody could reach it.
func public(rawURL string) bool {
	u, err := url.Parse(rawURL)
	if err != nil || u.Scheme != "https" {
		return false
	}
	host := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	if a, err := netip.ParseAddr(host); err == nil {
		return safehttp.Allowed(a, false)
	}
	for _, suffix := range []string{".localhost", ".local", ".internal", ".lan", ".home.arpa"} {
		if strings.HasSuffix(host, suffix) {
			return false
		}
	}
	return strings.Contains(host, ".")
}

// PerRun adds the tools of servers that differ from run to run, for example
// because each user has a token of their own:
//
//	mcp.PerRun(func(ctx context.Context) (*mcp.Server, error) {
//		return &mcp.Server{URL: "https://mcp.example.com", Token: deps.From[User](ctx).Token}, nil
//	}, nil)
//
// open is called when a run needs the tools for the first time, and the run
// closes the server when it ends. If change is not nil it gets the set of tools
// and returns the one to use, such as tool.Prefix(set, "example_").
func PerRun(open func(ctx context.Context) (*Server, error), change func(tool.Set) tool.Set) agent.Option {
	return func(s *agent.Setup) error {
		p := &perRun{open: open}
		var set tool.Set = p
		if change != nil {
			set = change(p)
		}
		if s.Run() != nil {
			// Run hooks are not called for what agent.OnDemand has loaded.
			context.AfterFunc(s.Context(), p.close)
		}
		return s.Apply(agent.Tools(set), agent.Use(agent.Hooks{Run: func(ctx context.Context, next func(context.Context) error) error {
			defer p.close()
			return next(ctx)
		}}))
	}
}

// perRun is the set of tools of a server that is opened when it is needed.
type perRun struct {
	open func(ctx context.Context) (*Server, error)

	mu     sync.Mutex
	server *Server
	closed bool
}

func (p *perRun) get(ctx context.Context) (*Server, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, errClosed
	}
	if p.server == nil {
		s, err := p.open(ctx)
		if err != nil {
			return nil, err
		}
		p.server = s
	}
	return p.server, nil
}

func (p *perRun) close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closed = true
	if p.server != nil {
		p.server.Close() // an error would not change what the run has achieved
	}
}

func (p *perRun) Tools(ctx context.Context) ([]tool.Tool, error) {
	s, err := p.get(ctx)
	if err != nil {
		return nil, err
	}
	return s.Tools(ctx)
}

func (p *perRun) Instructions(ctx context.Context) (string, error) {
	s, err := p.get(ctx)
	if err != nil {
		return "", err
	}
	return s.Instructions(ctx)
}
