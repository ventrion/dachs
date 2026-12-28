// Package full has a registry with everything from this module that a spec can
// use, and with all providers of models.
//
//	reg := full.New(full.Config{Store: s})
//	mcp.Register(reg, nil) // from other modules
//
//	s, err := spec.Parse(data)
//	opts, err := reg.Options(ctx, s)
//
// Use [spec.New] and the Register functions of single packages instead if specs
// should not be able to do all of this, or [spec.Registry.Remove].
//
// A spec can name any environment variable as the key for a model, together
// with the address it is sent to. So specs must come from people who may know
// all secrets of the program.
package full

import (
	"context"
	"fmt"
	"net/http"
	"strings"

	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/kit/background"
	"github.com/ventrion/dachs/kit/bridge"
	"github.com/ventrion/dachs/kit/browser"
	"github.com/ventrion/dachs/kit/coder"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/kit/computer"
	"github.com/ventrion/dachs/kit/convert"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/kit/finish"
	"github.com/ventrion/dachs/kit/guard"
	"github.com/ventrion/dachs/kit/limits"
	"github.com/ventrion/dachs/kit/media"
	"github.com/ventrion/dachs/kit/memory"
	"github.com/ventrion/dachs/kit/models"
	"github.com/ventrion/dachs/kit/peers"
	"github.com/ventrion/dachs/kit/permit"
	"github.com/ventrion/dachs/kit/plan"
	"github.com/ventrion/dachs/kit/prompts"
	"github.com/ventrion/dachs/kit/remind"
	"github.com/ventrion/dachs/kit/repocontext"
	"github.com/ventrion/dachs/kit/research"
	"github.com/ventrion/dachs/kit/search"
	"github.com/ventrion/dachs/kit/shape"
	"github.com/ventrion/dachs/kit/shell"
	"github.com/ventrion/dachs/kit/skills"
	"github.com/ventrion/dachs/kit/team"
	"github.com/ventrion/dachs/kit/web"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/provider/anthropic"
	"github.com/ventrion/dachs/provider/bedrock"
	"github.com/ventrion/dachs/provider/cohere"
	"github.com/ventrion/dachs/provider/compat"
	"github.com/ventrion/dachs/provider/google"
	"github.com/ventrion/dachs/provider/groq"
	"github.com/ventrion/dachs/provider/mistral"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/provider/openrouter"
	"github.com/ventrion/dachs/provider/systemone"
	"github.com/ventrion/dachs/provider/xai"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/workspace"
)

// Config says what abilities work with. All of it is optional.
type Config struct {
	// Store keeps budgets, notes, prompts and shapes. By default they are lost
	// with the program.
	Store store.Store
	// Notes is the notebook of the abilities notes and learn. By default it is
	// kept in Store, with separate notes for every user.
	Notes memory.Book
	// Skills are the libraries from which specs can choose skills.
	Skills []skills.Library
	// Tasks keeps the tasks of teams, so that agents can go back to them in later
	// runs and tasks can outlast a run. By default they end with the run.
	Tasks *team.Desk
	// Peers connects agents that work independently. By default it is kept in
	// Store, and everybody can write to everybody.
	Peers *peers.Network
	// Workspace is where the abilities files, shell, repository and coder work.
	// Without one there are no such abilities.
	Workspace workspace.Workspace
	// Display is the X display in Workspace that the ability computer controls,
	// such as ":1". Without one there is no such ability.
	Display string
	// Grants keeps what users have allowed for good, for the ability permissions.
	Grants *permit.Grants
	// Calls shows the tools that are running, for the ability background_tools.
	Calls *background.Calls
	// Chats are the conversations that can be searched. Without them there is
	// no such ability.
	Chats *chat.Store
	// Answer asks the user, for the ability ask_user. By default runs pause.
	Answer func(ctx context.Context, q ask.Questions) (ask.Reply, error)
	// Prompts are for the ability managed_prompt. The default is a
	// [prompts.Library] in Store.
	Prompts prompts.Source
}

// New returns a registry with all abilities.
func New(c Config) *spec.Registry {
	if c.Store == nil {
		c.Store = &store.Memory{}
	}
	if c.Prompts == nil {
		c.Prompts = &prompts.Library{Store: store.Sub(c.Store, "prompts")}
	}
	if c.Notes.Store == nil {
		c.Notes.Store = store.Sub(c.Store, "notes")
	}
	if c.Peers == nil {
		c.Peers = &peers.Network{Store: store.Sub(c.Store, "peers")}
	}
	r := spec.New()
	r.Open = Open
	ask.Register(r, c.Answer)
	compact.Register(r)
	finish.Register(r)
	limits.Register(r, store.Sub(c.Store, "budgets"))
	memory.Register(r, c.Notes, c.Chats)
	models.Register(r)
	plan.Register(r)
	prompts.Register(r, c.Prompts)
	remind.Register(r)
	shape.Register(r, store.Sub(c.Store, "shapes"))
	skills.Register(r, c.Skills...)
	team.Register(r, c.Tasks)
	guard.Register(r)
	permit.Register(r, c.Grants)
	media.Register(r, c.Workspace, store.Sub(c.Store, "descriptions"))
	convert.Register(r, c.Workspace, store.Sub(c.Store, "converted"))
	if c.Workspace != nil {
		search.Register(r, c.Workspace, store.Sub(c.Store, "index"))
		files.Register(r, c.Workspace)
		shell.Register(r, c.Workspace)
		repocontext.Register(r, c.Workspace)
		coder.Register(r, c.Workspace)
		if c.Display != "" {
			computer.Register(r, c.Workspace, c.Display)
		}
	}
	peers.Register(r, c.Peers)
	background.Register(r, c.Calls)
	bridge.Register(r)
	web.Register(r)
	browser.Register(r)
	research.Register(r)
	return r
}

// Open opens a model of any provider with the address, the key and the headers
// a spec gives it.
func Open(_ context.Context, m spec.Model) (llm.Model, error) {
	if m.BaseURL == "" && m.Key == nil && len(m.Headers) == 0 {
		return llm.Open(m.Name)
	}
	provider, name, ok := strings.Cut(m.Name, ":")
	if !ok || name == "" {
		return nil, fmt.Errorf("the model %q needs a provider in front of it, such as openai:%[1]s", m.Name)
	}
	var key string
	if m.Key != nil {
		var err error
		if key, err = m.Key.Value(); err != nil {
			return nil, err
		}
	}
	header := http.Header{}
	for k, v := range m.Headers {
		header.Set(k, v)
	}
	url := m.BaseURL
	switch provider {
	case "anthropic":
		return anthropic.Client{Key: key, BaseURL: url, Header: header}.Model(name), nil
	case "anthropic-vertex", "anthropic-foundry":
		c := anthropic.Foundry("")
		if provider == "anthropic-vertex" {
			c = anthropic.Vertex("", "")
		}
		if url != "" {
			c.BaseURL = url
		}
		c.Key, c.Header = key, header
		return c.Model(name), nil
	case "bedrock":
		return bedrock.Client{Key: key, BaseURL: url, Header: header}.Model(name), nil
	case "cohere":
		return cohere.Client{Key: key, BaseURL: url, Header: header}.Model(name), nil
	case "google", "google-cloud":
		return google.Client{Key: key, Cloud: provider == "google-cloud", BaseURL: url, Header: header}.Model(name), nil
	case "groq":
		return groq.Client{Key: key, BaseURL: url, Header: header}.Model(name), nil
	case "mistral":
		return mistral.Client{Key: key, BaseURL: url, Header: header}.Model(name), nil
	case "openai":
		return openai.Client{Key: key, BaseURL: url, Header: header}.Responses(name), nil
	case "openai-chat":
		return openai.Client{Key: key, BaseURL: url, Header: header}.Chat(name), nil
	case "openrouter":
		return openrouter.Client{Key: key, BaseURL: url, Header: header}.Model(name), nil
	case "openai-decisions":
		return openai.Client{Key: key, BaseURL: url, Header: header}.Decisions(name), nil
	case "google-decisions":
		return google.Client{Key: key, BaseURL: url, Header: header}.Decisions(name), nil
	case "systemone", "typesafe", "ollama-decisions", "cloudflare-decisions", "openrouter-decisions":
		return systemone.Client{Service: provider, Key: key, BaseURL: url, Header: header}.Model(name)
	case "xai":
		return xai.Client{Key: key, BaseURL: url, Header: header}.Model(name), nil
	}
	c, err := compat.Service{Name: provider, Key: key, BaseURL: url, Header: header}.Client()
	if err != nil {
		return nil, err
	}
	return c.Chat(name), nil
}
