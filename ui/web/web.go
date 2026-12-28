// Package web serves a chat page for an agent.
//
//	http.ListenAndServe("127.0.0.1:7932", web.Handler(assistant, web.Options{}))
//
// It is made for development and for tools used by a few people you know. The
// page is one document that loads nothing from elsewhere, and can be served
// below any path that ends in a slash:
//
//	http.Handle("/chat/", http.StripPrefix("/chat", web.Handler(assistant, o)))
//
// Chats are kept in the browser, or on the server with [ui.Options.Chats]. The
// page asks for approval of tool calls that need it, and shows the questions of
// package kit/ask as a form.
//
// # Security
//
// Whoever can reach the page can use the agent and approve its tool calls. There
// is no login: put your own in front of the handler if others can reach it, and
// have [ui.Options.Owner] return the user. The documentation of package ui says
// what a user can do.
//
// Listening on 127.0.0.1 is not enough to keep web sites away that are open in
// the same browser. They cannot send requests across origins, because only
// application/json is accepted. And they cannot pretend to be the same origin by
// pointing a name of theirs to 127.0.0.1, because only requests to IP addresses,
// to localhost and to [Options.Hosts] are answered.
//
// What a model writes is never treated as HTML, and links lead only to web and
// mail addresses. Pictures in its texts are shown as links, since loading them
// could send what the model knows to a stranger. A content security policy
// enforces all of this in the browser as well.
package web

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/base64"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/ui"
	"github.com/ventrion/dachs/ui/vercel"
)

// Options are the settings of a [Handler].
type Options struct {
	ui.Options

	// Title is shown above the chat. The default is the name of the agent.
	Title string
	// Models are offered in addition to the agent's own, which is called
	// "Default".
	Models []Model
	// Efforts are offered as levels of thinking.
	Efforts []llm.Effort
	// Tools are native tools the user can switch on, for models that support them;
	// see package native. Those the agent always uses do not belong here.
	Tools []llm.NativeTool
	// Instructions are given to the agent in addition to its own.
	Instructions string
	// Run returns further options for the run that a request starts, such as
	// dependencies of the tools. The request is not to be trusted.
	Run func(r *http.Request, in *vercel.Request) ([]agent.Option, error)
	// Hosts are the host names the page is reached by, besides localhost and IP
	// addresses. "*.example.com" stands for all names below example.com, and "*"
	// for every name, which is only safe behind a login.
	Hosts []string
}

// Model is a model the user can choose.
type Model struct {
	Name string // for the user; by default that of the model
	llm.Model
}

//go:embed page/page.html
var pageHTML string

//go:embed page/style.css
var pageCSS string

//go:embed page/markdown.js
var markdownJS string

//go:embed page/app.js
var appJS string

// config is what the page is told about its options.
type config struct {
	Title    string           `json:"title"`
	Models   []modelInfo      `json:"models"`
	Tools    []toolInfo       `json:"builtinTools"`
	Efforts  []llm.Effort     `json:"efforts"`
	Stored   bool             `json:"stored"` // the server keeps the chats
	MaxBytes int64            `json:"maxBytes"`
	models   map[string]Model // by ID
}

type modelInfo struct {
	ID       string   `json:"id"`
	Name     string   `json:"name"`
	Tools    []string `json:"builtinTools"`
	Thinking bool     `json:"thinking"`
}

type toolInfo struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	tool llm.NativeTool
}

// chosen is what the user has selected.
type chosen struct {
	Model  string     `json:"model"`
	Tools  []string   `json:"builtinTools"`
	Effort llm.Effort `json:"effort"`
}

// chatInfo is a chat in the list of chats.
type chatInfo struct {
	ID       string           `json:"id"`
	Title    string           `json:"title"`
	Updated  time.Time        `json:"updated"`
	Messages []vercel.Message `json:"messages,omitzero"`
}

// Handler returns a handler for the page and what it needs.
func Handler[O any](a *agent.Agent[O], o Options) http.Handler {
	if o.Title == "" {
		o.Title = a.Name()
	}
	c := o.config()
	protocol := vercel.Options{Options: o.Options, Run: func(r *http.Request, in *vercel.Request) ([]agent.Option, error) {
		options, err := c.choose(in)
		if err != nil {
			return nil, err
		}
		if o.Instructions != "" {
			options = append(options, agent.Instructions(o.Instructions))
		}
		if o.Run == nil {
			return options, nil
		}
		more, err := o.Run(r, in)
		return append(options, more...), err
	}}

	mux := http.NewServeMux()
	page, policy := document()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		h := w.Header()
		h.Set("Content-Type", "text/html; charset=utf-8")
		h.Set("Content-Security-Policy", policy)
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("Referrer-Policy", "no-referrer")
		h.Set("Cache-Control", "no-cache")
		w.Write(page)
	})
	mux.Handle("/api/chat", vercel.Handler(a, protocol))
	mux.HandleFunc("GET /api/configure", func(w http.ResponseWriter, r *http.Request) { ui.WriteJSON(w, http.StatusOK, c) })
	mux.HandleFunc("GET /api/health", func(w http.ResponseWriter, r *http.Request) {
		ui.WriteJSON(w, http.StatusOK, map[string]bool{"ok": true})
	})
	if o.Chats != nil {
		mux.HandleFunc("GET /api/chats", o.answer(func(r *http.Request, owner string) (any, error) {
			infos, err := o.Chats.List(r.Context(), owner)
			slices.SortFunc(infos, func(a, b chat.Info) int { return b.Updated.Compare(a.Updated) })
			list := make([]chatInfo, len(infos))
			for i, info := range infos {
				list[i] = chatInfo{ID: info.ID, Title: info.Title, Updated: info.Updated}
			}
			return list, err
		}))
		mux.HandleFunc("GET /api/chats/{id}", o.answer(func(r *http.Request, owner string) (any, error) {
			stored, err := o.Chats.Load(r.Context(), owner, r.PathValue("id"))
			if err != nil {
				return nil, err
			}
			return chatInfo{stored.ID, stored.Title, stored.Updated, protocol.Messages(owner, stored.Conversation)}, nil
		}))
		mux.HandleFunc("DELETE /api/chats/{id}", o.answer(func(r *http.Request, owner string) (any, error) {
			return map[string]bool{"ok": true}, o.Chats.Delete(r.Context(), owner, r.PathValue("id"))
		}))
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !allowed(r.Host, o.Hosts) {
			ui.WriteJSON(w, http.StatusMisdirectedRequest, map[string]string{"error": fmt.Sprintf("The host %q is not in web.Options.Hosts.", r.Host)})
			return
		}
		mux.ServeHTTP(w, r)
	})
}

// answer returns a handler that answers with the result of f, for the user who
// asks.
func (o *Options) answer(f func(r *http.Request, owner string) (any, error)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		owner := ""
		if o.Owner != nil {
			var err error
			if owner, err = o.Owner(r); err != nil {
				o.Fail(w, err)
				return
			}
		}
		v, err := f(r, owner)
		if errors.Is(err, chat.ErrNotFound) {
			err = ui.Refuse(http.StatusNotFound, "There is no such chat.")
		}
		if err != nil {
			o.Fail(w, err)
			return
		}
		ui.WriteJSON(w, http.StatusOK, v)
	}
}

// document returns the page and the policy that keeps everything out that is not
// part of it.
func document() (page []byte, policy string) {
	script := strings.TrimSpace(markdownJS) + "\n\n" + strings.TrimSpace(appJS) + "\n"
	html := strings.Replace(pageHTML, "/* style.css */", pageCSS, 1)
	html = strings.Replace(html, "/* script.js */", script, 1)
	hash := func(s string) string {
		sum := sha256.Sum256([]byte(s))
		return "'sha256-" + base64.StdEncoding.EncodeToString(sum[:]) + "'"
	}
	return bytes.ReplaceAll([]byte(html), []byte("\r\n"), []byte("\n")), strings.Join([]string{
		"default-src 'none'",
		"script-src " + hash(script),
		"style-src " + hash(pageCSS),
		"connect-src 'self'",
		"img-src data:",
		"media-src data:",
		"base-uri 'none'",
		"form-action 'none'",
		"frame-ancestors 'none'",
		"require-trusted-types-for 'script'",
		"trusted-types 'none'",
	}, "; ")
}

// config lists what the user can choose. Names that occur twice get a number.
func (o *Options) config() *config {
	c := &config{Title: o.Title, Stored: o.Chats != nil, MaxBytes: o.MaxBytes, Efforts: append([]llm.Effort{}, o.Efforts...), Tools: []toolInfo{}, models: map[string]Model{}}
	if c.Title == "" {
		c.Title = "Chat"
	}
	if c.MaxBytes <= 0 {
		c.MaxBytes = 32 << 20
	}
	unique := func(name string, taken func(string) bool) string {
		id := name
		for n := 2; taken(id); n++ {
			id = fmt.Sprintf("%s (%d)", name, n)
		}
		return id
	}
	all := []string{}
	for _, t := range o.Tools {
		id := unique(t.NativeKind(), func(id string) bool { return slices.Contains(all, id) })
		all = append(all, id)
		name := strings.ReplaceAll(id, "_", " ")
		c.Tools = append(c.Tools, toolInfo{ID: id, Name: strings.ToUpper(name[:1]) + name[1:], tool: t})
	}
	c.Models = []modelInfo{{Name: "Default", Tools: all, Thinking: true}}
	for _, m := range o.Models {
		info := m.Info()
		if m.Name == "" {
			m.Name = info.Name
		}
		id := unique(m.Name, func(id string) bool { _, ok := c.models[id]; return ok || id == "" || id == "Default" })
		c.models[id] = m
		mi := modelInfo{ID: id, Name: id, Tools: []string{}, Thinking: info.Profile.Thinking}
		for _, t := range c.Tools {
			if info.Profile.Supports(t.tool.NativeKind()) {
				mi.Tools = append(mi.Tools, t.ID)
			}
		}
		c.Models = append(c.Models, mi)
	}
	return c
}

// choose returns the options for what a request has selected, if all of it is on
// offer.
func (c *config) choose(in *vercel.Request) ([]agent.Option, error) {
	var ch chosen
	if err := jsonx.Unmarshal(jsonx.MustMarshal(in.Extra), &ch); err != nil {
		return nil, ui.Refuse(http.StatusBadRequest, "The request is malformed: %v", err)
	}
	var options []agent.Option
	if ch.Model != "" {
		m, ok := c.models[ch.Model]
		if !ok {
			return nil, ui.Refuse(http.StatusBadRequest, "The model %q is not on offer.", ch.Model)
		}
		options = append(options, agent.Model(m.Model))
	}
	for i, id := range ch.Tools {
		at := slices.IndexFunc(c.Tools, func(t toolInfo) bool { return t.ID == id })
		if at < 0 {
			return nil, ui.Refuse(http.StatusBadRequest, "The tool %q is not on offer.", id)
		}
		if !slices.Contains(ch.Tools[:i], id) {
			options = append(options, agent.Native(c.Tools[at].tool))
		}
	}
	if ch.Effort != "" {
		if !slices.Contains(c.Efforts, ch.Effort) {
			return nil, ui.Refuse(http.StatusBadRequest, "The effort %q is not on offer.", ch.Effort)
		}
		options = append(options, agent.Thinking(ch.Effort))
	}
	return options, nil
}

// allowed reports whether requests to a host are answered. A web site can make a
// name of its own point to this machine, but not an IP address or localhost.
func allowed(hostport string, names []string) bool {
	host, _, err := net.SplitHostPort(hostport)
	if err != nil {
		host = strings.TrimSuffix(strings.TrimPrefix(hostport, "["), "]")
	}
	if _, err := netip.ParseAddr(host); err == nil {
		return true
	}
	host = strings.ToLower(strings.TrimSuffix(host, "."))
	if host == "" {
		return slices.Contains(names, "*")
	}
	if host == "localhost" || strings.HasSuffix(host, ".localhost") {
		return true
	}
	return slices.ContainsFunc(names, func(name string) bool {
		name = strings.ToLower(strings.TrimSuffix(name, "."))
		if suffix, ok := strings.CutPrefix(name, "*"); ok {
			return suffix == "" || strings.HasPrefix(suffix, ".") && strings.HasSuffix(host, suffix) && host != suffix
		}
		return host == name
	})
}
