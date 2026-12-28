package acp

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/jsonrpc"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// ErrLoginRequired is what [Options.Open] returns if the user has to log in
// first. A run can fail with it too, for example because a hook has found that
// the login has expired. The editor then offers the [Options.Logins].
var ErrLoginRequired = errors.New("acp: login required")

// Options are the settings of [Serve].
type Options struct {
	// In and Out connect the editor. By default they are the standard input and
	// output.
	In  io.Reader
	Out io.Writer

	// Title is the name that the user sees. The default is the name of the agent.
	Title string
	// Version is the version of the program.
	Version string

	// Chats keeps the sessions, so that the user can come back to them. Without
	// it they last until the editor closes them.
	Chats *chat.Store
	// Owner is the owner of the sessions in Chats. It can be empty if they all
	// belong to the user who has started the program.
	Owner string

	// Open is called for every session that begins or continues. It returns
	// options for the runs in it, such as tools that work in the directory of
	// the session. It can also set the fields Settings and Commands. ctx ends with
	// the session.
	Open func(ctx context.Context, s *Session) ([]agent.Option, error)
	// MCP connects the MCP servers that the user has configured in the editor.
	// Package mcp of this project can do that. If the set has a method Close, it is
	// called when the session ends. ctx ends with the session. Without MCP,
	// sessions with such servers are refused.
	MCP func(ctx context.Context, s *Session, servers []MCPServer) (tool.Set, error)

	// Accept lists what files the model understands besides text, by prefixes of
	// their media type, as in [llm.Profile.InputTypes]. The default is "image/".
	Accept []string

	// Choices returns the answers that the user can choose from when a call waits
	// for an approval. By default these are [Allow], [AllowSame] and [Reject].
	Choices func(call agent.PendingCall) []Choice

	// Logins are ways to log in.
	Logins []Login
	// Logout, if set, lets the user log out.
	Logout func(ctx context.Context) error

	// Describe changes how a tool call is shown, for example its title. It is
	// called whenever something about the call has changed.
	Describe func(c *ToolCall)
	// Visibility says what the editor gets to see of a tool, by the name of the
	// tool.
	Visibility func(tool string) ui.Visibility
	// ErrorText returns what the user is told about an error, like the one of
	// [ui.Options]. This is also the place to log errors.
	ErrorText func(err error) string

	// MaxBytes limits the size of a message from the editor. The default is
	// 64 MiB.
	MaxBytes int
}

// Login is a way to log in. The user chooses one of them in the editor.
type Login struct {
	ID, Name, Description string
	// Do logs in, for example by opening a browser. It returns when that is done.
	Do func(ctx context.Context) error
	// Without Do, the editor starts this program again in a terminal, with these
	// further arguments and environment variables. It has to log in, and end with
	// the status 0. Not every editor can do that.
	Args []string
	Env  map[string]string
}

// Choice is an answer to the question whether a tool may be called.
type Choice struct {
	Name string // what the user reads
	Kind string // AllowOnce, AllowAlways, RejectOnce or RejectAlways
	// Decision is what happens to the call.
	Decision agent.Decision
	// Scope, if it is not empty, remembers the decision for the rest of the
	// session. It then also applies to later calls for which [Options.Choices]
	// returns a choice with the same Scope. Name should say what that includes.
	Scope string
}

// Kinds of choices, by which an editor decides how to show them.
const (
	AllowOnce    = "allow_once"
	AllowAlways  = "allow_always"
	RejectOnce   = "reject_once"
	RejectAlways = "reject_always"
)

// Allow lets a tool be called this time.
func Allow() Choice {
	return Choice{Name: "Allow", Kind: AllowOnce, Decision: agent.Approve()}
}

// AllowSame lets a tool be called with the same arguments for the rest of the
// session.
func AllowSame(call agent.PendingCall) Choice {
	args := call.Args.Clone()
	args.Canonicalize()
	return Choice{
		Name: "Always allow exactly this in this session", Kind: AllowAlways, Decision: agent.Approve(),
		Scope: "same " + call.Agent + " " + call.Tool + " " + string(args),
	}
}

// Reject refuses a call. The agent learns of it and goes on.
func Reject() Choice {
	return Choice{Name: "Reject", Kind: RejectOnce, Decision: agent.Deny("The user has rejected this call.")}
}

// Serve lets an editor use an agent. It returns when the editor ends the
// connection, which is not an error, or when ctx is done. What the agent is
// doing then is cancelled.
//
// The agent should have the output type string. Another output is shown as JSON.
func Serve[O any](ctx context.Context, a *agent.Agent[O], o Options) error {
	if o.In == nil {
		o.In = os.Stdin
	}
	if o.Out == nil {
		o.Out = os.Stdout
	}
	if o.Accept == nil {
		o.Accept = []string{"image/"}
	}
	if o.Choices == nil {
		o.Choices = func(call agent.PendingCall) []Choice { return []Choice{Allow(), AllowSame(call), Reject()} }
	}
	s := &server{o: o, agent: a.Any(), ui: ui.Options{Visibility: o.Visibility, ErrorText: o.ErrorText}, sessions: map[string]*Session{}}
	s.conn = jsonrpc.New(o.In, o.Out, s.handle)
	s.conn.MaxBytes = o.MaxBytes
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	s.ctx = ctx
	err := s.conn.Serve(ctx)
	cancel()
	for _, session := range s.sessions { // nothing changes them any more
		session.close()
	}
	return err
}

type server struct {
	o     Options
	agent *agent.Agent[any]
	ui    ui.Options
	conn  *jsonrpc.Conn
	ctx   context.Context // ends with the connection

	client *clientCapabilities // nil until the connection is initialized

	mu       sync.Mutex
	sessions map[string]*Session // those that are open
}

// with returns the function that answers a request with parameters of type In.
func with[In any](m *jsonrpc.Message, answer func(in *In) (any, error)) func() (any, error) {
	return func() (any, error) {
		in := new(In)
		if err := m.Decode(in); err != nil {
			return nil, err
		}
		return answer(in)
	}
}

type sessionID struct {
	ID string `json:"sessionId"`
}

func (s *server) handle(ctx context.Context, m *jsonrpc.Message) func() (any, error) {
	if m.ID == nil {
		var in sessionID
		if m.Method == "session/cancel" && m.Decode(&in) == nil {
			if session, err := s.session(in.ID); err == nil {
				session.cancelTurn()
			}
		}
		return nil
	}
	answer := s.method(ctx, m)
	if answer == nil {
		return nil
	}
	return func() (any, error) {
		result, err := answer()
		return result, s.public(ctx, err)
	}
}

func (s *server) method(ctx context.Context, m *jsonrpc.Message) func() (any, error) {
	if m.Method == "initialize" {
		return s.initialize(m)
	}
	if s.client == nil {
		return fail(jsonrpc.Errorf(jsonrpc.CodeInvalidRequest, "The connection has to be initialized first"))
	}
	switch m.Method {
	case "authenticate":
		return with(m, func(in *struct {
			ID string `json:"methodId"`
		}) (any, error) {
			i := slices.IndexFunc(s.o.Logins, func(l Login) bool { return l.ID == in.ID && l.Do != nil })
			if i < 0 {
				return nil, invalid("There is no such way to log in: %s", in.ID)
			}
			return yes{}, s.o.Logins[i].Do(ctx)
		})
	case "session/new":
		return with(m, func(in *sessionRequest) (any, error) {
			in.SessionID = uuid.NewV7().String()
			session, err := s.open(ctx, in, nil, false)
			if err != nil {
				return nil, err
			}
			out := session.state()
			out.SessionID = session.ID
			return jsonrpc.Reply{Result: out, Then: session.announce}, nil
		})
	case "session/prompt":
		return s.prompt(ctx, m)
	case "session/close":
		return with(m, func(in *sessionID) (any, error) { s.close(in.ID); return yes{}, nil })
	case "session/set_mode":
		return with(m, func(in *struct {
			sessionID
			Mode string `json:"modeId"`
		}) (any, error) {
			session, err := s.session(in.ID)
			if err != nil {
				return nil, err
			}
			i := session.mode()
			if i < 0 {
				return nil, invalid("There are no modes")
			}
			if err := session.choose(ctx, session.Settings[i].ID, in.Mode); err != nil {
				return nil, err
			}
			session.tellSettings(false)
			return yes{}, nil
		})
	case "session/set_config_option":
		return with(m, func(in *struct {
			sessionID
			Setting string         `json:"configId"`
			Value   jsontext.Value `json:"value"`
		}) (any, error) {
			session, err := s.session(in.ID)
			if err != nil {
				return nil, err
			}
			if in.Value.Kind() != '"' {
				return nil, invalid("The value has to be a string")
			}
			if err := session.choose(ctx, in.Setting, unquote(in.Value)); err != nil {
				return nil, err
			}
			if i := session.mode(); i >= 0 && session.Settings[i].ID == in.Setting {
				session.tellMode()
			}
			return map[string]any{"configOptions": session.state().Options}, nil
		})
	}
	if m.Method == "logout" && s.o.Logout != nil {
		return with(m, func(*yes) (any, error) { return yes{}, s.o.Logout(ctx) })
	}
	if s.o.Chats == nil {
		return nil
	}
	switch m.Method {
	case "session/load", "session/resume":
		return with(m, func(in *sessionRequest) (any, error) { return s.restore(ctx, in, m.Method == "session/load") })
	case "session/list":
		return with(m, func(in *listRequest) (any, error) { return s.list(ctx, in) })
	case "session/delete":
		return with(m, func(in *sessionID) (any, error) {
			s.close(in.ID)
			if err := s.o.Chats.Delete(ctx, s.o.Owner, in.ID); err != nil && !errors.Is(err, chat.ErrNotFound) {
				return nil, err
			}
			return yes{}, nil
		})
	case "session/set_title":
		return with(m, func(in *struct {
			sessionID
			Title string `json:"title"`
		}) (any, error) {
			return s.rename(ctx, in.ID, in.Title)
		})
	}
	return nil
}

func fail(err error) func() (any, error) {
	return func() (any, error) { return nil, err }
}

func unquote(v jsontext.Value) string {
	text, _ := jsontext.AppendUnquote(nil, v)
	return string(text)
}

// public returns the error to send to the editor.
func (s *server) public(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	if e, ok := errors.AsType[*jsonrpc.Error](err); ok {
		return e
	}
	if errors.Is(err, ErrLoginRequired) {
		return jsonrpc.Errorf(codeLogin, "Authentication required")
	}
	if ctx.Err() != nil {
		return jsonrpc.Errorf(jsonrpc.CodeCancelled, "Request cancelled")
	}
	return jsonrpc.Errorf(jsonrpc.CodeInternal, "%s", s.ui.Text(err))
}

func (s *server) initialize(m *jsonrpc.Message) func() (any, error) {
	var in initializeRequest
	if s.client != nil {
		return fail(jsonrpc.Errorf(jsonrpc.CodeInvalidRequest, "The connection is already initialized"))
	}
	if err := m.Decode(&in); err != nil {
		return fail(err)
	}
	s.client = &in.ClientCapabilities
	out := &initializeResponse{
		ProtocolVersion: protocolVersion,
		AgentInfo: &implementation{
			Name:    cmp.Or(s.agent.Name(), "agent"),
			Title:   cmp.Or(s.o.Title, s.agent.Name()),
			Version: cmp.Or(s.o.Version, "0"),
		},
		AuthMethods: []authMethod{},
	}
	c := &out.AgentCapabilities
	c.Prompt = promptCapabilities{Image: s.accepts("image/png"), Audio: s.accepts("audio/wav"), EmbeddedContext: true}
	c.MCP.HTTP, c.MCP.SSE = s.o.MCP != nil, s.o.MCP != nil
	c.Session.AdditionalDirectories, c.Session.SystemPrompt, c.Session.Close = &yes{}, &yes{}, &yes{}
	if s.o.Chats != nil {
		c.LoadSession = true
		c.Session.List, c.Session.Delete, c.Session.Title, c.Session.Resume = &yes{}, &yes{}, &yes{}, &yes{}
	}
	if s.o.Logout != nil {
		c.Auth.Logout = &yes{}
	}
	for _, l := range s.o.Logins {
		method := authMethod{ID: l.ID, Name: cmp.Or(l.Name, l.ID), Description: l.Description}
		if l.Do == nil {
			if !s.client.Auth.Terminal {
				continue
			}
			method.Type, method.Args, method.Env = "terminal", l.Args, l.Env
		}
		out.AuthMethods = append(out.AuthMethods, method)
	}
	return func() (any, error) { return out, nil }
}

// accepts reports whether the model understands files of a type.
func (s *server) accepts(mediaType string) bool {
	return slices.ContainsFunc(s.o.Accept, func(prefix string) bool { return strings.HasPrefix(mediaType, prefix) })
}

func (s *server) session(id string) (*Session, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if session := s.sessions[id]; session != nil {
		return session, nil
	}
	return nil, noSession(id)
}

func (s *server) close(id string) {
	s.mu.Lock()
	session := s.sessions[id]
	delete(s.sessions, id)
	s.mu.Unlock()
	if session != nil {
		session.close()
	}
}

// open starts a session. If c is not nil it continues that chat, and shows what
// was said if replay is set.
func (s *server) open(ctx context.Context, in *sessionRequest, c *chat.Chat, replay bool) (*Session, error) {
	for _, dir := range append([]string{in.Dir}, in.Dirs...) {
		if !filepath.IsAbs(dir) {
			return nil, invalid("Not an absolute path: %q", dir)
		}
	}
	instructions, err := in.SystemPrompt.text()
	if err != nil {
		return nil, err
	}
	servers := make([]MCPServer, len(in.MCPServers))
	for i, server := range in.MCPServers {
		if servers[i], err = server.public(); err != nil {
			return nil, err
		}
	}
	if len(servers) > 0 && s.o.MCP == nil {
		return nil, invalid("This agent cannot use MCP servers")
	}

	session := &Session{
		ID: in.SessionID, Dir: filepath.Clean(in.Dir), Dirs: in.Dirs,
		server: s, chat: c, chosen: map[string]string{}, remembered: map[string]agent.Decision{},
		calls: map[string]*shownCall{}, used: map[string]bool{}, kinds: map[string]string{},
	}
	session.ctx, session.cancel = context.WithCancel(s.ctx)
	stop := context.AfterFunc(ctx, session.cancel) // the editor may give up while the session is being opened
	ok := false
	defer func() {
		if !ok {
			session.close()
		}
	}()

	if instructions != "" {
		session.options = append(session.options, agent.Instructions(instructions))
	}
	if len(servers) > 0 {
		set, err := s.o.MCP(session.ctx, session, servers)
		if err != nil {
			return nil, err
		}
		if c, ok := set.(io.Closer); ok {
			session.Cleanup(func() { c.Close() })
		}
		session.options = append(session.options, agent.Tools(set))
	}
	if s.o.Open != nil {
		options, err := s.o.Open(session.ctx, session)
		if err != nil {
			return nil, err
		}
		session.options = append(session.options, options...)
	}
	if err := session.check(); err != nil {
		return nil, err
	}
	if c != nil {
		session.stored = true
		saved := savedIn(&c.Info)
		for id, value := range saved.Settings {
			if session.find(id, value) != nil { // the program may have changed since
				session.chosen[id] = value
			}
		}
		maps.Copy(session.kinds, saved.Kinds)
		session.replay(replay)
	}
	if !stop() {
		return nil, context.Cause(ctx)
	}
	s.mu.Lock()
	old := s.sessions[session.ID]
	s.sessions[session.ID] = session
	s.mu.Unlock()
	if ok = true; old != nil { // loaded twice at the same time
		old.close()
	}
	return session, nil
}

func (p *systemPrompt) text() (string, error) {
	if p == nil {
		return "", nil
	}
	if p.Mode != "append" {
		return "", invalid("The mode %q of the system prompt is not supported", p.Mode)
	}
	var texts []string
	for _, b := range p.Content {
		if b.Type != "text" {
			return "", invalid("The system prompt can only contain text")
		}
		texts = append(texts, b.Text)
	}
	return strings.Join(texts, "\n\n"), nil
}

func (m *mcpServer) public() (MCPServer, error) {
	out := MCPServer{Name: m.Name, Command: m.Command, URL: m.URL, SSE: m.Type == "sse"}
	switch m.Type {
	case "", "stdio":
		if m.Command == "" {
			return out, invalid("The MCP server %s has no command", m.Name)
		}
		out.URL = ""
	case "http", "sse":
		if m.URL == "" {
			return out, invalid("The MCP server %s has no URL", m.Name)
		}
		out.Command = ""
	default:
		return out, invalid("The MCP server %s has the unknown type %q", m.Name, m.Type)
	}
	if m.Args != nil {
		out.Args = *m.Args
	}
	out.Env, out.Header = toMap(m.Env), toMap(m.Headers)
	return out, nil
}

func toMap(list *[]nameValue) map[string]string {
	if list == nil || len(*list) == 0 {
		return nil
	}
	m := map[string]string{}
	for _, v := range *list {
		m[v.Name] = v.Value
	}
	return m
}

// restore opens a session that was kept, and shows what was said if replay is set.
func (s *server) restore(ctx context.Context, in *sessionRequest, replay bool) (any, error) {
	if !filepath.IsAbs(in.Dir) {
		return nil, invalid("Not an absolute path: %q", in.Dir)
	}
	s.close(in.SessionID) // it may still be open and about to save something
	c, err := s.load(ctx, in.SessionID)
	if err != nil {
		return nil, err
	}
	if dir := savedIn(&c.Info).Dir; dir != filepath.Clean(in.Dir) {
		return nil, invalid("The session belongs to the directory %s", dir)
	}
	session, err := s.open(ctx, in, c, replay)
	if err != nil {
		return nil, err
	}
	return jsonrpc.Reply{Result: session.state(), Then: session.announce}, nil
}

// load returns the chat of a session. Chats that others have made have no
// directory, and are not sessions.
func (s *server) load(ctx context.Context, id string) (*chat.Chat, error) {
	if id == "" || len(id) > 256 {
		return nil, noSession(id)
	}
	c, err := s.o.Chats.Load(ctx, s.o.Owner, id)
	if errors.Is(err, chat.ErrNotFound) || err == nil && savedIn(&c.Info).Dir == "" {
		return nil, noSession(id)
	}
	return c, err
}

type listRequest struct {
	Dir    string `json:"cwd"`
	Cursor string `json:"cursor"`
}

type listResponse struct {
	Sessions []sessionInfo `json:"sessions"`
	Next     string        `json:"nextCursor,omitzero"`
}

const (
	pageSize   = 100
	cursorTime = time.RFC3339Nano
)

func (s *server) list(ctx context.Context, in *listRequest) (any, error) {
	if in.Dir != "" {
		if !filepath.IsAbs(in.Dir) {
			return nil, invalid("Not an absolute path: %q", in.Dir)
		}
		in.Dir = filepath.Clean(in.Dir)
	}
	// A cursor is the place of the last session that was sent.
	var after time.Time
	var afterID string
	if in.Cursor != "" {
		data, err := base64.RawURLEncoding.DecodeString(in.Cursor)
		text, id, _ := strings.Cut(string(data), " ")
		if err == nil {
			after, err = time.Parse(cursorTime, text)
		}
		if afterID = id; err != nil {
			return nil, invalid("The cursor is invalid")
		}
	}
	chats, err := s.o.Chats.List(ctx, s.o.Owner)
	if err != nil {
		return nil, err
	}
	order := func(a, b chat.Info) int { return cmp.Or(b.Updated.Compare(a.Updated), strings.Compare(b.ID, a.ID)) }
	slices.SortFunc(chats, order)
	out := &listResponse{Sessions: []sessionInfo{}}
	for _, c := range chats {
		saved := savedIn(&c)
		if saved.Dir == "" || in.Dir != "" && saved.Dir != in.Dir || in.Cursor != "" && order(c, chat.Info{ID: afterID, Updated: after}) <= 0 {
			continue
		}
		if len(out.Sessions) == pageSize {
			last := out.Sessions[pageSize-1]
			out.Next = base64.RawURLEncoding.EncodeToString([]byte(last.Updated + " " + last.ID))
			break
		}
		out.Sessions = append(out.Sessions, sessionInfo{
			ID: c.ID, Dir: saved.Dir, Dirs: saved.Dirs, Title: c.Title, Updated: c.Updated.UTC().Format(cursorTime),
		})
	}
	return out, nil
}

func (s *server) rename(ctx context.Context, id, title string) (any, error) {
	title = oneLine(title, 200)
	if title == "" {
		return nil, invalid("The title is empty")
	}
	if session, err := s.session(id); err == nil && session.retitle(title) {
		return map[string]string{"title": title}, nil
	}
	if _, err := s.load(ctx, id); err != nil {
		return nil, err
	}
	if err := s.o.Chats.Update(ctx, s.o.Owner, id, func(i *chat.Info) error { i.Title = title; return nil }); err != nil {
		return nil, err
	}
	return map[string]string{"title": title}, nil
}

// oneLine makes a short line out of a text.
func oneLine(s string, limit int) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > limit {
		s = strings.TrimSpace(string(r[:limit-1])) + "…"
	}
	return s
}

// prompt answers a message of the user.
func (s *server) prompt(ctx context.Context, m *jsonrpc.Message) func() (any, error) {
	var in struct {
		sessionID
		Prompt []block `json:"prompt"`
	}
	if err := m.Decode(&in); err != nil {
		return fail(err)
	}
	session, err := s.session(in.ID)
	if err != nil {
		return fail(err)
	}
	content := make([]llm.Content, 0, len(in.Prompt))
	for _, b := range in.Prompt {
		c, err := b.content()
		if err != nil {
			return fail(err)
		}
		if f, ok := c.(*llm.File); ok && !f.IsText() && !s.accepts(f.MediaType) {
			return fail(invalid("Files of the type %s are not supported", f.MediaType))
		}
		if c != llm.Text("") {
			content = append(content, c)
		}
	}
	if len(content) == 0 {
		return fail(invalid("The prompt is empty"))
	}
	// The turn begins here, so that a cancellation behind this message finds it.
	ctx, end, err := session.begin(ctx)
	if err != nil {
		return fail(err)
	}
	return func() (any, error) {
		defer end()
		t := &turn{Session: session, ctx: ctx}
		reason, err := t.run(content)
		if err != nil {
			return nil, fmt.Errorf("session %s: %w", session.ID, err)
		}
		return map[string]string{"stopReason": reason}, nil
	}
}
