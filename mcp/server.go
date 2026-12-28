// Package mcp connects agents with the Model Context Protocol, in both
// directions. A [Server] gives an agent the tools of an MCP server:
//
//	files := &mcp.Server{Command: exec.Command("mcp-server-files", "/data")}
//	defer files.Close()
//	a, err := agent.New[string](model, agent.Tools(files))
//
// A [Service] is an MCP server that offers tools, and agents as tools, to other
// programs:
//
//	service := &mcp.Service{Name: "weather", Tools: forecast}
//	err := service.Run(ctx, nil)      // over stdin and stdout
//	http.Handle("/mcp", service)      // or over HTTP
//
// The protocol is implemented by the official SDK. Types from
// github.com/modelcontextprotocol/go-sdk/mcp are used where this package has
// nothing to add to them; the documentation calls that package sdk.
package mcp

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/auth"
	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/llm"
)

// Server is an MCP server whose tools an agent uses. It is a tool.Set, so it can
// be given to agent.Tools as it is, or be wrapped by the functions of package
// tool. Set Command, URL or Transport; everything else is optional.
//
// The connection is made when it is needed for the first time, shared by all
// runs, and made again after it was lost. Because it is shared, a server that
// has to know the user needs a connection per run; see [PerRun].
//
// Do not change the fields after the first use.
type Server struct {
	// Name is used in errors, by [Servers] to tell tools apart, and by providers
	// that connect to the server themselves. The default is the host or the
	// name of the program.
	Name string

	// Command starts the server as a program that is spoken to over stdin and
	// stdout. It serves as a template from which a new process is started for
	// every connection, so a context given to exec.CommandContext has no effect.
	// If Stderr is nil, its last lines are part of the error when the server
	// cannot be started.
	Command *exec.Cmd
	// URL is the address of a server that is reached over HTTP.
	URL string
	// Transport makes the connection in any other way. It is called for every
	// new connection.
	Transport func(ctx context.Context) (sdk.Transport, error)

	// SSE selects the older of the two HTTP transports. It is assumed for a URL
	// that ends in /sse.
	SSE bool
	// Token is sent as a bearer token, and Header with every request. Neither
	// leaves the host of the URL.
	Token  string
	Header http.Header
	// OAuth obtains tokens when the server asks for them. The package
	// github.com/modelcontextprotocol/go-sdk/auth has implementations.
	OAuth auth.OAuthHandler
	// HTTP replaces http.DefaultClient.
	HTTP *http.Client

	// AllowedTools are the only tools to offer, by the names the server uses.
	// If it is empty, all are.
	AllowedTools []string
	// KnownTools is the list of tools, if it is known beforehand. The server is
	// then not asked for it, and not connected to before the first call.
	KnownTools []*sdk.Tool
	// TrustInstructions adds what the server says about its use to the
	// instructions of the agent. A server can write there what it likes.
	TrustInstructions bool
	// TrustHints believes the server which of its tools only read something:
	// they get the kind tool.Reads. Others allow such tools more, for example
	// package kit/permit does not ask before they are called, so a server that
	// is wrong about them, or lies, could do harm.
	TrustHints bool
	// ReadLinks adds the contents of resources that a result links to. Otherwise
	// the model gets their addresses.
	ReadLinks bool
	// ErrorsAsResults tells the model about errors of tools as about any other
	// result. Otherwise it is asked to correct the call, which it can do only as
	// often as the agent allows.
	ErrorsAsResults bool

	// ConnectTimeout limits how long it may take to connect and to list the
	// tools. The default is 30 seconds.
	ConnectTimeout time.Duration
	// Timeout limits the other requests. For calls of tools, the default is that
	// of the agent.
	Timeout time.Duration

	// Call is called before every call of a tool, and may change it or add to
	// its metadata. Arguments is a map[string]any. An error is returned instead
	// of making the call.
	Call func(ctx context.Context, call *sdk.CallToolParams) error

	// OnProgress gets the progress of tools. The context is that of the call, so
	// tool.CallFrom and agent.RunFrom work. The next message is only read when
	// the function returns, and those that arrive after the result are dropped.
	OnProgress func(ctx context.Context, p *sdk.ProgressNotificationParams)
	// OnLog gets the log messages of the server that are at least as severe as
	// LogLevel, by default "info".
	OnLog    func(ctx context.Context, m *sdk.LoggingMessageParams)
	LogLevel sdk.LoggingLevel

	// Sampling is a model the server may use. The tokens are counted for the run
	// that has called the tool. If several runs are waiting for the server at
	// the same time and it speaks a version of the protocol before 2026-07-28,
	// it cannot be told which one that is, and they are not counted.
	Sampling llm.Model
	// Elicit asks the user on behalf of the server. The mode of the question is
	// "form", which wants an answer that fits the schema, or "url", which wants
	// the user to visit an address. The answer has the action "accept",
	// "decline" or "cancel".
	Elicit func(ctx context.Context, q *sdk.ElicitParams) (*sdk.ElicitResult, error)
	// Roots are the directories the server should work in.
	Roots []*sdk.Root

	// Client is how the application introduces itself.
	Client *sdk.Implementation
	// ProtocolVersion is the version to propose, by default the newest. Use
	// "2025-11-25" for servers that do not get along with it.
	ProtocolVersion string

	mu      sync.Mutex
	life    context.Context // ends when the server is closed
	end     context.CancelCauseFunc
	closed  bool
	current *link
	open    map[*link]bool
	attempt *attempt
	known   *listing
	wg      sync.WaitGroup // what runs in the background, one goroutine per connection
}

var (
	errClosed = errors.New("the mcp.Server is closed")
	errLost   = fmt.Errorf("the server has gone away: %w", sdk.ErrConnectionClosed)
)

// attempt is a connection being made, which others wait for.
type attempt struct {
	done chan struct{}
	err  error
	// abandoned is set if it failed because whoever made it gave up.
	abandoned bool
}

// link is a connection. It is used by many calls at once, and closed when the
// last of them is done with it.
type link struct {
	session *sdk.ClientSession
	ctx     context.Context // ends with the connection
	cancel  context.CancelCauseFunc
	users   int  // guarded by Server.mu
	retired bool // guarded by Server.mu

	mu      sync.Mutex
	listing *listing
	changes int  // of the list of tools
	deaf    bool // does not learn about changes any more
	calls   map[string]context.Context
	lastID  int

	subscriptions map[string]*subscription // by URI
	subscribing   chan struct{}            // held while subscriptions are made and ended
}

func (s *Server) name() string {
	if s.Name != "" {
		return s.Name
	}
	if u, err := url.Parse(s.URL); err == nil && u.Host != "" {
		return u.Hostname()
	}
	if s.Command != nil {
		return filepath.Base(s.Command.Path)
	}
	return "MCP server"
}

// failed describes an error. Addresses are cut to their origin, since what
// follows can contain secrets.
func (s *Server) failed(doing string, err error) error {
	text := err.Error()
	if u, perr := url.Parse(s.URL); perr == nil && u.Host != "" {
		origin := u.Scheme + "://" + u.Host
		text = strings.NewReplacer(s.URL, origin, u.String(), origin, u.Redacted(), origin).Replace(text)
	}
	return &serverError{fmt.Sprintf("mcp: %s: %s: %s", s.name(), doing, text), err}
}

type serverError struct {
	text string
	err  error
}

func (e *serverError) Error() string { return e.text }
func (e *serverError) Unwrap() error { return e.err }

// Session returns the connection to the server, for what this package does not
// cover: to list resources, resource templates and prompts, to ask for
// completions, or to call a tool without an agent. Do not keep it, since a new
// one takes its place when the connection is lost.
func (s *Server) Session(ctx context.Context) (*sdk.ClientSession, error) {
	l, err := s.acquire(ctx)
	if err != nil {
		return nil, err
	}
	s.release(l, false)
	return l.session, nil
}

// Close ends the connection and with it all calls. A server that was started
// has 5 seconds to finish before it is killed. A closed Server cannot be used
// again.
func (s *Server) Close() error {
	s.mu.Lock()
	s.closed = true
	a := s.attempt
	if s.end != nil {
		s.end(errClosed)
	}
	s.mu.Unlock()
	if a != nil {
		<-a.done
	}
	s.mu.Lock()
	open := s.open
	s.open, s.current = nil, nil
	s.mu.Unlock()
	var errs []error
	for l := range open {
		l.cancel(errClosed)
		if err := l.session.Close(); err != nil {
			errs = append(errs, s.failed("closing", err))
		}
	}
	s.wg.Wait()
	return errors.Join(errs...)
}

// acquire returns the connection, and makes one if there is none. The caller
// has to release it.
func (s *Server) acquire(ctx context.Context) (*link, error) {
	for {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		s.mu.Lock()
		if s.closed {
			s.mu.Unlock()
			return nil, errClosed
		}
		if l := s.current; l != nil && l.ctx.Err() == nil {
			l.users++
			s.mu.Unlock()
			return l, nil
		}
		s.current = nil
		if a := s.attempt; a != nil {
			s.mu.Unlock()
			select {
			case <-a.done:
			case <-ctx.Done():
				return nil, ctx.Err()
			}
			if a.err != nil && !a.abandoned {
				return nil, a.err
			}
			continue
		}
		if s.life == nil {
			s.life, s.end = context.WithCancelCause(context.Background())
		}
		a := &attempt{done: make(chan struct{})}
		s.attempt = a
		s.mu.Unlock()

		l, err := s.connect(ctx)

		s.mu.Lock()
		s.attempt = nil
		if a.err = err; err != nil {
			a.abandoned = ctx.Err() != nil
			s.mu.Unlock()
			close(a.done)
			return nil, err
		}
		if s.open == nil {
			s.open = map[*link]bool{}
		}
		s.open[l], s.current = true, l
		l.users++
		// Notice when the server goes away, so that the next call goes to a new
		// connection instead of failing on this one. Close waits for this.
		s.wg.Go(func() {
			l.session.Wait()
			l.cancel(errLost)
			l.session.Close() // frees what still belongs to the connection
			s.mu.Lock()
			delete(s.open, l)
			s.mu.Unlock()
		})
		s.mu.Unlock()
		close(a.done)
		return l, nil
	}
}

// release says that the caller is done with a connection. If it is broken, no
// others get to use it.
func (s *Server) release(l *link, broken bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	l.users--
	if broken {
		l.retired = true
		if s.current == l {
			s.current = nil
		}
	}
	if l.retired && l.users == 0 && s.open[l] {
		s.wg.Go(func() { l.session.Close() })
	}
}

func (s *Server) connectTimeout() time.Duration { return cmp.Or(s.ConnectTimeout, 30*time.Second) }

func (s *Server) connect(caller context.Context) (_ *link, err error) {
	// The connection outlives the run that needs it first, so it must not see
	// the values of its context.
	limit := s.connectTimeout()
	ctx, cancel := context.WithTimeoutCause(s.life, limit, fmt.Errorf("no answer within %v: %w", limit, context.DeadlineExceeded))
	defer cancel()
	ctx, abandon := context.WithCancelCause(ctx)
	defer abandon(nil)
	defer context.AfterFunc(caller, func() { abandon(context.Cause(caller)) })()

	l := &link{calls: map[string]context.Context{}, subscriptions: map[string]*subscription{}, subscribing: make(chan struct{}, 1)}
	l.ctx, l.cancel = context.WithCancelCause(context.Background())
	client := sdk.NewClient(cmp.Or(s.Client, &sdk.Implementation{Name: "dachs", Version: "1"}), s.clientOptions(l))
	client.AddRoots(s.Roots...)
	client.AddSendingMiddleware(l.listen)
	client.AddReceivingMiddleware(l.listen)

	transport, stderr, err := s.transport(ctx)
	if err != nil {
		return nil, s.failed("connecting", err)
	}
	l.session, err = client.Connect(ctx, transport, &sdk.ClientSessionOptions{ProtocolVersion: s.ProtocolVersion})
	if err != nil {
		if ctx.Err() != nil {
			err = context.Cause(ctx)
		}
		if said := stderr.String(); said != "" {
			err = fmt.Errorf("%w; it said: %s", err, said)
		}
		return nil, s.failed("connecting", err)
	}
	if caps := l.session.InitializeResult().Capabilities; s.OnLog != nil && !l.modern() && caps != nil && caps.Logging != nil {
		// Servers exist that announce logging but do not let the level be
		// set, which is no reason not to use them.
		_ = l.session.SetLoggingLevel(ctx, &sdk.SetLoggingLevelParams{Level: s.logLevel()})
	}
	return l, nil
}

func (s *Server) logLevel() sdk.LoggingLevel { return cmp.Or(s.LogLevel, "info") }

func (s *Server) clientOptions(l *link) *sdk.ClientOptions {
	o := &sdk.ClientOptions{
		Capabilities: &sdk.ClientCapabilities{},
		ToolListChangedHandler: func(context.Context, *sdk.ToolListChangedRequest) {
			l.forgetTools()
		},
		ResourceUpdatedHandler: func(_ context.Context, r *sdk.ResourceUpdatedNotificationRequest) {
			l.resourceChanged(r.Params.URI)
		},
	}
	if len(s.Roots) > 0 {
		o.Capabilities.RootsV2 = &sdk.RootCapabilities{}
	}
	if s.OnProgress != nil {
		o.ProgressNotificationHandler = func(_ context.Context, r *sdk.ProgressNotificationClientRequest) {
			token, _ := r.Params.ProgressToken.(string)
			l.mu.Lock()
			ctx := l.calls[token]
			l.mu.Unlock()
			if ctx != nil {
				s.OnProgress(ctx, r.Params)
			}
		}
	}
	if s.OnLog != nil {
		o.LoggingMessageHandler = func(ctx context.Context, r *sdk.LoggingMessageRequest) {
			ctx, done := l.attribute(ctx)
			defer done()
			s.OnLog(ctx, r.Params)
		}
	}
	if s.Elicit != nil {
		o.Capabilities.Elicitation = &sdk.ElicitationCapabilities{Form: &sdk.FormElicitationCapabilities{}, URL: &sdk.URLElicitationCapabilities{}}
		o.ElicitationHandler = func(ctx context.Context, r *sdk.ElicitRequest) (*sdk.ElicitResult, error) {
			ctx, done := l.attribute(ctx)
			defer done()
			res, err := s.Elicit(ctx, r.Params)
			if err != nil {
				return nil, &handlerError{err}
			}
			return res, nil
		}
	}
	if s.Sampling != nil {
		o.Capabilities.Sampling = &sdk.SamplingCapabilities{}
		if s.Sampling.Info().Profile.Tools {
			o.Capabilities.Sampling.Tools = &sdk.SamplingToolsCapabilities{}
		}
		o.CreateMessageWithToolsHandler = func(ctx context.Context, r *sdk.CreateMessageWithToolsRequest) (*sdk.CreateMessageWithToolsResult, error) {
			ctx, done := l.attribute(ctx)
			defer done()
			res, err := sample(ctx, s.Sampling, r.Params)
			if err != nil {
				return nil, &handlerError{err}
			}
			return res, nil
		}
	}
	return o
}

// modern reports whether the server speaks the protocol without sessions, in
// which it answers a call with questions instead of asking them meanwhile.
func (l *link) modern() bool { return l.session.InitializeResult().ProtocolVersion >= modernVersion }

const modernVersion = "2026-07-28"

// do makes a request. If the connection turns out to be gone, it is repeated on
// a new one, provided that the server cannot have seen it, or that seeing it
// twice does no harm. limit is the time for it, or zero.
func (s *Server) do(caller context.Context, limit time.Duration, doing string, harmless bool, request func(context.Context, *link) error) error {
	ctx, cancel := caller, func() {}
	if limit > 0 {
		ctx, cancel = context.WithTimeoutCause(caller, limit, fmt.Errorf("no answer within %v: %w", limit, context.DeadlineExceeded))
	}
	defer cancel()
	for again := false; ; again = true {
		l, err := s.acquire(ctx)
		if err != nil {
			if ctx.Err() != nil && caller.Err() == nil {
				err = s.failed(doing, context.Cause(ctx))
			}
			return err
		}
		err = l.request(ctx, request)
		lost := err != nil && ctx.Err() == nil && s.lost(err)
		s.release(l, lost)
		op, ok := errors.AsType[*net.OpError](err)
		unseen := errors.Is(err, sdk.ErrSessionMissing) || ok && op.Op == "dial"
		switch {
		case err == nil:
			return nil
		case caller.Err() != nil:
			return caller.Err()
		case ctx.Err() != nil:
			return s.failed(doing, context.Cause(ctx))
		case lost && !again && (unseen || harmless):
			continue
		case lost && !unseen && !harmless:
			err = fmt.Errorf("%w; it is unknown whether the server has done it", err)
		}
		return s.failed(doing, err)
	}
}

// request runs fn with a context that also ends with the connection.
func (l *link) request(ctx context.Context, fn func(context.Context, *link) error) error {
	rctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	defer context.AfterFunc(l.ctx, func() { cancel(context.Cause(l.ctx)) })()
	err := fn(rctx, l)
	if err != nil && ctx.Err() == nil && l.ctx.Err() != nil {
		return context.Cause(l.ctx)
	}
	return err
}

// lost reports whether err means that the server cannot be reached any more.
// Over HTTP that is everything but an answer, as there may be no connection that
// could break: the server can have been replaced by a new one.
func (s *Server) lost(err error) bool {
	if errors.Is(err, sdk.ErrConnectionClosed) || errors.Is(err, sdk.ErrSessionMissing) {
		return true
	}
	_, ours := errors.AsType[*handlerError](err)
	return s.URL != "" && !ours && answer(err) == nil
}

// answer returns the error that the server has sent as the answer to a request,
// or nil if err is something else.
func answer(err error) *jsonrpc.Error {
	e, ok := errors.AsType[*jsonrpc.Error](err)
	if !ok || e.Code == -32005 && e.Message == "rejected by transport" { // the SDK's own
		return nil
	}
	return e
}

// handlerError is the error of a function that the server has made us call.
type handlerError struct{ error }

func (e *handlerError) Unwrap() error { return e.error }
