package mcp

import (
	"cmp"
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"net/http"
	"sync"
	"time"
	"uuid"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Service is an MCP server that offers tools to other programs. It is an
// http.Handler, and Run serves a single client over stdin and stdout.
//
// An agent becomes a tool with its method Tool. If the client wants to know
// about the progress, it is told which tools the agent calls:
//
//	&mcp.Service{Name: "research", Tools: researcher.Tool("research", "Answers questions.")}
//
// Clients also get the results of a tool as structured content if it has the
// option tool.ShowReturns and returns a struct or a map. They are told that a
// tool only reads if its Kind is harmless; use [Annotate] to say more. Tools that
// wait for a person's approval or for a result from elsewhere cannot be offered,
// since a call cannot be continued later. Calls that a client makes at the same
// time run at the same time, even if a tool is marked as exclusive.
//
// The service lets everyone in. Wrap it with the function RequireBearerToken of
// github.com/modelcontextprotocol/go-sdk/auth, or with middleware of your own,
// and use [RequestFrom] in tools to see who is calling.
//
// Do not change the fields after the first use.
type Service struct {
	Name    string // the default is "dachs"
	Version string
	// Instructions tell the client's model how to use the tools.
	Instructions string
	// Tools is asked for every request, so tools can depend on the client.
	Tools tool.Set

	// Progress describes what an agent is doing, or returns "" for events that
	// are of no interest. The default mentions calls of tools.
	Progress func(ev agent.Event) string
	// OnError gets the errors of tools that are not meant for a model. The
	// client is only told that something went wrong.
	OnError func(ctx context.Context, tool string, err error)

	// AskClient lets tools send requests to the client, for [ClientModel] or to
	// ask the user with the method Elicit of the session. For that the service
	// has to use the version 2025-11-25 of the protocol, and keeps sessions when
	// it is used over HTTP.
	AskClient bool
	// HTTP replaces the options for HTTP. By default there are no sessions, so
	// requests can go to any instance of the program, but clients that use a
	// version of the protocol before 2026-07-28 cannot cancel their calls. With
	// AskClient, a session ends after an hour without requests.
	HTTP *sdk.StreamableHTTPOptions
	// Setup is called once with the server of the SDK, to add resources, prompts
	// and what else it can do.
	Setup func(s *sdk.Server)

	once    sync.Once
	server  *sdk.Server
	handler http.Handler
}

// Run serves a client over a transport until it disconnects or ctx ends. With
// nil it uses stdin and stdout; the program must then write nothing else to
// stdout.
func (s *Service) Run(ctx context.Context, t sdk.Transport) error {
	s.once.Do(s.init)
	if t == nil {
		t = &sdk.StdioTransport{}
	}
	return s.server.Run(ctx, t)
}

// ServeHTTP implements http.Handler.
func (s *Service) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.once.Do(s.init)
	s.handler.ServeHTTP(w, r)
}

func (s *Service) init() {
	o := &sdk.ServerOptions{
		Instructions: s.Instructions,
		// Clients are not told about changes, so newer ones have to ask again.
		Capabilities: &sdk.ServerCapabilities{Logging: &sdk.LoggingCapabilities{}, Tools: &sdk.ToolCapabilities{}},
	}
	web := &sdk.StreamableHTTPOptions{Stateless: true, PropagateRequestCancellation: true}
	if s.AskClient {
		web = &sdk.StreamableHTTPOptions{SessionTimeout: time.Hour}
		for _, v := range sdk.SupportedProtocolVersions() {
			if v < modernVersion {
				o.SupportedProtocolVersions = append(o.SupportedProtocolVersions, v)
			}
		}
	}
	s.server = sdk.NewServer(&sdk.Implementation{Name: cmp.Or(s.Name, "dachs"), Version: cmp.Or(s.Version, "1")}, o)
	if s.Setup != nil {
		s.Setup(s.server)
	}
	s.server.AddReceivingMiddleware(s.middleware)
	s.handler = sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return s.server }, cmp.Or(s.HTTP, web))
}

// middleware answers for the tools of the service. Those added in Setup are
// left to the SDK.
func (s *Service) middleware(next sdk.MethodHandler) sdk.MethodHandler {
	return func(ctx context.Context, method string, req sdk.Request) (sdk.Result, error) {
		switch req := req.(type) {
		case *sdk.ListToolsRequest:
			res, err := next(ctx, method, req)
			list, ok := res.(*sdk.ListToolsResult)
			if err != nil || !ok || req.Params != nil && req.Params.Cursor != "" {
				return res, err
			}
			tools, err := s.tools(ctx)
			if err != nil {
				return nil, s.internal(ctx, "", err)
			}
			var own []*sdk.Tool
			for _, t := range tools {
				d, err := describe(t)
				if err != nil {
					return nil, s.internal(ctx, t.Name, err)
				}
				own = append(own, d)
			}
			list.Tools = append(own, list.Tools...)
			return list, nil
		case *sdk.CallToolRequest:
			ctx = context.WithValue(ctx, requestKey{}, req)
			tools, err := s.tools(ctx)
			if err != nil {
				return nil, s.internal(ctx, req.Params.Name, err)
			}
			for _, t := range tools {
				if t.Name == req.Params.Name {
					return s.call(ctx, t, req)
				}
			}
		}
		return next(ctx, method, req)
	}
}

// internal reports an error to the application and returns another one for the
// client, which should not learn about the insides of the program.
func (s *Service) internal(ctx context.Context, name string, err error) error {
	if s.OnError != nil {
		s.OnError(ctx, name, err)
	}
	return errors.New("internal error")
}

func (s *Service) tools(ctx context.Context) ([]tool.Tool, error) {
	if s.Tools == nil {
		return nil, nil
	}
	all, err := s.Tools.Tools(ctx)
	if err != nil {
		return nil, err
	}
	var tools []tool.Tool
	for _, t := range all {
		if err := t.Err(); err != nil {
			return nil, err
		}
		if t.Prepare != nil {
			keep, err := t.Prepare(ctx, &t)
			if err != nil {
				return nil, fmt.Errorf("tool %s: %w", t.Name, err)
			}
			if !keep {
				continue
			}
		}
		if t.Approval || t.External {
			return nil, llm.Unsupportedf("tools that need approval or are external in an MCP service (%s)", t.Name)
		}
		tools = append(tools, t)
	}
	return tools, nil
}

// Annotate sets the hints that the clients of a [Service] get about a tool. They
// replace the one that follows from its Kind.
func Annotate(a sdk.ToolAnnotations) tool.Option {
	return func(t *tool.Tool) {
		d := sdk.Tool{}
		if known := ToolOf(*t); known != nil {
			d = *known
		}
		d.Annotations = &a
		tool.Meta(toolKey, &d)(t)
	}
}

// describe returns the tool as clients see it.
func describe(t tool.Tool) (*sdk.Tool, error) {
	parameters := t.Parameters
	if parameters == nil {
		parameters = jsonschema.Object()
	}
	in, err := jsonx.Marshal(parameters)
	if err != nil {
		return nil, fmt.Errorf("tool %s: %w", t.Name, err)
	}
	d := &sdk.Tool{Name: t.Name, Description: t.Description, InputSchema: json.RawMessage(in)}
	if known := ToolOf(t); known != nil { // annotated, or from another server
		d.Title, d.Annotations, d.Icons = known.Title, known.Annotations, known.Icons
	}
	if d.Annotations == nil && t.Kind.Harmless() {
		d.Annotations = &sdk.ToolAnnotations{ReadOnlyHint: true}
	}
	if structured(t) {
		out, err := jsonx.Marshal(t.Returns)
		if err != nil {
			return nil, fmt.Errorf("tool %s: %w", t.Name, err)
		}
		d.OutputSchema = json.RawMessage(out)
	}
	return d, nil
}

// structured reports whether a tool promises to return objects. Without
// ShowReturns the schema is not reliable, for example if the function returns a
// tool.Result.
func structured(t tool.Tool) bool { return t.ShowReturns && t.Returns != nil && t.Returns.Is("object") }

func (s *Service) call(ctx context.Context, t tool.Tool, req *sdk.CallToolRequest) (*sdk.CallToolResult, error) {
	value, err := s.perform(ctx, t, string(req.Params.Arguments))
	if err == nil {
		var res *sdk.CallToolResult
		if res, err = callResult(t, value); err == nil {
			return res, nil
		}
	}
	message := ""
	if retry, ok := errors.AsType[*llm.RetryError](err); ok {
		message = retry.Message
	} else if failure, ok := errors.AsType[*llm.FailureError](err); ok {
		message = failure.Message
	} else if ctx.Err() != nil {
		return nil, ctx.Err() // nobody is waiting any more
	} else {
		s.internal(ctx, t.Name, err)
		message = "The tool failed because of an internal error."
	}
	return &sdk.CallToolResult{IsError: true, Content: []sdk.Content{&sdk.TextContent{Text: message}}}, nil
}

func (s *Service) perform(ctx context.Context, t tool.Tool, written string) (any, error) {
	args, err := t.Validate(ctx, written)
	if err != nil {
		return nil, err
	}
	ctx = tool.WithCall(ctx, tool.Call{ID: uuid.NewV7().String(), Tool: t.Name, Attempt: 1})
	if RequestFrom(ctx).Params.GetProgressToken() != nil {
		ctx = context.WithValue(ctx, progressKey{}, &progress{last: -1})
		ctx = agent.Override(ctx, agent.OnEvent(s.report))
	}
	if t.Timeout <= 0 {
		return t.Handler(ctx, args)
	}
	limited, cancel := context.WithTimeout(ctx, t.Timeout)
	defer cancel()
	value, err := t.Handler(limited, args)
	if err != nil && limited.Err() != nil && ctx.Err() == nil {
		return nil, llm.Failf("The call took longer than %v.", t.Timeout)
	}
	return value, err
}

// report tells the client what an agent called by one of the tools is doing.
func (s *Service) report(ctx context.Context, ev agent.Event) {
	if agent.RunFrom(ctx).Parent() != nil {
		return // the outermost run gets it, too, and in the right order
	}
	for {
		n, ok := ev.(*agent.Nested)
		if !ok {
			break
		}
		ev = n.Event
	}
	message := ""
	if s.Progress != nil {
		message = s.Progress(ev)
	} else if started, ok := ev.(*agent.ToolStarted); ok {
		message = "Calling " + started.Tool
	}
	if message != "" {
		_ = ReportProgress(ctx, 0, 0, message) // the call matters more than the news about it
	}
}

func callResult(t tool.Tool, value any) (*sdk.CallToolResult, error) {
	r, text, err := tool.Render(value)
	if err != nil {
		return nil, err
	}
	res := &sdk.CallToolResult{IsError: r.Failed, Content: []sdk.Content{&sdk.TextContent{Text: text}}}
	if structured(t) && !r.Failed {
		object := jsontext.Value(text)
		if !object.IsValid() || object.Kind() != '{' {
			return nil, fmt.Errorf("tool %s should return an object, but has returned %T", t.Name, r.Value)
		}
		res.StructuredContent = json.RawMessage(object)
	}
	for _, f := range r.Files {
		res.Content = append(res.Content, fileContent(f))
	}
	return res, nil
}

func fileContent(f *llm.File) sdk.Content {
	if c, err := mediaContent(f); err == nil {
		return c
	}
	if len(f.Data) == 0 && f.URL != "" {
		return &sdk.ResourceLink{URI: f.URL, Name: cmp.Or(f.Name, f.URL), MIMEType: f.MediaType}
	}
	r := &sdk.ResourceContents{URI: "file:///" + f.Label(), MIMEType: f.MediaType}
	if f.IsText() {
		r.Text = string(f.Data)
	} else {
		r.Blob = f.Data
	}
	return &sdk.EmbeddedResource{Resource: r}
}

type requestKey struct{}

// RequestFrom returns the request that a tool of a [Service] is answering, or
// nil elsewhere. It has the headers and the identity of the client, and the
// session, with which a tool can write log messages or ask the user.
func RequestFrom(ctx context.Context) *sdk.CallToolRequest {
	r, _ := ctx.Value(requestKey{}).(*sdk.CallToolRequest)
	return r
}

type progressKey struct{}

// progress makes sure that the numbers a client sees only increase.
type progress struct {
	mu   sync.Mutex
	last float64
}

// ReportProgress tells the client of a [Service] how far a tool is. total is 0
// if it is unknown. If done is not more than what was reported before, for
// example because it is 0, the number is increased by one. Nothing happens if
// the client did not ask for it, or if the tool was not called by one.
func ReportProgress(ctx context.Context, done, total float64, message string) error {
	p, _ := ctx.Value(progressKey{}).(*progress)
	req := RequestFrom(ctx)
	if p == nil || req == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if done <= p.last {
		done = p.last + 1
	}
	p.last = done
	return req.Session.NotifyProgress(ctx, &sdk.ProgressNotificationParams{
		ProgressToken: req.Params.GetProgressToken(), Progress: done, Total: total, Message: message,
	})
}
