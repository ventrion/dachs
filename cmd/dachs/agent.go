package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/ventrion/dachs/a2a"
	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/kit/codemode"
	"github.com/ventrion/dachs/kit/coder"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/kit/convert"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/kit/guard"
	"github.com/ventrion/dachs/kit/permit"
	"github.com/ventrion/dachs/kit/plan"
	online "github.com/ventrion/dachs/kit/web"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/mcp"
	"github.com/ventrion/dachs/pricing"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/spec/full"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
	"github.com/ventrion/dachs/ui/term"
	"github.com/ventrion/dachs/ui/web"
	"github.com/ventrion/dachs/workspace"
	"github.com/ventrion/dachs/yaml"
)

var now = time.Now

// assistant is what the flags describe.
type assistant struct {
	options     []agent.Option
	name        string
	description string
	structured  bool // the output is not text
	model       llm.Model
	mode        permit.Mode
	modeOf      func() permit.Mode // the default returns mode
	close       func() error
}

func (c *command) store(name string) store.Store {
	return store.Dir(filepath.Join(c.data, name))
}

func (c *command) chats() *chat.Store { return &chat.Store{Data: c.store("chats")} }

func (c *command) workspace() workspace.Workspace {
	if c.space != nil {
		return c.space
	}
	local := workspace.Local{Dir: c.dir}
	if c.sandbox {
		// What is written there would be executed outside of the sandbox, by the
		// next git command of the user.
		for _, name := range []string{".git/config", ".git/hooks"} {
			if _, err := os.Lstat(filepath.Join(c.dir, name)); err == nil {
				local.Readable = append(local.Readable, name)
			}
		}
		return &workspace.Bubblewrap{Local: local}
	}
	return &local
}

func (c *command) grants() *permit.Grants {
	return &permit.Grants{Store: c.store("grants"), Owner: c.dir}
}

// registry has what agent files can use.
func (c *command) registry() *spec.Registry {
	r := full.New(full.Config{Store: c.store("state"), Chats: c.chats(), Workspace: c.workspace(), Grants: c.grants()})
	mcp.Register(r, func(*exec.Cmd) error { return nil })
	codemode.Register(r, c.store("tools"))
	return r
}

// assistant puts the agent together. If attended is false, nobody is there who
// could be asked.
func (c *command) assistant(ctx context.Context, attended bool) (*assistant, error) {
	a := &assistant{mode: permit.Careful, name: "assistant", close: func() error { return nil }}
	a.modeOf = func() permit.Mode { return a.mode }
	if !attended {
		a.mode = permit.Unattended
	}
	if c.mode != "" {
		var err error
		if a.mode, err = parseMode(c.mode); err != nil {
			return nil, err
		}
	}
	reg := c.registry()
	model := cmp.Or(c.model, c.env("DACHS_MODEL"))
	own := false // whether the file names a model
	if c.file != "" {
		data, err := os.ReadFile(c.file)
		if err != nil {
			return nil, err
		}
		if ext := strings.ToLower(filepath.Ext(c.file)); ext == ".yaml" || ext == ".yml" {
			if data, err = yaml.JSON(data); err != nil {
				return nil, fmt.Errorf("%s: %w", c.file, err)
			}
		}
		s, err := spec.Parse(data)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", c.file, err)
		}
		if a.options, err = reg.Options(ctx, s); err != nil {
			return nil, fmt.Errorf("%s: %w", c.file, err)
		}
		a.name, a.description, a.structured = cmp.Or(s.Name, a.name), s.Description, s.Output != nil
		if own = s.Model != nil; own {
			model = c.model
		}
	}
	if model == "" && !own {
		return nil, errors.New("which model? Choose one with -m or DACHS_MODEL, such as anthropic:claude-sonnet-5-6. The command dachs models lists them")
	}
	if model != "" {
		var err error
		if a.model, err = reg.Model(ctx, spec.Model{Name: model}); err != nil {
			return nil, err
		}
	}
	a.options = append(a.options,
		func(s *agent.Setup) error { // can be changed in the chat
			if a.model == nil {
				return nil
			}
			return s.Apply(agent.Model(a.model))
		},
		pricing.Track(nil),
		agent.ReportToolErrors(),
		convert.Files(convert.Options{}),
	)
	if c.effort != "" {
		a.options = append(a.options, agent.Thinking(llm.Effort(c.effort)))
	}
	if c.code {
		a.options = append(a.options,
			coder.New(c.workspace(), coder.Options{Unattended: !attended}),
			plan.Tasks(plan.Config{}),
			compact.Auto(compact.Config{}),
		)
	}
	if c.search != "" {
		var config online.Config // which only reads pages
		if c.search != "none" {
			config.Search = c.search
		}
		o, err := config.Options()
		if err != nil {
			return nil, err
		}
		a.options = append(a.options, online.New(o))
	}
	if c.servers != "" {
		servers, err := mcp.Load(c.servers)
		if err != nil {
			return nil, err
		}
		a.close = servers.Close
		a.options = append(a.options, agent.Tools(servers), agent.InstructionsFunc(servers.Instructions))
	}
	a.options = append(a.options, permit.Calls(permit.Config{
		ModeOf: func(context.Context) permit.Mode { return a.modeOf() },
		Grants: c.grants(), Dir: c.dir,
	}))
	if !attended {
		a.options = append(a.options, guard.DenyUnanswered(guard.Unanswered{}))
	}
	return a, nil
}

func (c *command) chat(ctx context.Context, message string) (err error) {
	a, err := c.assistant(ctx, !c.print)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, a.close()) }()
	if !c.print {
		a.options = append(a.options, ask.User(ask.Config{}))
	}
	if a.structured {
		return talk[any](ctx, c, a, message)
	}
	return talk[string](ctx, c, a, message)
}

func talk[O any](ctx context.Context, c *command, a *assistant, message string) error {
	agent, err := agent.New[O](nil, a.options...)
	if err != nil {
		return err
	}
	o := term.Options{
		In: c.in, Out: c.out, ReadLine: c.edit, Thinking: c.thinking,
		Chats: c.chats(), Commands: c.commands(a), Show: show,
		Always: permitAlways,
	}
	if c.last {
		all, err := o.Chats.List(ctx, "")
		if err != nil {
			return err
		}
		if len(all) == 0 {
			return errors.New("there is no chat to continue")
		}
		o.ID = all[0].ID
	}
	switch {
	case c.print:
		return printed(ctx, c.out, agent, message, o)
	case message != "":
		_, err = term.Run(ctx, agent, message, o)
		return err
	}
	return term.Chat(ctx, agent, o)
}

func permitAlways(agent.PendingCall) agent.Decision { return permit.ApproveAlways() }

// commands are those of the chat in addition to the ones of package term.
func (c *command) commands(a *assistant) map[string]term.Command {
	return map[string]term.Command{
		"model": {Help: "use another model", Run: func(ctx context.Context, arg string) (string, error) {
			if arg == "" {
				return "", errors.New("which one? Write it like openai:gpt-5.2")
			}
			m, err := c.registry().Model(ctx, spec.Model{Name: arg})
			if err != nil {
				return "", err
			}
			a.model = m
			return "From now on it is " + arg + ".", nil
		}},
		"mode": {Help: "say what is done without asking: careful, edits, free or read_only", Run: func(_ context.Context, arg string) (string, error) {
			if arg == "" {
				return "The mode is " + string(a.mode) + ".", nil
			}
			m, err := parseMode(arg)
			if err != nil {
				return "", err
			}
			a.mode = m
			return "The mode is " + arg + " now.", nil
		}},
	}
}

// show has the terminal show what changes in files, and the output of commands.
func show(ev agent.Event) string {
	switch ev := ev.(type) {
	case *files.Changed:
		return indent(ev.Diff, 40)
	case *agent.ToolFinished:
		if ev.Result != nil && ev.Result.Tool == "run_command" && ev.Result.Outcome == llm.Succeeded {
			return indent(ev.Result.Text, 10)
		}
	}
	return ""
}

// indent sets off the first n lines of a text.
func indent(text string, n int) string {
	lines := strings.Split(strings.TrimRight(text, "\n"), "\n")
	if len(lines) == 1 && lines[0] == "" {
		return ""
	}
	if more := len(lines) - n; more > 1 {
		lines = append(lines[:n], fmt.Sprintf("… %d more lines", more))
	}
	return "    " + strings.Join(lines, "\n    ")
}

// web serves the chat page.
func (c *command) web(ctx context.Context) (err error) {
	a, err := c.assistant(ctx, true)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, a.close()) }()
	assistant, err := agent.New[any](nil, append(a.options, ask.User(ask.Config{}))...)
	if err != nil {
		return err
	}
	o := web.Options{Options: ui.Options{Chats: c.chats(), ErrorText: error.Error}, Title: a.name}
	return c.listenAndServe(ctx, "The chat", web.Handler(assistant, o))
}

func (c *command) listenAndServe(ctx context.Context, what string, h http.Handler) error {
	listener, err := (&net.ListenConfig{}).Listen(ctx, "tcp", c.listen)
	if err != nil {
		return err
	}
	if a, ok := listener.Addr().(*net.TCPAddr); ok && a.IP.IsLoopback() {
		h = local(h)
	} else {
		fmt.Fprintln(c.err, "Whoever can reach this address can use the agent, and with it all that it may do on this machine.")
	}
	fmt.Fprintf(c.err, "%s is at http://%s/. Ctrl+C ends it.\n", what, listener.Addr())
	server := &http.Server{Handler: h, ReadHeaderTimeout: 10 * time.Second}
	stop := context.AfterFunc(ctx, func() { server.Close() })
	defer stop()
	if err := server.Serve(listener); ctx.Err() == nil {
		return err
	}
	return nil
}

// local refuses requests to other names than this machine's, with which a page in
// a browser could get around the rules for requests to other sites.
func local(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host := r.Host
		if name, _, err := net.SplitHostPort(host); err == nil {
			host = name
		}
		if host != "localhost" && net.ParseIP(strings.Trim(host, "[]")) == nil {
			http.Error(w, "This server is only for this machine.", http.StatusMisdirectedRequest)
			return
		}
		h.ServeHTTP(w, r)
	})
}

// agentServer offers the agent to other agents. As nobody can be asked, it only
// does what the mode allows without asking.
func (c *command) agentServer(ctx context.Context) (err error) {
	a, err := c.assistant(ctx, false)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, a.close()) }()
	assistant, err := agent.New[any](nil, append(a.options, agent.Name(a.name), agent.Description(a.description))...)
	if err != nil {
		return err
	}
	server := a2a.New(assistant, a2a.Options{Chats: c.chats(), Tasks: c.store("tasks")})
	defer func() {
		ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
		defer cancel()
		err = errors.Join(err, server.Shutdown(ctx))
	}()
	return c.listenAndServe(ctx, "The agent", server)
}

// serve offers the agent as an MCP server on the standard input and output.
func (c *command) serve(ctx context.Context) (err error) {
	a, err := c.assistant(ctx, false)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, a.close()) }()
	assistant, err := agent.New[any](nil, a.options...)
	if err != nil {
		return err
	}
	name := strings.Map(func(r rune) rune {
		if r == '_' || r == '-' || r >= '0' && r <= '9' || r|0x20 >= 'a' && r|0x20 <= 'z' {
			return r
		}
		return '_'
	}, a.name)
	service := mcp.Service{Name: a.name, Tools: tool.Set(assistant.Tool(name, cmp.Or(a.description, "Gives a task to an assistant and returns its answer.")))}
	if err := service.Run(ctx, nil); ctx.Err() == nil {
		return err
	}
	return nil
}
