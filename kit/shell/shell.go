// Package shell lets agents run commands in a workspace.
//
//	ws := &workspace.Bubblewrap{Local: workspace.Local{Dir: "/home/me/project"}}
//	a := agent.New[string](model, shell.New(ws, shell.Options{}))
//
// To ask a person about everything but some harmless commands:
//
//	shell.New(ws, shell.Options{Approve: func(_ context.Context, command string) bool {
//		return !shell.Covered(command, "ls *", "go test *", "git status")
//	}})
//
// # What rules can do
//
// [Options.Allow] and [Options.Deny] keep a model from mistakes, and Allow also
// from what it tries on purpose, as long as the commands on the list cannot
// start others. Many can: "find *" allows find -exec, and "go test *",
// "make *", "git *" and "python *" run whatever is in the files of the
// workspace. Deny only looks for words. A model that wants to get around it can
// write a script. What really holds back a command is where it runs: a
// [workspace.Bubblewrap] or a container.
package shell

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"path"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// Options changes how commands run. The zero value lets the model run
// everything.
type Options struct {
	// Allow are the commands that can be run; without any, all can. A pattern
	// describes a whole command, such as "git status" or "go test *". A * at the
	// end stands for any further words, elsewhere for a part of a word without a
	// slash. Every command of a line has to be allowed. Lines with substitutions,
	// redirections to files or compound statements are refused, see [Covered].
	Allow []string
	// Deny are commands that are refused even if they are allowed. A pattern
	// names the words that matter, in their order: "git push" also refuses
	// "sudo git -C x push -f". The words are looked for everywhere in the line,
	// in quotes and substitutions as well, so this also refuses some harmless
	// lines.
	Deny []string
	// Approve reports whether a person has to agree to a command. It is also
	// asked about text for a running command. The question has the command in
	// the Meta "command".
	Approve func(ctx context.Context, command string) bool

	// Timeout is for commands for which the model does not say how long they may
	// take, by default 2 minutes. MaxTimeout is the most it can ask for, by
	// default 10 minutes. Commands in the background have none.
	Timeout, MaxTimeout time.Duration
	// MaxBytes limits the output that the model gets from a call. The default is
	// 30,000 bytes. Of a longer one it gets the beginning and the end, and the
	// name of a file with all of it, up to 10 MB.
	MaxBytes int
	// OutputDir is where these files are. The default is ".dachs/output" in the
	// working directory, which git is told to ignore. Nobody deletes them.
	OutputDir string

	// Env is set for all commands.
	Env map[string]string
	// Secrets is also set for all commands. In the output the values are replaced
	// by the names. This helps against accidents, not against a model that wants
	// to know them.
	Secrets map[string]string

	// Background keeps commands running after the end of the run. By default they
	// are stopped then.
	Background *Background
	// NoBackground leaves out the tools for commands in the background.
	NoBackground bool
}

const (
	defaultTimeout    = 2 * time.Minute
	defaultMaxTimeout = 10 * time.Minute
	defaultBytes      = 30_000
	maxKept           = 10 << 20 // bytes of the output of a command
	maxKeptBackground = 2 << 20
	maxBackground     = 20              // commands at the same time
	grace             = 3 * time.Second // from SIGTERM to SIGKILL
	firstLook         = 500 * time.Millisecond
	maxWait           = 10 * time.Minute
)

// environment keeps programs from waiting for somebody at a terminal.
var environment = map[string]string{"TERM": "dumb", "NO_COLOR": "1", "PAGER": "cat", "GIT_PAGER": "cat", "GIT_TERMINAL_PROMPT": "0"}

// New gives an agent the tool run_command and, for commands in the background,
// read_output, send_input and stop_command. If no commands can be run in the
// workspace there are no tools.
func New(ws workspace.Workspace, o Options) agent.Option {
	return func(s *agent.Setup) error {
		o := o // several runs can begin at the same time
		if o.Allow != nil && len(o.Allow) == 0 {
			return errors.New("shell: the list of allowed commands is empty")
		}
		for _, rules := range [][]string{o.Allow, o.Deny} {
			for _, r := range rules {
				if _, err := path.Match(r, ""); err != nil || strings.TrimSpace(r) == "" {
					return fmt.Errorf("shell: %q is not a pattern for commands", r)
				}
			}
		}
		o.Timeout, o.MaxTimeout = cmp.Or(o.Timeout, defaultTimeout), cmp.Or(o.MaxTimeout, defaultMaxTimeout)
		o.MaxTimeout = max(o.Timeout, o.MaxTimeout)
		o.MaxBytes, o.OutputDir = max(cmp.Or(o.MaxBytes, defaultBytes), 500), cmp.Or(o.OutputDir, ".dachs/output")
		sh := &shell{Options: o, ws: ws, background: o.Background}
		for name, value := range o.Secrets {
			// Programs can also print parts of a key that has several lines.
			for part := range strings.Lines(value) {
				if part = strings.TrimSpace(part); len(part) >= 8 && part != value {
					sh.masked = append(sh.masked, masked{part, name})
				}
			}
			if value != "" {
				sh.masked = append(sh.masked, masked{value, name})
			}
		}
		slices.SortFunc(sh.masked, func(a, b masked) int {
			return cmp.Or(len(b.value)-len(a.value), strings.Compare(a.name, b.name))
		})
		opts := []agent.Option{agent.Tools(tool.Func(sh.tools))}
		if !o.NoBackground {
			hooks := agent.Hooks{Compose: sh.tell}
			if o.Background == nil {
				sh.background = &Background{}
				if run := s.Run(); run != nil {
					run.Cleanup(func() { sh.background.Close() })
				}
			}
			opts = append(opts, agent.Use(hooks))
		}
		return s.Apply(opts...)
	}
}

// masked is a text that must not be shown, and the name to show for it.
type masked struct{ value, name string }

// shell is the state of a run.
type shell struct {
	Options
	ws         workspace.Workspace
	background *Background
	masked     []masked // from Secrets, those with the longest values first

	mu    sync.Mutex
	info  *workspace.Info
	offer []tool.Tool
}

func (s *shell) tools(ctx context.Context) ([]tool.Tool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.info != nil {
		return s.offer, nil
	}
	info, err := durable.Step(ctx, "workspace", s.ws.Info)
	if err != nil {
		return nil, err
	}
	s.info = info
	if len(info.Shell) == 0 {
		return nil, nil
	}
	text := fmt.Sprintf("Runs a command with %s on %s/%s and returns its output. Each one starts in the working directory with a new shell, so cd and variables have no effect on the next. There is no terminal and no input.",
		path.Base(strings.ReplaceAll(info.Shell[0], `\`, "/")), info.OS, info.Arch)
	if s.NoBackground {
		text += " What it has started is stopped when it ends."
		s.offer = []tool.Tool{tool.New("run_command", text, func(ctx context.Context, in foreground) (tool.Result, error) {
			return s.run(ctx, runArgs{foreground: in})
		}, tool.OfKind(tool.Executes))}
		return s.offer, nil
	}
	text += " What it has started is stopped when it ends, also with & or nohup: for servers and the like use background."
	s.offer = []tool.Tool{
		tool.New("run_command", text, s.run, tool.OfKind(tool.Executes)),
		tool.New("read_output", "Returns what a command in the background has written since the last call, and whether it is still running.", s.read, tool.OfKind(tool.Reads)),
		tool.New("send_input", "Writes to the standard input of a command in the background.", s.send, tool.OfKind(tool.Executes)),
		tool.New("stop_command", "Stops a command in the background and returns the rest of its output.", s.stop, tool.OfKind(tool.Executes)),
	}
	return s.offer, nil
}

type foreground struct {
	Command   string  `json:"command" description:"The command, or several lines of shell code"`
	Timeout   float64 `json:"timeout,omitzero" description:"The seconds after which it is stopped. Set it for commands that take minutes"`
	Directory string  `json:"directory,omitzero" description:"Where to run it. The default is the working directory"`
}

type runArgs struct {
	foreground
	Background bool `json:"background,omitzero" description:"Do not wait for the end. The result has an ID for the other tools"`
}

func (s *shell) run(ctx context.Context, in runArgs) (tool.Result, error) {
	none := tool.Result{}
	if strings.TrimSpace(in.Command) == "" {
		return none, llm.Retryf("The command is empty.")
	}
	if err := s.check(ctx, in.Command, map[string]any{"command": in.Command, "directory": in.Directory}); err != nil {
		return none, err
	}
	env := maps.Clone(environment)
	maps.Copy(env, s.Env)
	maps.Copy(env, s.Secrets)
	c := &workspace.Command{Args: append(s.info.Shell[:len(s.info.Shell):len(s.info.Shell)], in.Command), Dir: in.Directory, Env: env, Grace: grace}
	if in.Background {
		return s.start(ctx, in.Command, c)
	}

	timeout := s.Timeout
	if in.Timeout > 0 {
		timeout = time.Duration(min(in.Timeout, s.MaxTimeout.Seconds()) * float64(time.Second))
	}
	out := s.newOutput(ctx, "", maxKept)
	c.Stdout, c.Stderr = out, out
	limited, cancel := context.WithTimeoutCause(ctx, timeout, errTimeout)
	defer cancel()
	exit, err := s.ws.Run(limited, c)
	out.flush()
	if err != nil && (ctx.Err() != nil || !errors.Is(err, errTimeout)) {
		return none, s.failure(ctx, in.Directory, err)
	}
	text, _, serr := s.text(ctx, out, 0)
	if serr != nil {
		return none, serr
	}
	if err != nil {
		hint := " Set timeout if it needs longer"
		if !s.NoBackground {
			hint += ", or run it in the background"
		}
		return tool.Result{Value: fmt.Sprintf("%s\n(Stopped after %v, when it had not ended.%s.)", text, timeout, hint), Failed: true}, nil
	}
	return tool.Result{Value: text + status(exit), Meta: map[string]any{"exit_code": exit}}, nil
}

var errTimeout = errors.New("the time is up")

func status(exit int) string {
	if exit == 0 {
		return ""
	}
	return fmt.Sprintf("\n(exit status %d)", exit)
}

// check applies the rules, and has a person asked if that is necessary.
func (s *shell) check(ctx context.Context, line string, question map[string]any) error {
	if len(s.Allow) > 0 {
		if !posix[path.Base(s.info.Shell[0])] {
			return llm.Failf("This cannot be run: the rules for commands need a POSIX shell, not %s.", s.info.Shell[0])
		}
		if err := covered(line, s.Allow); err != nil {
			return llm.Failf("This cannot be run: %v. Allowed are: %s.", err, strings.Join(s.Allow, ", "))
		}
	}
	return s.agree(ctx, line, question)
}

var posix = map[string]bool{"sh": true, "bash": true, "dash": true, "ash": true, "ksh": true, "zsh": true}

// agree is the part of check that is also for the input of a command.
func (s *shell) agree(ctx context.Context, line string, question map[string]any) error {
	for _, rule := range s.Deny {
		if mentions(line, rule) {
			return llm.Failf("%q is not allowed. This also applies if these words mean something else here; then find another way to say it.", rule)
		}
	}
	if s.Approve != nil && !tool.CallFrom(ctx).Approved && s.Approve(ctx, line) {
		return tool.AskApproval(question)
	}
	return nil
}

// failure turns the error of a command that did not run into something the
// model can work with. Only when the workspace itself is lost does the run end.
func (s *shell) failure(ctx context.Context, dir string, err error) error {
	switch {
	case ctx.Err() != nil || errors.Is(err, workspace.ErrUnavailable):
		return err
	case errors.Is(err, syscall.E2BIG):
		return llm.Failf("The command is too long. Write a part of it to a file first.")
	case errors.Is(err, workspace.ErrOutside):
		return llm.Failf("The directory %q is outside of the workspace.", dir)
	case errors.Is(err, fs.ErrNotExist) && dir != "":
		return llm.Failf("The directory %q does not exist.", dir)
	}
	return llm.Failf("The command could not be run: %s.", s.mask(err.Error()))
}
