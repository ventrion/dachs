// Package term lets people chat with an agent in a terminal.
//
//	err := term.Chat(ctx, assistant, term.Options{})
//
// Texts appear as they are written, with the tools the agent calls. Calls that
// need approval are shown in full before anything happens, and questions of
// package kit/ask can be answered. Ctrl+C stops the agent; the chat goes on
// from there. A line that ends in a backslash continues on the next one.
//
// The command cmd/dachs is a ready-made program that does this for any model
// and for agents described by a file.
package term

import (
	"cmp"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"os/signal"
	"slices"
	"strconv"
	"strings"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

// Options configures [Chat] and [Run]. The zero value uses the standard input
// and output and forgets the chat at the end.
type Options struct {
	In  io.Reader
	Out io.Writer
	// ReadLine is used in place of In. It is given the text to show in front of
	// what is typed, and returns io.EOF when the user wants to leave. The line
	// can have line feeds in it.
	ReadLine func(ctx context.Context, prompt string) (string, error)
	// Plain leaves out colours and the like. They are never used if Out is not a
	// terminal or if the environment variable NO_COLOR is set.
	Plain bool
	// Thinking shows what the model thinks, if it says so.
	Thinking bool

	// Chats keeps the chats of Owner. ID is the one that is continued, or
	// begun. By default there is a new one.
	Chats     *chat.Store
	Owner, ID string

	// Commands are further things a user can type, by their names without the
	// slash.
	Commands map[string]Command
	// Always is offered as a further answer when a call needs approval, for
	// example permit.ApproveAlways.
	Always func(call agent.PendingCall) agent.Decision
	// Show returns text for further events, such as those of the application.
	Show func(ev agent.Event) string
	// With are options for the runs.
	With []agent.Option
}

// Command is something other than a message that a user can type.
type Command struct {
	// Help says in a few words what it does.
	Help string
	// Run gets what was typed after the name, and returns what to show. An error
	// is shown as well and does not end the chat.
	Run func(ctx context.Context, arg string) (string, error)
}

// Chat talks with the user until they leave or the context ends.
func Chat[O any](ctx context.Context, a *agent.Agent[O], o Options) error {
	c := newConsole(o)
	commands := c.builtin()
	maps.Copy(commands, o.Commands)
	for {
		line, err := c.line(ctx, "> ")
		if errors.Is(err, io.EOF) {
			c.print("\n")
			return nil
		} else if err != nil {
			return err
		}
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if name, arg, _ := strings.Cut(line, " "); strings.HasPrefix(name, "/") {
			if name == "/exit" || name == "/quit" {
				return nil
			}
			c.command(ctx, commands, name[1:], strings.TrimSpace(arg))
			continue
		}
		_, err = turn(ctx, c, a, line)
		c.title(ctx, line)
		if ctx.Err() != nil {
			return ctx.Err()
		} else if err != nil {
			c.failed(err)
		}
	}
}

// Run has the agent answer one message, like [Chat] does. If there is none, it
// goes on with what the chat was waiting for.
func Run[O any](ctx context.Context, a *agent.Agent[O], message string, o Options) (*agent.Result[O], error) {
	return turn(ctx, newConsole(o), a, message)
}

// console is a chat in progress.
type console struct {
	Options
	input  input
	screen screen
	answer string // the last one
	titled string // ID of the chat that has a title
}

func newConsole(o Options) *console {
	o.In = cmp.Or[io.Reader](o.In, os.Stdin)
	o.Out = cmp.Or[io.Writer](o.Out, os.Stdout)
	if o.Chats == nil {
		o.Chats = &chat.Store{Data: &store.Memory{}}
	}
	if o.ID == "" {
		o.ID = uuid.NewV7().String()
	}
	c := &console{Options: o}
	c.screen = screen{out: o.Out, styled: !o.Plain && isTerminal(o.Out)}
	c.input = input{read: o.ReadLine, from: o.In}
	return c
}

func isTerminal(w io.Writer) bool {
	f, ok := w.(*os.File)
	if !ok || os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" {
		return false
	}
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

// line reads what the user types.
func (c *console) line(ctx context.Context, prompt string) (string, error) {
	c.screen.fresh()
	if c.input.read == nil {
		c.print(prompt)
	}
	var all []string
	for {
		line, err := c.input.line(ctx, prompt)
		if err != nil {
			return "", err
		}
		c.screen.written, c.screen.breaks = true, 1 // whoever has typed has seen the line end
		text, more := strings.CutSuffix(line, `\`)
		if all = append(all, text); !more {
			return strings.Join(all, "\n"), nil
		}
		if prompt = "  "; c.input.read == nil {
			c.print(prompt)
		}
	}
}

// title names a new chat after its first message, for lists.
func (c *console) title(ctx context.Context, message string) {
	if c.titled == c.ID {
		return
	}
	err := c.Chats.Update(ctx, c.Owner, c.ID, func(i *chat.Info) error {
		i.Title = cmp.Or(i.Title, short(message, 60))
		return nil
	})
	if err == nil {
		c.titled = c.ID
	}
}

func (c *console) print(s string) { c.screen.write(s) }

func (c *console) failed(err error) {
	if e, ok := errors.AsType[*agent.RunError](err); ok {
		err = e.Err
	}
	if errors.Is(err, context.Canceled) {
		c.screen.note("Stopped.")
		return
	}
	c.screen.problem(err.Error())
}

// builtin returns the commands that every chat has.
func (c *console) builtin() map[string]Command {
	var listed []chat.Info
	return map[string]Command{
		"new": {"begin a new chat", func(context.Context, string) (string, error) {
			c.ID = uuid.NewV7().String()
			return "This is a new chat.", nil
		}},
		"chats": {"list the last chats", func(ctx context.Context, _ string) (string, error) {
			all, err := c.Chats.List(ctx, c.Owner)
			if err != nil || len(all) == 0 {
				return "There are no chats yet.", err
			}
			listed = all[:min(len(all), 20)]
			var s strings.Builder
			for i, info := range listed {
				fmt.Fprintf(&s, "%2d  %s  %s\n", i+1, info.Updated.Local().Format("2006-01-02 15:04"), short(cmp.Or(info.Title, info.ID), 60))
			}
			return s.String() + "Continue one with /open and its number.", nil
		}},
		"open": {"continue a chat, by its number in /chats or its ID", func(ctx context.Context, arg string) (string, error) {
			if n, err := strconv.Atoi(arg); err == nil && n > 0 && n <= len(listed) {
				arg = listed[n-1].ID
			}
			found, err := c.Chats.Load(ctx, c.Owner, arg)
			if err != nil {
				return "", err
			}
			c.ID = found.ID
			text := lastTexts(found.Conversation.Messages)
			if len(found.Conversation.Pending) > 0 {
				text += "\n\nThis chat waits for you. Say something, and you will be asked."
			}
			return text, nil
		}},
		"usage": {"show what this chat has used", func(ctx context.Context, _ string) (string, error) {
			now, err := c.Chats.Load(ctx, c.Owner, c.ID)
			if errors.Is(err, chat.ErrNotFound) {
				return "Nothing so far.", nil
			} else if err != nil {
				return "", err
			}
			return now.Conversation.Usage.String(), nil
		}},
		"copy": {"copy the last answer to the clipboard", func(context.Context, string) (string, error) {
			if c.answer == "" {
				return "", errors.New("there is no answer yet")
			}
			if !c.screen.styled {
				return "", errors.New("the output is not a terminal")
			}
			c.screen.raw("\x1b]52;c;" + base64.StdEncoding.EncodeToString([]byte(c.answer)) + "\a")
			return "Copied, if your terminal allows it.", nil
		}},
	}
}

func (c *console) command(ctx context.Context, all map[string]Command, name, arg string) {
	cmd, ok := all[name]
	if !ok {
		if name != "help" {
			c.screen.problem("There is no command /" + name + ".")
		}
		for _, n := range slices.Sorted(maps.Keys(all)) {
			c.print(fmt.Sprintf("/%-8s %s\n", n, all[n].Help))
		}
		c.print("/exit     leave\n")
		return
	}
	text, err := cmd.Run(ctx, arg)
	if err != nil {
		c.screen.problem(err.Error())
	} else if text != "" {
		c.print(strings.TrimRight(text, "\n") + "\n")
	}
}

// lastTexts returns the last message of the user and the answer to it.
func lastTexts(h llm.History) string {
	var question, answer string
	for _, m := range h {
		switch m := m.(type) {
		case *llm.Request:
			for _, p := range m.Parts {
				if p, ok := p.(*llm.UserPart); ok && p.Author == "" {
					if t := p.Text(); t != "" {
						question, answer = t, ""
					}
				}
			}
		case *llm.Response:
			if t := m.Text(); t != "" {
				answer = t
			}
		}
	}
	return strings.TrimSpace("> " + short(question, 200) + "\n\n" + answer)
}

// turn runs the agent until it has answered, asking the user where necessary.
func turn[O any](ctx context.Context, c *console, a *agent.Agent[O], message string) (*agent.Result[O], error) {
	var decisions agent.Decisions
	for {
		opts := append([]agent.Option{c.Chats.Session(c.Owner, c.ID)}, c.With...)
		if decisions != nil {
			opts = append(opts, agent.Decide(decisions))
		}
		res, err := stream(ctx, c, a, message, decisions, opts)
		paused, ok := errors.AsType[*agent.Paused](err)
		if !ok {
			return res, err
		}
		if decisions, err = c.decide(ctx, paused.Calls); err != nil {
			return nil, err
		}
		message = ""
	}
}

// stream shows a run. Ctrl+C ends the run and not the program.
func stream[O any](ctx context.Context, c *console, a *agent.Agent[O], message string, d agent.Decisions, opts []agent.Option) (*agent.Result[O], error) {
	ctx, stop := signal.NotifyContext(ctx, os.Interrupt)
	defer stop()
	s := a.Stream(ctx, message, opts...)
	_, isText := any(*new(O)).(string)
	v := view{console: c, text: isText, decisions: d}
	for ev := range s.Events() {
		v.show(ev)
	}
	c.screen.fresh()
	res, err := s.Result()
	if err != nil {
		return nil, err
	}
	if isText {
		c.answer = any(res.Output).(string)
	} else {
		c.answer = indented(res.Output)
		c.print(c.answer + "\n")
	}
	return res, nil
}
