// Command dachs chats with language models and agents in a terminal or a
// browser.
//
//	dachs -m anthropic:claude-sonnet-5-6                 chat
//	dachs -m openai:gpt-5.2 "Why is the sky blue?"       answer one message
//	git diff | dachs -p "Write a commit message." -      take more from the input, print only the answer
//	dachs -code                                          work on the files of the current directory
//	dachs -a agent.yaml                                  chat with an agent described in a file
//	dachs web -a agent.yaml                              the same in the browser
//	dachs mcp -a agent.yaml                              offer the agent as a tool to MCP clients
//	dachs acp -code                                      be the agent of an editor, such as Zed
//	dachs a2a -a agent.yaml                              offer the agent to other agents over HTTP
//	dachs models anthropic                               list models and what they cost
//	dachs schema                                         print the JSON Schema of agent files
//
// The keys of the providers come from the usual environment variables, such as
// ANTHROPIC_API_KEY, and the default model from DACHS_MODEL. Chats are kept in
// the user's configuration directory.
//
// Before an agent does something that is not harmless, it asks. What that means
// is decided by the mode:
//
//	careful     ask before files are changed and commands are run
//	edits       change files without asking
//	free        ask about nothing
//	read_only   change nothing
//	unattended  do not ask, and do nothing one would have to ask about
//
// An agent file can start programs and read environment variables, so use only
// those you trust.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/kit/permit"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/pricing"
	"github.com/ventrion/dachs/ui/term"
	"github.com/ventrion/dachs/workspace"
)

func main() {
	c := &command{in: os.Stdin, out: os.Stdout, err: os.Stderr, env: os.Getenv}
	c.edit = editor(os.Stdin, os.Stdout)
	if err := c.run(context.Background(), os.Args[1:]); err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(os.Stderr, "dachs:", term.Printable(err.Error()))
		}
		os.Exit(1)
	}
}

// command is one call of the program.
type command struct {
	in       io.Reader
	out, err io.Writer
	env      func(string) string
	edit     func(ctx context.Context, prompt string) (string, error)

	model, file, servers, search, mode, effort string
	dir, data, listen                          string
	code, sandbox, last                        bool
	print, thinking                            bool

	space workspace.Workspace // instead of that of dir
}

const usage = `Usage: dachs [web|mcp|acp|a2a|models|schema] [flags] [message]

Without a message it is a chat; with one it is answered. A message of "-"
stands for the standard input, which can also follow another message.

`

func (c *command) run(ctx context.Context, args []string) error {
	verb := ""
	if len(args) > 0 && slices.Contains([]string{"web", "mcp", "acp", "a2a", "models", "schema"}, args[0]) {
		verb, args = args[0], args[1:]
	}
	f := flag.NewFlagSet("dachs", flag.ContinueOnError)
	f.SetOutput(c.err)
	f.Usage = func() { fmt.Fprint(c.err, usage); f.PrintDefaults() }
	f.StringVar(&c.model, "m", "", "`model`, such as openai:gpt-5.2, or several with commas, of which the first with a key is used (default $DACHS_MODEL)")
	f.StringVar(&c.file, "a", "", "`file` that describes the agent, in YAML or JSON")
	f.StringVar(&c.servers, "mcp", "", "`file` with the MCP servers whose tools the agent gets")
	f.BoolVar(&c.code, "code", false, "let the agent work on the files of the directory, with commands")
	f.BoolVar(&c.sandbox, "sandbox", false, "run its commands with bwrap, without network and the rest of the machine; look at what they have written before you run it")
	f.StringVar(&c.dir, "C", "", "`directory` to work in (default the current one)")
	f.StringVar(&c.mode, "mode", "", "what is done without asking: careful, edits, free, read_only or unattended")
	f.StringVar(&c.search, "web", "", "let the agent read web pages and search with a `service`: exa, firecrawl, you, keenable, tavily, brave, duckduckgo or none")
	f.StringVar(&c.effort, "effort", "", "how much the model thinks: none, minimal, low, medium, high, xhigh or max")
	f.BoolVar(&c.thinking, "thinking", false, "show what the model thinks")
	f.BoolVar(&c.last, "c", false, "continue the last chat")
	f.BoolVar(&c.print, "p", false, "print only the answer, and ask nothing")
	f.StringVar(&c.data, "data", "", "`directory` for chats and permissions")
	f.StringVar(&c.listen, "listen", "127.0.0.1:7932", "`address` to listen on, for dachs web and a2a; there is no login")
	if err := f.Parse(args); err != nil {
		return err
	}
	if c.data == "" {
		base, err := os.UserConfigDir()
		if err != nil {
			return err
		}
		c.data = filepath.Join(base, "dachs")
	}
	var err error
	if c.dir, err = filepath.Abs(c.dir); err != nil {
		return err
	}
	words := f.Args()
	switch verb {
	case "models":
		return c.models(words)
	case "schema":
		s, err := c.registry().Schema()
		if err != nil {
			return err
		}
		data, err := jsonx.Marshal(s)
		fmt.Fprintf(c.out, "%s\n", data)
		return err
	case "web", "mcp", "acp", "a2a":
		if len(words) > 0 {
			return fmt.Errorf("%s takes no message", verb)
		}
		ctx, stop := signal.NotifyContext(ctx, os.Interrupt)
		defer stop()
		switch verb {
		case "web":
			return c.web(ctx)
		case "a2a":
			return c.agentServer(ctx)
		case "acp":
			return c.editorAgent(ctx)
		}
		return c.serve(ctx)
	}
	message := strings.Join(words, " ")
	if len(words) > 0 && words[len(words)-1] == "-" {
		data, err := io.ReadAll(c.in)
		if err != nil {
			return err
		}
		message = strings.TrimSpace(strings.Join(words[:len(words)-1], " ") + "\n\n" + string(data))
	}
	if c.print && message == "" {
		return errors.New("-p needs a message")
	}
	return c.chat(ctx, message)
}

// models lists the models that have a price and contain all words in their names.
func (c *command) models(words []string) error {
	prices := pricing.Default()
	found := false
	for _, provider := range llm.Providers() {
		for _, m := range prices.Models(provider) {
			name := provider + ":" + m.ID
			if slices.ContainsFunc(words, func(w string) bool { return !strings.Contains(name, strings.ToLower(w)) }) {
				continue
			}
			found = true
			line := fmt.Sprintf("%-60s", name)
			if m.ContextWindow > 0 {
				line += fmt.Sprintf(" %8d tokens", m.ContextWindow)
			} else {
				line += strings.Repeat(" ", 16)
			}
			if p, err := prices.Cost(provider, m.ID, llm.Usage{InputTokens: 1000, OutputTokens: 1000}, now(), nil); err == nil && p.Total > 0 {
				line += fmt.Sprintf("  $%.2f in, $%.2f out per million", p.Input*1000, p.Output*1000)
			}
			fmt.Fprintln(c.out, strings.TrimRight(line, " "))
		}
	}
	if !found {
		return fmt.Errorf("no such model is known; the providers are %s", strings.Join(llm.Providers(), ", "))
	}
	return nil
}

// modes is what can be chosen.
var modes = []permit.Mode{permit.Careful, permit.Edits, permit.Free, permit.ReadOnly, permit.Unattended}

func parseMode(s string) (permit.Mode, error) {
	if m := permit.Mode(strings.ReplaceAll(s, "-", "_")); slices.Contains(modes, m) {
		return m, nil
	}
	return "", fmt.Errorf("the mode is one of %v, not %q", modes, s)
}
