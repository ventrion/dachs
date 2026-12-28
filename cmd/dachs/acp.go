package main

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"slices"

	"github.com/ventrion/dachs/acp"
	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/kit/permit"
	"github.com/ventrion/dachs/mcp"
	"github.com/ventrion/dachs/tool"
)

// editorAgent makes the program the agent of an editor, which speaks to it over
// the standard input and output.
func (c *command) editorAgent(ctx context.Context) error {
	first, err := c.assistant(ctx, true) // finds mistakes before the editor waits
	if err != nil {
		return err
	}
	if err := first.close(); err != nil {
		return err
	}
	base, err := agent.New[any](nil, agent.Name(first.name), agent.Description(first.description)) // open adds the rest
	if err != nil {
		return err
	}
	return acp.Serve(ctx, base, acp.Options{
		In: c.in, Out: c.out, Chats: c.chats(), ErrorText: error.Error,
		Open: c.open, MCP: servers, Choices: choices,
	})
}

// open returns the agent for a session, which has a directory of its own.
func (c *command) open(ctx context.Context, s *acp.Session) ([]agent.Option, error) {
	own := *c
	own.dir = s.Dir
	if c.sandbox {
		own.space = s.Workspace(own.workspace())
	} else {
		own.space = s.Workspace(nil)
	}
	a, err := own.assistant(ctx, true)
	if err != nil {
		return nil, err
	}
	s.Cleanup(func() { a.close() })
	s.Settings = []acp.Setting{modeSetting(a.mode)}
	a.modeOf = func() permit.Mode { return permit.Mode(s.Value("mode")) }
	return append(a.options, ask.User(ask.Config{})), nil
}

// modeSetting lets the user choose what is done without asking.
func modeSetting(first permit.Mode) acp.Setting {
	values := []acp.Value{
		{ID: string(permit.Careful), Name: "Careful", Description: "Ask before files are changed and commands are run"},
		{ID: string(permit.Edits), Name: "Edits", Description: "Change files without asking"},
		{ID: string(permit.Free), Name: "Free", Description: "Ask about nothing"},
		{ID: string(permit.ReadOnly), Name: "Read only", Description: "Change nothing"},
	}
	i := slices.IndexFunc(values, func(v acp.Value) bool { return v.ID == string(first) })
	chosen := acp.Value{ID: string(permit.Unattended), Name: "Unattended", Description: "Do nothing one would have to ask about"}
	if i >= 0 {
		chosen = values[i]
		values = slices.Delete(values, i, i+1)
	}
	values = slices.Insert(values, 0, chosen) // the first one applies
	return acp.Setting{ID: "mode", Name: "Mode", Description: "What is done without asking", Category: "mode", Values: values}
}

func choices(agent.PendingCall) []acp.Choice {
	always := acp.Choice{Name: "Always allow this here", Kind: acp.AllowAlways, Decision: permit.ApproveAlways()}
	return []acp.Choice{acp.Allow(), always, acp.Reject()}
}

// servers connects the MCP servers that are set up in the editor.
func servers(_ context.Context, s *acp.Session, list []acp.MCPServer) (tool.Set, error) {
	var all mcp.Servers
	for _, x := range list {
		server := &mcp.Server{Name: x.Name, URL: x.URL, SSE: x.SSE, Header: http.Header{}}
		for k, v := range x.Header {
			server.Header.Set(k, v)
		}
		if x.Command != "" {
			server.Command = exec.Command(x.Command, x.Args...)
			server.Command.Dir = s.Dir
			server.Command.Env = os.Environ()
			for k, v := range x.Env {
				server.Command.Env = append(server.Command.Env, fmt.Sprintf("%s=%s", k, v))
			}
		}
		all = append(all, server)
	}
	return all, nil
}
