// Package acp connects agents and code editors through the Agent Client
// Protocol (https://agentclientprotocol.com), version 1. It works in both
// directions.
//
// # An agent in an editor
//
// [Serve] makes a program out of an agent that an editor can start:
//
//	func main() {
//		err := acp.Serve(context.Background(), coder, acp.Options{
//			Chats: &chat.Store{Data: store.Dir(dir)},
//			Open: func(ctx context.Context, s *acp.Session) ([]agent.Option, error) {
//				return []agent.Option{files.New(s.Workspace(nil), files.Options{Approve: files.Changes})}, nil
//			},
//		})
//		if err != nil {
//			fmt.Fprintln(os.Stderr, err)
//			os.Exit(1)
//		}
//	}
//
// Everything the agent does appears in the editor: what it says and thinks, its
// tool calls with the files they concern, its plan, and how full its context
// is. Calls that wait for an approval become questions to the user, and so do
// the questions of package kit/ask. [Session.Workspace] lets the tools work with
// the editor's buffers and terminals.
//
// The protocol uses the standard output of the program, so nothing else may
// write to it. The standard error is free for logs.
//
// The editor is trusted like the user who sits in front of it. It says in which
// directories the agent works and which programs to start as MCP servers.
//
// # Another agent in a program
//
// [Agent] is an agent that somebody else has written, such as a coding agent
// that comes as a program:
//
//	helper := &acp.Agent{
//		Command:   exec.Command("some-agent", "--acp"),
//		Workspace: &workspace.Local{Dir: dir},
//		Permit: func(ctx context.Context, p *acp.Permission) (string, error) {
//			return p.Allow(), nil
//		},
//	}
//	defer helper.Close()
//
//	thread, err := helper.Open(ctx, acp.ThreadOptions{Dir: dir})
//	reply, err := thread.Run(ctx, "Why does the build fail?")
//
// With [Agent.Tool] it becomes a tool of an agent of this module. It cannot
// become an [agent.Agent] or an [llm.Model]: it keeps its conversation for
// itself, chooses its own tools and instructions, has no structured output, and
// does not say how many tokens it has used, so no limit can hold it back. Its
// questions, unless they are about permissions, come as text.
//
// Such an agent is a program that runs with the rights of the user. What it asks
// for permission is up to itself, and so is whether it uses Workspace. Neither
// is a sandbox.
package acp
