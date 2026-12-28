// Package coder makes an agent a software engineer: it can read and change the
// files of a workspace, run commands there, and knows the repository.
//
//	ws := &workspace.Bubblewrap{Local: workspace.Local{Dir: "/home/me/project"}}
//	a := agent.New[string](model, coder.New(ws, coder.Options{}))
//	res, err := a.Run(ctx, "Find out why TestParse fails, and fix it.")
//
// It is made of the packages files, shell and repocontext, which can also be
// used alone. For long work combine it with others:
//
//	a := agent.New[string](model,
//		coder.New(ws, coder.Options{}),
//		compact.Auto(compact.Config{}), // keeps the conversation within the context window
//		plan.Tasks(plan.Config{}),      // a list of tasks the model works by
//	)
//
// Skills that belong to the repository are offered by the package skills, which
// finds them with fs.Sub(workspace.FS(ctx, ws), ".agents/skills").
//
// The workspace decides what the agent can reach. In a [workspace.Local] its
// commands are not confined to the directory: they can do whatever the user can
// who runs the program. Use a sandbox, or have a person agree to the commands
// with [shell.Options.Approve].
package coder

import (
	"context"
	"fmt"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/kit/repocontext"
	"github.com/ventrion/dachs/kit/shell"
	"github.com/ventrion/dachs/workspace"
)

// Options are those of the parts, and some for the whole.
type Options struct {
	Files      files.Options
	Shell      shell.Options
	Repository repocontext.Options

	// NoShell leaves out the commands, for example for an agent that only
	// reviews code. Usually Files.ReadOnly is set then, too.
	NoShell bool
	// Unattended tells the model that nobody answers questions while it works,
	// and that nobody looks at the result before it is used.
	Unattended bool
	// Instructions replace the text about how to work. What the model has to know
	// about the workspace is always added.
	Instructions string
}

// New makes an agent a software engineer in a workspace.
func New(ws workspace.Workspace, o Options) agent.Option {
	return func(s *agent.Setup) error {
		opts := []agent.Option{
			agent.InstructionsFunc(func(ctx context.Context) (string, error) {
				info, err := durable.Step(ctx, "workspace", ws.Info)
				if err != nil {
					return "", err
				}
				return instructions(o, info), nil
			}),
			files.New(ws, o.Files),
		}
		if !o.NoShell {
			opts = append(opts, shell.New(ws, o.Shell))
		}
		return s.Apply(append(opts, repocontext.New(ws, o.Repository))...)
	}
}

// instructions returns what fits the abilities the agent has.
func instructions(o Options, info *workspace.Info) string {
	commands := !o.NoShell && len(info.Shell) > 0
	text := []string{o.Instructions}
	if o.Instructions == "" {
		text = []string{"You are a software engineer. You work on the code in a directory, with tools."}
		add := func(when bool, paragraph string) {
			if when {
				text = append(text, paragraph)
			}
		}
		add(true, "Understand the problem before you act: read the code in question and what uses it. "+
			"Use the tools for files to read and search, and call several at once if they do not depend on each other. "+
			"Do not read again what has not changed. Say what you have verified and what you only assume.")
		add(!o.Files.ReadOnly, "Make the change that was asked for and no other. Write code that looks like the code around it: its style, its names, its libraries. "+
			"Find the cause of an error instead of hiding the symptom. Do not weaken a test to make it pass. "+
			"If you find another problem on the way, mention it at the end.")
		add(!o.Files.ReadOnly && commands, "Check your work by running it: the tests, the compiler, the linters of the project. "+
			"Derive your checks from what was asked for, not from the code you have written. "+
			"Try things out with commands rather than with new files, and delete those that you do not need any more. "+
			"Do not commit, push, publish or install anything for the whole system unless you were asked to.")
		add(!o.Files.ReadOnly && !commands, "You cannot run anything here, so check your changes by reading them again, and say that they are not tested.")
		add(o.Files.ReadOnly, "You cannot change files here. Describe precisely what you have found, with file names and line numbers.")
		add(true, "If something seems contradictory or impossible, assume first that you have misread it, and look again.")
		if o.Unattended {
			add(true, "Nobody can answer questions while you work. Decide sensibly yourself, finish the work, and leave behind nothing but what was asked for.")
		} else {
			add(true, "Work until you are done. Ask only if the answer changes what you do and you cannot find it out.")
		}
		add(true, "At the end go through everything that was asked for and make sure that it is done. "+
			"Then answer briefly: what you have done, how you have checked it, and what is left open. Report failures as they are.")
	}
	where := fmt.Sprintf("The working directory is %q on %s/%s. Names of files are relative to it.", info.Dir, info.OS, info.Arch)
	return strings.Join(append(text, where), "\n\n")
}
