// Coder is a coding agent in a sandbox: it reads and changes the files of a
// directory and runs commands, but reaches neither the network nor the rest of
// the machine. (The command dachs -code does the same with more comfort.)
//
//	go run ./examples/coder ~/project "Find out why the tests fail, and fix it."
package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/kit/coder"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/kit/limits"
	"github.com/ventrion/dachs/kit/plan"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/workspace"
)

func newAgent(model llm.Model, ws workspace.Workspace) (*agent.Agent[string], error) {
	return agent.New[string](model,
		coder.New(ws, coder.Options{Unattended: true}),
		plan.Tasks(plan.Config{}),
		compact.Auto(compact.Config{}),
		limits.StopLoops(limits.Loops{}),
		agent.Limit(agent.Limits{Requests: 100}),
	)
}

func run(ctx context.Context, model llm.Model) error {
	if len(os.Args) < 3 {
		return errors.New("usage: coder directory task")
	}
	ws := &workspace.Bubblewrap{Local: workspace.Local{
		Dir:      os.Args[1],
		Readable: []string{".git/hooks", ".git/config"}, // others execute these later
	}}
	a, err := newAgent(model, ws)
	if err != nil {
		return err
	}
	s := a.Stream(ctx, strings.Join(os.Args[2:], " "))
	for ev := range s.Events() {
		switch ev := ev.(type) {
		case *files.Changed:
			fmt.Printf("\n%s\n", ev.Diff)
		case *agent.ToolStarted:
			fmt.Println("•", ev.Tool, ev.Args)
		case *llm.PartDelta:
			fmt.Print(ev.Text)
		}
	}
	_, err = s.Result()
	return err
}

func main() {
	model, err := llm.Open(cmp.Or(os.Getenv("DACHS_MODEL"), "anthropic:claude-sonnet-5-6"))
	if err != nil {
		log.Fatal(err)
	}
	if err := run(context.Background(), model); err != nil {
		log.Fatal(err)
	}
}
