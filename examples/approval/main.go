// Approval stops before something that cannot be undone, stores the half-finished
// run, and goes on after somebody has decided, possibly in another process.
//
//	go run ./examples/approval "Delete the logs, please."
//	go run ./examples/approval yes
package main

import (
	"cmp"
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/tool"
)

type target struct {
	Path string `json:"path"`
}

func remove(_ context.Context, in target) (string, error) {
	return "deleted " + in.Path + " (not really)", nil
}

func newAgent(model llm.Model) (*agent.Agent[string], error) {
	return agent.New[string](model,
		agent.Instructions("You administer a server. The logs are in /var/log/app.log."),
		agent.Tools(tool.New("delete_file", "Delete a file for good.", remove, tool.NeedsApproval())),
	)
}

// answer continues the run that is stored in file, if there is one, or begins
// a new one.
func answer(ctx context.Context, a *agent.Agent[string], file, input string) (string, error) {
	var opts []agent.Option
	if data, err := os.ReadFile(file); err == nil {
		var waiting agent.Conversation
		if err := json.Unmarshal(data, &waiting); err != nil {
			return "", err
		}
		decisions := agent.Decisions{}
		for _, call := range waiting.Waiting() {
			if decisions[call.CallID] = agent.Deny("The user says: " + input); input == "yes" {
				decisions[call.CallID] = agent.Approve()
			}
		}
		opts, input = append(opts, agent.Resume(waiting, decisions)), ""
	}
	res, err := a.Run(ctx, input, opts...)
	if paused, ok := errors.AsType[*agent.Paused](err); ok {
		data, err := json.Marshal(paused.Conversation)
		if err != nil {
			return "", err
		}
		text := ""
		for _, call := range paused.Calls {
			text += fmt.Sprintf("May I call %s with %s? Say yes, or what to do instead.\n", call.Tool, call.Args)
		}
		return text, os.WriteFile(file, data, 0o600)
	}
	if err != nil {
		return "", err
	}
	return res.Output, ignoreMissing(os.Remove(file))
}

func ignoreMissing(err error) error {
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

func run(ctx context.Context, model llm.Model) error {
	a, err := newAgent(model)
	if err != nil {
		return err
	}
	text, err := answer(ctx, a, "approval.json", strings.Join(os.Args[1:], " "))
	fmt.Println(text)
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
