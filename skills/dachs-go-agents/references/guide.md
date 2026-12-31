# Dachs for coding agents

Dachs (`github.com/ventrion/dachs`) is a Go framework for programs that use language models: agents with tools, typed output, approvals, durable runs. This guide is written for coding agents that write Go with it. Read it once, copy the first program, and look up the rest with `go doc`.

- Needs Go 1.27 or later. Look at `go version` and at the `go` line of the project's `go.mod` first, and do not raise the version of an existing project without asking.
- The core module has no dependencies outside the standard library. Optional modules, sandboxes and databases bring their own.
- This guide is written for v0.1.1, its code is compiled against it, and its links lead to it. If `go.mod` has another version, trust `go doc`. Before 1.0, a new minor version may change the interface.
- Dachs is probably newer than your training data. Do not guess names from other frameworks; look them up.

## Does it fit?

Say so if it does not. Dachs fits Go programs that need typed tools and answers, several providers behind one interface, approval by people, runs that survive a restart, or tests without a network. It does not fit if the project needs

- Go older than 1.27, or an SDK in another language;
- an interface that is promised to stay stable (version 1 or later);
- a login in the chat page, the MCP server or the A2A server: they have none, so put your own in front;
- an MCP server whose tools wait for approval;
- sandboxes on Windows or macOS: these were not tried;
- security that an outside party has reviewed.

For a single request to a single provider, that provider's own SDK can be simpler. [PARITY.md](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/docs/PARITY.md) says for each provider and protocol whether it was tested with the real service, with recorded traffic or only with a test server.

## Set up

In a new directory, `go mod init example.com/myagent` first. Then:

```sh
go get github.com/ventrion/dachs@v0.1.1
```

You need no key to begin: write the program and the test below, and `go test ./...` runs with a scripted model.

## Look things up

Every package has an overview with an example. This works offline once the module is downloaded:

```sh
go doc github.com/ventrion/dachs/agent            # overview and list of options
go doc github.com/ventrion/dachs/agent.Limits     # one type or function
go list github.com/ventrion/dachs/...             # all packages of the core
```

## Start from this program

Save it as `main.go`. The agent is built by a function that takes the model, so that the test can pass another one.

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/anthropic" // makes "anthropic:" known to llm.Open
	"github.com/ventrion/dachs/tool"
)

// Comparison is the answer. The model gets a JSON Schema made from it.
type Comparison struct {
	Warmest string `json:"warmest" description:"The city where it is warmest"`
	Advice  string `json:"advice" description:"What to wear there, in one sentence"`
}

type station map[string]float64

type place struct {
	City string `json:"city" description:"Name of the city in English"`
}

// Weather is a tool: a context and a struct in, a result and an error out.
func (s station) Weather(ctx context.Context, in place) (float64, error) {
	t, ok := s[in.City]
	if !ok {
		return 0, llm.Retryf("no station in %q; there are some in Oslo and Rome", in.City)
	}
	return t, nil
}

func newAgent(model llm.Model) (*agent.Agent[Comparison], error) {
	s := station{"Oslo": -4, "Rome": 13}
	return agent.New[Comparison](model,
		agent.Instructions("Compare the weather in the cities the user names."),
		agent.Tools(tool.New("weather", "Current temperature in a city, in Celsius.", s.Weather)),
		agent.Limit(agent.Limits{Requests: 10}),
	)
}

func main() {
	model, err := llm.Open("anthropic:claude-sonnet-5-6") // key from ANTHROPIC_API_KEY
	if err != nil {
		log.Fatal(err)
	}
	a, err := newAgent(model)
	if err != nil {
		log.Fatal(err)
	}
	res, err := a.Run(context.Background(), "Oslo and Rome")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Output.Warmest, res.Output.Advice, res.Usage)
}
```

## Test it without a key

Save it as `main_test.go` and run `go test ./...`. The scripted model says what you tell it to. Typed output arrives as a call of the tool `final_result`; for an `agent.Agent[string]` end with `agenttest.Text("…")` instead.

```go
package main

import (
	"testing"

	"github.com/ventrion/dachs/agenttest"
)

func TestAgent(t *testing.T) {
	m := agenttest.Script(
		agenttest.Call("weather", `{"city":"Rom"}`), // wrong, so the tool asks for a retry
		agenttest.Call("weather", `{"city":"Rome"}`),
		agenttest.Call("final_result", `{"warmest":"Rome","advice":"A light coat."}`),
	)
	a, err := newAgent(m)
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "Oslo and Rome")
	if err != nil {
		t.Fatal(err)
	}
	if res.Output.Warmest != "Rome" || len(m.Prompts()) != 3 {
		t.Errorf("got %+v after %d requests", res.Output, len(m.Prompts()))
	}
}
```

## Describe the data with struct tags

Tags whose names are JSON Schema keywords go into the schema, for arguments of tools and for output. They are enforced: a model that breaks one is told and tries again.

```go
package search

type Search struct {
	Query string   `json:"query" description:"What to look for" minLength:"1" maxLength:"200"`
	Sort  string   `json:"sort,omitzero" enum:"price,rating" default:"rating"`
	Limit int      `json:"limit,omitzero" minimum:"1" maximum:"50"`
	Tags  []string `json:"tags,omitempty" maxItems:"5"`
}
```

A field is required unless it is a pointer or has `omitzero` or `omitempty`. For rules that need code, use `agent.CheckOutput` for the output and `tool.CheckedBy` for arguments.

## Rules that prevent mistakes

1. **Tools are functions** of the form `func(ctx context.Context, in Struct) (Result, error)`. A tool without arguments takes `struct{}`. Describe fields with the tag `description`; doc comments are not sent to the model.
2. **Choose the error on purpose.** `llm.Retryf` asks the model to correct itself, `llm.Failf` says that something does not work, `llm.Denyf` that it is not allowed. Any other error from a tool ends the run.
3. **Everything is an option.** `agent.New`, `Agent.With` and a single `Run` take the same `agent.Option`. There is no plugin interface; an option of your own is a function that returns one.
4. **Keep secrets and identities away from the model.** Give them to a tool through its receiver, a closure or `deps`, never as an argument the model fills in.
5. **Tools that change something need approval:** `tool.NeedsApproval()`. Then handle `*agent.Paused`, which `Run` returns as an error, or answer with `agent.OnPaused` while the run goes on. In a durable workflow use the latter, see below.
6. **Keep a limit.** Without `agent.Limit` a run ends after 50 requests. `agent.Limits` also has tokens, tool calls and cost.
7. **Use a stream once.** Range over one of `Text`, `Partial` or `Events`, then call `Result` and check its error.
8. **Import a provider**, or `llm.Open` does not know it. `provider/anthropic`, `provider/openai` and so on have one each, `provider/all` has all of them.
9. **Commands and files:** `workspace.Local` does not confine commands to its directory. Use `workspace.Bubblewrap` or `workspace.Container` for a model you do not watch. They do not limit memory, processors or disk.
10. **Distrust what tools return.** Web pages, files and MCP servers can contain instructions from strangers. Asking the model to ignore them is no protection; sandboxes, approval and missing rights are.
11. **Stored conversations can contain secrets.** Protect them like the data the tools return.
12. **Durable steps:** a finished step is not repeated. If the program dies after an effect and before its result is stored, the step runs again, so pass `durable.Key(ctx)` to payment services and the like as the idempotency key.

## Patterns

These functions compile as they are.

```go
package patterns

import (
	"context"
	"encoding/json/v2"
	"errors"
	"fmt"
	"net/http"
	"os"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/kit/coder"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui/web"
	"github.com/ventrion/dachs/workspace"
)

// Continue a conversation, with options for this run only.
func followUp(ctx context.Context, a *agent.Agent[string], before *agent.Result[string]) (*agent.Result[string], error) {
	return a.Run(ctx, "And in Rome?",
		agent.Continue(before.Conversation),
		agent.Timeout(time.Minute),
	)
}

// Print text while it arrives.
func stream(ctx context.Context, a *agent.Agent[string]) error {
	s := a.Stream(ctx, "Tell me a story")
	for text := range s.Text() {
		fmt.Print(text)
	}
	_, err := s.Result()
	return err
}

// Stop for a person: store the conversation when the run pauses.
// The tool was made with tool.NeedsApproval().
func begin(ctx context.Context, a *agent.Agent[string], prompt, file string) (string, error) {
	res, err := a.Run(ctx, prompt)
	if paused, ok := errors.AsType[*agent.Paused](err); ok {
		data, err := json.Marshal(paused.Conversation)
		if err != nil {
			return "", err
		}
		return "waiting for approval", os.WriteFile(file, data, 0o600)
	}
	if err != nil {
		return "", err
	}
	return res.Output, nil
}

// Go on later, also in another process. The run can pause again.
func resume(ctx context.Context, a *agent.Agent[string], file string, approved bool) (*agent.Result[string], error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	var saved agent.Conversation
	if err := json.Unmarshal(data, &saved); err != nil {
		return nil, err
	}
	decisions := agent.Decisions{}
	for _, call := range saved.Waiting() {
		decisions[call.CallID] = agent.Deny("The user said no.")
		if approved {
			decisions[call.CallID] = agent.Approve()
		}
	}
	return a.Run(ctx, "", agent.Resume(saved, decisions))
}

// Values that differ between runs, such as the current user.
type Session struct{ Customer int }

func balance(ctx context.Context, _ struct{}) (string, error) {
	return fmt.Sprintf("balance of customer %d", deps.From[Session](ctx).Customer), nil
}

func withSession(ctx context.Context, model llm.Model) error {
	a, err := agent.New[string](model,
		agent.Needs[Session](), // forgetting agent.Deps is then an error at once
		agent.Tools(tool.New("balance", "The customer's balance.", balance)),
	)
	if err != nil {
		return err
	}
	_, err = a.Run(ctx, "What is my balance?", agent.Deps(Session{Customer: 7}))
	return err
}

// Check what the types cannot say. The model is told and tries again.
var atMostTen = agent.CheckOutput(func(ctx context.Context, words []string) error {
	if len(words) > 10 {
		return llm.Retryf("at most ten words, not %d", len(words))
	}
	return nil
})

// An agent as a tool of another one.
func editor(model llm.Model, researcher *agent.Agent[string]) (*agent.Agent[string], error) {
	return agent.New[string](model,
		agent.Instructions("Write a short article. Have the researcher find the facts."),
		agent.Tools(researcher.Tool("research", "Collects facts about a question.")),
	)
}

// An agent that works on the files of a directory, in a sandbox.
func newCoder(model llm.Model, dir string) (*agent.Agent[string], error) {
	ws := &workspace.Bubblewrap{Local: workspace.Local{Dir: dir}}
	return agent.New[string](model,
		coder.New(ws, coder.Options{Unattended: true}),
		compact.Auto(compact.Config{}), // keeps long work within the context window
	)
}

// A chat page. It has no login of its own.
func serve(a *agent.Agent[string]) error {
	return http.ListenAndServe("127.0.0.1:7932", web.Handler(a, web.Options{}))
}
```

Test a run that pauses like this. A resumed run is a run of its own, so its limits start again at zero.

```go
package patterns

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/tool"
)

func TestApproval(t *testing.T) {
	for _, approved := range []bool{true, false} {
		deleted := false
		remove := func(ctx context.Context, in struct {
			Path string `json:"path"`
		}) (string, error) {
			deleted = true
			return "deleted " + in.Path, nil
		}
		m := agenttest.Script(
			agenttest.Call("delete_file", `{"path":"a.log"}`), // the run pauses here
			agenttest.Text("Done."),                           // the model answers after the decision, also after a no
		)
		a, err := agent.New[string](m,
			agent.Tools(tool.New("delete_file", "Delete a file.", remove, tool.NeedsApproval())),
			agent.Limit(agent.Limits{Requests: 1}),
		)
		if err != nil {
			t.Fatal(err)
		}
		file := filepath.Join(t.TempDir(), "run.json")
		if text, err := begin(t.Context(), a, "Delete a.log", file); err != nil || text != "waiting for approval" || deleted {
			t.Fatal(text, err, deleted)
		}
		if _, err := resume(t.Context(), a, file, approved); err != nil || deleted != approved {
			t.Error(err, deleted)
		}
	}
}
```

## Runs that survive a restart

A workflow is a function with an ID for the work to be done. When the program dies, the function starts again from the top, and finished steps return what they returned before. With `durable.Agent()`, each request to the model and each tool call of an agent is a step. This one waits for a manager, for days if it has to:

```go
package refund

import (
	"context"
	"fmt"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

type Refund struct {
	Order string `json:"order"`
	Cents int    `json:"cents" minimum:"1"`
}

// Pay moves the money. It has to recognize a key it has seen before.
type Pay func(ctx context.Context, key string, r Refund) error

func newWorkflow(engine *durable.Engine, model llm.Model, pay Pay) (*durable.Workflow[string, string], error) {
	refund := func(ctx context.Context, in Refund) (string, error) {
		return "paid", pay(ctx, durable.Key(ctx), in)
	}
	clerk, err := agent.New[string](model,
		durable.Agent(),
		agent.Instructions("You handle complaints. Refund orders if that is justified."),
		agent.Tools(tool.New("refund", "Refund an order.", refund, tool.NeedsApproval())),
		agent.OnPaused(func(ctx context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
			decisions := agent.Decisions{}
			for _, call := range calls {
				approved, err := durable.Receive[bool](ctx, "approval") // waits for Send
				if err != nil {
					return nil, err
				}
				decisions[call.CallID] = agent.Deny("The manager has refused.")
				if approved {
					decisions[call.CallID] = agent.Approve()
				}
			}
			return decisions, nil
		}),
	)
	if err != nil {
		return nil, err
	}
	return engine.Workflow("refund", func(ctx context.Context, complaint string) (string, error) {
		res, err := clerk.Run(ctx, complaint)
		if err != nil {
			return "", fmt.Errorf("clerk: %w", err)
		}
		return res.Output, nil
	}), nil
}
```

- Begin or go on, in any process: `engine := &durable.Engine{Store: store.Dir("workflows")}`, then `w.Run(ctx, "refund-17", complaint)`. An ID that exists is continued, whatever the input is. If `ctx` ends, the workflow is only interrupted.
- Decide, also from another process: `engine.Send(ctx, "refund-17", "approval", true)`.
- In a server, register all workflows first and then run `engine.Recover(ctx)` in a goroutine, which continues what was interrupted.
- Between steps a workflow must do the same each time. Take the time from `durable.Now`, and put everything random or external into `durable.Step`.

Test the restart with a new engine on the same store:

```go
package refund

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/store"
)

func TestRestart(t *testing.T) {
	synctest.Test(t, func(t *testing.T) { // waiting takes no time in here
		data := &store.Memory{}
		paid := map[string]int{}
		m := agenttest.Script( // one script for both processes: nothing is asked twice
			agenttest.Call("refund", `{"order":"17","cents":2500}`),
			agenttest.Text("You get your money back."),
		)
		start := func() (*durable.Engine, *durable.Workflow[string, string]) {
			engine := &durable.Engine{Store: data}
			w, err := newWorkflow(engine, m, func(ctx context.Context, key string, r Refund) error {
				paid[key] += r.Cents
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			return engine, w
		}

		_, w := start()
		ctx, cancel := context.WithTimeout(t.Context(), 48*time.Hour)
		defer cancel()
		if _, err := w.Run(ctx, "refund-17", "It is broken."); !errors.Is(err, context.DeadlineExceeded) {
			t.Fatal(err)
		}

		engine, w := start()
		if err := engine.Send(t.Context(), "refund-17", "approval", true); err != nil {
			t.Fatal(err)
		}
		text, err := w.Run(t.Context(), "refund-17", "")
		if err != nil || text != "You get your money back." || len(m.Prompts()) != 2 || len(paid) != 1 {
			t.Error(text, err, len(m.Prompts()), paid)
		}
	})
}
```

## Models

`llm.Open("provider:model")` takes the key from the usual environment variable:

| Prefix | Key |
| --- | --- |
| `anthropic:` | `ANTHROPIC_API_KEY` |
| `openai:` | `OPENAI_API_KEY` |
| `azure:` | `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT` |

`openrouter:`, `google:`, `bedrock:`, `mistral:`, `groq:`, `cohere:`, `xai:`, `ollama:` and others exist too. `llm.Providers()` lists what is imported, and the overview of each provider package names its variables. To set the key or address in code, use the provider: `openai.Client{BaseURL: "http://localhost:8000/v1"}.Chat("my-model")`. Ask the user which model to use if it is not clear.

## Find the right package

| Task | Package |
| --- | --- |
| Agents, options, results | `agent`, `deps` |
| Tools, approval, sets of tools | `tool` |
| Models, messages, errors, retries, fallbacks | `llm`, `provider/...` |
| Tests | `agenttest` |
| Measuring quality | `evals` |
| Files, commands, coding | `workspace`, `kit/files`, `kit/shell`, `kit/coder`, `kit/repocontext` |
| Reading and searching the web | `kit/web`, `kit/browser` |
| Memory, stored chats | `kit/memory`, `chat`, `store` |
| Long conversations | `kit/compact` |
| Skills, plans, teams of agents | `kit/skills`, `kit/plan`, `kit/team` |
| Permissions, budgets, guardrails | `kit/permit`, `kit/limits`, `kit/guard` |
| Runs that survive crashes | `durable`, and the modules `durable/temporal`, `durable/dbos` |
| Workflows as a graph | `graph` |
| MCP client and server | module `mcp` |
| Other agents, editors, front ends | `a2a`, `acp`, `ui/web`, `ui/vercel`, `ui/agui` |
| Embeddings, images, transcription, voice | `embedding`, `imagegen`, `transcribe`, module `realtime` |
| Traces and metrics | module `otel` |
| Agents described in files | `spec`, module `yaml` |

Those marked *module* are fetched on their own, for example `go get github.com/ventrion/dachs/mcp@v0.1.1`. So are `kit/codemode` and `cmd/dachs`.

## Complete programs

Each has a test next to it. Read the one closest to your task:

- [weather](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/weather/main.go): tools and typed output
- [support](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/support/main.go): dependencies per run, checked output
- [approval](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/approval/main.go): a person decides before a tool runs
- [rag](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/rag/main.go): answers from documents
- [delegation](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/delegation/main.go): an agent that uses another one, streamed
- [workflow](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/workflow/main.go): a graph with a loop
- [chat](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/chat/main.go): a web page with stored conversations
- [durable](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/durable/main.go): a workflow that survives being killed
- [evals](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/evals/main.go): measuring and comparing agents
- [coder](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/examples/coder/main.go): a coding agent in a sandbox

## Before you say it is done

1. `go vet ./...` and `go test ./...` pass, with a test that uses `agenttest`.
2. Tools that delete, send or pay have `tool.NeedsApproval()`, and the program handles `*agent.Paused`.
3. No key is in the code.
4. If strangers can reach the agent, read [SECURITY.md](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/docs/SECURITY.md).

[PARITY.md](https://raw.githubusercontent.com/ventrion/dachs/v0.1.1/docs/PARITY.md) maps every feature of Pydantic AI to its name here and says what is missing. It is the quickest way to translate a Python program.
