# Dachs

Dachs is a framework for AI agents in Go. It does what
[Pydantic AI](https://ai.pydantic.dev) does for Python, but it is designed for
Go: agents are values, tools are functions, everything else is an option.

[Website](https://dachs.ventrion.dev) ·
[Guide for coding agents](https://dachs.ventrion.dev/agents.md) ·
[Reference](https://pkg.go.dev/github.com/ventrion/dachs) ·
[Releases](https://github.com/ventrion/dachs/releases) ·
[Security](docs/SECURITY.md)

```go
type Forecast struct {
	Summary string  `json:"summary"`
	High    float64 `json:"high" description:"In degrees Celsius"`
}

a, err := agent.New[Forecast](anthropic.New("claude-sonnet-5-6"),
	agent.Instructions("You are a meteorologist."),
	agent.Tools(tool.New("weather", "Current weather in a city.", station.Weather)),
)
if err != nil {
	return err
}
res, err := a.Run(ctx, "What's Oslo like tomorrow?")
if err != nil {
	return err
}
fmt.Println(res.Output.High) // a float64, checked against the schema
```

`station.Weather` is an ordinary method, `func(ctx context.Context, in Place)
(Weather, error)`. The model gets a schema made from its types. If the model
gets the arguments or the answer wrong, it is told why and tries again.

## What is in it

- **Models** of Anthropic, OpenAI, Google, Amazon Bedrock, Mistral, Groq, Cohere,
  xAI, OpenRouter and some thirty services with OpenAI's API, behind one interface, with
  streaming, fallbacks, retries, batches, prompt caching, prices.
- **Agents** with typed output, tools, approval by people, limits, message
  history, streaming of partial output, agents as tools of other agents.
- **Kits**, ready-made options for agents: files, shell, coding, web, memory,
  skills, planning, compaction of long conversations, guardrails, permissions,
  teams of agents, and more, in [`kit`](kit).
- **Workspaces**: the same file and shell tools on this machine, in a sandbox, in
  a container or over SSH.
- **Durable runs** that survive crashes and wait for days, with nothing but a
  directory or a database, or on Temporal or DBOS.
- **MCP** in both directions, **ACP** for code editors, **A2A** for agents
  elsewhere, a **chat page**, the protocols of the Vercel AI SDK and AG-UI, and a
  command line.
- **Voice** conversations in real time with OpenAI, Azure, Gemini, xAI and ElevenLabs.
- **Embeddings, images and transcription**, the last also with ElevenLabs, Deepgram and
  Fish Audio.
- **Evals**, tracing with OpenTelemetry, typed graphs, agents described in YAML.

[docs/PARITY.md](docs/PARITY.md) compares it with Pydantic AI in detail,
including what is missing and what could not be tried against the real service.

## Start

Dachs needs Go 1.27. The core has no dependencies outside the standard library.

```sh
go get github.com/ventrion/dachs
```

```go
model, err := llm.Open("openai:gpt-5.2") // key from OPENAI_API_KEY
```

`llm.Open` knows the providers that are imported; `provider/all` imports them all:

```go
import _ "github.com/ventrion/dachs/provider/all"
```

Or use a provider directly, which is type-safe and allows any setting:

```go
model := openai.Client{Key: key, HTTP: client}.Responses("gpt-5.2")
```

The [examples](examples) are small programs, each with a test:

| | |
| --- | --- |
| [weather](examples/weather) | tools and typed output, the place to begin |
| [support](examples/support) | dependencies that change per run, checked output |
| [approval](examples/approval) | a person decides before a tool runs, later and elsewhere |
| [rag](examples/rag) | answers from documents, found by meaning |
| [delegation](examples/delegation) | an agent that uses another one, streamed |
| [workflow](examples/workflow) | a graph of steps with a loop |
| [chat](examples/chat) | a web page with stored conversations |
| [durable](examples/durable) | a workflow that survives being killed |
| [evals](examples/evals) | measuring and comparing agents |
| [coder](examples/coder) | a coding agent in a sandbox |
| [voice](realtime/examples/voice) | a waiter to talk to in the browser |

## With a coding agent

Dachs is newer than what most models have learned. This installs a skill that teaches it to
Claude Code; `--agent` also takes `codex`, `cursor`, `github-copilot`, `gemini-cli` and many
others:

```sh
gh skill install ventrion/dachs dachs-go-agents --agent claude-code
```

Or tell your agent where to look, for example in the `AGENTS.md` or `CLAUDE.md` of your project:

```
This project uses Dachs (github.com/ventrion/dachs) for AI agents. Before writing code
with it, read https://dachs.ventrion.dev/agents.md and look up names with go doc.
```

## Five things to know

**Options are everything.** The same `agent.Option` can be given to `agent.New`,
to `Agent.With` and to a single `Run`. Limits, memory, guardrails and tracing
are options. An option of your own is a function; there is no plugin interface.

```go
res, err := a.Run(ctx, "And in Rome?",
	agent.Continue(res.Conversation),
	agent.Limit(agent.Limits{Requests: 5}),
	agent.Timeout(time.Minute),
)
```

**Errors talk to the model.** A tool that returns `llm.Retryf("no customer %q;
search first", name)` has the model correct itself. `llm.Failf` says that
something does not work, `llm.Denyf` that it is not allowed. Any other error ends the run.

**Waiting is an error value.** If a tool needs a person, `Run` returns
`*agent.Paused` with the conversation, which can be stored as JSON. Continue
with `agent.Resume` whenever the decision is there.

**Streams are iterators.**

```go
s := a.Stream(ctx, "Tell me a story")
for text := range s.Text() {
	fmt.Print(text)
}
res, err := s.Result()
```

**Tests need no network.** `agenttest.Script` is a model that says what you tell
it to and remembers what it was asked:

```go
m := agenttest.Script(agenttest.Call("weather", `{"city":"Oslo"}`), agenttest.Text("Cold."))
```

## The command

`cmd/dachs` is a program for the terminal, built from the packages:

```sh
go install github.com/ventrion/dachs/cmd/dachs@latest
dachs -m anthropic:claude-sonnet-5-6        # a chat
dachs -code                                 # an agent that works in this directory
dachs -web brave "What is new in Go?"       # with a search on the web
git diff | dachs -p "Write a commit message for this:" -
dachs web -a agent.yaml                     # a chat page for an agent in a file
dachs mcp -a agent.yaml                     # the agent as an MCP server
dachs a2a -a agent.yaml                     # the agent for other agents
dachs acp -code                             # the agent of an editor, such as Zed
```

## Modules

What needs other modules is a module of its own, so that you only get what you
use: `mcp`, `otel`, `yaml`, `realtime`, `kit/codemode`, `durable/temporal`,
`durable/dbos` and `cmd/dachs`. Get them by their path, for example
`go get github.com/ventrion/dachs/mcp`. They are released together, with the same version.

Before version 1, a new minor version (0.2, 0.3) may change what exists.

## More

- [docs/DESIGN.md](docs/DESIGN.md): why it is the way it is
- [docs/PARITY.md](docs/PARITY.md): Pydantic AI and Dachs side by side
- [docs/SECURITY.md](docs/SECURITY.md): what protects against what, to read before strangers can
  reach your agent
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md): rules and a map for working on it
- `go doc github.com/ventrion/dachs/agent`: every package has an overview with an example

## Licence

Dachs is under the [Apache License 2.0](LICENSE). Parts made by others are under the
MIT License, which lies next to them:

- the prices in [`pricing`](pricing/LICENSE.genai-prices), from Pydantic's genai-prices
- recordings of providers, for tests only, from Pydantic AI
  ([`internal/replay/LICENSE`](internal/replay/LICENSE), [`realtime/testdata/LICENSE`](realtime/testdata/LICENSE))
- the tests of [`jsonschema`](jsonschema/testdata/suite/LICENSE), from the JSON Schema Test Suite
