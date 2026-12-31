# Working on Dachs

Dachs is an AI agent framework for Go. It covers what [Pydantic AI](https://ai.pydantic.dev)
covers, but it is designed for Go and is not a port. When you add something that
exists in Pydantic AI, take over *what it can do* and *what its authors learned
about the providers*. Do not take over its class hierarchy, names or idioms.

## Design rules

1. **The zero value is useful.** `openai.Client{}` works, with the key from the
   environment. Add a field to a struct before you add a constructor argument,
   and a constructor only where a zero value cannot work.
2. **One extension mechanism.** Everything that changes an agent is an
   `agent.Option`. An option is applied to a fresh `agent.Setup` for every run,
   so variables created inside it are per-run state and need no reset. Do not
   invent middleware types, plugin interfaces or managers. See the package
   documentation of `agent` and `agent/ondemand.go`, `agent/search.go` for
   real examples.
3. **Accept functions, not one-method interfaces that only exist for users to
   implement.** Tools are ordinary functions: `tool.New(name, description,
   func(ctx context.Context, in Args) (Result, error))`.
4. **`context.Context` first, errors last.** Everything that blocks takes a
   context and stops when it is cancelled. Return errors; wrap them with `%w`.
   Never panic because of input, never log, never call `os.Exit`, no
   global mutable state besides the provider registries.
5. **Errors are values to test for.** Use the kinds in `llm/errors.go`
   (`ErrRateLimited`, `ErrUnsupported`, …). A new sentinel or type is only
   justified if callers will act on it.
6. **Refuse, do not guess.** What a provider cannot do is an error that wraps
   `llm.ErrUnsupported`, not something silently dropped. The exception is a
   *hint* that does not change the meaning (caching, a sampling parameter a
   reasoning model rejects).
7. **Streams are `iter.Seq2` push iterators** that run on the caller's
   goroutine. Starting a goroutine needs a reason, and somebody waits for it.
8. **Few names.** Before you export something, ask whether a user needs it. Say
   `Client`, not `OpenAIProviderClient`; the package name is part of the name.
   No getters, no builder chains, no `Interface` suffixes, no `util` packages.
9. **Standard library only** in the root module (Go 1.27: use `encoding/json/v2`
   through `internal/jsonx`, `uuid`, `iter`, `maps`, `slices`, `sync.WaitGroup.Go`,
   `errors.AsType`, `new(expr)`, `testing/synctest`). What needs a dependency goes into
   a nested module.

## Style

- Comments say what a caller needs to know, or why the code does something
  surprising. No comment repeats the code. Every exported name has a doc comment
  in plain, full sentences; each package has a package comment with a short example.
- Prefer one clear function of 60 lines to six helpers used once. Prefer tables
  to switch statements that repeat themselves. No dead code, no TODOs, no
  commented-out code, no "for future use".
- `gofmt`, `go vet ./...` and `go test -race ./...` are clean.
- Tests can run in any order and more than once in a process. What starts goroutines is
  tested with `go test -race -shuffle=on -count=20` before it is done: a test that fails
  once in a while has usually found a mistake in the code. Time in tests comes from
  `testing/synctest`; wait with `synctest.Wait`, not with `time.Sleep`.

## Map

Packages marked with * are modules of their own, because they need dependencies.

| Package | Contents |
| --- | --- |
| **Core** | |
| `llm` | messages, `Model`, streaming (`Assembler`), errors, retries, fallback, batches |
| `jsonschema` | schemas from types, validation, transformations |
| `tool` | functions as tools |
| `agent` | the agent loop, options, output, hooks, approvals |
| `agenttest` | scripted models for tests |
| `native` | tools that a provider runs |
| `deps` | dependencies in a context, for tools that cannot be closures |
| `spec`, `spec/full`, `yaml`* | agents described by data; `full` knows everything in the root module |
| **Models** | |
| `provider/*` | connections to providers |
| `embedding`, `imagegen`, `transcribe` | models that do something else |
| `realtime`* | conversations by voice |
| `decision` | models that choose instead of writing; a provider below `agent` |
| `pricing` | what a response has cost |
| **Around the loop** | |
| `store`, `store/sqlstore`, `store/s3store` | a key-value store with revisions; all persistence builds on it. `store/storetest` checks implementations |
| `chat` | conversations kept between runs |
| `runlog` | a record of runs, to look at or continue from |
| `durable`, `durable/temporal`*, `durable/dbos`* | workflows and agents that survive crashes |
| `graph` | workflows as typed graphs with branches, forks and joins |
| `evals` | test cases for agents, evaluators, reports, monitoring |
| `otel`* | traces and metrics |
| `workspace` | files and commands: local, confined, in a container, over SSH. `workspace/workspacetest` checks implementations |
| **Other programs** | |
| `ui`, `ui/agui`, `ui/vercel`, `ui/web`, `ui/term` | protocols for chats in a browser, a page, a terminal |
| `mcp`* | the Model Context Protocol, as client and server |
| `acp` | the Agent Client Protocol, for editors, as agent and client |
| `a2a` | the Agent2Agent protocol, as server and client |
| `cmd/dachs`* | the command |
| **Abilities** (`kit/…`) | |
| `files`, `shell`, `repocontext`, `permit`, `coder` | work on files with commands, what is allowed, and all of it together |
| `web`, `browser`, `computer`, `research` | the web, a browser, a desktop, and reports with sources |
| `media`, `convert`, `search` | files other than text, and finding things in many files |
| `codemode`*, `bridge` | tools called from programs that the model writes |
| `memory`, `skills`, `prompts`, `remind` | what an agent knows, and when |
| `plan`, `finish`, `limits`, `compact` | tasks, being done, budgets, long conversations |
| `models`, `shape` | which model, how much effort, which structure |
| `team`, `peers`, `background`, `ask` | other agents, slow tools, people |
| `guard` | checks of what goes in and comes out |
| **Internal** | |
| `internal/jsonx` | JSON encoding with the project's options |
| `internal/httpx` | the HTTP client of all providers: auth, errors, SSE, forms |
| `internal/safehttp` | requests that cannot be pointed at internal addresses |
| `internal/speech` | what the transcription services share |
| `internal/awsauth`, `internal/gcpauth` | credentials of the clouds |
| `internal/jsonrpc`, `internal/question` | for `acp` and `a2a` |
| `internal/tokens` | estimates how many tokens a text has |
| `internal/transcript` | writes down a conversation for a model to read as material |
| `internal/textsearch`, `internal/gitignore`, `internal/jsonrepair`, `internal/registry` | small helpers |
| `internal/replay` | recorded provider traffic for tests |
| `internal/integration`* | tests that need drivers or servers |

`examples` has one program for each larger topic, with a test, and `realtime/examples` one for voice. [DESIGN.md](DESIGN.md)
explains the decisions behind all this, [SECURITY.md](SECURITY.md) what must not break, and
[PARITY.md](PARITY.md) lists what Pydantic AI has and where to find it here.

## Extending agents

Ready-made abilities live in `kit/<name>`, each a small package whose main
function returns an `agent.Option` or a `tool.Set`. What an option can use:

- `agent.Tools`, `agent.InstructionsFunc`, `agent.State` (tells the model about
  something that changes, only when it has changed), `agent.OnDemand`;
- `agent.Use(agent.Hooks{…})` to surround runs, requests, tool calls and output.
  The hooks are, in the order of a step: `Run`, `Compose` (something has
  happened), `History` and `TooLong` (shorten the conversation, the latter after the model
  has refused it), `Inform` (what the model has to know all the time), `Tools`,
  `Request`, `Args` (before a call is checked and approved), `Tool`, `Output`,
  `Event`, and `Paused` (decide about calls that wait);
- `s.Last(…)` to run after all other options, `s.Surround(…)` to add hooks outside
  of all others, `s.Run()`, which is nil while `agent.New` checks the options,
  `s.Context()`. A function given to `Last` can call `Last` again to come after the
  others that did: `durable.Agent` does so twice and `otel.Trace` three times,
  so that spans are the innermost and are not opened for steps that are repeated;
- the fields `Kind` of `tool.Tool`, which says what a tool does (read, edit, execute, …)
  to approvals and user interfaces, and `Hidden`, for tools that only other tools call;
- inside of hooks and tools `agent.RunFrom(ctx)`: `Messages`, `Usage`, `Emit`
  (your own event types implement `agent.Event`), `Steer`/`Enqueue` (give the
  model something to read), `Go` (background work), `Value` (state shared between options
  of one run), `Meta`, `Call` (call another tool), `SubmitOutput`, `Spend`,
  `Conversation`;
- `agent.RunFrom(ctx).Runtime()` for time, IDs and goroutines, so that it works in
  workflow engines. Anything random or external that is not a tool call or a
  model request goes through `durable.Step`, which just calls the function
  outside of a workflow. That includes reading a mailbox or a file in a hook: when
  a workflow is repeated, the model's earlier answers are played back, and must
  not be shown news they were given without;
- `(*Run).Cleanup` for what has to be closed when the run ends;
- `llm.Retryf`, `llm.Failf` and `llm.Denyf` answer the model instead of ending the
  run: try again, it doesn't work, you may not. `tool.AskApproval` and `tool.AskUser`
  wait for a person;
- `(*Run).Allow` asks whether the limits leave room for more, `(*Run).Effects` and `Apply`
  take what a call has changed in the run to another process.

Persistent things take a `store.Store`.

Conventions of `kit`, for which `kit/limits` and `kit/compact` are the models:

- An ability is a function that takes a config struct whose zero value works and
  returns an `agent.Option`: `limits.StopLoops(limits.Loops{})`. Things that
  belong together share a package; the package name is part of the name.
- State of a run lives in variables created inside the option, or in
  `run.Value(key{}, …)` if several options share it.
- Remarks to the model are an `llm.ContextPart` with `Authority:
  llm.OperatorAuthority` and the name of the ability as `Source`. Something that
  has happened is added with `Compose`. Something the model must know all the time
  is returned by `Inform` (or `agent.State`), which is asked again when a
  compaction has hidden it. What is for one request only is added with
  `(*llm.Prompt).Append` in a `Request` hook. Text that comes from
  somewhere else (files, web pages, other models) has `llm.NoAuthority`.
- Prompts are short, say what to do and why, and are written anew for this
  project. A model that judges or summarizes gets its material through
  `internal/transcript`, which keeps text from posing as something else.
- Another model is asked with a small agent that also has `durable.Agent()`. Its
  usage counts towards the run by itself. A nil `Model` in a config means the
  model of the run.
- Events are structs with an `EventKind`; nothing is logged.
- Content that neither the user nor the application wrote but that has to be a
  `llm.UserPart`, such as files returned by a tool in the background, has an
  `Author`. It never counts as consent.
- An option must also work when the run is streamed, resumed after a pause,
  repeated in a workflow, and when two tools run at the same time.
- Never lose what was said: hide it from the model with
  `llm.ToolResultPart.Stub` or a compaction, but leave it in the history.

A package that specs can use has a function `Register(r *spec.Registry, …)`
that adds its abilities, with a separate config type with `json` and
`description` tags if the one for Go contains functions or models.

A dependency makes a package a nested module with `replace
github.com/ventrion/dachs => ../..` in its `go.mod`, and it gets an entry in
`internal/release.sh`. Tests use `agenttest` models and never the network.

## Providers

`provider/openai/chat.go` is the reference. A provider package has

- `type Client struct` with `Key`, `BaseURL`, `HTTP *http.Client`,
  `Header http.Header` and what else it needs; its zero value reads the
  environment;
- a method per API: `Chat(model)`/`Model(model) llm.Model`,
  `Embeddings(model) embedding.Model`, `Images(model) imagegen.Model`,
  `Transcription(model) transcribe.Model`;
- `New(model string) llm.Model`, short for `Client{}.Model(model)`;
- `init`, which calls `llm.Register("name", …)` (and the `Register` of
  `embedding` and so on). The function registered returns an error if the key is missing;
- `type Options struct` with settings only this provider has, read with
  `llm.OptionsOf[*Options](p.Settings)`;
- a function that describes models by name: an `llm.Profile` plus an unexported
  struct with quirks.

How the pieces work together:

- `p.Turns(llm.TurnOptions{…})` reduces a prompt to a system prompt and
  alternating turns; do not walk `p.Messages` yourself.
- `llm.Assembler` builds the response and emits the stream events. `Generate`
  runs the same code with a single chunk, so there is one implementation of
  parsing.
- `httpx.Client.JSON` and `.Events` send requests, and turn failures into
  `*llm.APIError`. `Settings.Headers/Body/Timeout` are handled there. Use
  `httpx.Guard` for any other request with a key: it does not follow redirects to
  other hosts with it.
- Parts that only make sense to the provider that made them (signatures, IDs)
  carry an `llm.Origin`; check `Origin.IsFrom(provider)` before you send them back.
  Data that has to survive a round trip goes into `Origin.Details`.
- `ToolCallPart.Object()` returns arguments that are certain to be valid JSON.
- `prompt.Settings` that the API does not have are ignored if they are hints and
  refused if not. Token counts follow the rules in `llm.Usage`: cached tokens
  are part of `InputTokens`.

Test a provider against recordings of the real API:

```sh
internal/replay/convert.py CLONE provider/x/testdata name=models/cassettes/test_x/test_something
```

converts recordings of the Pydantic AI project (`CLONE` is a checkout of its
repository). `replay.Load(t, "name")` plays one, and `tape.Compare(paths…)`
checks that the requests equal the ones the API has accepted. Look at every
difference before you list its path as expected: either it is a deliberate
choice, or a bug. Pick recordings that cover text, streaming, tools, structured
output, thinking with signatures, native tools, images and documents, and errors.
Keep the test data of a package below about 1 MB; skip recordings above 200 KB.
Forms are recorded with their fields and the names and types of their files, and other
uploads with their type only.

With keys for the real services, `internal/live` tries them for a few cents. It only
runs if `DACHS_LIVE` is set:

```sh
DACHS_LIVE=1 ANTHROPIC_API_KEY=… go test -v ./internal/live
```

## Releases

All modules are released together, with the same version:

```sh
internal/release.sh v0.2.0
```

sets the version, commits that, installs everything from a copy like a stranger
would, and makes a tag for each module. It pushes nothing, but prints the command
that does. Run it when the tests of all modules have passed on GitHub
(`.github/workflows/test.yml`; a new module gets an entry there too). A version that was pushed is
kept by Go's proxy for good: if it has a mistake, release the next one.

Then publish the release on GitHub. That starts `.github/workflows/public.yml`, which
installs each module from Go's proxy (`internal/smoke.sh`), and tests the guide on
[dachs.ventrion.dev](https://dachs.ventrion.dev/agents.md) with the new version. The website
fails until it has the guide of that version: the README of the branch `gh-pages` says how.

`skills/dachs-go-agents` is a skill that teaches coding agents to use Dachs, and has the guide.
Change the guide there and not on the website. Its code is compiled by the tests in
`internal/skill`; `gh skill install` gives people the skill of the latest release.

`cmd/dachs` has a `go.work` instead of `replace`, because `go install` with a version
refuses modules that have it.
