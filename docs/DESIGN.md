# Design

This says why Dachs is the way it is, and what each decision costs. The rules
that follow from it are in [CONTRIBUTING.md](CONTRIBUTING.md).

## The aim

Everything Pydantic AI can do, for people who write Go. Its authors have learned
a great deal about models and providers: which model rejects a sampling
parameter, where a cache boundary has to be, what a half-finished tool call
looks like after a crash. That knowledge is taken over, together with the
recorded provider traffic it is tested with. The shape is not: decorators,
class hierarchies, dependency injection by generics and `async` answer
questions that Go does not ask.

## Layers

```
cmd/dachs            the command
ui  acp  a2a  mcp    others talk to agents, agents talk to others
kit/*                ready-made options
durable  otel        options that surround everything
agent                the loop: request, tools, output, again
tool  llm            what a tool is; what a model is
jsonschema           Go types, described for models
provider/*           models, over HTTP
```

Each layer uses only what is below it. A provider knows nothing about agents,
and the agent nothing about files or shells. The kits have no access that an
application does not have: every one of them could have been written outside of
this repository. That is the test for whether the extension mechanism is good
enough, and it was changed until all of them could be.

## Decisions

### One extension mechanism

An `agent.Option` is `func(*Setup) error`. It adds tools, instructions, settings
or hooks. Options are applied again for every run, so a variable declared inside
an option is the state of that run. There is nothing to reset, and nothing is
shared by accident. State declared outside the inner function is shared by all runs, as in any closure.

This replaces what elsewhere are capabilities, toolsets, history processors,
middleware, plugins and lifecycle classes. *The cost:* an option that does heavy
work does it for each run. Do that work before you return the option.

### Generic only where it pays

`Agent[O]` has a type parameter for the output and none for dependencies. Tools
get what they need as Go code does: from a closure or a method value. For
values that change with every run there is `deps`, which looks them up by type in
the context. *The cost:* a missing dependency is found at run time. `agent.Needs`
moves that to the start of the run.

### Errors carry decisions

Whether a tool's failure ends the run is decided by the error it returns.
`llm.Retryf` asks the model to correct itself, `llm.Failf` tells it that
something does not work, `llm.Denyf` that it is not allowed, and any other error
stops everything. This is the right default: an unexpected error, such as a
broken database connection, is not a matter to discuss with a model.
`agent.ReportToolErrors` changes that.

### Waiting is an error value too

A run that needs a person returns `*agent.Paused`. The alternatives were an
output type that everyone has to check for, or a callback that has to be there
when the answer comes, which may be next week in another process. An error
cannot be overlooked, and the conversation in it can be stored. `agent.OnPaused` is
for programs that can answer at once.

### Streams run on the caller's goroutine

`Stream` returns an iterator. Nothing happens until somebody reads it, breaking
out of the loop stops the request, and there is no channel to drain. *The cost:*
whoever needs events in two places has to distribute them.

### Messages are for all providers, details are kept

A conversation is a list of messages that every provider can read. What only one
of them understands, such as signatures of thinking or IDs of stored responses,
is kept with the part it belongs to and marked with its origin. It goes back to
that provider only. So a conversation can move from one provider to another and back.

The IDs of tool calls are what connects calls, results, approvals and the steps of
workflows. Some providers count them anew in every response. The agent makes them
unique in a conversation, by adding `-2` to one that was used before.

### Refuse, do not guess

If a provider cannot do what a prompt asks for, the result is an error that wraps
`llm.ErrUnsupported`. A setting that is dropped silently costs somebody a day.
Hints that do not change the meaning, such as caching, are the exception.

### Durability needs no engine

An agent's progress is a list of finished steps. `durable` writes them to a
`store.Store`: memory, a directory, SQL or S3. When the function is run again,
finished steps return what they returned before. The same small interface,
`durable.Backend`, has been implemented for Temporal and DBOS. For that to
work, everything a hook reads from outside goes through `durable.Step`, also in
the kits. Many tests kill a run at every single step and compare the result.

### Text that nobody wrote

What a tool returns, what a file says and what an option remarks are not
instructions of the user. Remarks of options are marked as such in the
conversation, and guards look at results before the model does. It does not make
injection impossible. Permissions, sandboxes and approval are what limits the
damage, and they do not rely on the model. [SECURITY.md](SECURITY.md) says how far each of them goes.

### Conversations are shortened, not cut

`kit/compact` replaces old parts by summaries or stubs *for the model*. The
stored conversation keeps everything. So a user can still read it, and a
different strategy can be chosen later.

### The standard library

The core has no dependencies. HTTP, SSE, JSON Schema, AWS signatures and
Google's tokens are small enough to be written well once, and the module graph of
somebody who only wants an agent stays empty. What is large, such as MCP, OpenTelemetry,
Temporal or Starlark, comes from its authors and is in a module of its own.
*The cost:* `encoding/json/v2` and other new parts need Go 1.27.

## How it is tested

- **Recorded traffic.** Providers are tested against requests and responses that
  the Pydantic AI project has recorded with the real services. A test fails if
  Dachs would send something else, so differences are deliberate.
- **Scripted models** (`agenttest`) for everything above.
- **Real programs** where that was possible here: SQLite, PostgreSQL, a browser,
  bubblewrap, containers, the MCP SDK.
- **`testing/synctest`** for everything with time, so that a week takes no time.

- **Real keys** (`internal/live`) for Anthropic, Azure OpenAI and OpenRouter, run by hand.

No other provider was tried with a real key. [PARITY.md](PARITY.md) says how each one
was checked.
