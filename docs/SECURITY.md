# What protects against what

An agent does what a model says, and a model says what the texts it reads make
likely. Some of these texts come from strangers: web pages, e-mails, files,
results of tools. So assume that sooner or later a model will ask for something
harmful, and decide what happens then. Nothing in Dachs that works by
persuading a model is a protection.

## Boundaries

These hold no matter what the model wants.

| | What it does | What it does not do |
| --- | --- | --- |
| `workspace.Bubblewrap` | Commands see the working directory, further directories you name, and the system's programs without the right to write. No network unless you allow it | No limits for memory, processors and disk |
| `workspace.Container` | The same with a container of yours | Is as good as the container's settings |
| `workspace.Local` | The file tools stay in the directory, also when links lead out of it | **Commands are not confined at all** |
| `tool.NeedsApproval`, `tool.Approve` | The run pauses until a person has agreed to this call with these arguments | People get used to agreeing |
| `kit/web`, and files that are loaded from a URL | No request reaches private networks and the metadata services of clouds, also not after redirects or by way of DNS | A public address can still carry information out. `web.Options.Known` and `Domains` limit that |
| `kit/browser` | The same for all connections of the browser, through a proxy in the program | Do not give it a profile that is logged in to anything |
| `agent.Limit`, `limits.Budgets` | End a run that uses too much | Work that is under way is still paid for |
| `kit/codemode` | Programs of the model can only calculate and call the tools they were given, within limits. Every call passes the same checks and approvals as without a program | The tools can do what they can do. The limit for calculating rests on what each operation of the interpreter was found to cost; if strangers can influence the programs, also set `agent.Timeout` and a memory limit for the process |

## Rules about commands

`kit/permit` reads shell commands and decides which are allowed, forbidden or
have to be asked about. A shell offers countless ways to say something, so:

- what it cannot take apart with certainty, it asks about. It never allows it;
- a rule that forbids something is a seat belt and not a wall. Where a command
  must be impossible, use a sandbox that does not have it.

Without rules for a kind of tool, people are asked.

## Two things that are easily overlooked

**What an agent leaves behind.** An agent in a sandbox can still write to the
directory it works in. A changed `Makefile`, a test, an editor's settings or a
hook of git are executed later by you, outside of the sandbox. Read the changes
first. `dachs -code -sandbox` keeps `.git/config` and `.git/hooks` from being
changed if they exist.

**What an agent saves for later.** Notes of `kit/memory` and programs in a
`codemode.Library` are read by the model in later runs, and so is what a stranger
got it to write there. `Library.Approval` has a person look first. Do not share
either between users who do not trust each other.

**What a server claims.** Descriptions of the tools of an MCP server are read by
the model, and its hints, such as "only reads", are what it says about itself.
Dachs does not use these hints to do without approval unless you set
`mcp.Server.TrustHints`.

## When others can connect

- **There is no login** in `ui/web`, the other handlers of `ui`, `mcp.Service`,
  `a2a` and the servers of the command. Put them behind something that knows who
  is asking, and have the function `Owner` in the options of `ui` and `a2a` return
  that user. Without it, whoever knows the ID of a conversation or a task can read
  and continue it.
- With `ui.Options.Chats` the server keeps the conversations. Without, the client
  sends the whole conversation each time and can invent any part of it, except
  approvals: these are only valid with a signature that the server has given
  out for the same call. It can send an old request with its approval again. So
  keep the chats on the server if a tool must not run twice.
- A client can only deliver the results of tools made with `tool.External`. Those
  of a tool that returned `tool.AwaitResult` come from your program, with
  `agent.Resume`; the handlers of `ui` and `a2a` refuse them from a client. If
  you write a handler of your own, ask `agent.PendingCall.ByClient`.
- `ui.Options.Visibility` says which tools a user does not get to see.
- `realtime.AcceptTwilio` does not check Twilio's signature. Do that before you
  call it, or put something into the address that nobody can guess.

## Secrets

- Keys are sent only to the address they belong to. If a server redirects a request
  with a key to another host, the request fails.
- Conversations, the records of `runlog` and the traces of `otel` contain what
  was said, which can be confidential. `otel.Config` has `NoContent` and `Redact`.
- Users of `ui` are only told the kind of an error, since its text can contain
  what is not meant for them. `ErrorText` changes that.
- A spec can name any environment variable as a key and the address it is sent
  to. Load specs only from people who may know all secrets of the program.

## If you find a mistake

The rules here have tests. Some of them run thousands of spellings of a forbidden
command in a real shell, or exchange files for links while they are being opened.
That is no proof that there are no more mistakes, and no outside party has
looked for them yet.
