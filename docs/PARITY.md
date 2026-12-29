# Pydantic AI and Dachs

This compares Dachs with Pydantic AI 2 and its harness, as of December 2026, page
by page of their documentation. "Pydantic AI" stands for both.

**How far to trust it.** With real keys, `internal/live` was run in December 2026
against Anthropic (Claude Haiku 5.5), Azure OpenAI (GPT-5.6 and GPT-6) and OpenRouter
(chat, decisions, images, embeddings): tools, typed output, streaming, thinking,
images, errors. No other provider was called with a real key. Connections to
providers are otherwise tested against traffic that the Pydantic AI project has recorded
with the real services, or, where there is none, against servers written after
the documentation. The column *Checked* says which:

- **recorded**: against recorded traffic of the real service
- **real**: with the real program or library, on this machine
- **written**: only against a server or model written for the test
- empty: ordinary code with ordinary tests

## Agents

| Pydantic AI | Dachs | Remarks |
| --- | --- | --- |
| `Agent`, `run`, `run_stream`, `iter` | `agent.New`, `Run`, `Stream` | One stream for text, partial output and events. No separate synchronous variants, as Go needs none |
| `output_type`, tool, native and prompted output | type parameter of `agent.New`, `agent.OutputMode` | |
| Output functions, unions, text or structure | `agent.Output` with `agent.Variant`, `agent.VariantFunc`, `agent.Choice`, `agent.Text`, `agent.TextFunc`, `agent.Image` | |
| Output validators | `agent.CheckOutput` | also for partial output |
| Dependencies, `RunContext` | closures; `deps.From`, `agent.Deps`, `agent.Needs` | |
| Instructions, dynamic and templates | `agent.Instructions`, `agent.InstructionsFunc` | templates in package `spec` |
| System prompts, reinjection | `agent.SystemPrompt` | |
| State the model sees | `agent.State` | |
| Settings, per request too | `agent.Settings`, `agent.SettingsFunc` | |
| Usage limits | `agent.Limit`, `agent.Limits` | requests, tokens, tool calls, cost |
| Cancelling, timeouts | `context.Context`, `agent.Timeout`, `agent.ToolTimeout`, `agent.End` | |
| Recovering a failed run | `agent.RunError`, `agent.Continue` | |
| Message history | `llm.History`, `agent.History`, `agent.Continue` | JSON of its own, not that of Pydantic AI |
| Agents as tools, hand-offs | `Agent.Tool`, `agent.AsTool` | |
| `override` | `agent.Override` | |
| Agent specs | package `spec`, `spec/full`, module `yaml` | the format differs |
| Direct requests | `llm.Model` | |
| Testing | `agenttest.Script`, `agenttest.Func`, `agenttest.Auto` | |
| Citations | `llm.TextPart` has them | |
| Batches | `llm.Batched`, `llm.Batcher` | Anthropic, OpenAI and Google, as in Pydantic AI |
| Four voices, authority | `llm.ContextPart`, `workspace.Info` | operator, user and nobody; see DESIGN |

## Tools

| Pydantic AI | Dachs | Remarks |
| --- | --- | --- |
| Function tools, docstrings | `tool.New` | descriptions come from struct tags, not from comments |
| Tools with their own schema | `tool.Raw`, `tool.Schema` | |
| Retries, timeouts, sequential, strict | `tool.Retries`, `tool.Timeout`, `tool.Exclusive`, `tool.Strict` | |
| Argument validators | `tool.CheckedBy` | |
| `ToolReturn`, files as results | `tool.Result` | |
| Toolsets: filtered, prefixed, renamed, prepared, combined, wrapper | `tool.Filter`, `tool.Prefix`, `tool.Rename`, `tool.Map`, `tool.Join`, `tool.Wrap` | |
| Dynamic toolsets | any `tool.Set` | |
| Approval, external tools | `tool.NeedsApproval`, `tool.Approve`, `tool.External`, `tool.Defer`, `agent.Resume` | |
| Handling deferred calls in the run | `agent.OnPaused` | |
| Tool search, loading on demand | `agent.ToolSearch`, `agent.OnDemand` | natively where the provider can |
| Including return schemas | `tool.ShowReturns` | |
| Tool metadata | `tool.Meta`, `agent.MapTools` | |
| Native tools: web search, web fetch, X search, code, files, images, MCP, memory, shell, advisor | package `native` | not Google Maps, nor OpenAI's computer tool |
| LangChain and ACI tools | | Python only |

## Capabilities and hooks

Everything here is an `agent.Option`.

| Pydantic AI | Dachs |
| --- | --- |
| Custom capabilities | an `agent.Option`, made of others |
| Hooks | `agent.Hooks` |
| Caching | `agent.Caching` |
| Compaction | `compact.Auto`, `compact.Request` |
| Image generation, web search and fetch, X search with local fallback | `agent.NativeFunc`, packages `native`, `kit/web`, `imagegen` |
| Instrumentation | module `otel` |
| Model fallback, retries | `llm.Fallback`, `llm.WithRetry` |
| Model from credentials | `llm.OpenFirst` |
| Model instructions | `llm.WithInstructions` |
| Choosing a model per step, resolving IDs | `agent.ModelFunc`, `llm.Register` |
| Content filter as error | `guard.Unfiltered` |
| Prepare, prefix and tag tools | `agent.MapTools`, `tool.Prefix` |
| Processing events and history | `agent.OnEvent`, `agent.Hooks` |
| Thinking | `agent.Thinking` |
| Thread executor | not needed |

## Models

| Provider | Chat | Checked | Not included |
| --- | --- | --- | --- |
| Anthropic | Messages, batches, counting tokens, native compaction | recorded | Files API, bash, text editor and computer tools, skills, task budgets |
| Anthropic on Vertex and Foundry | the same | written | |
| OpenAI | Responses and Chat Completions, batches, moderation | recorded | WebSocket mode, native computer tool |
| Google Gemini, Google Cloud | generateContent, batches, caches | recorded | Interactions API, Maps, MCP and computer tools |
| Amazon Bedrock | Converse | recorded | batches, `aws login`, MFA roles, prompt management |
| Mistral, Groq, Cohere, OpenRouter | their own APIs | recorded | |
| xAI | Responses | written | |
| Alibaba, Azure, Cerebras, Cloudflare, Crusoe, DeepSeek, Fireworks, Heroku, Hugging Face, LiteLLM, llama.cpp, LM Studio, Meta, MiniMax, Moonshot, Nebius, Ollama, OVHcloud, SambaNova, Snowflake, Together, Vercel, vLLM, Z.ai and others | Chat Completions | some recorded | most were only checked for address, key and known peculiarities |
| Models that make decisions: OpenAI, Google, System One, Typesafe, Cloudflare, OpenRouter, Ollama | package `decision` | some recorded | |

Left out on purpose: signing in with a subscription (GitHub Copilot, ChatGPT,
Codex, Claude), because those are not meant for other programs; Claude Agent SDK and
sentence-transformers, which are Python; the Pydantic AI gateway; GitHub Models,
which has ended. Bedrock's endpoint for Anthropic's own API can be used through `anthropic.Client`
with `Authorizer`.

| Other models | Providers | Checked | Not included |
| --- | --- | --- | --- |
| Embeddings | OpenAI, Google, Cohere, Voyage, Bedrock, Mistral, OpenRouter, Cloudflare, and all services with Chat Completions | recorded, apart from Mistral, OpenRouter and most services | sentence-transformers |
| Images | OpenAI, Google, xAI, OpenRouter, Cloudflare | recorded for OpenAI and Cloudflare, otherwise written | Imagen |
| Transcription | OpenAI, Google, Groq, Mistral, Cohere, ElevenLabs, Deepgram, Fish Audio, and all services with Chat Completions | recorded, apart from Google, Mistral and the services | |

## Connecting

| Pydantic AI | Dachs | Checked | Not included |
| --- | --- | --- | --- |
| MCP client | `mcp.Server`, `mcp.Load`, `mcp.PreferNative` | real (the official SDK) | MCP Apps, tasks; OAuth over SSE |
| MCP server | `mcp.Service` | real | a login; tools that need approval; notices of changed lists |
| AG-UI | package `ui/agui` | recorded formats | Protocol Buffers |
| Vercel AI | package `ui/vercel` | written | approvals with version 5 of the SDK |
| Web chat | `web.Handler` | real (Chromium) | an own page; it has no login |
| CLI, Pax | `cmd/dachs`, package `ui/term` | real (a terminal) | Pax's full-screen interface |
| ACP, as the agent and as the client | package `acp`, `dachs acp` | written | version 2 of the protocol, `auth/status`, subagents. No editor and no agent of others was tried |
| A2A, server and client | package `a2a` | written | REST and gRPC bindings, version 0.3, signed cards. No other SDK was tried |
| Realtime | module `realtime`, see below | recorded | |

### Voice

| Pydantic AI | Dachs | Checked | Not included |
| --- | --- | --- | --- |
| OpenAI, Azure | `realtime.OpenAI`, `realtime.Azure` | recorded | GPT-Live; other formats than PCM only written |
| Azure Voice Live | `realtime.VoiceLive` | recorded | settings that are not in the recordings, WebRTC |
| Gemini Live | `realtime.Gemini` | recorded | the Interactions API; Google Cloud, resuming and turns by hand only written |
| xAI, ElevenLabs | `realtime.XAI`, `realtime.ElevenLabs` | recorded | text output and images, which they do not have; ElevenLabs Agents |
| Fish Audio | | | needs a LiveKit room |
| Sessions: interrupting, transcripts, tools while talking, approval, handover to another model, reconnecting, keeping audio | `realtime.Connect`, `realtime.Session` | scripted | forced tools, structured output other than through tools |
| WebRTC, keys for browsers, sideband | `realtime.Answer`, `realtime.Secret` | recorded | |
| Telephone, browsers | `realtime.AcceptTwilio`, `realtime.AcceptBrowser` | browser: tried with Chromium; Twilio: written | Twilio's signature is not checked; accepting SIP calls |
| Testing | package `realtime/realtimetest` | | |

What a person has heard before they interrupted is an estimate. Otherwise a session is
a run of the agent, with its tools, hooks and limits, also for messages that arrive from work
in the background.

## Durable execution

| Pydantic AI | Dachs | Checked | Limits |
| --- | --- | --- | --- |
| Step persistence | `durable.Engine` with any `store.Store` | real (SQLite, PostgreSQL, MySQL) | |
| Temporal | module `durable/temporal` | its test environment | no server was available. A tool must not start goroutines through the run |
| DBOS | module `durable/dbos` | real (SQLite, PostgreSQL) | steps inside steps are not recorded |
| Restate, Hatchet | | | possible through `durable.Backend`; their servers were not available. Restate allows one goroutine only |
| Prefect, Airflow, Absurd, pgtask, Azure Durable Task, AWS Lambda, Render Workflows | | | Python only or bound to a service |

## Workspaces

| Pydantic AI | Dachs | Checked | Limits |
| --- | --- | --- | --- |
| Local | `workspace.Local` | real | commands are not confined |
| Bubblewrap | `workspace.Bubblewrap` | real | no limits for memory, processors and disk |
| Docker | `workspace.Container` | real, with Podman | |
| SSH | `workspace.SSH` | written | no real server was tried |
| Memory, custom | `workspace.Memory`, `workspace.Workspace` | | `workspacetest` checks implementations |
| E2B, Daytona, Modal, Sprites, Kubernetes, AgentCore, Render, Boxd, BoxLite, OpenSandbox, smolvm, Agent37 | | | implement `workspace.Remote`, which needs little more than running a command |

There are no snapshots, forwarded ports or shells that stay open between calls. Windows and macOS were not tried.

## Harness

| Pydantic AI | Dachs | Remarks |
| --- | --- | --- |
| Coder | `coder.New` | |
| Filesystem | `files.New` | |
| Shell | `shell.New` | |
| Freehand | | the shell and `compact` cover it |
| Repo context | `repocontext.New` | |
| Memory, work log | `memory.Notes`, `memory.Learn`, `memory.WorkLog` | |
| Conversation store and search | `chat.Store`, `memory.Chats` | no MongoDB |
| Skills | `skills.Offer`, `skills.Dir` | `allowed-tools` gives no permission |
| Planning, plan mode | `plan.Tasks`, `plan.First` | |
| Sub-agents | `team.Delegate` | also in the background; agents elsewhere through A2A |
| Peers | `peers.Network` | |
| Dynamic output | `shape.Designed` | |
| Dynamic workflow, code mode | module `kit/codemode` | `codemode.Tools`, `codemode.Orchestrate`; in Starlark, a dialect of Python, in the process itself; no files, mounts or remote workers, and a program starts when all of it is there |
| Runtime capability creation | module `kit/codemode` | `codemode.Library`: programs become tools, and nothing else, because Go cannot load source code into a running program |
| Tool bridge | `bridge.Tools` | tools that need approval stay outside unless you name them |
| Compaction | `compact.Auto` | no "keep results by turns" |
| Tool output limits | `compact.LimitResults` | |
| Guardrails | `guard.Input`, `guard.Output`, `guard.Args`, `guard.Results`, `guard.Judge` | |
| Prompt injection defender | `guard.Injections`, `guard.Results` | patterns and a model; not tried with real attacks |
| Artifact scanning | `guard.Files`, `guard.Workspace` | |
| Tool call and trajectory judge | `guard.JudgeCalls`, `guard.Supervise` | |
| Approval reviewer, deny unanswered | `guard.ReviewApprovals`, `guard.DenyUnanswered` | |
| Permissions | `permit.Calls` | no PowerShell |
| Ask user | package `kit/ask` | |
| Background tools | `background.Tools` | |
| Goal, refine, require verification | `finish.WhenReached`, `finish.WhenRefined`, `finish.WhenChecked` | |
| Adaptive reasoning, model router, advisor | `models.AdaptEffort`, `models.Route`, `models.Advise` | |
| Detect loops, tool budgets, wrap up at limits, remaining budget | `limits.StopLoops`, `limits.Calls`, `limits.WrapUp`, `limits.ShowRemaining` | |
| Spend | `limits.Budgets`, package `pricing` | |
| Reminders, timers, time, directory, cross-model labels, cache warnings | `remind.That`, `remind.Timers`, `remind.Time`, `remind.Directory`, `remind.OtherModels`, `remind.WatchCache` | |
| Repair arguments, report tool errors, stale files | `agent.RepairArguments`, `agent.ReportToolErrors`, `files.Changes` | |
| Managed prompts | `prompts.Managed` | any `prompts.Source`; none for Logfire |
| Step persistence | packages `runlog`, `durable` | |
| Media | `media.Tools`, `media.Describer`, `media.Transcriber` | |
| File conversion | `convert.Files`, `convert.Text` | PDF and old Office formats only through a program such as pdftotext |
| Smart search | `search.Workspace` | reads all files each time, at most 32 MB |
| Researcher, browser, computer, web services | packages `kit/research`, `kit/browser`, `kit/computer`, `kit/web` | not "find similar", answers and crawls of the search services; in the browser no scripts, uploads or frames of other sites. The services were tried against recorded and documented responses only, and DuckDuckGo, which has no documentation, only against a page written by hand; the browser with Chromium, the desktop only with an imitation |

Not included, because an MCP server exists or is the better way: GitHub, Linear,
Notion, Slack, Google Workspace, PostHog, Pylon, StackOne, Grain, Day AI, Ordinal,
Macroscope, Pixeltable, LocalStack, Logfire. Not included, because they are
about developing Pydantic AI or in Python itself: its documentation tool, GitHub
agentic workflows, mutation testing, IPython.

## Graphs and evals

| Pydantic AI | Dachs | Remarks |
| --- | --- | --- |
| Graphs, the builder, joins, persistence, Mermaid | package `graph` | |
| Datasets, cases, evaluators, reports | package `evals` | files have another format |
| LLM judge, G-Eval, RAG and translation rubrics | `evals.Judge`, `evals.GEval`, `evals.Faithfulness`, `evals.Translation` | |
| Spans, agentic evaluators | `evals.HasSpan`, `evals.Trajectory`, `evals.CalledTools` | |
| Report evaluators | `evals.Analyzer` | |
| Several runs, retries, concurrency, life cycle | `evals.Options` | |
| pytest | `Report.Check` in an ordinary test | |
| Online evaluation | `evals.Monitor` | |
| Generating datasets | `evals.Generate` | |
| Logfire | module `otel` | reports are not sent to Logfire's pages for evals |
| Ragas, DeepEval | `evals.FuncOf` | Python; call them as a service |

## Observability

`otel.Trace` follows the conventions of OpenTelemetry for generative AI as they
are in their main branch, so names may still change. It was not tried with a real backend.
On Temporal, a run has a span for each of its steps. Steps of graphs and the single
responses of a voice session have no spans.
