---
name: dachs-go-agents
description: Write, test and debug AI agents in Go with the framework Dachs (github.com/ventrion/dachs). Use it when go.mod or the code mentions Dachs, or when the user has chosen Dachs, for tools, typed output, streaming, approval by people, durable runs, MCP or tests with a scripted model. Not for Go programs without Dachs, and not for work on Dachs itself.
license: Apache-2.0
compatibility: Needs Go 1.27 or later. Works offline once the module is downloaded.
---

# AI agents in Go with Dachs

You probably do not know Dachs from your training. Do not write from memory or by analogy with other frameworks.

1. **Look at the project.** Run `go version`, and `go list -m github.com/ventrion/dachs` if there is a `go.mod`. If Go is older than 1.27, tell the user; do not raise the version of an existing project without asking.
2. **Read [references/guide.md](references/guide.md)**, all of it, before you write code. It says when Dachs does not fit, and has a program with its test to start from, the rules that prevent mistakes, patterns that compile, durable workflows, and a map of the packages. Its links need a network; the rest does not. It is for the version in its `go get` command. If the project has another version, `go doc` decides.
3. **Look up every name the guide does not show:** `go doc github.com/ventrion/dachs/agent` for a package, `go doc github.com/ventrion/dachs/agent.Limits` for a type or function. Read signatures before you use them.
4. **Write the agent as a function that takes an `llm.Model`,** and its test with `agenttest.Script`. You need no key and no network for that. Do not call a real model unless the user wants it.
5. **Cover what can go wrong:** a tool that gets wrong arguments, a denied approval, a limit that is reached.
6. **Finish** with `gofmt -l .`, `go vet ./...` and `go test ./...`. Tell the user what you did not try, such as a run with a real model.

Use the user's words for what the agent should do; ask which model to use if it matters and is not clear. Never put keys into the code.
