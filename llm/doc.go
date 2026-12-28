// Package llm defines what every language model has in common: messages, the
// [Model] interface, streaming events, settings, usage and errors.
//
// A conversation is a [History] of messages. What the application sends is a
// [*Request], what a model answers is a [*Response]; both are made of parts.
// Requests and responses accept different parts, which the type system enforces
// in the way go/ast separates expressions from statements.
//
// A [Model] turns a [Prompt] into a [Response]. The provider packages implement
// it; importing one also registers its name with [Open]:
//
//	import _ "github.com/ventrion/dachs/provider/anthropic"
//
//	model, err := llm.Open("anthropic:claude-sonnet-5-6")
//
// Most programs use this package through package agent. Use it directly for
// single requests that need no agent loop.
package llm
