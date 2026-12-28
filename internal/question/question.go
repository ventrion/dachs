// Package question turns tool calls that wait for an answer into questions that
// a protocol can show to a user.
package question

import (
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/kit/ask"
)

// From returns the questions of a call. known is false if it is not a call of
// package ask; there is one question then, without options, and any text is an
// answer.
func From(call agent.PendingCall) (q ask.Questions, known bool) {
	if q, err := ask.From(call); err == nil {
		return q, true
	}
	text := "The agent needs an answer."
	for _, key := range []string{"question", "message", "prompt"} {
		if s, ok := call.Meta[key].(string); ok && s != "" {
			text = s
			break
		}
	}
	return ask.Questions{List: []ask.Question{{Header: "Answer", Text: text}}}, false
}

// Text writes questions down for users who can only answer with a message.
func Text(q ask.Questions) string {
	var b strings.Builder
	for i, x := range q.List {
		if i > 0 {
			b.WriteString("\n")
		}
		b.WriteString(x.Text + "\n")
		for _, o := range x.Options {
			b.WriteString("- " + o.Label)
			if o.Description != "" {
				b.WriteString(": " + o.Description)
			}
			b.WriteString("\n")
		}
	}
	return b.String()
}
