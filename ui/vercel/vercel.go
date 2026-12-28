// Package vercel serves an agent to the Vercel AI SDK: the hook useChat and
// everything else that speaks its UI message stream protocol.
//
//	http.Handle("/api/chat", vercel.Handler(assistant, vercel.Options{}))
//
// The conversation is kept by the browser unless [ui.Options.Chats] is set. Read
// the documentation of package ui about what a malicious client can do with it.
//
// Tools can send data of their own while they work:
//
//	agent.RunFrom(ctx).Emit(&vercel.Data{Name: "progress", ID: "import", Data: 40})
//
// Three kinds of tools need the browser. The result of a [tool.External] is
// delivered with addToolOutput, as is the answer to a tool that has returned
// [tool.AskUser]. A tool with [tool.NeedsApproval] waits for
// addToolApprovalResponse, which AI SDK 5 does not have. Set
// sendAutomaticallyWhen in the front end, so that the answer starts a new
// request.
//
// To do more than [Handler] does, write a handler with the same three steps:
//
//	func serve(w http.ResponseWriter, r *http.Request) {
//		in, err := o.Read(w, r)
//		if err != nil {
//			o.Fail(w, err)
//			return
//		}
//		run, err := o.Start(r, in)
//		if err != nil {
//			o.Fail(w, err)
//			return
//		}
//		o.Write(w, in, assistant.Stream(o.Context(r), "", run, agent.Deps(db)))
//	}
package vercel

import (
	"crypto/rand"
	"encoding/json/jsontext"
	"net/http"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/ui"
)

// Options are the settings of a [Handler].
type Options struct {
	ui.Options

	// Version is the major version of the AI SDK in the front end: 5, 6 or 7. The
	// default is 6, whose protocol 7 has kept. A front end that uses version 5
	// refuses streams made for version 6.
	Version int
	// Run returns further options for the run that a request starts, such as the
	// model the user has chosen in the front end or dependencies of the tools.
	// The request is not to be trusted. An error made with [ui.Refuse] is shown
	// to the client.
	Run func(r *http.Request, in *Request) ([]agent.Option, error)
	// Metadata returns what to attach to an answer as its metadata. The history
	// has the messages the answer consists of. By default that is the time of
	// the last response, as {"time": "2006-01-02T15:04:05Z"}.
	Metadata func(answer llm.History) any
}

// Handler returns a handler for the chat endpoint.
func Handler[O any](a *agent.Agent[O], o Options) http.Handler {
	if len(o.Secret) == 0 {
		o.Secret = []byte(rand.Text())
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		in, err := o.Read(w, r)
		if err != nil {
			o.Fail(w, err)
			return
		}
		run, err := o.Start(r, in)
		if err != nil {
			o.Fail(w, err)
			return
		}
		options := []agent.Option{run}
		if o.Run != nil {
			more, err := o.Run(r, in)
			if err != nil {
				o.Fail(w, err)
				return
			}
			options = append(options, more...)
		}
		o.Write(w, in, a.Stream(o.Context(r), "", options...))
	})
}

// Request is what useChat sends.
type Request struct {
	// Trigger is "submit-message" or "regenerate-message".
	Trigger  string    `json:"trigger,omitzero"`
	ID       string    `json:"id"` // of the chat
	Messages []Message `json:"messages"`
	// MessageID is the ID of the message that is edited or generated again.
	MessageID string `json:"messageId,omitzero"`
	// Extra holds what else the front end has put into the body of the request.
	Extra map[string]jsontext.Value `json:",embed"`

	turn *ui.Turn
}

// Read decodes a request. Its errors are meant for Fail.
func (o *Options) Read(w http.ResponseWriter, r *http.Request) (*Request, error) {
	in := &Request{}
	if err := o.Options.Read(w, r, in); err != nil {
		return nil, err
	}
	switch in.Trigger {
	case "", "submit-message", "regenerate-message":
	default:
		return nil, ui.Refuse(http.StatusBadRequest, "The trigger %q is unknown.", in.Trigger)
	}
	return in, nil
}

// Start checks a request and returns an option for the run it asks for. The run
// needs no prompt.
func (o *Options) Start(r *http.Request, in *Request) (agent.Option, error) {
	h, answers, err := load(in.Messages)
	if err != nil {
		return nil, err
	}
	if o.Chats == nil && len(in.Messages) > 0 && in.Messages[len(in.Messages)-1].Role == "user" {
		// An approval in an earlier message has been sent before, and may have been
		// carried out although the front end has not heard of it. The AI SDK
		// ignores it, too.
		answers = nil
	}
	in.turn = &ui.Turn{Chat: in.ID, Messages: h, Answers: answers, Again: in.Trigger == "regenerate-message"}
	return o.Options.Start(r, in.turn)
}
