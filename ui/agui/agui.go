// Package agui serves an agent over AG-UI, the protocol of CopilotKit and other
// front ends. See https://docs.ag-ui.com.
//
//	http.Handle("/agent", agui.Handler(assistant, agui.Options{}))
//
// The conversation is kept by the front end unless [ui.Options.Chats] is set.
// Read the documentation of package ui about what a malicious client can do with
// it.
//
// Tools the front end brings along are given to the model as [tool.External]:
// the run ends when one is called and goes on when the next request has the
// result. Tools with [tool.NeedsApproval] end the run with an interrupt, and so
// do tools that return [tool.AskUser]. Its "message" is what the user is asked,
// and the payload of the answer becomes the result of the tool.
//
// # Shared state
//
// A front end can share its state with the agent. Decode it into a type of your
// own, and give it to the tools as a dependency:
//
//	o := agui.Options{Run: func(r *http.Request, in *agui.Input) ([]agent.Option, error) {
//		recipe, err := agui.NewState[Recipe](in)
//		return []agent.Option{agent.Deps(recipe)}, err
//	}}
//
//	func rename(ctx context.Context, recipe *agui.State[Recipe], in struct{ Title string }) (string, error) {
//		return "Renamed.", recipe.Update(ctx, func(r *Recipe) error { r.Title = in.Title; return nil })
//	}
//
// The front end sees every update at once. Nothing tells the model about the
// state: have the instructions of the agent mention what it should know. The
// same goes for [Input.Context]. Both come from the client, so do not give them
// the authority of instructions if that matters.
package agui

import (
	"cmp"
	"crypto/rand"
	"encoding/json/jsontext"
	"errors"
	"net/http"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// Options are the settings of a [Handler].
type Options struct {
	ui.Options

	// Version is the version of the protocol that is spoken with the front end,
	// such as "0.1.10" or "1.0", the default. It decides about what an older front
	// end would refuse: how thinking is sent (0.1.11), files in messages (0.1.15),
	// activities and interrupts (0.1.19).
	Version string
	// Run returns further options for the run that a request starts, such as the
	// shared state or other dependencies of the tools. The request is not to be
	// trusted. An error made with [ui.Refuse] is shown to the client.
	Run func(r *http.Request, in *Input) ([]agent.Option, error)
	// Tools says which of the tools a front end offers the model may use. By
	// default that is all of them. Their names and descriptions are written by
	// the client.
	Tools func(t Tool) bool
	// FixedArgs keeps the user from changing the arguments of a call while
	// approving it.
	FixedArgs bool
	// Usage reports the tokens used by a run to the front end, with the name of
	// the model. This needs version 1.0.
	Usage bool
}

// Handler returns a handler for the endpoint of an agent.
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
			if e, ok := errors.AsType[*ui.Error](err); ok && len(in.Resume) > 0 && e.Status != http.StatusUnauthorized {
				o.reject(w, in, err) // the protocol wants this to be an event
				return
			}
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

// Input is a request: the RunAgentInput of the protocol.
type Input struct {
	ThreadID    string `json:"threadId"` // identifies the conversation
	RunID       string `json:"runId"`
	ParentRunID string `json:"parentRunId,omitzero"`
	// ProtocolVersion is what the front end says it speaks. Those before 1.0 do
	// not say.
	ProtocolVersion string         `json:"protocolVersion,omitzero"`
	State           jsontext.Value `json:"state,omitzero"` // see NewState
	Messages        []Message      `json:"messages"`
	Tools           []Tool         `json:"tools,omitempty"`
	Context         []Context      `json:"context,omitempty"`
	// ForwardedProps is whatever else the front end wants the application to know.
	ForwardedProps jsontext.Value `json:"forwardedProps,omitzero"`
	Resume         []Resume       `json:"resume,omitempty"`

	turn *ui.Turn
}

// Tool is a tool that runs in the front end.
type Tool struct {
	Name        string             `json:"name"`
	Description string             `json:"description"`
	Parameters  *jsonschema.Schema `json:"parameters,omitzero"`
}

// Context is something the front end wants the agent to know, such as what the
// user is looking at. It is up to the application to use it.
type Context struct {
	Description string `json:"description"`
	Value       string `json:"value"`
}

// Resume answers an [Interrupt].
type Resume struct {
	InterruptID string         `json:"interruptId"`
	Status      string         `json:"status"` // "resolved" or "cancelled"
	Payload     jsontext.Value `json:"payload,omitzero"`
}

// Read decodes a request. Its errors are meant for Fail.
func (o *Options) Read(w http.ResponseWriter, r *http.Request) (*Input, error) {
	in := &Input{}
	if err := o.Options.Read(w, r, in); err != nil {
		return nil, err
	}
	return in, nil
}

// Start checks a request and returns an option for the run it asks for,
// including the tools of the front end. The run needs no prompt.
func (o *Options) Start(r *http.Request, in *Input) (agent.Option, error) {
	h, err := History(in.Messages)
	if err != nil {
		return nil, err
	}
	answers, results, err := o.resume(in.Resume)
	if err != nil {
		return nil, err
	}
	if len(results) > 0 {
		h = append(h, &llm.Request{Parts: results})
	}
	var tools []tool.Set
	for _, t := range in.Tools {
		if o.Tools != nil && !o.Tools(t) {
			continue
		}
		external := tool.Raw(t.Name, t.Description, cmp.Or(t.Parameters, &jsonschema.Schema{}), nil)
		external.External = true
		if err := external.Err(); err != nil || t.Name == "" {
			return nil, ui.Refuse(http.StatusBadRequest, "The tool %q cannot be used: %v", t.Name, err)
		}
		tools = append(tools, external)
	}
	in.turn = &ui.Turn{Chat: in.ThreadID, Messages: h, Answers: answers}
	run, err := o.Options.Start(r, in.turn)
	if err != nil || len(tools) == 0 {
		return run, err
	}
	return agent.Options(run, agent.Tools(tools...)), nil
}

// Interrupt asks the user for something before the run can go on.
type Interrupt struct {
	ID string `json:"id"`
	// Reason is "tool_call" if a call needs approval, and "input_required" if a
	// tool wants an answer.
	Reason         string             `json:"reason"`
	Message        string             `json:"message,omitzero"`
	ToolCallID     string             `json:"toolCallId,omitzero"`
	ResponseSchema *jsonschema.Schema `json:"responseSchema,omitzero"`
	Metadata       map[string]any     `json:"metadata,omitempty"`
}

const (
	approvalPrefix = "int-"
	questionPrefix = "ask-"
)

// approval is what the user decides.
type approval struct {
	Approved   *bool          `json:"approved"`
	EditedArgs jsontext.Value `json:"editedArgs"`
	Reason     string         `json:"reason"`
}

// Interrupts lists what a conversation is waiting for, for a front end that opens
// a stored one. A front end that starts a run is told at its end.
func (o *Options) Interrupts(owner string, c agent.Conversation) []Interrupt {
	return o.interrupts(&ui.Turn{Owner: owner, Chat: c.ID}, c, ui.Waiting(c))
}

func (o *Options) interrupts(t *ui.Turn, c agent.Conversation, waiting []agent.PendingCall) []Interrupt {
	schema := &jsonschema.Schema{Types: []string{"object"}, Required: []string{"approved"}, Properties: []jsonschema.Property{
		{Name: "approved", Schema: &jsonschema.Schema{Types: []string{"boolean"}}},
		{Name: "editedArgs", Schema: &jsonschema.Schema{Types: []string{"object"}}},
		{Name: "reason", Schema: &jsonschema.Schema{Types: []string{"string"}}},
	}}
	if o.FixedArgs {
		schema.Properties = slices.Delete(schema.Properties, 1, 2)
	}

	var list []Interrupt
	for _, call := range waiting {
		switch call.Kind {
		case tool.ForApproval:
			i := Interrupt{
				ID: approvalPrefix + call.CallID, Reason: "tool_call", ToolCallID: call.CallID, ResponseSchema: schema,
				Message:  "Approve " + call.Tool + "(" + string(call.Args) + ")?",
				Metadata: map[string]any{"ag-ui:tool-execution": "server"},
			}
			for k, v := range call.Meta {
				i.Metadata[k] = v
			}
			if o.Chats == nil {
				// The client will send the arguments back as the model has written them.
				if last := c.Messages.LastResponse(); last != nil {
					for _, p := range last.ToolCalls() {
						if p.CallID == call.CallID {
							call.Args = p.Object()
						}
					}
				}
				i.ID += "." + o.Token(t, call)
			}
			list = append(list, i)
		case tool.ForAnswer:
			message, _ := call.Meta["message"].(string)
			list = append(list, Interrupt{ID: questionPrefix + call.CallID, Reason: "input_required", ToolCallID: call.CallID, Message: message, Metadata: call.Meta})
		}
	}
	return list
}

// resume translates the answers to interrupts: approvals, and results of the
// tools that have asked for something.
func (o *Options) resume(entries []Resume) (map[string]ui.Answer, []llm.RequestPart, error) {
	answers := map[string]ui.Answer{}
	var results []llm.RequestPart
	seen := map[string]Resume{}
	for _, e := range entries {
		if first, again := seen[e.InterruptID]; again {
			if first.Status != e.Status || string(first.Payload) != string(e.Payload) {
				return nil, nil, ui.Refuse(http.StatusBadRequest, "The interrupt %q has two different answers.", e.InterruptID)
			}
			continue
		}
		seen[e.InterruptID] = e
		if e.Status != "resolved" && e.Status != "cancelled" {
			return nil, nil, ui.Refuse(http.StatusBadRequest, "The answer to the interrupt %q has the unknown status %q.", e.InterruptID, e.Status)
		}
		if id, ok := strings.CutPrefix(e.InterruptID, questionPrefix); ok {
			r := &llm.ToolResultPart{CallID: id, Outcome: llm.Denied, Text: "Cancelled by user."}
			if e.Status == "resolved" {
				r.Outcome, r.Text = llm.Succeeded, textOf(e.Payload)
			}
			results = append(results, r)
			continue
		}
		id, ok := strings.CutPrefix(e.InterruptID, approvalPrefix)
		if !ok {
			return nil, nil, ui.Refuse(http.StatusBadRequest, "The interrupt %q is unknown.", e.InterruptID)
		}
		a := ui.Answer{Decision: agent.Deny("Cancelled by user.")}
		if o.Chats == nil {
			dot := max(strings.LastIndexByte(id, '.'), 0)
			id, a.Token = id[:dot], strings.TrimPrefix(id[dot:], ".")
		}
		if e.Status == "resolved" {
			var p approval
			if err := jsonx.Unmarshal(e.Payload, &p); err != nil || p.Approved == nil {
				return nil, nil, ui.Refuse(http.StatusBadRequest, "The answer to the interrupt %q does not match its responseSchema.", e.InterruptID)
			}
			a.Decision = agent.Deny(p.Reason)
			if *p.Approved {
				a.Decision = agent.Approve()
				switch p.EditedArgs.Kind() {
				case '{':
					if o.FixedArgs {
						return nil, nil, ui.Refuse(http.StatusBadRequest, "The arguments of this call cannot be changed.")
					}
					a.Decision = agent.Approve().WithArgs(p.EditedArgs)
				case 'n', jsontext.KindInvalid:
				default:
					return nil, nil, ui.Refuse(http.StatusBadRequest, "The answer to the interrupt %q does not match its responseSchema.", e.InterruptID)
				}
			}
		}
		if _, twice := answers[id]; twice {
			return nil, nil, ui.Refuse(http.StatusBadRequest, "The tool call %q has two answers.", id)
		}
		answers[id] = a
	}
	return answers, results, nil
}
