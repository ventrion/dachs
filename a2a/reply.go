package a2a

import (
	"encoding/json/jsontext"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/question"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// Question is what an agent of this module needs before it can go on. The
// message of a task that is [InputRequired] has one in the data of a part for
// every tool call that waits, and a text that says the same. It is not part of
// the protocol, so other clients answer with a text.
type Question struct {
	CallID string `json:"callId"`
	// Kind is [tool.ForApproval], [tool.ForAnswer], or [tool.ForResult] if the
	// client has to run the tool.
	Kind tool.PauseKind `json:"kind"`
	Tool string         `json:"tool"`
	Args jsontext.Value `json:"args,omitzero"`
	// Questions are those of a call of package ask.
	Questions []ask.Question `json:"questions,omitempty"`
	// Elsewhere says that the result does not come from the client but, for
	// example, from a job of the server. An [Answer] to this call is refused.
	Elsewhere bool `json:"elsewhere,omitzero"`
}

// Answer answers a [Question], in the data of a part of a message for the task.
type Answer struct {
	CallID string `json:"callId"`
	// Approved lets the call proceed if it waits for an approval. Otherwise Reason
	// is what the agent is told.
	Approved bool   `json:"approved,omitzero"`
	Reason   string `json:"reason,omitzero"`
	// Answer is the result of a call that waits for something else. For the
	// questions of package ask it is an [ask.Reply], or a text if there is only one.
	Answer any `json:"answer,omitzero"`
}

// Questions returns what an agent of this module wants to know. It is empty for
// other agents, whose question is only a text: that of t.Status.Message.
func (t *Task) Questions() []Question {
	var out []Question
	if t.Status.State.Waiting() && t.Status.Message != nil {
		for _, p := range t.Status.Message.Parts {
			var q Question
			if p.Data != nil && jsonx.Unmarshal(p.Data, &q) == nil && q.CallID != "" && q.Kind != "" {
				out = append(out, q)
			}
		}
	}
	return out
}

// Part returns a part with the answer.
func (a Answer) Part() (Part, error) {
	data, err := jsonx.Marshal(a)
	return Part{Data: data, MediaType: "application/json"}, err
}

// questions says what the client has to decide or to answer.
func (w *work) questions(waiting []agent.PendingCall) []Part {
	var texts []string
	var parts []Part
	approvals := 0
	for _, call := range waiting {
		q := Question{CallID: call.CallID, Kind: call.Kind, Tool: call.Tool, Elsewhere: !call.ByClient()}
		with := ""
		if w.server.ui.Sees(call.Tool) == ui.Public && call.Args.IsValid() {
			q.Args = call.Args
			if len(call.Args) > 0 && string(call.Args) != "{}" {
				with = " with " + string(call.Args)
			}
		}
		switch {
		case call.Kind == tool.ForApproval:
			approvals++
			text := fmt.Sprintf("The agent wants to call %s%s.", call.Tool, with)
			if reason, _ := call.Meta["reason"].(string); reason != "" {
				text += " " + reason
			}
			texts = append(texts, text)
		case call.Kind == tool.ForAnswer:
			list, known := question.From(call)
			if known {
				q.Questions = list.List
			}
			texts = append(texts, strings.TrimSpace(question.Text(list)))
		case q.Elsewhere:
			texts = append(texts, fmt.Sprintf("The agent waits for the result of %s, which will come from elsewhere.", call.Tool))
		default:
			texts = append(texts, fmt.Sprintf("The agent needs the result of %s%s.", call.Tool, with))
		}
		parts = append(parts, Part{Data: jsonx.MustMarshal(q), MediaType: "application/json"})
	}
	if approvals > 0 && approvals == len(waiting) {
		text := `Answer "approve" or "deny".`
		if approvals > 1 {
			text = `Answer "approve" or "deny" for all of them.`
		}
		texts = append(texts, text)
	}
	return append([]Part{{Text: strings.Join(texts, "\n\n")}}, parts...)
}

var (
	yes = []string{"approve", "approved", "yes"}
	no  = []string{"deny", "denied", "reject", "rejected", "no"}
)

// decide finds out what a message means for the calls that wait. content has one
// element for each part. What it returns is left to say to the agent.
func decide(waiting []agent.PendingCall, m *Message, content []llm.Content) (agent.Decisions, []llm.Content, error) {
	decisions := agent.Decisions{}
	var rest []llm.Content
	onlyText := true
	for i, p := range m.Parts {
		var a Answer
		if p.Data != nil && jsonx.Unmarshal(p.Data, &a) == nil && a.CallID != "" {
			j := slices.IndexFunc(waiting, func(c agent.PendingCall) bool { return c.CallID == a.CallID })
			if j < 0 || !waiting[j].ByClient() {
				return nil, nil, invalid("message.parts", "The call %q is not waiting for you", a.CallID)
			}
			d, err := a.decision(waiting[j])
			if err != nil {
				return nil, nil, invalid("message.parts", "The answer to the call %q cannot be used: %v", a.CallID, err)
			}
			decisions[a.CallID] = d
			continue
		}
		onlyText = onlyText && p.File() == nil
		rest = append(rest, content[i])
	}
	if len(rest) == 0 {
		return decisions, nil, nil // the agent asks again for the others
	}

	var open, approvals []agent.PendingCall
	for _, c := range waiting {
		if _, ok := decisions[c.CallID]; ok {
			continue
		}
		open = append(open, c)
		if c.Kind == tool.ForApproval {
			approvals = append(approvals, c)
		}
	}
	text := strings.TrimSpace(textOf(m.Parts))
	if word := strings.ToLower(strings.TrimRight(text, ".!")); onlyText && len(open) > 0 && len(approvals) == len(open) {
		approved := slices.Contains(yes, word)
		if approved || slices.Contains(no, word) {
			for _, c := range open {
				decisions[c.CallID] = agent.Deny("")
				if approved {
					decisions[c.CallID] = agent.Approve()
				}
			}
			return decisions, nil, nil
		}
	}
	if onlyText && len(open) == 1 && len(approvals) == 0 && open[0].ByClient() {
		if d, err := (Answer{Answer: text}).decision(open[0]); err == nil {
			decisions[open[0].CallID] = d
			return decisions, nil, nil
		}
	}
	for _, c := range open {
		switch c.Kind {
		case tool.ForApproval:
			decisions[c.CallID] = agent.Deny("The user has sent a message instead of deciding about this call.")
		case tool.ForAnswer:
			decisions[c.CallID] = agent.Answer("The user has answered with the message that follows.")
		default:
			decisions[c.CallID] = agent.AnswerError("There was no result.")
		}
	}
	return decisions, rest, nil
}

func (a Answer) decision(c agent.PendingCall) (agent.Decision, error) {
	if c.Kind == tool.ForApproval {
		if a.Approved {
			return agent.Approve(), nil
		}
		return agent.Deny(a.Reason), nil
	}
	list, known := question.From(c)
	if !known {
		if a.Answer == nil {
			return agent.AnswerError(a.Reason), nil
		}
		return agent.Answer(a.Answer), nil
	}
	text, isText := a.Answer.(string)
	if !isText {
		var r ask.Reply
		if err := jsonx.Convert(a.Answer, &r); err != nil {
			return agent.Decision{}, err
		}
		return list.Decide(r)
	}
	if len(list.List) != 1 {
		return agent.Decision{}, fmt.Errorf("there are %d questions", len(list.List))
	}
	q := list.List[0]
	reply := ask.Answer{Header: q.Header, Text: text}
	for _, o := range q.Options {
		if strings.EqualFold(o.Label, text) {
			reply.Chosen, reply.Text = []string{o.Label}, ""
		}
	}
	return list.Decide(ask.Reply{Answers: []ask.Answer{reply}})
}

// content checks a message, and returns the content of each of its parts.
func (s *Server) content(m *Message) ([]llm.Content, error) {
	switch {
	case m.ID == "":
		return nil, invalid("message.messageId", "It is missing")
	case m.Role != RoleUser:
		return nil, invalid("message.role", "It has to be %s", RoleUser)
	case len(m.ContextID) > 256:
		return nil, invalid("message.contextId", "It is too long")
	case len(m.TaskID) > 256:
		return nil, notFound(m.TaskID)
	case len(m.Parts) == 0:
		return nil, invalid("message.parts", "At least one part is required")
	}
	out := make([]llm.Content, len(m.Parts))
	empty := true
	for i, p := range m.Parts {
		n := 0
		for _, set := range []bool{p.Text != "", p.Raw != nil, p.URL != "", p.Data != nil} {
			if set {
				n++
			}
		}
		if n > 1 {
			return nil, invalid("message.parts", "A part can only have one of text, raw, url and data")
		}
		f := p.File()
		switch {
		case p.Data != nil:
			out[i] = llm.Text(p.Data)
		case f == nil:
			out[i] = llm.Text(p.Text)
			if strings.TrimSpace(p.Text) == "" {
				continue
			}
		case !s.accepts(f.MediaType):
			return nil, failure(CodeContentTypeUnsupported, map[string]string{"mediaType": f.MediaType}, "Files of the type %q are not accepted", f.MediaType)
		case f.URL != "" && !s.o.AllowFile(f):
			return nil, invalid("message.parts", "The file %s cannot be used", f.URL)
		default:
			out[i] = f
		}
		empty = false
	}
	if empty {
		return nil, invalid("message.parts", "There is no content")
	}
	return out, nil
}

// accepts reports whether clients can send files of a type.
func (s *Server) accepts(mediaType string) bool {
	return matches(s.card.InputModes, mediaType) || slices.ContainsFunc(s.card.Skills, func(k Skill) bool { return matches(k.InputModes, mediaType) })
}

// withoutFiles replaces the content of files by their names, since tasks can
// have many messages.
func withoutFiles(parts []Part) []Part {
	out := slices.Clone(parts)
	for i, p := range out {
		if p.Raw != nil {
			out[i] = Part{Text: fmt.Sprintf("[%s]", p.File().Label()), Metadata: p.Metadata}
		}
	}
	return out
}
