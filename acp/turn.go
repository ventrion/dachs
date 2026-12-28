package acp

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/question"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// turn is the work on one message of the user, which takes several runs if calls
// wait for a decision.
type turn struct {
	*Session
	ctx context.Context

	current    *agent.Run
	outputs    map[string]bool // names of tools that deliver the output
	message    string          // ID of the message that is being written
	spoken     map[int]bool    // parts of the response of which text was shown
	cut        bool            // whether the last response was cut off
	compaction string          // ID of the one in progress
	usage      usage           // as last reported
	silent     bool            // only keep track of calls, for a session that is resumed
}

// Reasons why a turn has ended.
const (
	EndTurn     = "end_turn"
	MaxTokens   = "max_tokens"
	MaxRequests = "max_turn_requests"
	Refusal     = "refusal"
	Cancelled   = "cancelled"
)

var errCancelled = errors.New("cancelled")

func (t *turn) run(content []llm.Content) (reason string, err error) {
	content, err = t.expand(content)
	if err != nil || len(content) == 0 {
		return EndTurn, err
	}
	if err := t.store(t.ctx, firstLine(content)); err != nil {
		return "", err
	}
	conversation := t.conversation
	if t.chat != nil {
		conversation = t.chat.Conversation
	}
	// The message is an answer to whatever the agent was waiting for.
	decisions := agent.Decisions{}
	for _, call := range ui.Waiting(conversation) {
		switch call.Kind {
		case tool.ForApproval:
			decisions[call.CallID] = agent.Deny("The user has sent a message instead of deciding about this call.")
		case tool.ForAnswer:
			decisions[call.CallID] = agent.Answer("The user has answered with the message that follows.")
		default:
			decisions[call.CallID] = agent.AnswerError("There was no result.")
		}
	}

	for {
		end := t.stream(content, decisions)
		if t.chat == nil {
			t.conversation = end.Conversation
		}
		switch {
		case t.ctx.Err() != nil:
			return Cancelled, nil
		case end.Err != nil:
			return reasonOf(end.Err)
		case len(end.Waiting) == 0 && t.cut:
			return MaxTokens, nil
		case len(end.Waiting) == 0:
			return EndTurn, nil
		}
		content = nil
		if decisions, err = t.decide(end.Waiting); err != nil {
			if errors.Is(err, errCancelled) || t.ctx.Err() != nil {
				t.abandon(end.Waiting)
				return Cancelled, nil
			}
			return "", err
		}
		if len(decisions) == 0 {
			return EndTurn, nil
		}
	}
}

// expand carries out a command at the beginning of a message.
func (t *turn) expand(content []llm.Content) ([]llm.Content, error) {
	text, ok := content[0].(llm.Text)
	if !ok || !strings.HasPrefix(string(text), "/") {
		return content, nil
	}
	name, input := string(text[1:]), ""
	if i := strings.IndexAny(name, " \t\r\n"); i >= 0 {
		name, input = name[:i], strings.TrimSpace(name[i:])
	}
	i := slices.IndexFunc(t.Commands, func(c Command) bool { return c.Name == name })
	if i < 0 || t.Commands[i].Expand == nil {
		return content, nil
	}
	prompt, err := t.Commands[i].Expand(t.ctx, input)
	if err != nil || prompt == "" {
		return nil, err
	}
	return append([]llm.Content{llm.Text(prompt)}, content[1:]...), nil
}

func firstLine(content []llm.Content) string {
	for _, c := range content {
		if text, ok := c.(llm.Text); ok {
			line, _, _ := strings.Cut(strings.TrimSpace(string(text)), "\n")
			return oneLine(line, 60)
		}
	}
	return ""
}

// stream makes one run and shows it to the user.
func (t *turn) stream(content []llm.Content, decisions agent.Decisions) *ui.End {
	options := slices.Concat(t.options, t.valueOptions(), []agent.Option{
		agent.OnPaused(t.recall), t.continued(), agent.Decide(decisions), agent.Attach(content...),
	})
	turn := &ui.Turn{Chat: t.ID, Owner: t.server.o.Owner, Answers: map[string]ui.Answer{}}
	for id, d := range decisions {
		turn.Answers[id] = ui.Answer{Decision: d}
	}
	known := t.knownKinds()
	stream := t.server.agent.Stream(t.ctx, "", options...)
	t.current, t.message, t.cut = stream.Run(), uuid.NewV7().String(), false
	t.outputs, t.spoken = map[string]bool{}, map[int]bool{}
	var end *ui.End
	for ev := range t.server.ui.Events(turn, stream) {
		if e, ok := ev.(*ui.End); ok {
			end = e
			break
		}
		t.event(ev)
	}
	final := t.usage
	final.cost = end.Conversation.Usage.Cost
	t.tellUsage(final)
	t.compacted("failed", "", "") // if it has not ended
	if !maps.Equal(known, t.knownKinds()) {
		t.save(context.WithoutCancel(t.ctx)) // without the kinds, the calls only look less nice next time
	}
	return end
}

// valueOptions returns the options of the values that are chosen now.
func (s *Session) valueOptions() []agent.Option {
	var out []agent.Option
	for _, x := range s.Settings {
		out = append(out, s.find(x.ID, s.Value(x.ID)).Options...)
	}
	return out
}

func (s *Session) knownKinds() map[string]string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return maps.Clone(s.kinds)
}

func reasonOf(err error) (string, error) {
	if e, ok := errors.AsType[*agent.LimitError](err); ok {
		if e.What == "requests" || e.What == "tool calls" {
			return MaxRequests, nil
		}
		return MaxTokens, nil
	}
	switch {
	case errors.Is(err, agent.ErrTruncated):
		return MaxTokens, nil
	case errors.Is(err, llm.ErrContentFiltered):
		return Refusal, nil
	}
	return "", err
}

// decide asks the user about calls. Those without a decision stay as they are.
func (t *turn) decide(waiting []agent.PendingCall) (agent.Decisions, error) {
	decisions := agent.Decisions{}
	for _, call := range waiting {
		var d agent.Decision
		var err error
		switch call.Kind {
		case tool.ForApproval:
			d, err = t.permission(call)
		case tool.ForAnswer:
			d, err = t.ask(call)
		}
		if err != nil {
			return nil, err
		}
		if d.Action != "" {
			decisions[call.CallID] = d
		}
	}
	return decisions, nil
}

// recall decides about calls as the user has done before in this session.
func (t *turn) recall(_ context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
	decisions := agent.Decisions{}
	for _, call := range calls {
		if call.Kind != tool.ForApproval || len(t.remembered) == 0 {
			continue
		}
		for _, c := range t.server.o.Choices(call) {
			if d, ok := t.remembered[c.Scope]; ok {
				decisions[call.CallID] = d
				break
			}
		}
	}
	return decisions, nil
}

type permissionOption struct {
	ID   string `json:"optionId"`
	Name string `json:"name"`
	Kind string `json:"kind"`
}

type permissionRequest struct {
	Session string             `json:"sessionId"`
	Call    *toolCall          `json:"toolCall"`
	Options []permissionOption `json:"options"`
}

type permissionResponse struct {
	Outcome struct {
		Outcome string `json:"outcome"`
		Option  string `json:"optionId,omitzero"`
	} `json:"outcome"`
}

func (t *turn) permission(call agent.PendingCall) (agent.Decision, error) {
	choices := t.server.o.Choices(call)
	for _, c := range choices { // the user may have decided about another call in the meantime
		if d, ok := t.remembered[c.Scope]; ok {
			return d, nil
		}
	}
	in := permissionRequest{Session: t.ID, Call: t.question(call)}
	for i, c := range choices {
		in.Options = append(in.Options, permissionOption{ID: strconv.Itoa(i), Name: c.Name, Kind: c.Kind})
	}
	var out permissionResponse
	if err := t.server.conn.Call(t.ctx, "session/request_permission", &in, &out); err != nil {
		return agent.Decision{}, err
	}
	if out.Outcome.Outcome == "selected" {
		if i, err := strconv.Atoi(out.Outcome.Option); err == nil && i >= 0 && i < len(choices) {
			if c := choices[i]; c.Scope != "" {
				t.remembered[c.Scope] = c.Decision
			}
			return choices[i].Decision, nil
		}
		return agent.Decision{}, fmt.Errorf("the editor has chosen %q, which was not offered", out.Outcome.Option)
	}
	return agent.Decision{}, errCancelled
}

// question returns what the user has to know about a call to decide about it.
func (t *turn) question(call agent.PendingCall) *toolCall {
	shown := t.calls[call.CallID]
	c := shown.call
	for _, key := range []string{"reason", "message", "question", "summary"} {
		if text, ok := call.Meta[key].(string); ok && text != "" {
			c.Content = append(c.Content, Content{Text: text})
		}
	}
	file, _ := call.Meta["path"].(string)
	if diff, _ := call.Meta["diff"].(string); diff != "" {
		c.Content = append(c.Content, hunks(t.abs(file), diff)...)
	}
	c = t.described(c)
	if !explained(call.Args, c) {
		args := call.Args.Clone()
		args.Indent()
		c.Content = append(c.Content, Content{Text: fence(string(args), "json")})
	}
	return c.wire(&ToolCall{})
}

// explained reports whether the user can see everything about a call without
// looking at its arguments.
func explained(args jsontext.Value, c ToolCall) bool {
	if slices.ContainsFunc(c.Content, func(c Content) bool { return c.Diff != nil }) {
		return true
	}
	var all map[string]any
	jsonx.Unmarshal(args, &all)
	for _, v := range all {
		if text, ok := v.(string); !ok || !strings.Contains(c.Title, text) {
			return false
		}
	}
	return true
}

// ask puts a question to the user, in a form if the editor has forms. Otherwise
// it is written down, and the next message is the answer.
func (t *turn) ask(call agent.PendingCall) (agent.Decision, error) {
	questions, known := question.From(call)
	if t.server.client.Elicitation.Form == nil {
		t.message = uuid.NewV7().String()
		t.say(question.Text(questions))
		return agent.Decision{}, nil
	}
	in := elicitationRequest{Session: t.ID, Call: t.calls[call.CallID].call.ID, Mode: "form"}
	in.Message, in.Schema = form(questions)
	var out elicitationResponse
	if err := t.server.conn.Call(t.ctx, "elicitation/create", &in, &out); err != nil {
		return agent.Decision{}, err
	}
	if out.Action != "accept" {
		if known {
			return questions.Decide(ask.Reply{Declined: true})
		}
		return agent.AnswerError("The user does not want to answer."), nil
	}
	reply := answers(questions, out.Content)
	if !known {
		return agent.Answer(reply.Answers[0].Text), nil
	}
	return questions.Decide(reply)
}

// abandon tells the editor that nothing will happen to calls any more. The agent
// learns of it with the next message.
func (t *turn) abandon(calls []agent.PendingCall) {
	for _, call := range calls {
		t.show(call.CallID, func(c *ToolCall) { c.Status = Failed })
	}
}
