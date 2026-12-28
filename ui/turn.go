package ui

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"net/http"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Turn is what a client asks for, translated from its protocol.
type Turn struct {
	// Chat identifies the conversation. The client chooses it.
	Chat string
	// Owner is who asks. [Options.Start] sets it.
	Owner string
	// Messages are the messages the client has sent. What comes after the last
	// response is new. See [SetMessageID] for their IDs.
	Messages llm.History
	// Answers decide about tool calls that wait for approval, by call ID.
	Answers map[string]Answer
	// Again asks for another answer to the last message.
	Again bool
}

// Answer is a decision made by a client.
type Answer struct {
	agent.Decision
	// Token is what [Options.Token] returned when the client was asked.
	Token string
}

const idKey = "ui_id"

// SetMessageID records the ID a client knows a message by. If the client sends a
// message with an ID that is already part of a chat kept on the server, the
// message takes the place of the old one and of everything after it. That is
// how messages are edited and answers are generated again.
func SetMessageID(m *llm.Request, id string) {
	if id != "" {
		m.Meta = map[string]any{idKey: id}
	}
}

// MessageID returns the ID a client knows a message by, or "".
func MessageID(m llm.Message) string {
	if r, ok := m.(*llm.Request); ok {
		id, _ := r.Meta[idKey].(string)
		return id
	}
	return ""
}

// Start checks what a client asks for and returns an option for the run that
// does it. The run needs no prompt.
func (o *Options) Start(r *http.Request, t *Turn) (agent.Option, error) {
	if o.Owner != nil {
		owner, err := o.Owner(r)
		if err != nil {
			return nil, err
		}
		t.Owner = owner
	}
	if len(t.Chat) > 256 {
		return nil, Refuse(http.StatusBadRequest, "The ID of the chat is too long.")
	}
	past, news, err := o.split(t)
	if err != nil {
		return nil, err
	}
	if o.Chats != nil {
		return o.continueStored(r.Context(), t, past, news)
	}
	return o.continueSent(t, past, news)
}

// news is what a client adds to a conversation.
type news struct {
	id      string // of the first message
	content []llm.Content
	results []*llm.ToolResultPart
}

// split cleans the messages of a turn and separates the new ones from the past.
func (o *Options) split(t *Turn) (past llm.History, n news, err error) {
	h, err := o.clean(t.Messages)
	if err != nil {
		return nil, n, err
	}
	for i, m := range slices.Backward(h) {
		if _, ok := m.(*llm.Response); ok {
			past, h = h[:i+1:i+1], h[i+1:]
			break
		}
	}
	var system []llm.Message
	for _, m := range h {
		var instructions []llm.RequestPart
		for _, p := range m.(*llm.Request).Parts {
			switch p := p.(type) {
			case *llm.UserPart:
				if len(n.content) == 0 {
					n.id = MessageID(m)
				}
				n.content = append(n.content, p.Content...)
			case *llm.ToolResultPart:
				n.results = append(n.results, p)
			case *llm.SystemPart:
				instructions = append(instructions, p)
			}
		}
		if len(instructions) > 0 {
			system = append(system, &llm.Request{Parts: instructions})
		}
	}
	return append(past, system...), n, nil
}

// continueStored continues a chat that is kept on the server.
func (o *Options) continueStored(ctx context.Context, t *Turn, past llm.History, n news) (agent.Option, error) {
	if t.Chat == "" {
		return nil, Refuse(http.StatusBadRequest, "The ID of the chat is missing.")
	}
	c, err := o.Chats.Load(ctx, t.Owner, t.Chat)
	if errors.Is(err, chat.ErrNotFound) {
		if past.LastResponse() != nil || len(t.Answers) > 0 {
			return nil, Refuse(http.StatusNotFound, "There is no such chat.")
		}
		c, err = chat.New(t.Owner, t.Chat), nil
		c.Title = title(n.content)
	}
	if err != nil {
		return nil, err
	}
	conv := c.Conversation
	answers := t.Answers
	if i := slices.IndexFunc(conv.Messages, func(m llm.Message) bool { return n.id != "" && MessageID(m) == n.id }); i >= 0 {
		conv = agent.Conversation{ID: conv.ID, Usage: conv.Usage, Messages: cut(conv.Messages, i)}
		answers, n.results = nil, nil
	} else if t.Again && len(conv.Messages) > 0 {
		return nil, Refuse(http.StatusConflict, "The message to answer again is not part of the chat.")
	}

	waiting := map[string]agent.PendingCall{}
	for _, p := range Waiting(conv) {
		waiting[p.CallID] = p
	}
	decisions := agent.Decisions{}
	for id, a := range answers {
		if p, ok := waiting[id]; !ok || p.Kind != tool.ForApproval {
			if len(n.content) > 0 {
				continue // the client still shows an old question, but the user has moved on
			}
			return nil, notWaiting(id)
		}
		if decisions[id], err = a.checked(); err != nil {
			return nil, err
		}
	}
	for _, r := range n.results {
		if p, ok := waiting[r.CallID]; ok && p.Kind != tool.ForApproval && p.ByClient() {
			decisions[r.CallID] = decision(r)
		}
	}
	if len(n.content) == 0 && len(decisions) == 0 {
		return nil, Refuse(http.StatusConflict, "There is nothing new to respond to.")
	}
	if len(n.content) > 0 && len(decisions) > 0 {
		for id := range waiting { // the user has moved on, and wants a response to the message
			if _, ok := decisions[id]; !ok {
				decisions[id] = agent.Deny("The user sent a message instead of deciding about this call.")
			}
		}
	}
	c.Conversation = conv
	return agent.Options(o.Chats.Continue(c), agent.Decide(decisions), agent.Attach(n.content...), agent.Use(composeWith(n.id))), nil
}

// Waiting lists the calls a conversation is waiting for. Like in
// [agent.Paused], calls of agents behind a tool have the ID of the call to the
// tool in front of their own.
//
// Their arguments are those the model has sent, with the values the tool will
// get. What defaults and hooks have added is left out, since it is not always
// meant for the user.
func Waiting(c agent.Conversation) []agent.PendingCall {
	var calls []agent.PendingCall
	sent := map[string]jsontext.Value{}
	if last := c.Messages.LastResponse(); last != nil {
		for _, call := range last.ToolCalls() {
			sent[call.CallID] = call.Object()
		}
	}
	for _, p := range c.Pending {
		if p.Nested == nil {
			if args, ok := sent[p.CallID]; ok {
				p.Args = sentValues(args, p.Args)
			}
			calls = append(calls, p)
			continue
		}
		for _, inner := range Waiting(*p.Nested) {
			inner.CallID = p.CallID + "/" + inner.CallID
			calls = append(calls, inner)
		}
	}
	return calls
}

// sentValues returns sent with every value it has replaced by the one at the same
// place in valid, as long as they have the same shape.
func sentValues(sent, valid jsontext.Value) jsontext.Value {
	switch {
	case sent.Kind() != valid.Kind():
		if k := valid.Kind(); k == '{' || k == '[' || sent.Kind() == '{' || sent.Kind() == '[' {
			return sent
		}
	case sent.Kind() == '{':
		var s, v map[string]jsontext.Value
		if jsonx.Unmarshal(sent, &s) != nil || jsonx.Unmarshal(valid, &v) != nil {
			return sent
		}
		for k := range s {
			if value, ok := v[k]; ok {
				s[k] = sentValues(s[k], value)
			}
		}
		return jsonx.MustMarshal(s)
	case sent.Kind() == '[':
		var s, v []jsontext.Value
		if jsonx.Unmarshal(sent, &s) != nil || jsonx.Unmarshal(valid, &v) != nil || len(s) != len(v) {
			return sent
		}
		for i := range s {
			s[i] = sentValues(s[i], v[i])
		}
		return jsonx.MustMarshal(s)
	}
	return valid
}

// cut returns the messages before h[i], and the results of tools in h[i], which
// belong to the response before it.
func cut(h llm.History, i int) llm.History {
	out := slices.Clone(h[:i])
	m := *h[i].(*llm.Request)
	m.Meta = nil
	m.Parts = slices.DeleteFunc(slices.Clone(m.Parts), func(p llm.RequestPart) bool {
		_, isResult := p.(*llm.ToolResultPart)
		_, isSystem := p.(*llm.SystemPart)
		return !isResult && !isSystem
	})
	if len(m.Parts) > 0 {
		out = append(out, &m)
	}
	return out
}

func title(content []llm.Content) string {
	for _, c := range content {
		if t, ok := c.(llm.Text); ok {
			line, _, _ := strings.Cut(strings.TrimSpace(string(t)), "\n")
			if r := []rune(line); len(r) > 60 {
				line = strings.TrimSpace(string(r[:60])) + "…"
			}
			return line
		}
	}
	return ""
}

func notWaiting(id string) error {
	return Refuse(http.StatusConflict, "The tool call %q is not waiting for approval.", id)
}

// checked returns the decision if it is one that may be made about an approval.
func (a Answer) checked() (agent.Decision, error) {
	if a.Action != agent.ActionApprove && a.Action != agent.ActionDeny {
		return agent.Decision{}, Refuse(http.StatusBadRequest, "A tool call can only be approved or denied.")
	}
	return agent.Decision{Action: a.Action, Args: a.Args, Text: a.Text}, nil
}

// decision turns the result of a tool that ran in the browser into a decision.
func decision(r *llm.ToolResultPart) agent.Decision {
	switch r.Outcome {
	case llm.Succeeded:
		return agent.Answer(tool.Result{Value: r.Text, Files: r.Files})
	case llm.Denied:
		return agent.Deny(r.Text)
	}
	return agent.AnswerError(r.Text)
}

// continueSent continues a conversation that the client keeps.
func (o *Options) continueSent(t *Turn, past llm.History, n news) (agent.Option, error) {
	conv := agent.Conversation{ID: t.Chat, Messages: past}
	decisions := agent.Decisions{}
	var closed []llm.RequestPart // results of the calls of the last response
	news := len(n.content) > 0

	if last := past.LastResponse(); last != nil {
		results := map[string]*llm.ToolResultPart{}
		for _, r := range n.results {
			results[r.CallID] = r
		}
		seen := map[string]bool{}
		for _, c := range last.ToolCalls() {
			if seen[c.CallID] {
				return nil, Refuse(http.StatusBadRequest, "Two tool calls have the ID %q.", c.CallID)
			}
			seen[c.CallID] = true
			if r := results[c.CallID]; r != nil {
				closed, news = append(closed, r), true
				continue
			}
			a, ok := t.Answers[c.CallID]
			p := agent.PendingCall{CallID: c.CallID, Tool: c.Tool, Args: c.Object(), Kind: tool.ForApproval}
			valid := ok && len(o.Secret) > 0 && hmac.Equal([]byte(a.Token), []byte(o.Token(t, p)))
			if ok && !valid && len(n.content) == 0 {
				return nil, Refuse(http.StatusForbidden, "The tool call %q was not offered for approval by this server.", c.CallID)
			}
			if !valid {
				// Left open, it would be executed, whoever has written it.
				closed = append(closed, &llm.ToolResultPart{Tool: c.Tool, CallID: c.CallID, Outcome: llm.Aborted, Text: llm.AbortedText})
				continue
			}
			d, err := a.checked()
			if err != nil {
				return nil, err
			}
			decisions[c.CallID], news = d, true
			conv.Pending = append(conv.Pending, p)
		}
	}
	for id := range t.Answers {
		if _, ok := decisions[id]; !ok && len(n.content) == 0 {
			return nil, notWaiting(id)
		}
	}
	if !news {
		return nil, Refuse(http.StatusBadRequest, "There is nothing new to respond to.")
	}
	if len(closed) > 0 {
		conv.Messages = append(conv.Messages, &llm.Request{Parts: closed})
	}
	return agent.Options(agent.Continue(conv), agent.Decide(decisions), agent.Attach(n.content...), agent.Use(composeWith(n.id))), nil
}

// Token returns what a client has to send back with its [Answer] to a call that
// waits for approval. If the client holds the conversation it is a signature;
// otherwise the server knows which calls wait, and it is the ID of the call.
func (o *Options) Token(t *Turn, c agent.PendingCall) string {
	if o.Chats != nil {
		return c.CallID
	}
	args := slices.Clone(c.Args)
	args.Canonicalize() // a client may decode and encode it
	mac := hmac.New(sha256.New, o.Secret)
	mac.Write(jsonx.MustMarshal([]string{t.Owner, t.Chat, c.CallID, c.Tool, string(args)}))
	return base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
}

// composeWith returns hooks that record the client's ID with its message.
func composeWith(id string) agent.Hooks {
	done := id == ""
	return agent.Hooks{Compose: func(_ context.Context, r *llm.Request) error {
		if !done && slices.ContainsFunc(r.Parts, func(p llm.RequestPart) bool { _, ok := p.(*llm.UserPart); return ok }) {
			SetMessageID(r, id)
			done = true
		}
		return nil
	}}
}

// clean returns a copy of messages from a client without the things only the
// application may say, and those a provider would act on with the application's
// credentials.
func (o *Options) clean(h llm.History) (llm.History, error) {
	out := make(llm.History, 0, len(h))
	for _, m := range h {
		switch m := m.(type) {
		case *llm.Request:
			r := &llm.Request{Time: m.Time}
			SetMessageID(r, MessageID(m))
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.SystemPart:
					if o.AllowSystem {
						r.Parts = append(r.Parts, p)
					}
				case *llm.UserPart:
					u := &llm.UserPart{Time: p.Time}
					for _, c := range p.Content {
						switch c := c.(type) {
						case llm.Text:
							u.Content = append(u.Content, c)
						case *llm.File:
							f, err := o.file(c)
							if err != nil {
								return nil, err
							}
							u.Content = append(u.Content, f)
						}
					}
					if len(u.Content) > 0 {
						r.Parts = append(r.Parts, u)
					}
				case *llm.ToolResultPart:
					res := &llm.ToolResultPart{Tool: p.Tool, CallID: p.CallID, Outcome: p.Outcome, Text: p.Text, Time: p.Time}
					for _, f := range p.Files {
						f, err := o.file(f)
						if err != nil {
							return nil, err
						}
						res.Files = append(res.Files, f)
					}
					r.Parts = append(r.Parts, res)
				}
			}
			if len(r.Parts) > 0 {
				out = append(out, r)
			}
		case *llm.Response:
			r := &llm.Response{Time: m.Time}
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.TextPart:
					r.Parts = append(r.Parts, &llm.TextPart{Text: p.Text, Citations: p.Citations, Origin: Portable(p.Origin)})
				case *llm.ThinkingPart:
					r.Parts = append(r.Parts, &llm.ThinkingPart{Text: p.Text, Signature: p.Signature, Origin: Portable(p.Origin)})
				case *llm.ToolCallPart:
					r.Parts = append(r.Parts, &llm.ToolCallPart{Tool: p.Tool, CallID: p.CallID, Args: p.Args, Origin: Portable(p.Origin)})
				case *llm.SpeechPart:
					r.Parts = append(r.Parts, &llm.TextPart{Text: p.Transcript})
				case *llm.CompactionPart:
					r.Parts = append(r.Parts, &llm.CompactionPart{Summary: p.Summary, Encrypted: p.Encrypted, Origin: Portable(p.Origin)})
				case *llm.FilePart:
					f, err := o.file(p.File)
					if err != nil {
						return nil, err
					}
					r.Parts = append(r.Parts, &llm.FilePart{File: f, Origin: Portable(p.Origin)})
				}
			}
			if len(r.Parts) > 0 {
				out = append(out, r)
			}
		}
	}
	return out, nil
}

// file returns a copy of a file from a client if it is acceptable.
func (o *Options) file(f *llm.File) (*llm.File, error) {
	if f == nil || len(f.Data) == 0 && f.URL == "" && f.ID == "" {
		return nil, Refuse(http.StatusBadRequest, "A file is empty.")
	}
	c := &llm.File{MediaType: f.MediaType, Name: f.Name}
	if len(f.Data) > 0 {
		c.Data = f.Data
		return c, nil
	}
	allowed := o.AllowFile
	if allowed == nil {
		allowed = PublicFile
	}
	c.URL, c.ID, c.Provider = f.URL, f.ID, f.Provider
	if !allowed(c) {
		return nil, Refuse(http.StatusBadRequest, "The file %s cannot be used. Upload it instead.", f.Label())
	}
	return c, nil
}

// kept are the keys of [llm.Origin.Details] that hold a label or a provider's
// own signature. Everything else could refer to something the provider stores.
var kept = map[string][]string{
	"phase": nil, "raw": nil, "redacted": nil, "refusal": nil, "tool_plan": nil, "thought_signature": nil,
	"reasoning_detail": {"type", "format", "index", "data"},
	"extra_content":    {"google"},
	"google":           {"thought_signature"},
}

// Portable returns what a client may keep of the origin of a part, if it holds
// the conversation: the provider, and what the provider needs to recognize its
// own work, but no IDs of anything it stores.
func Portable(o llm.Origin) llm.Origin {
	return llm.Origin{Provider: o.Provider, Details: only(o.Details, "phase", "raw", "redacted", "refusal", "tool_plan", "thought_signature", "reasoning_detail", "extra_content")}
}

// only returns the entries of m that have one of the given keys.
func only(m map[string]any, keys ...string) map[string]any {
	var out map[string]any
	for _, k := range keys {
		v, ok := m[k]
		if !ok {
			continue
		}
		if inner := kept[k]; inner != nil {
			sub, _ := v.(map[string]any)
			if sub = only(sub, inner...); sub == nil {
				continue
			}
			v = sub
		} else if _, simple := v.(map[string]any); simple {
			continue
		}
		if out == nil {
			out = map[string]any{}
		}
		out[k] = v
	}
	return out
}
