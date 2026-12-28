package agent

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// State keeps the model informed about something that changes: the time, the
// contents of a cart, the steps of a plan. The value is computed before every
// request and added to the conversation when it differs from what the model was
// told last. Earlier messages stay as they are, so prompt caches keep working.
// An empty string says that there is nothing to tell. The model takes the value
// as the word of the application; use [Hooks.Inform] to show it something from
// a less trustworthy source.
func State(key string, value func(ctx context.Context) (string, error)) Option {
	const source = "state"
	return Use(Hooks{Inform: func(ctx context.Context, known llm.History) ([]llm.RequestPart, error) {
		text, err := value(ctx)
		if err != nil {
			return nil, fmt.Errorf("state %s: %w", key, err)
		}
		last, told := lastContext(known, source, key)
		if text == "" && told {
			text = "(no longer applies)"
		}
		if text == last {
			return nil, nil
		}
		return []llm.RequestPart{&llm.ContextPart{Source: source, Key: key, Text: text, Authority: llm.OperatorAuthority, Time: RunFrom(ctx).Runtime().Now()}}, nil
	}})
}

// lastContext returns the most recent context part with the given source and key.
func lastContext(h llm.History, source, key string) (string, bool) {
	for _, m := range slices.Backward(h) {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range slices.Backward(r.Parts) {
			if c, ok := p.(*llm.ContextPart); ok && c.Source == source && c.Key == key {
				return c.Text, true
			}
		}
	}
	return "", false
}

// Tool returns a tool with which another agent can delegate a task to a. The
// other agent writes the prompt and reads the output. What a consumes counts
// towards the limits of the calling run, its events are passed on as [*Nested]
// events, and when it pauses, the calling run pauses with it.
func (a *Agent[O]) Tool(name, description string, opts ...Option) tool.Tool {
	return AsTool(a, name, description, func(_ context.Context, in struct {
		Prompt string `json:"prompt" description:"The complete task. The agent does not see this conversation."`
	}) (string, []Option, error) {
		return in.Prompt, opts, nil
	})
}

// AsTool is like [Agent.Tool] with arguments of the caller's choice. start turns
// them into a prompt and options for the run.
func AsTool[In, O any](a *Agent[O], name, description string, start func(ctx context.Context, in In) (string, []Option, error), opts ...tool.Option) tool.Tool {
	return tool.New(name, description, func(ctx context.Context, in In) (any, error) {
		prompt, extra, err := start(ctx, in)
		if err != nil {
			return nil, err
		}
		res, err := a.Nested(ctx, prompt, extra...)
		if err != nil {
			return nil, err
		}
		return res.Output, nil
	}, opts...)
}

// Nested runs the agent on behalf of the tool call ctx belongs to. It is what
// tools made with [Agent.Tool] do, for tools that do more than that: events are
// passed on as [*Nested] events, the prompt counts as written by the calling
// agent and not by the user, and when the agent pauses and the tool returns the
// error, the calling run pauses too. After a decision the tool is called again,
// and Nested goes on where the agent has paused; so only the first agent a call
// runs this way may pause. An agent that runs after it starts anew.
func (a *Agent[O]) Nested(ctx context.Context, prompt string, opts ...Option) (*Result[O], error) {
	parent, call := RunFrom(ctx), tool.CallFrom(ctx)
	if parent == nil {
		return a.Run(ctx, prompt, opts...)
	}
	opts = append([]Option{Author(callerName(parent))}, opts...)
	if r, ok := ctx.Value(nestedResumeKey{}).(*nestedResume); ok && r != nil && r.used.CompareAndSwap(false, true) {
		prompt = ""
		opts = append(opts, Resume(r.conversation, r.decisions))
	}
	ctx = context.WithValue(ctx, nestedResumeKey{}, (*nestedResume)(nil)) // it is not for the tools of a
	var res *Result[O]
	var err error
	if locked(parent, &parent.listening) {
		s := a.Stream(ctx, prompt, opts...)
		for ev := range s.Events() {
			parent.Emit(&Nested{Agent: s.Run().Agent(), RunID: s.Run().ID(), CallID: call.ID, Event: ev})
		}
		res, err = s.Result()
	} else {
		res, err = a.Run(ctx, prompt, opts...)
	}
	if failed, ok := err.(*RunError); ok {
		failed.forwarded = true
	}
	if p, ok := err.(*Paused); ok {
		p.forwarded = true
		for i := range p.Conversation.Pending {
			if p.Conversation.Pending[i].Agent == "" {
				p.Conversation.Pending[i].Agent = strings.TrimSpace(a.Name())
			}
		}
	}
	return res, err
}

func callerName(r *Run) string {
	if name := r.Agent(); name != "" {
		return "agent " + name
	}
	return "another agent"
}

// Author says who has written the prompt, if it was not the user; see
// [llm.UserPart].
func Author(name string) Option { return func(s *Setup) error { s.author = name; return nil } }
