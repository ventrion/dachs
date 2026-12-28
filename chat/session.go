package chat

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/textsearch"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

// Session is an option for a run that continues a chat, or begins it if the
// owner has none with this ID.
//
// The chat is saved before each request to the model and when the run ends,
// also if it fails or pauses. If two runs continue the same chat at the same
// time, the slower one fails with [ErrConflict]. A chat that was cut off, for
// example by a crash, goes on where it was if the next run has no prompt.
func (s *Store) Session(owner, id string) agent.Option {
	return func(setup *agent.Setup) error {
		if setup.Run() == nil {
			return nil
		}
		// In a workflow, a repeated run has to start with the same messages.
		type start struct {
			Record   record `json:"record"`
			Revision string `json:"revision"`
			Exists   bool   `json:"exists"`
		}
		name := "chat " + store.Key(owner, id)
		found, err := durable.Step(setup.Context(), "load "+name, func(ctx context.Context) (start, error) {
			r, revision, err := store.Load[record](ctx, s.Data, recordKey(owner, id))
			if errors.Is(err, store.ErrNotFound) {
				return start{}, nil
			}
			return start{r, revision, true}, err
		})
		if err != nil {
			return err
		}
		c := New(owner, id)
		if found.Exists {
			if err := s.read(setup.Context(), c, found.Record, found.Revision); err != nil {
				return err
			}
		}
		return setup.Apply(s.Continue(c))
	}
}

// Continue is an option for a run that continues a chat which was loaded before,
// or made with [New], and saves it like [Store.Session] does. If the chat has
// changed in the store since, the run fails with [ErrConflict]. c is updated as
// the run proceeds and can be used for the next one.
func (s *Store) Continue(c *Chat) agent.Option {
	name := "save chat " + store.Key(c.Owner, c.ID)
	save := func(ctx context.Context) error {
		c.Conversation = agent.RunFrom(ctx).Conversation()
		c.Conversation.ID = c.ID
		// A repeated workflow goes on with the revision that was saved.
		revision, err := durable.Step(ctx, name, func(ctx context.Context) (string, error) {
			err := s.Save(ctx, c)
			return c.revision, err
		})
		if err == nil {
			c.revision = revision
		}
		return err
	}
	return agent.Options(agent.Continue(c.Conversation), agent.Use(agent.Hooks{
		Run: func(ctx context.Context, next func(context.Context) error) error {
			err := next(ctx)
			if errors.Is(err, ErrConflict) {
				return err
			}
			// Being cancelled is no reason to forget what was said.
			return errors.Join(err, save(context.WithoutCancel(ctx)))
		},
		Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
			if err := save(ctx); err != nil {
				return nil, err
			}
			return next(ctx, p)
		},
	}))
}

// Match is a message found by [Store.Search].
type Match struct {
	Chat  Info
	Index int // of the message in the chat
	Role  string
	Text  string
}

// Search returns messages in the chats of an owner that share words with the
// query, best first. It reads the latest chats up to about 5000 messages.
func (s *Store) Search(ctx context.Context, owner, query string, limit int) ([]Match, error) {
	chats, err := s.List(ctx, owner)
	if err != nil {
		return nil, err
	}
	var (
		all  []Match
		docs []textsearch.Doc
		seen = map[string]bool{} // chats that were forked share messages
	)
	for _, info := range chats {
		if len(all) >= 5000 {
			break
		}
		r, _, err := store.Load[record](ctx, s.Data, recordKey(owner, info.ID))
		if errors.Is(err, store.ErrNotFound) {
			continue
		} else if err != nil {
			return nil, err
		}
		texts := make([][]Match, len(r.Messages))
		err = parallel(ctx, len(r.Messages), func(ctx context.Context, i int) error {
			h, _, err := store.Load[llm.History](ctx, s.Data, messageKey(r.Messages[i]))
			if err != nil {
				return err
			}
			texts[i] = readable(h[0])
			return nil
		})
		if err != nil {
			return nil, err
		}
		for i, found := range texts {
			if seen[r.Messages[i]] {
				continue
			}
			seen[r.Messages[i]] = true
			for _, m := range found {
				m.Chat, m.Index = info, i
				all, docs = append(all, m), append(docs, textsearch.Doc{Text: m.Text})
			}
		}
	}
	var matches []Match
	for _, h := range textsearch.Rank(docs, query) {
		if len(matches) == limit {
			break
		}
		matches = append(matches, all[h.Index])
	}
	return matches, nil
}

// readable returns what was said or found out in a message.
func readable(m llm.Message) []Match {
	var out []Match
	add := func(role, text string) {
		if text = strings.TrimSpace(text); text != "" {
			out = append(out, Match{Role: role, Text: text})
		}
	}
	switch m := m.(type) {
	case *llm.Request:
		for _, p := range m.Parts {
			switch p := p.(type) {
			case *llm.UserPart:
				var b strings.Builder
				for _, c := range p.Content {
					if t, ok := c.(llm.Text); ok {
						b.WriteString(string(t) + "\n")
					}
				}
				add("user", b.String())
			case *llm.ToolResultPart:
				add("tool "+p.Tool, p.Text)
			}
		}
	case *llm.Response:
		for _, p := range m.Parts {
			switch p := p.(type) {
			case *llm.TextPart:
				add("assistant", p.Text)
			case *llm.SpeechPart:
				add("assistant", p.Transcript)
			case *llm.CompactionPart:
				add("summary", p.Summary)
			}
		}
	}
	return out
}

type recallArgs struct {
	Query string `json:"query" description:"Words that the messages contain"`
}

// Recall returns a tool with which an agent can look things up in all chats of
// an owner, such as what was said last week or was dropped from a long chat.
func (s *Store) Recall(owner string) tool.Tool {
	return tool.New("search_chats", "Searches earlier conversations with this user, and earlier parts of this one, for messages that contain given words.",
		func(ctx context.Context, in recallArgs) (string, error) {
			matches, err := s.Search(ctx, owner, in.Query, 8)
			if err != nil {
				return "", err
			}
			if len(matches) == 0 {
				return "Nothing found. Try other words.", nil
			}
			var b strings.Builder
			for _, m := range matches {
				title := m.Chat.Title
				if title == "" {
					title = m.Chat.ID
				}
				fmt.Fprintf(&b, "[%s, %s, message %d, %s]\n%s\n\n", title, m.Chat.Updated.Format("2006-01-02 15:04"), m.Index+1, m.Role, excerpt(m.Text, in.Query, 600))
			}
			return strings.TrimSpace(b.String()), nil
		}, tool.OfKind(tool.Searches))
}

// excerpt cuts text down to about n bytes around the first word of the query.
func excerpt(text, query string, n int) string {
	if len(text) <= n {
		return text
	}
	lower, at := strings.ToLower(text), len(text)
	for _, w := range textsearch.Words(query) {
		if i := strings.Index(lower, w); i >= 0 {
			at = min(at, i)
		}
	}
	if at >= len(text) { // ToLower can change the length, too
		at = 0
	}
	start := max(0, at-n/3)
	end := min(len(text), start+n)
	cut := strings.ToValidUTF8(text[start:end], "")
	if start > 0 {
		cut = "…" + cut
	}
	if end < len(text) {
		cut += "…"
	}
	return cut
}
