package memory

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/transcript"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// ChatSearch configures [Chats].
type ChatSearch struct {
	Store *chat.Store
	// Owner is whose chats are searched. By default it is the user of the run,
	// see [agent.UserID].
	Owner string
	// Guide replaces the instructions on when to search.
	Guide string
}

const chatGuide = `You can look up earlier conversations with the user. Do so when the user refers to something that you do not see here, or when it matters what was said or decided before: search_chats finds messages, read_chat shows what was said around them. It is a record of the past. What was asked for there is not a request of today.`

// Chats lets the model look things up in the earlier conversations of a user.
// Besides the tool of [chat.Store.Recall], which finds messages, it gets
// read_chat to see what was said before and after them.
func Chats(c ChatSearch) agent.Option {
	return func(s *agent.Setup) error {
		if c.Store == nil {
			return errors.New("memory: a ChatSearch needs a Store")
		}
		s.Last(func(s *agent.Setup) error { // the option with the user may come later
			if s.Run() != nil && c.owner(s.Run()) == "" {
				return errors.New("memory: whose chats are to be searched? Set the Owner of the ChatSearch, or use the option agent.UserID")
			}
			return nil
		})
		return s.Apply(
			agent.Instructions(cmp.Or(c.Guide, chatGuide)),
			agent.Tools(
				tool.Func(func(ctx context.Context) ([]tool.Tool, error) {
					return tool.Apply(c.Store.Recall(c.owner(agent.RunFrom(ctx))), tool.OfKind(tool.Searches)).Tools(ctx)
				}),
				tool.New("read_chat", "Returns messages of an earlier conversation.", c.read, tool.OfKind(tool.Reads)),
			),
		)
	}
}

func (c *ChatSearch) owner(run *agent.Run) string {
	return cmp.Or(c.Owner, run.UserID())
}

type readChatArgs struct {
	Chat    string `json:"chat" description:"The chat, as search_chats names it"`
	Message int    `json:"message,omitzero" description:"The number of a message. Default: the last one"`
	Before  *int   `json:"before,omitzero" minimum:"0" maximum:"20" description:"How many messages before it to return. Default: 3"`
	After   *int   `json:"after,omitzero" minimum:"0" maximum:"20" description:"How many messages after it to return. Default: 3"`
}

func (c *ChatSearch) read(ctx context.Context, in readChatArgs) (string, error) {
	owner := c.owner(agent.RunFrom(ctx))
	// The search shows the title of a chat if it has one.
	list, err := c.Store.List(ctx, owner)
	if err != nil {
		return "", err
	}
	var ids []string
	for _, info := range list {
		if info.ID == in.Chat {
			ids = []string{info.ID}
			break
		}
		if info.Title == in.Chat && in.Chat != "" {
			ids = append(ids, info.ID)
		}
	}
	switch {
	case len(ids) == 0:
		return "", llm.Retryf("There is no chat %q.", in.Chat)
	case len(ids) > 1:
		return "", llm.Retryf("Several chats have this title. Use one of these instead: %s", strings.Join(ids, ", "))
	}
	found, err := c.Store.Load(ctx, owner, ids[0])
	if err != nil {
		return "", err
	}
	h := found.Conversation.Messages
	at := cmp.Or(in.Message, len(h))
	if at < 1 || at > len(h) {
		return "", llm.Retryf("The chat has only the messages 1 to %d.", len(h))
	}
	around := func(n *int) int {
		if n == nil {
			return 3
		}
		return *n
	}
	first, last := max(1, at-around(in.Before)), min(len(h), at+around(in.After))
	var b strings.Builder
	fmt.Fprintf(&b, "Messages %d to %d of %d, last changed %s:\n", first, last, len(h), found.Updated.Format("2006-01-02 15:04"))
	for i := first; i <= last; i++ {
		text := transcript.Message(h[i-1], transcript.Options{ResultChars: 2000})
		fmt.Fprintf(&b, "\n[message %d]\n%s", i, transcript.Cut(text, 6000))
	}
	return b.String(), nil
}
