package memory

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
)

// Register adds the abilities "notes", "learn", "work_log" and, unless chats is
// nil, "search_chats" to a registry. Notes are kept in book. If it has no Owner,
// runs need the option [agent.UserID].
func Register(r *spec.Registry, book Book, chats *chat.Store) {
	r.Add("notes", "Gives the model a notebook that lasts beyond the conversation.", func(_ context.Context, c struct {
		Name     string `json:"name,omitzero" description:"Tells several notebooks apart; becomes a part of the names of the tools" pattern:"^[a-z][a-z0-9_]*$"`
		Subject  string `json:"subject,omitzero" description:"What belongs in the notebook"`
		Show     int    `json:"show,omitzero" description:"How many tokens of notes the model is shown at the start; -1 for none. Default: 2000" minimum:"-1"`
		ReadOnly bool   `json:"read_only,omitzero" description:"The model cannot change the notes"`
		Guide    string `json:"guide,omitzero" description:"Replaces the instructions on what is worth noting"`
	}) (agent.Option, error) {
		b := book
		if c.Name != "" {
			b.Store = store.Sub(b.Store, store.Key("books", c.Name))
		}
		return Notes(Config{Book: b, Name: c.Name, Subject: c.Subject, Show: c.Show, ReadOnly: c.ReadOnly, Guide: c.Guide}), nil
	})
	r.Add("learn", "Has a model take notes when a run is over.", func(ctx context.Context, c struct {
		Model   *spec.Model `json:"model,omitempty" description:"The model that takes notes. Default: the model of the agent"`
		Name    string      `json:"name,omitzero" description:"The notebook, if there are several"`
		Subject string      `json:"subject,omitzero" description:"What belongs in the notebook"`
		Guide   string      `json:"guide,omitzero" description:"Replaces the instructions on what is worth noting"`
	}) (agent.Option, error) {
		l := Learning{Book: book, Subject: c.Subject, Guide: c.Guide}
		if c.Name != "" {
			l.Book.Store = store.Sub(book.Store, store.Key("books", c.Name))
		}
		if c.Model != nil {
			var err error
			if l.Model, err = r.Model(ctx, *c.Model); err != nil {
				return nil, err
			}
		}
		return Learn(l), nil
	})
	r.Add("work_log", "Lets the model look up what it has done earlier in a long piece of work.", func(_ context.Context, c struct {
		Guide string `json:"guide,omitzero" description:"Replaces the instructions on when to look into the log"`
	}) (agent.Option, error) {
		return WorkLog(Log{Guide: c.Guide}), nil
	})
	if chats == nil {
		return
	}
	r.Add("search_chats", "Lets the model look things up in earlier conversations with the user.", func(_ context.Context, c struct {
		Guide string `json:"guide,omitzero" description:"Replaces the instructions on when to search"`
	}) (agent.Option, error) {
		return Chats(ChatSearch{Store: chats, Owner: book.Owner, Guide: c.Guide}), nil
	})
}
