// Package chat keeps conversations between runs.
//
//	chats := &chat.Store{Data: store.Dir("chats")}
//
//	r, err := assistant.Run(ctx, "And in Rome?", chats.Session(user, "trip-to-italy"))
//
// The option [Store.Session] continues a chat and saves it as the run
// proceeds, so nothing is lost if the run fails, waits for a decision, or the
// process dies. To decide yourself when to load and save, use [Store.Load] and
// [Store.Save].
//
// Messages are stored once, however long a chat becomes, and are shared by
// chats made with [Store.Fork].
package chat

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

// Store keeps chats. Each belongs to an owner, usually a user or tenant, who
// may be empty. A chat can only be reached together with its owner.
type Store struct {
	Data store.Store
	// Files is where files in messages are kept if they have at least FileSize
	// bytes. By default that is Data, and 64 KiB.
	Files    store.Store
	FileSize int
}

var (
	// ErrNotFound means that the owner has no such chat.
	ErrNotFound = errors.New("chat: not found")
	// ErrConflict means that somebody else has saved the chat since it was loaded.
	ErrConflict = errors.New("chat: changed by someone else")
)

// Chat is a stored conversation. The ID is that of the conversation.
type Chat struct {
	Info
	Conversation agent.Conversation

	revision string
	stored   []string // hashes of messages that need not be written again
}

// Info describes a chat.
type Info struct {
	ID      string         `json:"-"`
	Owner   string         `json:"-"`
	Title   string         `json:"title,omitzero"`
	Meta    map[string]any `json:"meta,omitempty"`
	Created time.Time      `json:"created"`
	Updated time.Time      `json:"-"` // when it was last saved
	Length  int            `json:"-"` // number of messages
}

// New returns a chat that has not been saved yet.
func New(owner, id string) *Chat {
	return &Chat{Conversation: agent.Conversation{ID: id}, Info: Info{ID: id, Owner: owner}}
}

// record is what changes with every save. It is kept apart from the Info so
// that giving a chat a title does not conflict with a run.
type record struct {
	Messages []string              `json:"messages"` // hashes
	Usage    llm.Usage             `json:"usage,omitzero"`
	Pending  []agent.PendingCall   `json:"pending,omitempty"`
	Queued   []agent.QueuedMessage `json:"queued,omitempty"`
	Output   jsontext.Value        `json:"output,omitzero"`
	Updated  time.Time             `json:"updated"`
}

func recordKey(owner, id string) string { return store.Key("chat", owner, id) }
func infoKey(owner, id string) string   { return store.Key("chat-info", owner, id) }
func messageKey(hash string) string     { return store.Key("message", hash) }
func fileKey(hash string) string        { return store.Key("file", hash) }

func hashOf(data []byte) string {
	sum := sha256.Sum256(data)
	return base64.RawURLEncoding.EncodeToString(sum[:])
}

func (s *Store) files() store.Store {
	if s.Files != nil {
		return s.Files
	}
	return s.Data
}

// Load returns a chat, or [ErrNotFound].
func (s *Store) Load(ctx context.Context, owner, id string) (*Chat, error) {
	r, revision, err := store.Load[record](ctx, s.Data, recordKey(owner, id))
	if errors.Is(err, store.ErrNotFound) {
		return nil, ErrNotFound
	} else if err != nil {
		return nil, err
	}
	c := New(owner, id)
	if err := s.read(ctx, c, r, revision); err != nil {
		return nil, err
	}
	info, _, err := store.Load[Info](ctx, s.Data, infoKey(owner, id))
	if err != nil && !errors.Is(err, store.ErrNotFound) {
		return nil, err
	}
	c.Title, c.Meta, c.Created = info.Title, info.Meta, info.Created
	return c, nil
}

func (s *Store) read(ctx context.Context, c *Chat, r record, revision string) error {
	c.revision, c.stored = revision, r.Messages
	c.Updated, c.Length = r.Updated, len(r.Messages)
	c.Conversation = agent.Conversation{ID: c.ID, Usage: r.Usage, Pending: r.Pending, Queued: r.Queued, Output: r.Output, Messages: make(llm.History, len(r.Messages))}
	return parallel(ctx, len(r.Messages), func(ctx context.Context, i int) (err error) {
		c.Conversation.Messages[i], err = s.message(ctx, r.Messages[i])
		return err
	})
}

// parallel calls fn for 0 to n-1, a few at a time.
func parallel(ctx context.Context, n int, fn func(ctx context.Context, i int) error) error {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	var wg sync.WaitGroup
	slots := make(chan struct{}, 8)
	for i := range n {
		if n == 1 {
			return fn(ctx, i)
		}
		slots <- struct{}{}
		if ctx.Err() != nil {
			break
		}
		wg.Go(func() {
			defer func() { <-slots }()
			if err := fn(ctx, i); err != nil {
				cancel(err)
			}
		})
	}
	wg.Wait()
	return context.Cause(ctx)
}

const scheme = "store:" // of the URL that stands for a file kept apart

func (s *Store) message(ctx context.Context, hash string) (llm.Message, error) {
	h, _, err := store.Load[llm.History](ctx, s.Data, messageKey(hash))
	if err != nil {
		return nil, fmt.Errorf("chat: reading message %s: %w", hash, err)
	}
	if len(h) != 1 {
		return nil, fmt.Errorf("chat: message %s is damaged", hash)
	}
	for f := range llm.FilesIn(h[0]) {
		if hash, ok := strings.CutPrefix(f.URL, scheme); ok {
			item, err := s.files().Get(ctx, fileKey(hash))
			if err != nil {
				return nil, fmt.Errorf("chat: reading file %s: %w", hash, err)
			}
			f.Data, f.URL = item.Value, ""
		}
	}
	return h[0], nil
}

// write stores a message unless it is there already, and returns its hash.
func (s *Store) write(ctx context.Context, m llm.Message, known map[string]bool) (string, error) {
	data, err := jsonx.Marshal(llm.History{m})
	if err != nil {
		return "", fmt.Errorf("chat: encoding a message: %w", err)
	}
	limit := cmp.Or(s.FileSize, 64<<10)
	var large []*llm.File
	if len(data) >= limit {
		var copied llm.History
		if err := jsonx.Unmarshal(data, &copied); err != nil {
			return "", err
		}
		for f := range llm.FilesIn(copied[0]) {
			if len(f.Data) < limit {
				continue
			}
			large = append(large, &llm.File{Name: hashOf(f.Data), Data: f.Data})
			f.Data, f.URL = nil, scheme+hashOf(f.Data)
		}
		if data, err = jsonx.Marshal(copied); err != nil {
			return "", err
		}
	}
	hash := hashOf(data)
	if known[hash] {
		return hash, nil
	}
	for _, f := range large {
		if _, err := s.files().Put(ctx, fileKey(f.Name), f.Data, store.Any); err != nil {
			return "", fmt.Errorf("chat: storing a file: %w", err)
		}
	}
	// Writing it even if it exists keeps Sweep from deleting it.
	if _, err := s.Data.Put(ctx, messageKey(hash), data, store.Any); err != nil {
		return "", fmt.Errorf("chat: storing a message: %w", err)
	}
	return hash, nil
}

// Save stores a chat. If somebody else has saved it since c was loaded, or
// there is one with the same ID and c was not loaded, Save changes nothing and
// returns [ErrConflict]. Title and Meta are only saved with a new chat; use
// [Store.Update] to change them later.
func (s *Store) Save(ctx context.Context, c *Chat) error {
	if c.Conversation.ID != "" {
		c.ID = c.Conversation.ID
	}
	if c.ID == "" {
		return errors.New("chat: a chat needs an ID")
	}
	r, revision, err := s.save(ctx, c)
	if err != nil {
		return err
	}
	if c.revision == store.New {
		c.Created = r.Updated
		if _, err := store.Save(ctx, s.Data, infoKey(c.Owner, c.ID), c.Info, store.Any); err != nil {
			return err
		}
	}
	c.revision, c.stored, c.Updated, c.Length = revision, r.Messages, r.Updated, len(r.Messages)
	return nil
}

func (s *Store) save(ctx context.Context, c *Chat) (record, string, error) {
	r := record{Messages: make([]string, len(c.Conversation.Messages)), Usage: c.Conversation.Usage, Pending: c.Conversation.Pending, Queued: c.Conversation.Queued, Output: c.Conversation.Output, Updated: time.Now().UTC()}
	stored := map[string]bool{}
	for _, h := range c.stored {
		stored[h] = true
	}
	err := parallel(ctx, len(r.Messages), func(ctx context.Context, i int) (err error) {
		r.Messages[i], err = s.write(ctx, c.Conversation.Messages[i], stored)
		return err
	})
	if err != nil {
		return r, "", err
	}
	revision, err := store.Save(ctx, s.Data, recordKey(c.Owner, c.ID), r, c.revision)
	if errors.Is(err, store.ErrConflict) {
		err = ErrConflict
	}
	return r, revision, err
}

// Update changes the title and metadata of a chat. It does not conflict with
// a run that is saving the chat.
func (s *Store) Update(ctx context.Context, owner, id string, change func(*Info) error) error {
	if _, err := s.Data.Get(ctx, recordKey(owner, id)); errors.Is(err, store.ErrNotFound) {
		return ErrNotFound
	} else if err != nil {
		return err
	}
	_, err := store.Update(ctx, s.Data, infoKey(owner, id), func(i *Info, _ bool) error {
		i.ID, i.Owner = id, owner
		return change(i)
	})
	return err
}

// List returns the chats of an owner, the last one saved first.
func (s *Store) List(ctx context.Context, owner string) ([]Info, error) {
	infos := map[string]Info{}
	for item, err := range s.Data.List(ctx, store.Query{Prefix: store.Key("chat-info", owner, "")}) {
		if err != nil {
			return nil, err
		}
		var i Info
		if err := jsonx.Unmarshal(item.Value, &i); err != nil {
			return nil, err
		}
		infos[store.Names(item.Key)[2]] = i
	}
	var list []Info
	for item, err := range s.Data.List(ctx, store.Query{Prefix: store.Key("chat", owner, "")}) {
		if err != nil {
			return nil, err
		}
		var r record
		if err := jsonx.Unmarshal(item.Value, &r); err != nil {
			return nil, err
		}
		id := store.Names(item.Key)[2]
		i := infos[id]
		i.ID, i.Owner, i.Updated, i.Length = id, owner, r.Updated, len(r.Messages)
		list = append(list, i)
	}
	slices.SortStableFunc(list, func(a, b Info) int { return b.Updated.Compare(a.Updated) })
	return list, nil
}

// Fork stores a copy of a chat under a new ID and returns it. If keep is not
// negative, the copy has only that many messages. The usage starts at zero.
func (s *Store) Fork(ctx context.Context, owner, id, newID string, keep int) (*Chat, error) {
	c, err := s.Load(ctx, owner, id)
	if err != nil {
		return nil, err
	}
	f := New(owner, newID)
	f.Title, f.Meta = c.Title, c.Meta
	if f.Conversation = c.Conversation; keep >= 0 && keep < c.Length {
		f.Conversation = agent.Conversation{Messages: c.Conversation.Messages[:keep]}
	}
	f.Conversation.ID, f.Conversation.Usage = newID, llm.Usage{}
	return f, s.Save(ctx, f)
}

// Delete deletes a chat. Its messages remain until [Store.Sweep] is called,
// since other chats may share them.
func (s *Store) Delete(ctx context.Context, owner, id string) error {
	return errors.Join(s.Data.Delete(ctx, recordKey(owner, id), store.Any), s.Data.Delete(ctx, infoKey(owner, id), store.Any))
}

// Sweep deletes messages and files that belong to no chat any more and are
// older than age, and returns their number. The age must be longer than it
// takes to save a chat, for example an hour. It reads all chats, so call it
// rarely.
func (s *Store) Sweep(ctx context.Context, age time.Duration) (int, error) {
	limit := time.Now().Add(-age)
	used := map[string]bool{}
	for item, err := range s.Data.List(ctx, store.Query{Prefix: "chat/"}) {
		if err != nil {
			return 0, err
		}
		var r record
		if err := jsonx.Unmarshal(item.Value, &r); err != nil {
			return 0, err
		}
		for _, h := range r.Messages {
			used[messageKey(h)] = true
		}
	}
	n := 0
	sweep := func(from store.Store, prefix string, keep func(store.Item) error) error {
		for item, err := range from.List(ctx, store.Query{Prefix: prefix, KeysOnly: keep == nil}) {
			if err != nil {
				return err
			}
			if used[item.Key] || item.Updated.After(limit) {
				if keep != nil {
					if err := keep(item); err != nil {
						return err
					}
				}
				continue
			}
			switch err := from.Delete(ctx, item.Key, item.Revision); {
			case err == nil:
				n++
			case !errors.Is(err, store.ErrConflict): // or else it was just written again
				return err
			}
		}
		return nil
	}
	err := sweep(s.Data, "message/", func(item store.Item) error {
		var h llm.History
		if err := jsonx.Unmarshal(item.Value, &h); err != nil {
			return err
		}
		for _, m := range h {
			for f := range llm.FilesIn(m) {
				if hash, ok := strings.CutPrefix(f.URL, scheme); ok {
					used[fileKey(hash)] = true
				}
			}
		}
		return nil
	})
	if err != nil {
		return n, err
	}
	return n, sweep(s.files(), "file/", nil)
}
