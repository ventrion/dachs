// Package memory lets agents know tomorrow what they have learned today.
//
//	book := memory.Book{Store: db}
//	a, err := agent.New[string](model,
//		memory.Notes(memory.Config{Book: book}),
//		memory.Learn(memory.Learning{Book: book, Model: small}),
//		memory.WorkLog(memory.Log{}),
//	)
//	r, err := a.Run(ctx, "Book me a table.", agent.UserID(user))
//
// [Notes] gives the model a notebook about a user, a project or a team, which
// it reads and writes itself. [Learn] has another model write down what is
// worth keeping when a run is over. The application can look into a notebook and
// change it with the methods of [Book].
//
// Two more options help an agent to find what was said or done earlier:
// [WorkLog] in the same piece of work, also after the conversation was
// shortened, and [Chats] in the other conversations of a user.
package memory

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/textsearch"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

const (
	maxName  = 64
	maxAbout = 200
	maxText  = 16_000 // characters
	maxNotes = 1000
)

// Book is a collection of notes about one subject. Several runs can read and
// write it at the same time.
type Book struct {
	Store store.Store
	// Owner is whose notes these are, such as the ID of a user or a project.
	// Notes of different owners never meet. For the options of this package it
	// can be empty; then it is the user of the run, see [agent.UserID].
	Owner string
	// Embedder finds notes that mean the same as a query but use other words.
	Embedder embedding.Model
	// Check is asked before a note is stored, and may change it. Use it to keep
	// secrets or personal data out. If a model writes the note, return
	// llm.Failf to tell it why it cannot.
	Check func(ctx context.Context, n *Note) error
}

// Note is something worth remembering.
type Note struct {
	// Name identifies the note. It consists of lower-case letters, digits and
	// hyphens; other names are converted.
	Name string `json:"-"`
	// About says in one line what the note is about.
	About string `json:"about,omitzero"`
	Text  string `json:"text"`
	// Always shows the text in every conversation. Of other notes the model
	// only sees Name and About until it reads them.
	Always bool `json:"always,omitzero"`
	// Updated is when the note was changed last, and Conversation the ID of the
	// conversation in which that happened.
	Updated      time.Time `json:"updated"`
	Conversation string    `json:"conversation,omitzero"`
}

// Changed is the event for a note that the model has written, changed or
// deleted. Old is nil if the note is new, and New if it is gone.
type Changed struct {
	Owner    string
	Old, New *Note
}

// EventKind implements [agent.Event].
func (*Changed) EventKind() string { return "note_changed" }

// List returns all notes, the one that was changed last first.
func (b Book) List(ctx context.Context) ([]Note, error) {
	if err := b.valid(); err != nil {
		return nil, err
	}
	var notes []Note
	for item, err := range b.Store.List(ctx, store.Query{Prefix: store.Key("notes", b.Owner, "")}) {
		if err != nil {
			return nil, fmt.Errorf("memory: %w", err)
		}
		n, err := decode(item)
		if err != nil {
			return nil, err
		}
		notes = append(notes, n)
	}
	slices.SortStableFunc(notes, func(a, b Note) int { return b.Updated.Compare(a.Updated) })
	return notes, nil
}

// Get returns a note, or an error that wraps [store.ErrNotFound].
func (b Book) Get(ctx context.Context, name string) (Note, error) {
	if err := b.valid(); err != nil {
		return Note{}, err
	}
	item, err := b.Store.Get(ctx, b.key(name))
	if err != nil {
		return Note{}, fmt.Errorf("memory: note %s: %w", cleanName(name), err)
	}
	return decode(item)
}

// Write stores a note, replacing one with the same name.
func (b Book) Write(ctx context.Context, n Note) error {
	_, err := b.change(ctx, n.Name, "", func(old *Note, _ bool) error {
		*old = n
		return nil
	})
	return err
}

// Delete deletes a note. It is not an error if there is none.
func (b Book) Delete(ctx context.Context, name string) error {
	if err := b.valid(); err != nil {
		return err
	}
	for _, key := range []string{b.key(name), b.vectorKey(name)} {
		if err := b.Store.Delete(ctx, key, store.Any); err != nil {
			return fmt.Errorf("memory: %w", err)
		}
	}
	return nil
}

// Search returns up to limit notes that fit a query, best first. If the
// embedder fails, there is an error, but the notes that share words with the
// query are returned nevertheless.
func (b Book) Search(ctx context.Context, query string, limit int) ([]Note, error) {
	notes, err := b.List(ctx)
	if err != nil || len(notes) == 0 {
		return nil, err
	}
	docs := make([]textsearch.Doc, len(notes))
	for i, n := range notes {
		docs[i] = textsearch.Doc{Name: n.Name, Text: n.About + "\n" + n.Text}
	}
	// Two rankings whose scores cannot be compared are combined by rank.
	scores := map[int]float64{}
	for rank, hit := range textsearch.Rank(docs, query) {
		scores[hit.Index] += 1 / float64(60+rank)
	}
	near, err := b.nearest(ctx, notes, query)
	for rank, i := range near {
		scores[i] += 1 / float64(60+rank)
	}
	var found []int
	for i := range notes {
		if scores[i] > 0 {
			found = append(found, i)
		}
	}
	slices.SortStableFunc(found, func(i, j int) int { return cmp.Compare(scores[j], scores[i]) })
	var out []Note
	for _, i := range found[:min(len(found), max(limit, 0))] {
		out = append(out, notes[i])
	}
	return out, err
}

// vector is the embedding of a note.
type vector struct {
	Of     string    `json:"of"` // digest of the model and the text
	Values []float32 `json:"values"`
}

// nearest returns the indices of the notes in the order of their distance to
// the query. Embeddings of notes that have changed are brought up to date here,
// so that writing a note is fast and does not depend on another service.
func (b Book) nearest(ctx context.Context, notes []Note, query string) ([]int, error) {
	if b.Embedder == nil {
		return nil, nil
	}
	stored := map[string]vector{}
	for item, err := range b.Store.List(ctx, store.Query{Prefix: store.Key("note_vectors", b.Owner, "")}) {
		if err != nil {
			return nil, fmt.Errorf("memory: %w", err)
		}
		var v vector
		if err := jsonx.Unmarshal(item.Value, &v); err != nil {
			return nil, fmt.Errorf("memory: %s: %w", item.Key, err)
		}
		stored[item.Key] = v
	}
	info := b.Embedder.Info()
	vectors := make([][]float32, len(notes))
	var texts, digests []string
	var missing []int
	for i, n := range notes {
		text := strings.TrimSpace(n.Name + "\n" + n.About + "\n" + n.Text)
		of := digest(info.Provider, info.Name, text)
		if v := stored[b.vectorKey(n.Name)]; v.Of == of {
			vectors[i] = v.Values
			continue
		}
		missing, texts, digests = append(missing, i), append(texts, text), append(digests, of)
	}
	if len(missing) > 0 {
		found, err := embedding.Documents(ctx, b.Embedder, texts...)
		if err != nil {
			return nil, fmt.Errorf("memory: %w", err)
		}
		for k, i := range missing {
			vectors[i] = found[k]
			if _, err := store.Save(ctx, b.Store, b.vectorKey(notes[i].Name), vector{digests[k], found[k]}, store.Any); err != nil {
				return nil, fmt.Errorf("memory: %w", err)
			}
		}
	}
	q, err := embedding.Query(ctx, b.Embedder, query)
	if err != nil {
		return nil, fmt.Errorf("memory: %w", err)
	}
	order := make([]int, len(notes))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(i, j int) int {
		return cmp.Compare(embedding.Cosine(q, vectors[j]), embedding.Cosine(q, vectors[i]))
	})
	return order, nil
}

// record is a note as it is stored.
type record struct {
	Note
	// Op identifies the tool call that has changed the note last. In a workflow
	// a call can be repeated after a crash, and must not change the note twice.
	Op string `json:"op,omitzero"`
}

func decode(item store.Item) (Note, error) {
	var r record
	if err := jsonx.Unmarshal(item.Value, &r); err != nil {
		return Note{}, fmt.Errorf("memory: %s: %w", item.Key, err)
	}
	names := store.Names(item.Key)
	r.Name = names[len(names)-1]
	return r.Note, nil
}

// change applies fn to a note, or to an empty one if it does not exist, and
// again if somebody else changes the note at the same time.
func (b Book) change(ctx context.Context, name, op string, fn func(n *Note, exists bool) error) (*Changed, error) {
	if err := b.valid(); err != nil {
		return nil, err
	}
	name = cleanName(name)
	if name == "" || utf8.RuneCountInString(name) > maxName {
		return nil, llm.Retryf("The name of a note has 1 to %d letters, digits and hyphens.", maxName)
	}
	ch := &Changed{Owner: b.Owner}
	_, err := store.Update(ctx, b.Store, b.key(name), func(r *record, exists bool) error {
		r.Name = name
		n := r.Note
		if ch.Old, ch.New = nil, &n; exists {
			ch.Old = new(r.Note)
		}
		if op != "" && r.Op == op {
			return nil
		}
		if err := fn(&n, exists); err != nil {
			return err
		}
		n.Name, n.About, n.Text = name, strings.Join(strings.Fields(n.About), " "), strings.TrimSpace(n.Text)
		n.Updated = time.Now()
		if run := agent.RunFrom(ctx); run != nil {
			n.Updated, n.Conversation = run.Runtime().Now(), run.ConversationID()
		}
		if b.Check != nil {
			if err := b.Check(ctx, &n); err != nil {
				return err
			}
		}
		switch chars := utf8.RuneCountInString(n.Text); {
		case chars == 0:
			return llm.Retryf("A note needs a text.")
		case chars > maxText:
			return llm.Retryf("The text has %d characters, but a note can only have %d. Shorten it, or use several notes.", chars, maxText)
		case utf8.RuneCountInString(n.About) > maxAbout:
			return llm.Retryf("The description of a note can only have %d characters.", maxAbout)
		}
		if !exists {
			if err := b.hasRoom(ctx); err != nil {
				return err
			}
		}
		*r = record{n, op}
		return nil
	})
	return ch, err
}

func (b Book) hasRoom(ctx context.Context) error {
	count := 0
	for _, err := range b.Store.List(ctx, store.Query{Prefix: store.Key("notes", b.Owner, ""), KeysOnly: true}) {
		if err != nil {
			return fmt.Errorf("memory: %w", err)
		}
		if count++; count >= maxNotes {
			return llm.Retryf("There are already %d notes, which is the limit. Delete some that are no longer of use.", maxNotes)
		}
	}
	return nil
}

func (b Book) valid() error {
	switch {
	case b.Store == nil:
		return errors.New("memory: a Book needs a Store")
	case b.Owner == "":
		return errors.New("memory: whose notes are these? Set the Owner of the Book, or use the option agent.UserID")
	}
	return nil
}

func (b Book) key(name string) string { return store.Key("notes", b.Owner, cleanName(name)) }
func (b Book) vectorKey(name string) string {
	return store.Key("note_vectors", b.Owner, cleanName(name))
}

// cleanName gives names that a model writes slightly differently each time the
// same form.
func cleanName(s string) string {
	return strings.Join(strings.FieldsFunc(strings.ToLower(s), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }), "-")
}

func digest(parts ...string) string {
	return fmt.Sprintf("%x", sha256.Sum256([]byte(strings.Join(parts, "\x00"))))[:16]
}
