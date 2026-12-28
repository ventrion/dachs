// Package sqlstore keeps items in a table of a SQL database. It works with any
// driver for SQLite, PostgreSQL or MySQL:
//
//	db, err := sql.Open("pgx", os.Getenv("DATABASE_URL"))
//	s := sqlstore.New(db, sqlstore.Postgres)
//	err = s.CreateTable(ctx)
package sqlstore

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"iter"
	"regexp"
	"strings"
	"time"

	"github.com/ventrion/dachs/store"
)

// Dialect is a flavor of SQL.
type Dialect int

const (
	SQLite Dialect = iota
	Postgres
	MySQL // also MariaDB
)

// DB is what the store needs from a database: a *sql.DB, *sql.Conn or *sql.Tx.
// With a transaction, changes become part of it. In PostgreSQL a conflict does
// not make the transaction fail.
type DB interface {
	ExecContext(ctx context.Context, query string, args ...any) (sql.Result, error)
	QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error)
}

// Store implements [store.Store].
type Store struct {
	db      DB
	dialect Dialect
	table   string
}

// New returns a store that uses the table "dachs".
func New(db DB, d Dialect) *Store { return &Store{db, d, "dachs"} }

var validName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$`)

// Table returns a store that uses another table. The name may include a schema.
// It panics if the name has anything but letters, digits and underscores.
func (s *Store) Table(name string) *Store {
	if !validName.MatchString(name) {
		panic(fmt.Sprintf("sqlstore: invalid table name %q", name))
	}
	return &Store{s.db, s.dialect, name}
}

// On returns a store that uses another connection to the same database, such
// as a transaction.
func (s *Store) On(db DB) *Store { return &Store{db, s.dialect, s.table} }

// Schema returns the statement that creates the table, for use with migration tools.
func (s *Store) Schema() string {
	// Keys are bytes, so that they are compared and sorted as such.
	columns := map[Dialect]string{
		SQLite:   "item_key TEXT PRIMARY KEY COLLATE BINARY, item_value BLOB NOT NULL, revision TEXT NOT NULL, updated INTEGER NOT NULL) WITHOUT ROWID",
		Postgres: `item_key TEXT COLLATE "C" PRIMARY KEY, item_value BYTEA NOT NULL, revision TEXT NOT NULL, updated BIGINT NOT NULL)`,
		MySQL:    "item_key VARBINARY(3000) PRIMARY KEY, item_value LONGBLOB NOT NULL, revision VARCHAR(40) NOT NULL, updated BIGINT NOT NULL)",
	}[s.dialect]
	return "CREATE TABLE IF NOT EXISTS " + s.table + " (" + columns
}

// CreateTable creates the table if there is none.
func (s *Store) CreateTable(ctx context.Context) error {
	_, err := s.db.ExecContext(ctx, s.Schema())
	return err
}

// bind replaces question marks by the placeholders of the dialect.
func (s *Store) bind(query string) string {
	query = strings.ReplaceAll(query, "TABLE", s.table)
	if s.dialect != Postgres {
		return query
	}
	var b strings.Builder
	n := 0
	for _, c := range query {
		if c == '?' {
			n++
			fmt.Fprintf(&b, "$%d", n)
			continue
		}
		b.WriteRune(c)
	}
	return b.String()
}

// key converts a key to the type of its column.
func (s *Store) key(k string) any {
	if s.dialect == MySQL {
		return []byte(k)
	}
	return k
}

func (s *Store) exec(ctx context.Context, query string, args ...any) (int64, error) {
	r, err := s.db.ExecContext(ctx, s.bind(query), args...)
	if err != nil {
		return 0, err
	}
	return r.RowsAffected()
}

// Get implements [store.Store].
func (s *Store) Get(ctx context.Context, key string) (store.Item, error) {
	for item, err := range s.query(ctx, false, "SELECT item_key, revision, updated, item_value FROM TABLE WHERE item_key = ?", s.key(key)) {
		return item, err
	}
	return store.Item{}, store.ErrNotFound
}

// Put implements [store.Store].
func (s *Store) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	next, now := store.NewRevision(), time.Now().UnixMicro()
	if value == nil {
		value = []byte{}
	}
	if revision != store.New && revision != store.Any {
		n, err := s.exec(ctx, "UPDATE TABLE SET item_value = ?, revision = ?, updated = ? WHERE item_key = ? AND revision = ?", value, next, now, s.key(key), revision)
		return s.changed(next, n, err)
	}
	insert := "INSERT INTO TABLE (item_key, item_value, revision, updated) VALUES (?, ?, ?, ?)"
	switch {
	case s.dialect == MySQL && revision == store.New:
		// Assigning a column to itself is not a change, unlike INSERT IGNORE this
		// does not hide other problems.
		insert += " ON DUPLICATE KEY UPDATE revision = TABLE.revision"
	case s.dialect == MySQL:
		insert += " ON DUPLICATE KEY UPDATE item_value = VALUES(item_value), revision = VALUES(revision), updated = VALUES(updated)"
	case revision == store.New:
		insert += " ON CONFLICT (item_key) DO NOTHING"
	default:
		insert += " ON CONFLICT (item_key) DO UPDATE SET item_value = excluded.item_value, revision = excluded.revision, updated = excluded.updated"
	}
	n, err := s.exec(ctx, insert, s.key(key), value, next, now)
	if err == nil && revision == store.New && s.dialect == MySQL {
		// Depending on the driver's settings the number of rows is 1 in both cases.
		item, err := s.Get(ctx, key)
		if err != nil {
			return "", err
		}
		if item.Revision != next {
			return "", store.ErrConflict
		}
		return next, nil
	}
	return s.changed(next, n, err)
}

func (s *Store) changed(revision string, rows int64, err error) (string, error) {
	switch {
	case err != nil:
		return "", err
	case rows == 0:
		return "", store.ErrConflict
	}
	return revision, nil
}

// Delete implements [store.Store].
func (s *Store) Delete(ctx context.Context, key, revision string) error {
	if revision == store.Any {
		_, err := s.exec(ctx, "DELETE FROM TABLE WHERE item_key = ?", s.key(key))
		return err
	}
	n, err := s.exec(ctx, "DELETE FROM TABLE WHERE item_key = ? AND revision = ?", s.key(key), revision)
	if n > 0 || err != nil {
		return err
	}
	if _, err := s.Get(ctx, key); !errors.Is(err, store.ErrNotFound) {
		return errors.Join(err, store.ErrConflict)
	}
	return nil
}

// pageSize limits how many items are read at once, so that no statement is
// open while the caller works with them.
const pageSize = 100

// List implements [store.Store].
func (s *Store) List(ctx context.Context, q store.Query) iter.Seq2[store.Item, error] {
	columns := "item_key, revision, updated"
	if !q.KeysOnly {
		columns += ", item_value"
	}
	return func(yield func(store.Item, error) bool) {
		after, left := q.After, q.Limit
		for {
			size := pageSize
			if q.Limit > 0 {
				size = min(size, left)
			}
			where, args := []string{"item_key > ?"}, []any{s.key(after)}
			if q.Prefix != "" {
				where, args = append(where, "item_key >= ?"), append(args, s.key(q.Prefix))
				if end := successor(q.Prefix); end != "" {
					where, args = append(where, "item_key < ?"), append(args, s.key(end))
				}
			}
			var page []store.Item
			query := fmt.Sprintf("SELECT %s FROM TABLE WHERE %s ORDER BY item_key LIMIT %d", columns, strings.Join(where, " AND "), size)
			for item, err := range s.query(ctx, q.KeysOnly, query, args...) {
				if err != nil {
					yield(item, err)
					return
				}
				page = append(page, item)
			}
			for _, item := range page {
				if !strings.HasPrefix(item.Key, q.Prefix) || !yield(item, nil) {
					return
				}
				after = item.Key
			}
			left -= len(page)
			if len(page) < size || q.Limit > 0 && left <= 0 {
				return
			}
		}
	}
}

// successor returns a string that is greater than all with the prefix. It
// only changes ASCII, since text columns do not take half a character. After
// other prefixes it returns "", and the caller has to look where they end.
func successor(prefix string) string {
	if last := len(prefix) - 1; prefix[last] < 0x7f {
		return prefix[:last] + string(prefix[last]+1)
	}
	return ""
}

func (s *Store) query(ctx context.Context, keysOnly bool, query string, args ...any) iter.Seq2[store.Item, error] {
	return func(yield func(store.Item, error) bool) {
		rows, err := s.db.QueryContext(ctx, s.bind(query), args...)
		if err != nil {
			yield(store.Item{}, err)
			return
		}
		defer rows.Close()
		for rows.Next() {
			var (
				item    store.Item
				updated int64
			)
			into := []any{&item.Key, &item.Revision, &updated}
			if !keysOnly {
				into = append(into, &item.Value)
			}
			err := rows.Scan(into...)
			item.Updated = time.UnixMicro(updated)
			if !yield(item, err) || err != nil {
				return
			}
		}
		if err := rows.Err(); err != nil {
			yield(store.Item{}, err)
		}
	}
}
