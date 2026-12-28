// Package integration tests the main module together with things it must not
// depend on, such as database drivers.
package integration

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	_ "github.com/go-sql-driver/mysql"
	_ "github.com/jackc/pgx/v5/stdlib"
	_ "modernc.org/sqlite"

	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/store/sqlstore"
	"github.com/ventrion/dachs/store/storetest"
)

func open(t *testing.T, driver, dsn string) *sql.DB {
	t.Helper()
	db, err := sql.Open(driver, dsn)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	if err := db.PingContext(t.Context()); err != nil {
		t.Fatal(err)
	}
	return db
}

func sqlite(t *testing.T) *sql.DB {
	return open(t, "sqlite", "file:"+filepath.Join(t.TempDir(), "test.db")+"?_pragma=busy_timeout(10000)&_pragma=journal_mode(WAL)&_txlock=immediate")
}

func create(t *testing.T, s *sqlstore.Store) *sqlstore.Store {
	t.Helper()
	for range 2 { // the second time it exists
		if err := s.CreateTable(t.Context()); err != nil {
			t.Fatal(err)
		}
	}
	return s
}

func TestSQLite(t *testing.T) {
	storetest.Run(t, func(t *testing.T) store.Store { return create(t, sqlstore.New(sqlite(t), sqlstore.SQLite)) })
	transaction(t, sqlite(t), sqlstore.SQLite, "tx")
	workflow(t, create(t, sqlstore.New(sqlite(t), sqlstore.SQLite)))
}

// server tests a database server whose address is in an environment variable.
func server(t *testing.T, variable, driver string, d sqlstore.Dialect) {
	dsn := os.Getenv(variable)
	if dsn == "" {
		t.Skip(variable + " is not set")
	}
	db := open(t, driver, dsn)
	var n atomic.Int64
	table := func(t *testing.T) string {
		name := fmt.Sprintf("dachs_test_%d_%d", os.Getpid(), n.Add(1))
		t.Cleanup(func() {
			if _, err := db.Exec("DROP TABLE " + name); err != nil {
				t.Error(err)
			}
		})
		return name
	}
	storetest.Run(t, func(t *testing.T) store.Store { return create(t, sqlstore.New(db, d).Table(table(t))) })
	transaction(t, db, d, table(t))
	workflow(t, create(t, sqlstore.New(db, d).Table(table(t))))
}

func TestPostgres(t *testing.T) { server(t, "DACHS_TEST_POSTGRES", "pgx", sqlstore.Postgres) }
func TestMySQL(t *testing.T)    { server(t, "DACHS_TEST_MYSQL", "mysql", sqlstore.MySQL) }

func transaction(t *testing.T, db *sql.DB, d sqlstore.Dialect, table string) {
	s := create(t, sqlstore.New(db, d).Table(table))
	for _, commit := range []bool{false, true} {
		tx, err := db.BeginTx(t.Context(), nil)
		if err != nil {
			t.Fatal(err)
		}
		in := s.On(tx)
		if _, err := in.Put(t.Context(), "a", []byte("x"), store.New); err != nil {
			t.Fatal(err)
		}
		if _, err := in.Put(t.Context(), "a", []byte("x"), store.New); !errors.Is(err, store.ErrConflict) {
			t.Error(err)
		}
		if _, err := in.Put(t.Context(), "b", []byte("x"), store.New); err != nil {
			t.Error("after a conflict:", err)
		}
		want := store.ErrNotFound
		if commit {
			err, want = tx.Commit(), nil
		} else {
			err = tx.Rollback()
		}
		if err != nil {
			t.Fatal(err)
		}
		if _, err := s.Get(t.Context(), "b"); !errors.Is(err, want) {
			t.Errorf("commit %v: %v", commit, err)
		}
	}
}

func workflow(t *testing.T, s store.Store) {
	e := &durable.Engine{Store: s}
	w := e.Workflow("w", func(ctx context.Context, in string) (string, error) {
		if err := e.Send(ctx, "id/1", "m", "x"); err != nil {
			return "", err
		}
		m, err := durable.Receive[string](ctx, "m")
		if err != nil {
			return "", err
		}
		return durable.Step(ctx, "s", func(context.Context) (string, error) { return strings.ToUpper(in + m), nil })
	})
	if out, err := w.Run(t.Context(), "id/1", "a"); err != nil || out != "AX" {
		t.Error(out, err)
	}
	if err := e.Forget(t.Context(), "id/1"); err != nil {
		t.Error(err)
	}
	for item, err := range s.List(t.Context(), store.Query{}) {
		t.Errorf("left over: %s, %v", item.Key, err)
	}
}
