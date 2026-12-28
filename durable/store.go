package durable

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"time"
	"uuid"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/store"
)

// Status is the state of a workflow.
type Status string

const (
	Running   Status = "running" // or interrupted, or not started yet
	Done      Status = "done"
	Failed    Status = "failed"
	Cancelled Status = "cancelled"
)

// Record describes a workflow.
type Record struct {
	ID       string `json:"id"`
	Workflow string `json:"workflow"`
	Status   Status `json:"status"`
	// Instance tells the workflow from one that had the same ID before and was
	// forgotten.
	Instance string         `json:"instance"`
	Input    jsontext.Value `json:"input,omitzero"`
	Output   jsontext.Value `json:"output,omitzero"`
	Error    string         `json:"error,omitzero"`
	Created  time.Time      `json:"created,omitzero"`
	// Owner is the process that works on it, until the time in Until.
	Owner string    `json:"owner,omitzero"`
	Until time.Time `json:"until,omitzero"`
}

// entry is the stored result of a step: its value or its error.
type entry struct {
	Value jsontext.Value `json:"value,omitzero"`
	Error jsontext.Value `json:"error,omitzero"` // see [EncodeError]
}

// journal arranges workflows in a store:
//
//	workflow/<id>                             the Record
//	open/<id>                                 exists while the workflow is running
//	step/<instance>/<key>                     the entry of a step
//	message/<instance>/<name>/<sortable id>   a message
type journal struct{ store.Store }

// errOver means that a workflow has ended in the meantime.
var errOver = errors.New("durable: the workflow has ended")

// open marks a workflow as one that is not finished. Each marker is different,
// so that only the one that was seen is deleted.
func (j journal) open(ctx context.Context, id string) error {
	_, err := j.Put(ctx, store.Key("open", id), jsonx.MustMarshal(uuid.NewV7().String()), store.Any)
	return err
}

func (j journal) close(ctx context.Context, id, revision string) error {
	if err := j.Delete(ctx, store.Key("open", id), revision); err != nil && !errors.Is(err, store.ErrConflict) && !errors.Is(err, store.ErrNotFound) {
		return err
	}
	return nil
}

func (j journal) get(ctx context.Context, id string) (Record, error) {
	r, _, err := store.Load[Record](ctx, j.Store, store.Key("workflow", id))
	if errors.Is(err, store.ErrNotFound) {
		err = ErrNotFound
	}
	return r, err
}

// create stores a workflow unless the ID is taken, and returns what is stored.
func (j journal) create(ctx context.Context, r Record) (Record, error) {
	if old, err := j.get(ctx, r.ID); !errors.Is(err, ErrNotFound) {
		return old, err
	}
	// First the marker: one without a workflow does no harm.
	if err := j.open(ctx, r.ID); err != nil {
		return r, err
	}
	_, err := store.Save(ctx, j.Store, store.Key("workflow", r.ID), r, store.New)
	if errors.Is(err, store.ErrConflict) {
		return j.get(ctx, r.ID)
	}
	return r, err
}

func (j journal) change(ctx context.Context, id string, change func(r *Record) error) error {
	_, err := store.Update(ctx, j.Store, store.Key("workflow", id), func(r *Record, exists bool) error {
		if !exists {
			return ErrNotFound
		}
		return change(r)
	})
	return err
}

// reserve makes owner the only one to work on a workflow until the given time.
// The zero time ends that.
func (j journal) reserve(ctx context.Context, id, instance, owner string, until time.Time) error {
	return j.change(ctx, id, func(r *Record) error {
		switch {
		case r.Instance != instance:
			return ErrNotFound
		case r.Status == Cancelled:
			return ErrCancelled
		case r.Status != Running:
			return errOver
		case r.Owner != owner && r.Until.After(time.Now()):
			return ErrBusy
		}
		r.Owner, r.Until = owner, until
		return nil
	})
}

func (j journal) finish(ctx context.Context, id, instance, owner string, s Status, output jsontext.Value, message string) error {
	marker, err := j.Get(ctx, store.Key("open", id))
	if err != nil && !errors.Is(err, store.ErrNotFound) {
		return err
	}
	restarted := false
	err = j.change(ctx, id, func(r *Record) error {
		if r.Instance != instance {
			return ErrNotFound
		}
		if r.Owner != owner {
			return ErrBusy
		}
		s, output, message := s, output, message
		if r.Status == Cancelled && s != Done {
			s, output, message = Cancelled, nil, ""
		}
		restarted = r.Status == Running && s == Cancelled
		if restarted { // before the cancelled one has ended
			s = Running
		}
		r.Status, r.Output, r.Error, r.Owner, r.Until = s, output, message, "", time.Time{}
		return nil
	})
	if err != nil || restarted || marker.Revision == "" {
		return err
	}
	return j.close(ctx, id, marker.Revision)
}

func (j journal) setStatus(ctx context.Context, id string, s Status) error {
	if s == Running {
		if err := j.open(ctx, id); err != nil {
			return err
		}
	}
	err := j.change(ctx, id, func(r *Record) error {
		if r.Status != Done {
			r.Status, r.Error = s, ""
		}
		return nil
	})
	if s == Running && err == nil {
		// Somebody may have found the marker while the status was the old one.
		return j.open(ctx, id)
	}
	return err
}

// unfinished calls fn with the workflows that nobody works on.
func (j journal) unfinished(ctx context.Context, fn func(Record)) error {
	for item, err := range j.List(ctx, store.Query{Prefix: "open/", KeysOnly: true}) {
		if err != nil {
			return err
		}
		id := store.Names(item.Key)[1]
		r, err := j.get(ctx, id)
		switch {
		case errors.Is(err, ErrNotFound): // about to be created
		case err != nil:
			return err
		case r.Status == Running && !r.Until.After(time.Now()):
			fn(r)
		case r.Status != Running:
			// Somebody stopped before deleting the marker, or is just about to
			// restart the workflow, and then sets it again.
			if err := j.close(ctx, id, item.Revision); err != nil {
				return err
			}
		}
	}
	return nil
}

func (j journal) entries(ctx context.Context, instance string) (map[string]entry, error) {
	all := map[string]entry{}
	for item, err := range j.List(ctx, store.Query{Prefix: store.Key("step", instance, "")}) {
		if err != nil {
			return nil, err
		}
		var en entry
		if err := jsonx.Unmarshal(item.Value, &en); err != nil {
			return nil, err
		}
		all[store.Names(item.Key)[2]] = en
	}
	return all, nil
}

// append stores the result of a step. If somebody else has done so, the
// workflow is being run twice, and this one has to stop.
func (j journal) append(ctx context.Context, instance, key string, en entry) error {
	_, err := store.Save(ctx, j.Store, store.Key("step", instance, key), en, store.New)
	if errors.Is(err, store.ErrConflict) {
		return ErrBusy
	}
	return err
}

func (j journal) remove(ctx context.Context, instance, key string) error {
	return j.Delete(ctx, store.Key("step", instance, key), store.Any)
}

func (j journal) send(ctx context.Context, id, name string, message jsontext.Value) error {
	r, err := j.get(ctx, id)
	if err != nil {
		return err
	}
	_, err = j.Put(ctx, store.Key("message", r.Instance, name, uuid.NewV7().String()), message, store.New)
	return err
}

// erase deletes a workflow and everything about it.
func (j journal) erase(ctx context.Context, id string) error {
	r, err := j.get(ctx, id)
	if err != nil {
		return err
	}
	if err := j.clear(ctx, r.Instance); err != nil {
		return err
	}
	return errors.Join(j.Delete(ctx, store.Key("open", id), store.Any), j.Delete(ctx, store.Key("workflow", id), store.Any))
}

// clear deletes the steps and messages of a workflow.
func (j journal) clear(ctx context.Context, instance string) error {
	for _, prefix := range []string{store.Key("step", instance, ""), store.Key("message", instance, "")} {
		for item, err := range j.List(ctx, store.Query{Prefix: prefix, KeysOnly: true}) {
			if err != nil {
				return err
			}
			if err := j.Delete(ctx, item.Key, store.Any); err != nil {
				return err
			}
		}
	}
	return nil
}
