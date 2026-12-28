package agui

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/ui"
)

// State is what a front end shares with the tools of a run. It can be used by
// several tools at the same time.
type State[T any] struct {
	mu   sync.Mutex
	json jsontext.Value // as the client has it
}

// NewState decodes the state of a request. It is the zero value of T if the front
// end has sent none.
//
// T should describe the whole state. What it has no field for is removed from
// the state of the front end by the first update; keep it with a field like
//
//	Rest map[string]jsontext.Value `json:",embed"`
func NewState[T any](in *Input) (*State[T], error) {
	if err := jsonx.Unmarshal(nonNull(in.State), new(T)); err != nil {
		return nil, ui.Refuse(http.StatusBadRequest, "The state is malformed: %v", err)
	}
	return &State[T]{json: in.State}, nil
}

func nonNull(v jsontext.Value) jsontext.Value {
	if len(v) == 0 {
		return jsontext.Value("null")
	}
	return v
}

// Load returns a copy of the state.
func (s *State[T]) Load() T {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.load()
}

func (s *State[T]) load() T {
	var v T
	jsonx.Unmarshal(nonNull(s.json), &v) // has worked before
	return v
}

// Update changes the state and sends the change to the front end. Nothing is
// changed if change returns an error, which Update returns. The context has to be
// that of the run; without one, the front end is not told.
func (s *State[T]) Update(ctx context.Context, change func(v *T) error) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	v := s.load()
	if err := change(&v); err != nil {
		return err
	}
	data, err := jsonx.Marshal(v)
	if err != nil {
		return err
	}
	if err := jsonx.Unmarshal(data, new(T)); err != nil {
		return err
	}
	var ev agent.Event = Event{"type": "STATE_SNAPSHOT", "snapshot": jsontext.Value(data)}
	if old := s.json; old.Kind() == jsontext.Value(data).Kind() && old.Kind() == '{' {
		ops := diff(nil, "", old, data)
		if len(ops) == 0 {
			return nil
		}
		ev = Event{"type": "STATE_DELTA", "delta": ops}
	}
	s.json = data
	if run := agent.RunFrom(ctx); run != nil {
		run.Emit(ev)
	}
	return nil
}

// Op is an operation of a JSON Patch (RFC 6902).
type Op struct {
	Op    string         `json:"op"` // add, remove, replace, ...
	Path  string         `json:"path"`
	From  string         `json:"from,omitzero"`
	Value jsontext.Value `json:"value,omitzero"`
}

var escapePath = strings.NewReplacer("~", "~0", "/", "~1")

// diff appends the operations that turn a into b.
func diff(ops []Op, path string, a, b jsontext.Value) []Op {
	a, b = canonical(a), canonical(b)
	if bytes.Equal(a, b) {
		return ops
	}
	switch {
	case a.Kind() == '{' && b.Kind() == '{':
		var x, y map[string]jsontext.Value
		if jsonx.Unmarshal(a, &x) != nil || jsonx.Unmarshal(b, &y) != nil {
			break
		}
		for _, k := range slices.Sorted(maps.Keys(x)) {
			if _, ok := y[k]; !ok {
				ops = append(ops, Op{Op: "remove", Path: path + "/" + escapePath.Replace(k)})
			}
		}
		for _, k := range slices.Sorted(maps.Keys(y)) {
			p := path + "/" + escapePath.Replace(k)
			if old, ok := x[k]; ok {
				ops = diff(ops, p, old, y[k])
			} else {
				ops = append(ops, Op{Op: "add", Path: p, Value: y[k]})
			}
		}
		return ops
	case a.Kind() == '[' && b.Kind() == '[':
		var x, y []jsontext.Value
		if jsonx.Unmarshal(a, &x) != nil || jsonx.Unmarshal(b, &y) != nil {
			break
		}
		// Usually something is inserted, removed or changed at one place.
		start := 0
		for start < min(len(x), len(y)) && bytes.Equal(x[start], y[start]) {
			start++
		}
		for len(x) > start && len(y) > start && bytes.Equal(x[len(x)-1], y[len(y)-1]) {
			x, y = x[:len(x)-1], y[:len(y)-1]
		}
		common := min(len(x), len(y))
		for i := start; i < common; i++ {
			ops = diff(ops, path+"/"+strconv.Itoa(i), x[i], y[i])
		}
		for i := len(x) - 1; i >= common; i-- {
			ops = append(ops, Op{Op: "remove", Path: path + "/" + strconv.Itoa(i)})
		}
		for i := common; i < len(y); i++ {
			ops = append(ops, Op{Op: "add", Path: path + "/" + strconv.Itoa(i), Value: y[i]})
		}
		return ops
	}
	return append(ops, Op{Op: "replace", Path: path, Value: b})
}

// canonical returns v in a form that is equal for equal values.
func canonical(v jsontext.Value) jsontext.Value {
	c := slices.Clone(v)
	if c.Format(jsontext.CanonicalizeRawInts(false), jsontext.CanonicalizeRawFloats(false), jsontext.ReorderRawObjects(true)) != nil {
		return v
	}
	return c
}
