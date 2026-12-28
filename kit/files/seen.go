package files

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/workspace"
)

// seen remembers which files the model knows. The results of the tools carry
// the same information, so that it is also known in a later run of the
// conversation, and in a workflow that is repeated without calling the tools.
type seen struct {
	mu    sync.Mutex
	calls map[string]int       // how many results of calls with an ID are known; some models repeat them
	files map[string]*seenFile // by canonical name
	clock int
}

type seenFile struct {
	hash string
	// upTo is the number of lines, from the first one, that the model has read,
	// or -1 if it knows all of the file.
	upTo int
	last int // orders files by the time of their last use
}

const (
	metaSeen = "seen_file" // the key of a result's Meta

	maxTracked   = 100
	maxCheckSize = 1 << 20 // larger files are not looked at before every request
)

func hashOf(data []byte) string {
	h := sha256.Sum256(data)
	return hex.EncodeToString(h[:])
}

// restore reads what the results of tools say. The caller holds the lock.
func (s *seen) restore(ctx context.Context) {
	run := agent.RunFrom(ctx)
	if run == nil {
		return
	}
	found := map[string]int{}
	for _, m := range run.Messages() {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range r.Parts {
			part, ok := p.(*llm.ToolResultPart)
			if !ok || part.Meta[metaSeen] == nil {
				continue
			}
			if found[part.CallID]++; found[part.CallID] <= s.calls[part.CallID] {
				continue
			}
			s.calls[part.CallID]++
			notes, _ := part.Meta[metaSeen].([]any)
			for _, n := range notes {
				note, _ := n.(map[string]any)
				name, _ := note["path"].(string)
				hash, _ := note["sha256"].(string)
				from, _ := note["from"].(float64)
				to, _ := note["to"].(float64)
				if name != "" {
					s.add(name, hash, int(from), int(to))
				}
			}
		}
	}
}

// add notes that the model knows lines from to to of a file, or all of it if to
// is negative. Without a hash the file is gone.
func (s *seen) add(name, hash string, from, to int) {
	if hash == "" {
		delete(s.files, name)
		return
	}
	old := s.files[name]
	if old == nil || old.hash != hash {
		old = &seenFile{hash: hash}
		s.files[name] = old
	}
	switch {
	case to < 0:
		old.upTo = -1
	case old.upTo >= 0 && from <= old.upTo+1:
		old.upTo = max(old.upTo, to)
	}
	s.clock++
	old.last = s.clock
}

// note is what add gets, for the Meta of a result.
func note(name, hash string, from, to int) map[string]any {
	return map[string]any{"path": name, "sha256": hash, "from": float64(from), "to": float64(to)}
}

// remember adds notes and returns the Meta for the result of the tool.
func (s *seen) remember(ctx context.Context, notes ...map[string]any) map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.restore(ctx)
	s.calls[tool.CallFrom(ctx).ID]++
	list := make([]any, len(notes))
	for i, n := range notes {
		s.add(n["path"].(string), n["sha256"].(string), int(n["from"].(float64)), int(n["to"].(float64)))
		list[i] = n
	}
	return map[string]any{metaSeen: list}
}

// moved takes over what the model knows about a file or directory that has a
// new name.
func (s *seen) moved(ctx context.Context, from, to string) map[string]any {
	s.mu.Lock()
	s.restore(ctx)
	var notes []map[string]any
	for name, f := range s.files {
		if below, ok := strings.CutPrefix(name, from); ok && (below == "" || below[0] == '/') {
			notes = append(notes, note(name, "", 0, 0), note(to+below, f.hash, 1, f.upTo))
		}
	}
	s.mu.Unlock()
	return s.remember(ctx, notes...)
}

// knows says what the model knows about a file with the given contents.
func (s *seen) knows(ctx context.Context, name string, data []byte) (known, current, complete bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.restore(ctx)
	f := s.files[name]
	if f == nil {
		return false, false, false
	}
	lines, _ := splitLines(data)
	return true, f.hash == hashOf(data), f.upTo < 0 || f.upTo >= len(lines)
}

// changedByOthers is a state for the model: files it knows that are different
// now. It is empty again when the model has read them.
func (f *files) changedByOthers(ctx context.Context) (string, error) {
	s := &f.seen
	s.mu.Lock()
	s.restore(ctx)
	names := slices.SortedFunc(maps.Keys(s.files), func(a, b string) int { return cmp.Compare(s.files[b].last, s.files[a].last) })
	names = names[:min(len(names), maxTracked)]
	hashes := map[string]string{}
	for _, name := range names {
		hashes[name] = s.files[name].hash
	}
	s.mu.Unlock()
	if len(names) == 0 {
		return "", nil
	}
	slices.Sort(names)

	var changed []string
	for c, err := range workspace.ReadFiles(ctx, f.ws, names, maxCheckSize) {
		switch {
		case err != nil:
			return "", err
		case errors.Is(c.Err, fs.ErrNotExist):
			changed = append(changed, "- "+show(c.Name)+" (deleted)")
		case c.Err == nil && !c.TooLarge && hashOf(c.Data) != hashes[c.Name]:
			changed = append(changed, "- "+show(c.Name))
		}
	}
	if len(changed) == 0 {
		return "", nil
	}
	const most = 20
	if len(changed) > most {
		changed = append(changed[:most], fmt.Sprintf("- and %d more", len(changed)-most))
	}
	return "These files have changed since you read or wrote them, by a command or by somebody else. Read them again before you rely on what you know about them:\n" + strings.Join(changed, "\n"), nil
}
