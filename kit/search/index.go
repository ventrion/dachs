package search

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"slices"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

const (
	batch      = 128    // passages that are sent and stored together
	maxNew     = 4000   // passages that one search adds to the index
	maxIndexed = 20_000 // passages in memory
	maxNear    = 100
	indexKey   = "files"
)

// index keeps the vectors of passages, by file.
type index struct {
	model embedding.Model
	store store.Store // can be nil
	// busy has room for the one search that uses the index. Others wait for it,
	// and find done what they would have done as well.
	busy  chan struct{}
	files map[string]indexed // by name; nil until the store was read
}

// indexed has the vectors of a file by the digests of its passages, so it does
// not matter whether the file has changed since.
type indexed struct {
	Name    string            `json:"name"`
	Vectors map[string]vector `json:"vectors"`
}

// vector has two bytes for each dimension. Only its direction matters.
type vector []byte

func pack(values []float32) vector {
	var largest float32
	for _, v := range values {
		largest = max(largest, v, -v)
	}
	packed := make(vector, 0, 2*len(values))
	for _, v := range values {
		if largest > 0 {
			v = v / largest * math.MaxInt16
		}
		packed = binary.LittleEndian.AppendUint16(packed, uint16(int16(v)))
	}
	return packed
}

// unpack writes the values to a slice of the right length.
func (v vector) unpack(to []float32) {
	for i := range to {
		to[i] = float32(int16(binary.LittleEndian.Uint16(v[2*i:])))
	}
}

func newIndex(m embedding.Model, s store.Store) *index {
	return &index{model: m, store: s, busy: make(chan struct{}, 1)}
}

func keyOf(name string) string {
	sum := sha256.Sum256([]byte(name)) // names can be longer than keys
	return store.Key(indexKey, hex.EncodeToString(sum[:16]))
}

// nearest returns the passages that are closest to a query in their meaning,
// best first. It brings the index up to date before, beginning with the passages
// that come first in order. The note says what is missing.
func (x *index) nearest(ctx context.Context, c *corpus, order []int, query string) (near []int, note string, err error) {
	select {
	case x.busy <- struct{}{}:
		defer func() { <-x.busy }()
	case <-ctx.Done():
		return nil, "", context.Cause(ctx)
	}
	if err := x.load(ctx, c); err != nil {
		return nil, "", err
	}
	q, err := x.embed(ctx, embedding.ForQuery, query)
	if err != nil {
		return nil, "", err
	}
	digests := make([]string, len(c.passages))
	info := x.model.Info()
	for i, p := range c.passages {
		sum := sha256.Sum256([]byte(info.Provider + "\x00" + info.Name + "\x00" + c.names[p.file] + "\x00" + p.text))
		digests[i] = hex.EncodeToString(sum[:16])
	}
	missing, err := x.update(ctx, c, digests, order, 2*len(q[0]))
	if missing > 0 {
		note = fmt.Sprintf("The meaning of %d of %d passages was not compared, as the index is not complete yet.", missing, len(c.passages))
		if len(c.passages) > maxIndexed {
			note = fmt.Sprintf("The meaning of %d of %d passages was not compared, as there are too many: choose a directory.", missing, len(c.passages))
		}
	}
	if err != nil {
		return nil, "", err
	}
	type hit struct {
		index int
		score float64
	}
	var hits []hit
	values := make([]float32, len(q[0]))
	for i, p := range c.passages {
		if v := x.files[c.names[p.file]].Vectors[digests[i]]; len(v) == 2*len(values) {
			v.unpack(values)
			hits = append(hits, hit{i, embedding.Cosine(q[0], values)})
		}
	}
	slices.SortStableFunc(hits, func(a, b hit) int { return cmp.Compare(b.score, a.score) })
	for _, h := range hits[:min(len(hits), maxNear)] {
		near = append(near, h.index)
	}
	return near, note, nil
}

// load reads the index from the store once. It removes files that are gone, and
// forgets others if there are too many.
func (x *index) load(ctx context.Context, c *corpus) error {
	if x.files == nil {
		files := map[string]indexed{}
		if x.store != nil {
			n := 0
			for item, err := range x.store.List(ctx, store.Query{Prefix: store.Key(indexKey, "")}) {
				if err != nil {
					return fmt.Errorf("reading the index: %w", err)
				}
				var f indexed
				// What cannot be read is made again.
				if jsonx.Unmarshal(item.Value, &f) == nil && n+len(f.Vectors) <= 2*maxIndexed {
					files[f.Name] = f
					n += len(f.Vectors)
				}
			}
		}
		x.files = files
	}
	total := 0
	for _, f := range x.files {
		total += len(f.Vectors)
	}
	if !c.whole && total <= 2*maxIndexed {
		return nil
	}
	have := make(map[string]bool, len(c.names))
	for _, name := range c.names {
		have[name] = true
	}
	for name := range x.files {
		if have[name] {
			continue
		}
		if x.store != nil && c.whole {
			if err := x.store.Delete(ctx, keyOf(name), store.Any); err != nil {
				return fmt.Errorf("cleaning up the index: %w", err)
			}
		}
		delete(x.files, name)
	}
	return nil
}

// update embeds the passages that the index does not have, file by file, and
// returns how many are still missing. size is the length of the vectors.
func (x *index) update(ctx context.Context, c *corpus, digests []string, order []int, size int) (missing int, err error) {
	byFile := make([][]int, len(c.names))
	for i, p := range c.passages {
		byFile[p.file] = append(byFile[p.file], i)
	}
	// The files with the best passages first.
	var files []int
	seen := make([]bool, len(c.names))
	for _, i := range order {
		if f := c.passages[i].file; !seen[f] {
			seen[f] = true
			files = append(files, f)
		}
	}
	for f := range c.names {
		if !seen[f] {
			files = append(files, f)
		}
	}

	var texts []string
	var added []string // digests of texts
	pending := map[string]indexed{}
	flush := func() error {
		vectors, err := x.embed(ctx, embedding.ForDocument, texts...)
		if err != nil {
			return err
		}
		packed := make(map[string]vector, len(vectors))
		for i, v := range vectors {
			packed[added[i]] = pack(v)
		}
		for name, f := range pending {
			for digest, v := range f.Vectors {
				if v == nil {
					f.Vectors[digest] = packed[digest]
				}
			}
			x.files[name] = f
			if x.store != nil {
				if _, err := store.Save(ctx, x.store, keyOf(name), f, store.Any); err != nil {
					return fmt.Errorf("writing the index: %w", err)
				}
			}
		}
		texts, added = nil, nil
		clear(pending)
		return nil
	}
	fresh, total := 0, 0
	for _, f := range files {
		name := c.names[f]
		old := x.files[name].Vectors
		now := indexed{Name: name, Vectors: make(map[string]vector, len(byFile[f]))}
		var needed []int
		for _, i := range byFile[f] {
			v, known := old[digests[i]]
			if known = known && len(v) == size; !known {
				if _, twice := now.Vectors[digests[i]]; !twice {
					needed = append(needed, i)
				}
				v = nil
			}
			now.Vectors[digests[i]] = v
		}
		if len(needed) == 0 && len(old) == len(now.Vectors) {
			total += len(old)
			continue
		}
		if fresh+len(needed) > maxNew || total+len(now.Vectors) > maxIndexed {
			missing += len(needed)
			continue
		}
		fresh += len(needed)
		total += len(now.Vectors)
		pending[name] = now
		for _, i := range needed {
			texts = append(texts, name+"\n"+c.passages[i].text)
			added = append(added, digests[i])
		}
		if len(texts) >= batch {
			if err := flush(); err != nil {
				return missing, err
			}
		}
	}
	if len(pending) > 0 {
		return missing, flush()
	}
	return missing, nil
}

func (x *index) embed(ctx context.Context, purpose embedding.Purpose, texts ...string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	r, err := embedding.Embed(ctx, x.model, &embedding.Request{Texts: texts, Purpose: purpose, Truncate: true})
	if err != nil {
		return nil, err
	}
	if len(r.Vectors) != len(texts) {
		return nil, fmt.Errorf("the model for embeddings returned %d vectors for %d texts", len(r.Vectors), len(texts))
	}
	// Limits of requests are for those to models that answer.
	used := r.Usage
	used.Requests = 0
	return r.Vectors, spend(ctx, used)
}

func spend(ctx context.Context, u llm.Usage) error {
	if run := agent.RunFrom(ctx); run != nil {
		return run.Spend(u)
	}
	return nil
}
