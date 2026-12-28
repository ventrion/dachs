// Package textsearch ranks short documents by the words they share with a query.
package textsearch

import (
	"cmp"
	"math"
	"slices"
	"strings"
	"unicode"
)

// Doc is something to be found.
type Doc struct {
	Name string // its words count more
	Text string
}

// Hit is a document that shares at least one word with a query.
type Hit struct {
	Index int
	Score float64
}

// Rank returns the documents that match, best first. Rare words count more
// than common ones (BM25), and a query that is the name of a document finds it
// before all others.
func Rank(docs []Doc, queries ...string) []Hit {
	type counted struct {
		name  map[string]bool
		words map[string]int
		n     int
	}
	wanted := map[string]bool{}
	for _, q := range queries {
		for _, w := range Words(q) {
			wanted[w] = true
		}
	}
	all := make([]counted, len(docs))
	seenIn := map[string]int{}
	total := 0
	for i, d := range docs {
		c := counted{name: map[string]bool{}, words: map[string]int{}}
		for _, w := range Words(d.Name) {
			if c.n++; wanted[w] {
				c.name[w] = true
				c.words[w]++
			}
		}
		for _, w := range Words(d.Text) {
			if c.n++; wanted[w] {
				c.words[w]++
			}
		}
		for w := range c.words {
			seenIn[w]++
		}
		total += c.n
		all[i] = c
	}
	average := float64(max(total, 1)) / float64(max(len(docs), 1))
	var hits []Hit
	for i, c := range all {
		var score float64
		for _, q := range queries {
			if docs[i].Name != "" && strings.EqualFold(strings.TrimSpace(q), docs[i].Name) {
				score += 1000
			}
			for _, w := range Words(q) {
				tf := float64(c.words[w])
				if tf == 0 {
					continue
				}
				if c.name[w] {
					tf += 2
				}
				idf := math.Log(1 + (float64(len(docs))-float64(seenIn[w])+0.5)/(float64(seenIn[w])+0.5))
				score += idf * tf * 2.2 / (tf + 1.2*(0.25+0.75*float64(c.n)/average))
			}
		}
		if score > 0 {
			hits = append(hits, Hit{i, score})
		}
	}
	slices.SortStableFunc(hits, func(a, b Hit) int { return cmp.Compare(b.Score, a.Score) })
	return hits
}

var fillers = map[string]bool{"a": true, "an": true, "and": true, "the": true, "to": true, "of": true, "for": true, "in": true, "on": true, "or": true, "with": true, "by": true, "is": true, "it": true, "from": true}

// Words splits text into lower-case words, also at case changes, and removes
// plural endings.
func Words(s string) []string {
	var out []string
	var cur []rune
	end := func() {
		if len(cur) > 0 {
			w := strings.ToLower(string(cur))
			if len(w) > 3 && strings.HasSuffix(w, "s") && !strings.HasSuffix(w, "ss") {
				w = w[:len(w)-1]
			}
			if !fillers[w] {
				out = append(out, w)
			}
			cur = cur[:0]
		}
	}
	for _, r := range s {
		switch {
		case !unicode.IsLetter(r) && !unicode.IsDigit(r):
			end()
			continue
		case unicode.IsUpper(r) && len(cur) > 0 && unicode.IsLower(cur[len(cur)-1]):
			end()
		}
		cur = append(cur, r)
	}
	end()
	return out
}
