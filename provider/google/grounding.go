package google

import (
	"cmp"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// grounding says what a response is based on. It comes once, at the end.
type grounding struct {
	Queries  []string `json:"webSearchQueries"`
	Chunks   []source `json:"groundingChunks"`
	Supports []struct {
		Segment segment `json:"segment"`
		Chunks  []int   `json:"groundingChunkIndices"`
	} `json:"groundingSupports"`
}

// source is something a response is based on. One of its fields is set.
type source struct {
	Web   *page `json:"web"`
	Maps  *page `json:"maps"`
	Image *struct {
		URI   string `json:"sourceUri"`
		Title string `json:"title"`
	} `json:"image"`
	Retrieved map[string]any `json:"retrievedContext"` // from a file search
}

type page struct {
	URI   string `json:"uri"`
	Title string `json:"title"`
	Text  string `json:"text,omitzero"`
}

// segment is a range of the response, in bytes.
type segment struct {
	Start int    `json:"startIndex"`
	End   int    `json:"endIndex"`
	Text  string `json:"text"`
}

// ground adds to the finished text where its statements come from, and to the
// response the use of tools that shows in no other way.
func (r *reader) ground() error {
	if len(r.grounding) == 0 {
		return nil
	}
	var g grounding
	var raw any
	if err := cmp.Or(jsonx.Unmarshal(r.grounding, &g), jsonx.Unmarshal(r.grounding, &raw)); err != nil {
		return err
	}
	r.detail("grounding_metadata", raw, true)

	var texts []*llm.TextPart
	for _, p := range r.a.Response.Parts {
		if t, ok := p.(*llm.TextPart); ok {
			texts = append(texts, t)
		}
	}
	for _, s := range g.Supports {
		t, start, end := locate(texts, s.Segment)
		if t == nil {
			continue
		}
		for _, i := range s.Chunks {
			if i < 0 || i >= len(g.Chunks) {
				continue
			}
			if c, ok := g.Chunks[i].citation(); ok {
				c.Start, c.End = start, end
				t.Citations = append(t.Citations, c)
			}
		}
	}

	var pages, documents []any
	for _, c := range g.Chunks {
		if c.Web != nil {
			pages = append(pages, map[string]any{"url": c.Web.URI, "title": c.Web.Title})
		}
		if c.Retrieved != nil {
			documents = append(documents, c.Retrieved)
		}
	}
	found := map[string]any{"result": documents}
	switch {
	case documents == nil:
	case r.searches != nil: // it does not say which of them found what
		for _, p := range r.searches {
			p.Result = found
		}
	case r.search != "":
		r.a.Part(r.key(), &llm.NativeResultPart{Tool: native.KindFileSearch, CallID: r.search, Result: found, Origin: r.origin("", "")})
	case !r.explicit:
		r.rebuilt(native.KindFileSearch, map[string]any{}, found)
	}
	if len(g.Queries) > 0 && !r.explicit {
		r.rebuilt(native.KindWebSearch, map[string]any{"queries": g.Queries}, map[string]any{"sources": pages})
	}
	return nil
}

func (s source) citation() (llm.Citation, bool) {
	switch {
	case s.Web != nil:
		return llm.Citation{URL: s.Web.URI, Title: s.Web.Title}, s.Web.URI != ""
	case s.Maps != nil:
		return llm.Citation{URL: s.Maps.URI, Title: s.Maps.Title, Quote: s.Maps.Text}, s.Maps.URI != ""
	case s.Image != nil:
		return llm.Citation{URL: s.Image.URI, Title: s.Image.Title}, s.Image.URI != ""
	}
	var c llm.Citation
	c.Document, _ = s.Retrieved["documentName"].(string)
	c.Title, _ = s.Retrieved["title"].(string)
	c.Quote, _ = s.Retrieved["text"].(string)
	if c.Quote == "" {
		chunk, _ := s.Retrieved["ragChunk"].(map[string]any)
		c.Quote, _ = chunk["text"].(string)
	}
	return c, c != llm.Citation{}
}

// locate finds the text a segment is part of, and its range there. The range
// is empty if the segment is in the text but it is not clear where. Offsets
// count from the start of a part or of all the text, depending on the model,
// and are sometimes off, so they are only trusted if they lead to the text of
// the segment.
func locate(texts []*llm.TextPart, s segment) (t *llm.TextPart, start, end int) {
	if s.Text == "" {
		return nil, 0, 0
	}
	before := 0
	for _, t := range texts {
		for _, base := range []int{0, before} {
			start, end := s.Start-base, s.End-base
			if start >= 0 && start <= end && end <= len(t.Text) && t.Text[start:end] == s.Text {
				return t, start, end
			}
		}
		before += len(t.Text)
	}
	for _, candidate := range texts {
		n := strings.Count(candidate.Text, s.Text)
		if n == 0 {
			continue
		}
		if t != nil {
			return nil, 0, 0
		}
		t = candidate
		if n == 1 {
			start = strings.Index(t.Text, s.Text)
			end = start + len(s.Text)
		}
	}
	if t == nil && len(texts) == 1 {
		return texts[0], 0, 0
	}
	return t, start, end
}
