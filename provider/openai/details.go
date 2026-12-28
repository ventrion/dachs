package openai

import (
	"crypto/sha256"
	"encoding/base32"
	"fmt"
	"maps"
	"strings"

	"github.com/ventrion/dachs/llm"
)

// detailKey is the key in Origin.Details of a thinking part under which the
// rest of an entry of reasoning_details is kept.
const detailKey = "reasoning_detail"

// details turns a list of reasoning_details into thinking parts. In a stream,
// fragments of an entry have its type and index in common.
func (r *reader) details(list []map[string]any) {
	for i, d := range list {
		var index any = i
		if n, ok := d["index"]; ok && n != nil {
			index = n
		}
		text, _ := d["text"].(string)
		if s, ok := d["summary"].(string); ok {
			text = s
		}
		key := fmt.Sprint("detail ", d["type"], " ", index)
		r.a.Update(key, func() llm.ResponsePart {
			return &llm.ThinkingPart{Origin: llm.Origin{Provider: r.model.client.Provider, Details: map[string]any{detailKey: map[string]any{}}}}
		}, func(p llm.ResponsePart) {
			t := p.(*llm.ThinkingPart)
			if s, ok := d["signature"].(string); ok && s != "" {
				t.Signature = s
			}
			if s, ok := d["id"].(string); ok && s != "" {
				t.Origin.ID = s
			}
			rest := t.Origin.Details[detailKey].(map[string]any)
			for k, v := range d {
				switch k {
				case "text", "summary", "signature", "id":
				default:
					if v != nil {
						rest[k] = v
					}
				}
			}
		})
		r.a.Thinking(key, text)
	}
}

// detail returns the entry of reasoning_details a thinking part was made from,
// or nil.
func detail(p *llm.ThinkingPart) map[string]any {
	rest, _ := p.Origin.Details[detailKey].(map[string]any)
	if rest == nil {
		return nil
	}
	d := maps.Clone(rest)
	switch d["type"] {
	case "reasoning.summary":
		d["summary"] = p.Text
	case "reasoning.text":
		d["text"] = p.Text
	}
	if p.Signature != "" {
		d["signature"] = p.Signature
	}
	if p.Origin.ID != "" {
		d["id"] = p.Origin.ID
	}
	return d
}

// callID returns the ID to send for a tool call and its result.
func (m *chat) callID(id string) string {
	n := m.quirks.CallIDLength
	if n == 0 || len(id) == n && strings.IndexFunc(id, func(r rune) bool {
		return !('0' <= r && r <= '9' || 'a' <= r && r <= 'z' || 'A' <= r && r <= 'Z')
	}) < 0 {
		return id
	}
	sum := sha256.Sum256([]byte(id))
	return base32.StdEncoding.EncodeToString(sum[:])[:n]
}
