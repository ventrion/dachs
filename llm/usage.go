package llm

import (
	"fmt"
	"maps"
	"reflect"
	"strings"
)

// Usage counts what one or more requests consumed. Cached and audio tokens are
// included in InputTokens and OutputTokens; the detail fields say how many of
// those were special.
type Usage struct {
	Requests  int `json:"requests,omitzero"`
	ToolCalls int `json:"tool_calls,omitzero"`

	InputTokens      int `json:"input_tokens,omitzero"`
	CacheReadTokens  int `json:"cache_read_tokens,omitzero"`
	CacheWriteTokens int `json:"cache_write_tokens,omitzero"`
	InputAudioTokens int `json:"input_audio_tokens,omitzero"`

	OutputTokens      int `json:"output_tokens,omitzero"`
	ThinkingTokens    int `json:"thinking_tokens,omitzero"`
	OutputAudioTokens int `json:"output_audio_tokens,omitzero"`

	// Cost is in US dollars. It is zero unless prices are known.
	Cost float64 `json:"cost,omitzero"`

	// Details holds further counters reported by a provider.
	Details map[string]int `json:"details,omitempty"`
}

// TotalTokens returns input plus output tokens.
func (u Usage) TotalTokens() int { return u.InputTokens + u.OutputTokens }

// IsZero reports whether nothing was counted.
func (u Usage) IsZero() bool { return reflect.ValueOf(u).IsZero() }

// Add returns the sum of u and v.
func (u Usage) Add(v Usage) Usage {
	u.Requests += v.Requests
	u.ToolCalls += v.ToolCalls
	u.InputTokens += v.InputTokens
	u.CacheReadTokens += v.CacheReadTokens
	u.CacheWriteTokens += v.CacheWriteTokens
	u.InputAudioTokens += v.InputAudioTokens
	u.OutputTokens += v.OutputTokens
	u.ThinkingTokens += v.ThinkingTokens
	u.OutputAudioTokens += v.OutputAudioTokens
	u.Cost += v.Cost
	if len(v.Details) > 0 {
		d := maps.Clone(u.Details)
		if d == nil {
			d = make(map[string]int, len(v.Details))
		}
		for k, n := range v.Details {
			d[k] += n
		}
		u.Details = d
	}
	return u
}

// String formats the usage for people.
func (u Usage) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%d input", u.InputTokens)
	if u.CacheReadTokens > 0 {
		fmt.Fprintf(&b, " (%d cached)", u.CacheReadTokens)
	}
	fmt.Fprintf(&b, ", %d output tokens", u.OutputTokens)
	if u.Requests > 0 {
		fmt.Fprintf(&b, ", %d requests", u.Requests)
	}
	if u.Cost > 0 {
		fmt.Fprintf(&b, ", $%.4f", u.Cost)
	}
	return b.String()
}
