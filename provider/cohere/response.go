package cohere

import (
	"fmt"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

type response struct {
	ID      string `json:"id"`
	Message struct {
		Plan      string     `json:"tool_plan"`
		Content   []content  `json:"content"`
		ToolCalls []toolCall `json:"tool_calls"`
		Citations []citation `json:"citations"`
	} `json:"message"`
	ending
}

// event is a part of a response in a stream.
type event struct {
	Type  string `json:"type"`
	Index int    `json:"index"`
	Delta struct {
		Message struct {
			Plan     string   `json:"tool_plan"`
			Content  content  `json:"content"`
			ToolCall toolCall `json:"tool_calls"`
			Citation citation `json:"citations"`
		} `json:"message"`
		ending
	} `json:"delta"`
}

type ending struct {
	FinishReason string `json:"finish_reason"`
	Error        string `json:"error"`
	Usage        struct {
		// These numbers are written as floats, though they are whole.
		Billed map[string]float64 `json:"billed_units"`
		Tokens struct {
			Input     float64 `json:"input_tokens"`
			Output    float64 `json:"output_tokens"`
			Reasoning float64 `json:"reasoning_tokens"`
		} `json:"tokens"`
		Cached float64 `json:"cached_tokens"`
	} `json:"usage"`
}

type content struct {
	Type     string `json:"type"`
	Text     string `json:"text"`
	Thinking string `json:"thinking"`
}

type toolCall struct {
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type citation struct {
	Start   int    `json:"start"` // in characters
	End     int    `json:"end"`
	Type    string `json:"type"` // "TEXT_CONTENT", or a place in what the model thought
	Content *int   `json:"content_index"`
	Sources []struct {
		ID       string         `json:"id"`
		Document map[string]any `json:"document"`
	} `json:"sources"`
}

type reader struct {
	model     *chat
	a         *llm.Assembler
	text      int        // index of the text
	citations []citation // until the text is complete
}

func (m *chat) reader(yield func(llm.StreamEvent, error) bool) *reader {
	a := llm.NewAssembler(yield)
	a.Response.Provider, a.Response.Model = provider, m.name
	return &reader{model: m, a: a}
}

// whole evaluates a response that came at once.
func (r *reader) whole(out *response) {
	r.a.Response.ID = out.ID
	r.plan(out.Message.Plan)
	for i, c := range out.Message.Content {
		r.content(i, c)
	}
	for i, c := range out.Message.ToolCalls {
		r.toolCall(i, c)
	}
	r.citations = out.Message.Citations
	r.end(&out.ending)
}

func (r *reader) event(data []byte) error {
	var ev event
	// The first event has empty lists where the others have an element.
	var start struct {
		Type string `json:"type"`
		ID   string `json:"id"`
	}
	if jsonx.Unmarshal(data, &start) == nil && start.Type == "message-start" {
		r.a.Response.ID = start.ID
		return nil
	}
	if err := jsonx.Unmarshal(data, &ev); err != nil {
		return r.model.malformed(err.Error(), data)
	}
	message := &ev.Delta.Message
	switch ev.Type {
	case "tool-plan-delta":
		r.plan(message.Plan)
	case "content-start", "content-delta":
		r.content(ev.Index, message.Content)
	case "tool-call-start", "tool-call-delta":
		r.toolCall(ev.Index, message.ToolCall)
	case "tool-call-end":
		r.a.End(callKey(ev.Index))
	case "citation-start":
		r.citations = append(r.citations, message.Citation)
	case "message-end":
		r.end(&ev.Delta.ending)
	}
	return nil
}

func contentKey(i int) string { return fmt.Sprint("content ", i) }
func callKey(i int) string    { return fmt.Sprint("call ", i) }

func (r *reader) plan(text string) {
	if text == "" {
		return
	}
	r.a.Update("plan", func() llm.ResponsePart {
		return &llm.ThinkingPart{Origin: llm.Origin{Provider: provider, Details: map[string]any{planKey: true}}}
	}, func(llm.ResponsePart) {})
	r.a.Thinking("plan", text)
}

func (r *reader) content(i int, c content) {
	if c.Thinking != "" {
		r.a.Thinking(contentKey(i), c.Thinking)
	}
	if c.Text != "" {
		r.a.Text(contentKey(i), c.Text)
		r.text = i
	}
}

func (r *reader) toolCall(i int, c toolCall) {
	r.a.ToolCall(callKey(i), c.Function.Name, c.ID, c.Function.Arguments)
}

func (r *reader) end(e *ending) {
	resp := r.a.Response
	r.cite()
	resp.Details = map[string]any{"finish_reason": e.FinishReason}
	if e.Error != "" {
		resp.Details["error"] = e.Error
	}
	switch e.FinishReason {
	case "COMPLETE", "STOP_SEQUENCE":
		resp.FinishReason = llm.FinishStop
	case "MAX_TOKENS":
		resp.FinishReason = llm.FinishLength
	case "TOOL_CALL":
		resp.FinishReason = llm.FinishToolCalls
	case "ERROR", "TIMEOUT":
		resp.FinishReason = llm.FinishError
	default:
		resp.FinishReason = llm.FinishReason(e.FinishReason)
	}
	u := e.Usage
	resp.Usage = llm.Usage{
		Requests: 1, InputTokens: int(u.Tokens.Input), OutputTokens: int(u.Tokens.Output),
		CacheReadTokens: int(u.Cached), ThinkingTokens: int(u.Tokens.Reasoning),
	}
	for k, v := range u.Billed { // fewer, without what Cohere adds to a prompt
		if v != 0 {
			if resp.Usage.Details == nil {
				resp.Usage.Details = map[string]int{}
			}
			resp.Usage.Details["billed_"+k] = int(v)
		}
	}
}

// cite adds the citations to the text, which has to be complete to convert
// their positions.
func (r *reader) cite() {
	for _, c := range r.citations {
		if c.Type != "" && c.Type != "TEXT_CONTENT" {
			continue
		}
		i := r.text
		if c.Content != nil {
			i = *c.Content
		}
		r.a.Update(contentKey(i), nil, func(p llm.ResponsePart) {
			t, ok := p.(*llm.TextPart)
			if !ok {
				return
			}
			start, end := byteOffset(t.Text, c.Start), byteOffset(t.Text, c.End)
			for _, s := range c.Sources {
				title, _ := s.Document["title"].(string)
				url, _ := s.Document["url"].(string)
				t.Citations = append(t.Citations, llm.Citation{Start: start, End: end, Document: s.ID, Title: title, URL: url})
			}
		})
	}
}

// byteOffset converts an offset in characters.
func byteOffset(s string, n int) int {
	for i := range s {
		if n == 0 {
			return i
		}
		n--
	}
	return len(s)
}
