package bedrock

import (
	"encoding/base64"
	"encoding/json/jsontext"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// redacted marks thinking that is encrypted. The signature holds all of it.
const redacted = "redacted_content"

// chunk is a response, or an event of a streamed one.
type chunk struct {
	// Output is set in a whole response only.
	Output *struct {
		Message struct {
			Content []fragment `json:"content"`
		} `json:"message"`
	} `json:"output"`

	Index int       `json:"contentBlockIndex"`
	Start *fragment `json:"start"`
	Delta *fragment `json:"delta"`
	stop  bool      // the block is complete

	StopReason     string `json:"stopReason"`
	Usage          *usage `json:"usage"`
	Trace          any    `json:"trace"`
	ResponseFields any    `json:"additionalModelResponseFields"`
	ServiceTier    struct {
		Type string `json:"type"`
	} `json:"serviceTier"`
	Performance struct {
		Latency string `json:"latency"`
	} `json:"performanceConfig"`
}

// fragment is a content block, or its beginning, or a piece of it.
type fragment struct {
	Text      string `json:"text"`
	Reasoning *struct {
		reasoning           // in a piece
		Whole     reasoning `json:"reasoningText"`
		Redacted  []byte    `json:"redactedContent"`
	} `json:"reasoningContent"`
	ToolUse *struct {
		ID    string         `json:"toolUseId"`
		Name  string         `json:"name"`
		Type  string         `json:"type"`
		Input jsontext.Value `json:"input"` // a string in a piece, otherwise the object
	} `json:"toolUse"`
	// ToolResult is of a tool that Amazon ran: an object, or in a piece the list
	// that is its content.
	ToolResult jsontext.Value `json:"toolResult"`
	Citation   *citation      `json:"citation"` // in a piece
	Cited      *struct {
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
		Citations []citation `json:"citations"`
	} `json:"citationsContent"`
	Image *struct {
		Format string `json:"format"`
		Source struct {
			Bytes []byte `json:"bytes"`
		} `json:"source"`
	} `json:"image"`
}

type reasoning struct {
	Text      string `json:"text"`
	Signature string `json:"signature"`
}

type toolResult struct {
	ID      string          `json:"toolUseId"`
	Type    string          `json:"type"`
	Status  string          `json:"status"`
	Content []resultContent `json:"content"`
}

type resultContent struct {
	JSON any `json:"json"`
}

type citation struct {
	Title  string `json:"title"`
	Quotes []struct {
		Text string `json:"text"`
	} `json:"sourceContent"`
	Location struct {
		Web struct {
			URL string `json:"url"`
		} `json:"web"`
	} `json:"location"`
}

type usage struct {
	Input      int `json:"inputTokens"` // without what the cache took part in
	Output     int `json:"outputTokens"`
	CacheRead  int `json:"cacheReadInputTokens"`
	CacheWrite int `json:"cacheWriteInputTokens"`

	CacheDetails []struct {
		Tokens int    `json:"inputTokens"`
		TTL    string `json:"ttl"`
	} `json:"cacheDetails"`
	ServerTools map[string]int `json:"serverToolUsage"`
}

func (u *usage) convert() llm.Usage {
	out := llm.Usage{
		Requests: 1, InputTokens: u.Input + u.CacheRead + u.CacheWrite, OutputTokens: u.Output,
		CacheReadTokens: u.CacheRead, CacheWriteTokens: u.CacheWrite,
	}
	detail := func(k string, n int) {
		if n == 0 {
			return
		}
		if out.Details == nil {
			out.Details = map[string]int{}
		}
		out.Details[k] += n
	}
	for _, d := range u.CacheDetails {
		detail("cache_write_"+d.TTL+"_tokens", d.Tokens) // they differ in price
	}
	for k, n := range u.ServerTools {
		detail(k, n)
	}
	return out
}

// reader turns chunks into a response.
type reader struct {
	a         *llm.Assembler
	documents []string          // labels of the documents in the request
	blocks    map[int]*state    // of blocks that are not complete
	kinds     map[string]string // of native tools by the ID of a call
}

// state is what has to be known about a block until it is complete.
type state struct {
	native    bool   // a call of a native tool
	redacted  []byte // encrypted thinking so far
	citations []citation
	result    *toolResult
}

func (m *model) reader(yield func(llm.StreamEvent, error) bool, documents []string) *reader {
	a := llm.NewAssembler(yield)
	a.Tags = m.profile.ThinkingTags
	a.Response.Provider, a.Response.Model = provider, m.name
	a.Response.Usage.Requests = 1
	return &reader{a: a, documents: documents, blocks: map[int]*state{}, kinds: map[string]string{}}
}

func (r *reader) read(c *chunk) {
	resp := r.a.Response
	if c.Output != nil {
		for i, f := range c.Output.Message.Content {
			r.fragment(i, &f)
			r.end(i)
		}
	}
	for _, f := range []*fragment{c.Start, c.Delta} {
		if f != nil {
			r.fragment(c.Index, f)
		}
	}
	if c.stop {
		r.end(c.Index)
	}
	if c.StopReason != "" {
		resp.FinishReason = finishReason(c.StopReason)
		r.detail("finish_reason", c.StopReason)
	}
	if c.Usage != nil {
		resp.Usage = c.Usage.convert()
	}
	if c.Trace != nil {
		r.detail("trace", c.Trace)
	}
	if c.ResponseFields != nil {
		r.detail("additional_model_response_fields", c.ResponseFields)
	}
	if c.ServiceTier.Type != "" {
		r.detail("service_tier", c.ServiceTier.Type)
	}
	if c.Performance.Latency != "" {
		r.detail("latency", c.Performance.Latency)
	}
}

func (r *reader) detail(k string, v any) {
	if r.a.Response.Details == nil {
		r.a.Response.Details = map[string]any{}
	}
	r.a.Response.Details[k] = v
}

func finishReason(s string) llm.FinishReason {
	switch s {
	case "end_turn", "stop_sequence":
		return llm.FinishStop
	case "max_tokens", "model_context_window_exceeded":
		return llm.FinishLength
	case "tool_use":
		return llm.FinishToolCalls
	case "guardrail_intervened", "content_filtered":
		return llm.FinishContentFilter
	case "malformed_model_output", "malformed_tool_use", "service_unavailable", "invalid_query", "max_tool_invocations":
		return llm.FinishError
	}
	return llm.FinishReason(s)
}

func (r *reader) fragment(i int, f *fragment) {
	a, key := r.a, fmt.Sprint(i)
	s := r.blocks[i]
	if s == nil {
		s = &state{}
		r.blocks[i] = s
	}
	a.Text(key, f.Text)
	if c := f.Cited; c != nil {
		for _, text := range c.Content {
			a.Text(key, text.Text)
		}
		s.citations = append(s.citations, c.Citations...)
	}
	if f.Citation != nil {
		s.citations = append(s.citations, *f.Citation)
	}
	if t := f.Reasoning; t != nil {
		origin := llm.Origin{Provider: provider}
		if s.redacted = append(s.redacted, t.Redacted...); s.redacted != nil {
			origin.ID = redacted
		}
		a.Update(key, func() llm.ResponsePart { return &llm.ThinkingPart{Origin: origin} }, func(p llm.ResponsePart) {
			p.(*llm.ThinkingPart).Signature += t.Signature + t.Whole.Signature
			if s.redacted != nil {
				p.(*llm.ThinkingPart).Signature = base64.StdEncoding.EncodeToString(s.redacted)
			}
		})
		a.Thinking(key, t.Text+t.Whole.Text)
	}
	if c := f.ToolUse; c != nil {
		args := string(c.Input)
		if strings.HasPrefix(args, `"`) {
			_ = jsonx.Unmarshal(c.Input, &args)
		}
		s.native = s.native || c.Type == serverTool
		if !s.native {
			a.ToolCall(key, c.Name, c.ID, args)
		} else {
			if c.ID != "" {
				r.kinds[c.ID] = kindOf(c.Name)
			}
			a.NativeCall(key, kindOf(c.Name), c.ID, args)
			a.Update(key, nil, func(p llm.ResponsePart) { p.(*llm.NativeCallPart).Origin.Provider = provider })
		}
	}
	if len(f.ToolResult) > 0 {
		if s.result == nil {
			s.result = &toolResult{}
		}
		if f.ToolResult[0] == '[' {
			var more []resultContent
			_ = jsonx.Unmarshal(f.ToolResult, &more)
			s.result.Content = append(s.result.Content, more...)
		} else {
			_ = jsonx.Unmarshal(f.ToolResult, s.result)
		}
	}
	if f.Image != nil && len(f.Image.Source.Bytes) > 0 {
		a.Part(key, &llm.FilePart{File: llm.Data(f.Image.Source.Bytes, "image/"+f.Image.Format), Origin: llm.Origin{Provider: provider}})
	}
}

// kindOf returns the kind of a native tool by Amazon's name for it.
func kindOf(name string) string {
	switch name {
	case codeInterpreter:
		return native.KindCodeExecution
	case grounding:
		return native.KindWebSearch
	}
	return name
}

// end completes a block.
func (r *reader) end(i int) {
	key, s := fmt.Sprint(i), r.blocks[i]
	if s == nil {
		return
	}
	delete(r.blocks, i)
	if len(s.citations) > 0 {
		r.a.Update(key, nil, func(p llm.ResponsePart) {
			t, ok := p.(*llm.TextPart)
			if !ok {
				return
			}
			for _, c := range s.citations { // they are for all of the text
				t.Citations = append(t.Citations, r.citation(c, len(t.Text)))
			}
		})
	}
	if t := s.result; t != nil {
		result := &llm.NativeResultPart{Tool: r.kinds[t.ID], CallID: t.ID, Origin: llm.Origin{Provider: provider}}
		if result.Tool == "" {
			result.Tool = kindOf(strings.TrimSuffix(t.Type, resultSuffix))
		}
		if t.Status == "error" {
			result.Outcome = llm.Failed
		}
		for _, c := range t.Content { // text is what leaks out of a sandbox that failed
			if c.JSON != nil {
				result.Result = c.JSON
			}
		}
		r.a.Part(key, result)
	}
	r.a.End(key)
}

func (r *reader) citation(c citation, length int) llm.Citation {
	out := llm.Citation{End: length, URL: c.Location.Web.URL, Title: c.Title}
	if out.URL == "" {
		out.Document = c.Title
		for i, label := range r.documents {
			if c.Title == documentName(i+1) {
				out.Document, out.Title = label, ""
			}
		}
	}
	var quotes []string
	for _, q := range c.Quotes {
		quotes = append(quotes, q.Text)
	}
	out.Quote = strings.Join(quotes, "\n")
	return out
}

func (r *reader) finish() {
	for _, i := range slices.Sorted(maps.Keys(r.blocks)) {
		r.end(i)
	}
	resp := r.a.Response
	if len(resp.ToolCalls()) > 0 && resp.FinishReason == llm.FinishStop {
		resp.FinishReason = llm.FinishToolCalls
	}
	r.a.Finish()
}
