package google

import (
	"cmp"
	"encoding/json/jsontext"
	"fmt"
	"strings"
	"uuid"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// generation is a response, or a chunk of one.
type generation struct {
	Candidates     []candidate `json:"candidates"`
	PromptFeedback struct {
		BlockReason        string `json:"blockReason"`
		BlockReasonMessage string `json:"blockReasonMessage"`
		SafetyRatings      []any  `json:"safetyRatings"`
	} `json:"promptFeedback"`
	Usage jsontext.Value `json:"usageMetadata"`
	Model string         `json:"modelVersion"`
	ID    string         `json:"responseId"`
	Error jsontext.Value `json:"error"`
}

type candidate struct {
	Content struct {
		Parts []responsePart `json:"parts"`
	} `json:"content"`
	FinishReason     string         `json:"finishReason"`
	FinishMessage    string         `json:"finishMessage"`
	SafetyRatings    []any          `json:"safetyRatings"`
	CitationMetadata any            `json:"citationMetadata"`
	Logprobs         any            `json:"logprobsResult"`
	Grounding        jsontext.Value `json:"groundingMetadata"`
	URLContext       struct {
		Pages []struct {
			URL    string `json:"retrievedUrl"`
			Status string `json:"urlRetrievalStatus"`
		} `json:"urlMetadata"`
	} `json:"urlContextMetadata"`
}

type responsePart struct {
	Text       *string `json:"text"`
	Thought    bool    `json:"thought"`
	Signature  string  `json:"thoughtSignature"`
	InlineData *struct {
		MediaType string `json:"mimeType"`
		Data      []byte `json:"data"`
	} `json:"inlineData"`
	FileData *struct {
		MediaType string `json:"mimeType"`
		URI       string `json:"fileUri"`
	} `json:"fileData"`
	FunctionCall *struct {
		ID   string         `json:"id"`
		Name string         `json:"name"`
		Args jsontext.Value `json:"args"`
	} `json:"functionCall"`

	// Calls of native tools and their results.
	ExecutableCode *struct {
		ID       string `json:"id"`
		Language string `json:"language"`
		Code     string `json:"code"`
	} `json:"executableCode"`
	CodeResult *struct {
		ID      string `json:"id"`
		Outcome string `json:"outcome"`
		Output  string `json:"output"`
	} `json:"codeExecutionResult"`
	ToolCall *struct {
		ID   string         `json:"id"`
		Type string         `json:"toolType"`
		Args jsontext.Value `json:"args"`
	} `json:"toolCall"`
	ToolResponse *struct {
		ID       string `json:"id"`
		Type     string `json:"toolType"`
		Response any    `json:"response"`
	} `json:"toolResponse"`
}

// usage is Gemini's account of the tokens. Later chunks of a stream leave out
// some of the fields, so all chunks are read into the same value.
type usage struct {
	Prompt     int `json:"promptTokenCount"`
	Candidates int `json:"candidatesTokenCount"`
	Cached     int `json:"cachedContentTokenCount"`
	Thoughts   int `json:"thoughtsTokenCount"`
	ToolUse    int `json:"toolUsePromptTokenCount"`

	PromptDetails     []modality `json:"promptTokensDetails"`
	CandidatesDetails []modality `json:"candidatesTokensDetails"`
	ToolUseDetails    []modality `json:"toolUsePromptTokensDetails"`

	ServiceTier string `json:"serviceTier"`
	TrafficType string `json:"trafficType"`
}

type modality struct {
	Name   string `json:"modality"`
	Tokens int    `json:"tokenCount"`
}

func (u *usage) convert() llm.Usage {
	out := llm.Usage{
		Requests: 1, InputTokens: u.Prompt + u.ToolUse, OutputTokens: u.Candidates + u.Thoughts,
		CacheReadTokens: u.Cached, ThinkingTokens: u.Thoughts,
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
	detail("tool_use_prompt_tokens", u.ToolUse)
	count := func(direction string, list []modality, audio *int) {
		for _, m := range list {
			switch m.Name {
			case "TEXT":
			case "AUDIO":
				*audio += m.Tokens
			default: // such as input_image_tokens
				detail(direction+"_"+strings.ToLower(m.Name)+"_tokens", m.Tokens)
			}
		}
	}
	count("input", u.PromptDetails, &out.InputAudioTokens)
	count("input", u.ToolUseDetails, &out.InputAudioTokens)
	count("output", u.CandidatesDetails, &out.OutputAudioTokens)
	return out
}

var finishReasons = map[string]llm.FinishReason{
	"STOP":       llm.FinishStop,
	"MAX_TOKENS": llm.FinishLength, "CONTINUATION": llm.FinishLength,

	"SAFETY": llm.FinishContentFilter, "RECITATION": llm.FinishContentFilter, "BLOCKLIST": llm.FinishContentFilter,
	"PROHIBITED_CONTENT": llm.FinishContentFilter, "SPII": llm.FinishContentFilter, "MODEL_ARMOR": llm.FinishContentFilter,
	"IMAGE_SAFETY": llm.FinishContentFilter, "IMAGE_PROHIBITED_CONTENT": llm.FinishContentFilter, "IMAGE_RECITATION": llm.FinishContentFilter,
	"ESCALATION": llm.FinishContentFilter, "PUP_LIMITED_DISABLED": llm.FinishContentFilter,

	"LANGUAGE": llm.FinishError, "NO_IMAGE": llm.FinishError, "MALFORMED_RESPONSE": llm.FinishError,
	"MALFORMED_FUNCTION_CALL": llm.FinishError, "UNEXPECTED_TOOL_CALL": llm.FinishError, "TOO_MANY_TOOL_CALLS": llm.FinishError,
	"MISSING_THOUGHT_SIGNATURE": llm.FinishError,
}

// nativeKinds translates Gemini's names of native tools.
var nativeKinds = map[string]string{
	"GOOGLE_SEARCH_WEB": native.KindWebSearch, "GOOGLE_SEARCH_IMAGE": native.KindWebSearch,
	"URL_CONTEXT": native.KindWebFetch, "FILE_SEARCH": native.KindFileSearch,
}

// reader turns chunks into a response.
type reader struct {
	model *model
	a     *llm.Assembler
	usage usage
	count int // of parts, to give each a key

	// text is the key of the text or thinking that is being written, if any.
	text    string
	thought bool

	// code is the ID of the last call that came as code, and codeTool its tool.
	code, codeTool string
	grounding      jsontext.Value
	// explicit is set if the response has parts for native tools. Otherwise
	// their use only shows in the metadata.
	explicit bool
	fetched  bool // pages fetched have been reported
	// Searches of files whose results are still missing: a call that came as
	// code, and empty results.
	search   string
	searches []*llm.NativeResultPart
}

func (r *reader) add(g *generation) {
	a, resp := r.a, r.a.Response
	if len(g.Error) > 0 && string(g.Error) != "null" {
		var status struct {
			Code int `json:"code"`
		}
		_ = jsonx.Unmarshal(g.Error, &status) // without a code, the text has to do
		a.Fail(r.model.lateError(status.Code, jsonx.MustMarshal(map[string]any{"error": g.Error})))
		return
	}
	resp.Provider = r.model.service.Provider
	resp.ID = cmp.Or(resp.ID, g.ID)
	resp.Model = cmp.Or(g.Model, resp.Model, r.model.name)
	if len(g.Usage) > 0 {
		if err := jsonx.Unmarshal(g.Usage, &r.usage); err != nil {
			a.Fail(r.model.badResponse(err.Error(), g.Usage))
			return
		}
	}
	if f := g.PromptFeedback; f.BlockReason != "" && len(g.Candidates) == 0 {
		resp.FinishReason = llm.FinishContentFilter
		r.detail("block_reason", f.BlockReason, true)
		r.detail("block_reason_message", f.BlockReasonMessage, f.BlockReasonMessage != "")
		r.detail("safety_ratings", f.SafetyRatings, len(f.SafetyRatings) > 0)
	}
	if len(g.Candidates) == 0 {
		return
	}

	c := &g.Candidates[0]
	for _, p := range c.Content.Parts {
		if p.ToolCall != nil && p.ToolCall.Type != "" || p.ToolResponse != nil && p.ToolResponse.Type != "" {
			r.explicit = true
		}
	}
	if len(c.URLContext.Pages) > 0 && !r.explicit && !r.fetched { // it comes before the text based on it
		r.fetched = true
		var urls, pages []any
		for _, p := range c.URLContext.Pages {
			urls = append(urls, p.URL)
			pages = append(pages, map[string]any{"url": p.URL, "status": p.Status})
		}
		r.rebuilt(native.KindWebFetch, map[string]any{"urls": urls}, pages)
	}
	for _, p := range c.Content.Parts {
		r.part(&p)
	}
	if len(c.Grounding) > len("{}") {
		r.grounding = c.Grounding
	}
	if c.FinishReason != "" {
		resp.FinishReason = finishReasons[c.FinishReason]
		r.detail("finish_reason", c.FinishReason, true)
		r.detail("finish_message", c.FinishMessage, c.FinishMessage != "")
		r.detail("safety_ratings", c.SafetyRatings, len(c.SafetyRatings) > 0)
	}
	r.detail("citation_metadata", c.CitationMetadata, c.CitationMetadata != nil)
	r.detail("logprobs", c.Logprobs, c.Logprobs != nil)
}

func (r *reader) detail(k string, v any, set bool) {
	if !set {
		return
	}
	if r.a.Response.Details == nil {
		r.a.Response.Details = map[string]any{}
	}
	r.a.Response.Details[k] = v
}

func (r *reader) origin(id, signature string) llm.Origin {
	o := llm.Origin{ID: id, Provider: r.model.service.Provider}
	if signature != "" {
		o.Details = map[string]any{signatureKey: signature}
	}
	return o
}

func (r *reader) key() string {
	r.count++
	return fmt.Sprint(r.count)
}

func newCallID() string { return "call_" + uuid.NewV7().String() }

// part adds a part of a response. Text arrives in pieces; everything else is complete.
func (r *reader) part(p *responsePart) {
	if p.Text != nil {
		r.addText(*p.Text, p.Thought, p.Signature)
		return
	}
	a := r.a
	switch {
	case p.FunctionCall != nil:
		c := p.FunctionCall
		key, args := r.key(), string(c.Args)
		if args == "" || args == "null" {
			args = "{}"
		}
		a.ToolCall(key, c.Name, cmp.Or(c.ID, newCallID()), args)
		a.Update(key, nil, func(part llm.ResponsePart) { part.(*llm.ToolCallPart).Origin = r.origin(c.ID, p.Signature) })
		a.End(key)
	case p.InlineData != nil && !p.Thought: // images in thoughts are drafts
		f := &llm.File{MediaType: p.InlineData.MediaType, Data: p.InlineData.Data}
		a.Part(r.key(), &llm.FilePart{File: f, Origin: r.origin("", p.Signature)})
	case p.FileData != nil && !p.Thought:
		f := &llm.File{MediaType: p.FileData.MediaType, URL: p.FileData.URI}
		a.Part(r.key(), &llm.FilePart{File: f, Origin: r.origin("", p.Signature)})
	case p.ExecutableCode != nil:
		c := p.ExecutableCode
		r.code = cmp.Or(c.ID, newCallID())
		r.codeTool = native.KindCodeExecution
		if strings.Contains(c.Code, "file_search.query(") { // how older models search files
			r.codeTool, r.search = native.KindFileSearch, r.code
		}
		args := jsonx.MustMarshal(map[string]any{"language": c.Language, "code": c.Code})
		a.Part(r.key(), &llm.NativeCallPart{Tool: r.codeTool, CallID: r.code, Args: string(args), Origin: r.origin(c.ID, p.Signature)})
	case p.CodeResult != nil:
		c := p.CodeResult
		result := &llm.NativeResultPart{Tool: cmp.Or(r.codeTool, native.KindCodeExecution), CallID: cmp.Or(c.ID, r.code), Origin: r.origin(c.ID, p.Signature)}
		result.Result = map[string]any{"outcome": c.Outcome, "output": c.Output}
		if c.Outcome != "OUTCOME_OK" {
			result.Outcome = llm.Failed
		}
		if result.CallID == r.search {
			r.search = ""
		}
		a.Part(r.key(), result)
	case p.ToolCall != nil && p.ToolCall.Type != "": // without a type, it is a step of watching a video
		c := p.ToolCall
		o := r.origin(c.ID, p.Signature)
		o.Details = with(o.Details, toolTypeKey, c.Type)
		a.Part(r.key(), &llm.NativeCallPart{Tool: nativeKind(c.Type), CallID: c.ID, Args: cmp.Or(string(c.Args), "{}"), Origin: o})
	case p.ToolResponse != nil && p.ToolResponse.Type != "":
		c := p.ToolResponse
		o := r.origin(c.ID, p.Signature)
		o.Details = with(o.Details, toolTypeKey, c.Type)
		result := &llm.NativeResultPart{Tool: nativeKind(c.Type), CallID: c.ID, Result: c.Response, Origin: o}
		key := r.key()
		a.Update(key, func() llm.ResponsePart { return result }, func(llm.ResponsePart) {})
		if result.Tool == native.KindFileSearch && c.Response == nil { // the results follow in the metadata
			r.searches = append(r.searches, result)
		} else {
			a.End(key)
		}
	default:
		return
	}
	r.text = ""
}

func with(m map[string]any, k string, v any) map[string]any {
	if m == nil {
		m = map[string]any{}
	}
	m[k] = v
	return m
}

func nativeKind(toolType string) string {
	return cmp.Or(nativeKinds[toolType], strings.ToLower(toolType))
}

// addText adds to the current text or thinking, or begins a new one. A
// signature belongs to all that has been written since the last one; Gemini
// wants text with a signature kept apart from the text that follows.
func (r *reader) addText(text string, thought bool, signature string) {
	open := r.text != "" && r.thought == thought
	switch {
	case text == "" && signature == "":
		return
	case text == "" && !open: // there is nothing the signature could be attached to
		r.a.Part(r.key(), &llm.ThinkingPart{Signature: signature, Origin: r.origin("", "")})
		r.text = ""
		return
	case !open:
		r.text, r.thought = r.key(), thought
	}
	if thought {
		r.a.Update(r.text, func() llm.ResponsePart { return &llm.ThinkingPart{Origin: r.origin("", "")} }, func(llm.ResponsePart) {})
		r.a.Thinking(r.text, text)
	} else {
		r.a.Text(r.text, text)
	}
	if signature == "" {
		return
	}
	r.a.Update(r.text, nil, func(p llm.ResponsePart) {
		switch p := p.(type) {
		case *llm.TextPart:
			p.Origin = r.origin("", signature)
		case *llm.ThinkingPart:
			p.Signature = signature
		}
	})
	r.text = ""
}

// rebuilt adds the call of a native tool that shows only in the metadata of
// the response. Such parts are not sent back to Gemini.
func (r *reader) rebuilt(tool string, args, result any) {
	id, origin := newCallID(), r.origin("", "")
	r.a.Part(r.key(), &llm.NativeCallPart{Tool: tool, CallID: id, Args: string(jsonx.MustMarshal(args)), Origin: origin})
	r.a.Part(r.key(), &llm.NativeResultPart{Tool: tool, CallID: id, Result: result, Origin: origin})
}

func (r *reader) finish() {
	a, resp := r.a, r.a.Response
	if a.Stopped() {
		return
	}
	if resp.FinishReason == "" && resp.Details["finish_reason"] == nil {
		a.Fail(r.model.badResponse("the response ended without a finish reason", nil))
		return
	}
	resp.Usage = r.usage.convert()
	// Batches spell the tier in another way.
	tier := strings.ToLower(strings.TrimPrefix(r.usage.ServiceTier, "SERVICE_TIER_"))
	r.detail("service_tier", tier, tier != "")
	r.detail("traffic_type", r.usage.TrafficType, r.usage.TrafficType != "")
	if err := r.ground(); err != nil {
		a.Fail(r.model.badResponse(err.Error(), r.grounding))
		return
	}
	if len(resp.ToolCalls()) > 0 && (resp.FinishReason == llm.FinishStop || resp.FinishReason == "") {
		resp.FinishReason = llm.FinishToolCalls
	}
	a.Finish()
}
