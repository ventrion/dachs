package openrouter

import (
	"cmp"
	"maps"
	"net/http"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// parsedFiles is the key in Response.Details for the text OpenRouter has
// extracted from documents. It saves parsing them again with every request.
const parsedFiles = "parsed_files"

// inspect finds what OpenRouter adds to the protocol: who served the request,
// what it cost, and the contents of documents.
func inspect(a *llm.Assembler, chunk, message map[string]any) {
	r := a.Response
	detail := func(k string, v any) {
		if r.Details == nil {
			r.Details = map[string]any{}
		}
		r.Details[k] = v
	}
	if inner, ok := chunk["provider"].(map[string]any); ok && chunk["choices"] == nil {
		maps.Copy(chunk, inner) // sometimes the whole response is in this field
	}
	if s, ok := chunk["provider"].(string); ok {
		detail("served_by", s)
	}
	if chunk["choices"] == nil && chunk["error"] == nil {
		chunk["error"] = map[string]any{"code": http.StatusBadGateway, "message": "there is no answer in the response"}
	}
	if choices, _ := chunk["choices"].([]any); len(choices) > 0 {
		choice, _ := choices[0].(map[string]any)
		if s, ok := choice["native_finish_reason"].(string); ok {
			detail("native_finish_reason", s)
		}
	}
	annotations, _ := message["annotations"].([]any)
	for _, n := range annotations {
		if n, ok := n.(map[string]any); ok && n["type"] == "file" {
			files, _ := r.Details[parsedFiles].([]any)
			detail(parsedFiles, append(files, n))
		}
	}
	if u, ok := chunk["usage"].(map[string]any); ok {
		r.Usage.Cost = cost(u)
		tools, _ := u["server_tool_use_details"].(map[string]any)
		for k, v := range tools {
			if n, ok := v.(float64); ok {
				if r.Usage.Details == nil {
					r.Usage.Details = map[string]int{}
				}
				r.Usage.Details[k] = int(n)
			}
		}
	}
}

// cost returns what a request cost. With a key of one's own for the company
// that served it, OpenRouter reports its own fee and the company's price.
func cost(usage map[string]any) float64 {
	total, _ := usage["cost"].(float64)
	if usage["is_byok"] == true {
		details, _ := usage["cost_details"].(map[string]any)
		upstream, _ := details["upstream_inference_cost"].(float64)
		total += upstream
	}
	return total
}

func replayFiles(r *llm.Response, message map[string]any) {
	if files := r.Details[parsedFiles]; files != nil && r.Provider == provider {
		message["annotations"] = files
	}
}

// classify adds the message of the company that served the request, which
// OpenRouter hides behind "Provider returned error".
func classify(e *llm.APIError) {
	type failure struct {
		Metadata struct {
			Raw     any      `json:"raw"`
			Flagged string   `json:"flagged_input"`
			Reasons []string `json:"reasons"`
		} `json:"metadata"`
	}
	var body struct {
		failure         // in a stream
		Error   failure `json:"error"`
	}
	_ = jsonx.Unmarshal(e.Body, &body)
	about := body.Metadata
	if about.Raw == nil && about.Reasons == nil && about.Flagged == "" {
		about = body.Error.Metadata
	}
	if about.Flagged != "" || len(about.Reasons) > 0 {
		e.Kind = llm.ErrContentFiltered
		if len(about.Reasons) > 0 {
			e.Message += " (" + strings.Join(about.Reasons, ", ") + ")"
		}
	}
	raw, _ := about.Raw.(string)
	if raw == "" {
		return
	}
	upstream := llm.APIError{Status: e.Status}
	httpx.Describe(&upstream, []byte(raw))
	if upstream.Message != "" {
		e.Message += ": " + upstream.Message
	}
	e.Kind = cmp.Or(upstream.Kind, e.Kind)
}
