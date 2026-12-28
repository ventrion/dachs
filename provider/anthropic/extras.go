package anthropic

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"io"
	"iter"
	"maps"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// countable are the fields a request to count tokens can have.
var countable = []string{"model", "tool_choice", "cache_control", "thinking", "context_management", "speed"}

// CountTokens implements llm.TokenCounter. The API does not count prompts with
// native tools that Anthropic runs, or with files it would have to load.
func (m *model) CountTokens(ctx context.Context, p *llm.Prompt) (int, error) {
	d, err := m.draft(ctx, p)
	if err != nil {
		return 0, err
	}
	other := func(field string, _ any) bool { return !slices.Contains(countable, field) }
	maps.DeleteFunc(d.body, other)
	q := *p
	q.Settings.Body = maps.Clone(p.Settings.Body)
	maps.DeleteFunc(q.Settings.Body, other)
	d.p = &q

	var out struct {
		InputTokens int `json:"input_tokens"`
	}
	err = m.send(ctx, countEndpoint, d, &out)
	return out.InputTokens, err
}

// Compact implements llm.Compactor.
func (m *model) Compact(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	if !m.family.traits.has(compacts) {
		return nil, llm.Unsupportedf("compaction with %s", m.Info().ID())
	}
	q := *p
	q.Messages = p.Messages.Repair(true)
	q.Output, q.NeedsTool, q.Settings.Stop = nil, false, nil // only the summary is wanted
	if q.ToolChoice.Mode == llm.ChooseRequired {
		q.ToolChoice.Mode = llm.ChooseAuto
	}
	d, err := m.draft(ctx, &q)
	if err != nil {
		return nil, err
	}
	// Automatic compaction cannot be on at the same time, and without it the
	// API does not take the summary of an earlier one for what it is.
	delete(d.body, "context_management")
	if first := &d.messages[0]; isAutomaticSummary(first.Content[0]) {
		summary, _ := first.Content[0]["content"].(string)
		first.Content = first.Content[1:]
		d.messages = slices.DeleteFunc(d.messages, func(m message) bool { return len(m.Content) == 0 })
		d.messages = slices.Insert(d.messages, 0, message{user, []block{summaryBlock(summary)}})
	}
	compaction := map[string]any{"type": "summarize"}
	if s := d.options.CompactInstructions; s != "" {
		compaction["instructions"] = s
	}
	d.body["compaction"] = compaction
	d.need(betaCompactNow)

	resp, err := m.generate(ctx, d)
	if err != nil {
		return nil, err
	}
	if !slices.ContainsFunc(resp.Parts, func(p llm.ResponsePart) bool { _, ok := p.(*llm.CompactionPart); return ok }) {
		return nil, &llm.APIError{Provider: m.client.Provider, Model: m.name, Message: "the model wrote no summary; it finished with the reason " + strconv.Quote(string(resp.FinishReason))}
	}
	return resp, nil
}

// isAutomaticSummary reports whether a block is the summary of a compaction
// that the API started itself. The others are signed.
func isAutomaticSummary(b block) bool { return b["type"] == "compaction" && b["signature"] == nil }

// batcher adds the Message Batches API, which only Anthropic itself has.
type batcher struct{ *model }

const batchesEndpoint = "/v1/messages/batches"

type batch struct {
	ID      string         `json:"id"`
	Status  string         `json:"processing_status"`
	Created time.Time      `json:"created_at"`
	Expires string         `json:"expires_at"`
	Counts  map[string]int `json:"request_counts"`
}

var batchStates = map[string]llm.BatchState{"in_progress": llm.BatchRunning, "canceling": llm.BatchCanceling, "ended": llm.BatchDone}

func (m *batcher) describe(b *batch) (*llm.Batch, error) {
	state, ok := batchStates[b.Status]
	if !ok {
		return nil, m.malformed("unknown state of a batch: "+strconv.Quote(b.Status), nil)
	}
	out := &llm.Batch{ID: b.ID, Provider: m.client.Provider, Model: m.name, State: state, Created: b.Created, Details: map[string]any{"expires_at": b.Expires}}
	for k, n := range b.Counts {
		out.Requests += n
		out.Details[k] = n
	}
	return out, nil
}

// SubmitBatch implements llm.Batcher. Fast mode, fallbacks and timeouts do not
// apply to batches. Headers are those of the first prompt.
func (m *batcher) SubmitBatch(ctx context.Context, prompts []*llm.Prompt) (*llm.Batch, error) {
	if len(prompts) == 0 {
		return nil, errors.New("a batch needs at least one prompt")
	}
	var requests []any
	all := &draft{}
	for i, p := range prompts {
		d, err := m.draft(ctx, p)
		if err != nil {
			return nil, err
		}
		params := d.parameters()
		maps.Copy(params, p.Settings.Body)
		for _, k := range []string{"speed", "fallbacks", "stream"} {
			delete(params, k)
		}
		all.need(d.betas...)
		requests = append(requests, map[string]any{"custom_id": strconv.Itoa(i), "params": params})
	}
	req := httpx.Request{Path: batchesEndpoint, Body: map[string]any{"requests": requests}, Model: m.name}
	req.Settings.Headers = prompts[0].Settings.Headers.Clone()
	req.Settings.Headers.Del(betaHeader)
	if len(all.betas) > 0 {
		req.Header = http.Header{betaHeader: {all.betaList()}}
	}
	var out batch
	if _, err := m.client.JSON(ctx, req, &out); err != nil {
		return nil, err
	}
	return m.describe(&out)
}

// Batch implements llm.Batcher.
func (m *batcher) Batch(ctx context.Context, id string) (*llm.Batch, error) {
	var out batch
	req := httpx.Request{Method: http.MethodGet, Path: batchesEndpoint + "/" + url.PathEscape(id), Model: m.name}
	if _, err := m.client.JSON(ctx, req, &out); err != nil {
		return nil, err
	}
	return m.describe(&out)
}

// CancelBatch implements llm.Batcher.
func (m *batcher) CancelBatch(ctx context.Context, id string) error {
	_, err := m.client.JSON(ctx, httpx.Request{Path: batchesEndpoint + "/" + url.PathEscape(id) + "/cancel", Model: m.name}, nil)
	return err
}

// BatchResults implements llm.Batcher.
func (m *batcher) BatchResults(ctx context.Context, b *llm.Batch) iter.Seq2[llm.BatchResult, error] {
	return func(yield func(llm.BatchResult, error) bool) {
		req := httpx.Request{Method: http.MethodGet, Path: batchesEndpoint + "/" + url.PathEscape(b.ID) + "/results", Model: m.name}
		resp, err := m.client.Do(ctx, req)
		if err != nil {
			yield(llm.BatchResult{}, err)
			return
		}
		defer resp.Body.Close()
		for lines := jsontext.NewDecoder(resp.Body); ; {
			line, err := lines.ReadValue()
			if errors.Is(err, io.EOF) {
				return
			}
			if err != nil {
				yield(llm.BatchResult{}, err)
				return
			}
			if r, err := m.batchResult(line); !yield(r, err) || err != nil {
				return
			}
		}
	}
}

func (m *batcher) batchResult(line []byte) (llm.BatchResult, error) {
	var in struct {
		CustomID string `json:"custom_id"`
		Result   struct {
			Type    string         `json:"type"`
			Message reply          `json:"message"`
			Error   jsontext.Value `json:"error"`
		} `json:"result"`
	}
	if err := jsonx.Unmarshal(line, &in); err != nil {
		return llm.BatchResult{}, m.malformed(err.Error(), slices.Clone(line))
	}
	index, err := strconv.Atoi(in.CustomID)
	if err != nil {
		return llm.BatchResult{}, m.malformed("a batch with requests of another application: "+strconv.Quote(in.CustomID), nil)
	}
	out := llm.BatchResult{Index: index}
	switch in.Result.Type {
	case "succeeded":
		out.Response, out.Err = m.read(&in.Result.Message)
	case "errored":
		out.Err = m.lateError(in.Result.Error)
	case "expired":
		out.Err = &llm.APIError{Provider: m.client.Provider, Model: m.name, Kind: llm.ErrTimeout, Message: "the batch expired before this request was processed"}
	default:
		out.Err = &llm.APIError{Provider: m.client.Provider, Model: m.name, Code: in.Result.Type, Message: "the request was " + in.Result.Type}
	}
	return out, nil
}
