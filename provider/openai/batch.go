package openai

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"iter"
	"maps"
	"net/http"
	"net/url"
	"strconv"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// batcher adds llm.Batcher to a model of one of the two APIs. The files with
// the requests and the results stay at OpenAI for 30 days.
type batcher struct {
	client   *httpx.Client
	name     string // of the model
	endpoint string
	request  func(ctx context.Context, p *llm.Prompt) (map[string]any, error)
	response func(body []byte) (*llm.Response, error)
}

// batchingChat is a chat model of OpenAI. Hardly any other service has the
// same batch API.
type batchingChat struct {
	*chat
	batcher
}

func newBatchingChat(m *chat) *batchingChat {
	return &batchingChat{m, batcher{
		client: m.client, name: m.name, endpoint: "/v1/chat/completions",
		request:  func(ctx context.Context, p *llm.Prompt) (map[string]any, error) { return m.body(ctx, p, false) },
		response: func(body []byte) (*llm.Response, error) { return m.parse(body, nil) },
	}}
}

// job is a batch as the API describes it.
type job struct {
	ID       string  `json:"id"`
	Status   string  `json:"status"`
	Endpoint string  `json:"endpoint"`
	Created  float64 `json:"created_at"`
	Output   string  `json:"output_file_id"`
	Failed   string  `json:"error_file_id"`
	Errors   struct {
		List []jsontext.Value `json:"data"`
	} `json:"errors"`
	Counts struct {
		Total int `json:"total"`
	} `json:"request_counts"`
}

func (b *batcher) convert(j *job) *llm.Batch {
	out := &llm.Batch{
		ID: j.ID, Provider: b.client.Provider, Model: b.name, State: llm.BatchRunning, Created: time.Unix(int64(j.Created), 0).UTC(),
		Requests: j.Counts.Total, Details: map[string]any{"status": j.Status, "endpoint": j.Endpoint},
	}
	switch j.Status {
	case "cancelling":
		out.State = llm.BatchCanceling
	case "completed", "failed", "expired", "cancelled":
		out.State = llm.BatchDone
	}
	return out
}

// SubmitBatch implements [llm.Batcher]. The requests have no headers of their own.
func (b *batcher) SubmitBatch(ctx context.Context, prompts []*llm.Prompt) (*llm.Batch, error) {
	var lines bytes.Buffer
	for i, p := range prompts {
		if len(p.Settings.Headers) > 0 || options(p.Settings).Background {
			return nil, llm.Unsupportedf("headers and the background mode for a request in a batch")
		}
		body, err := b.request(ctx, p)
		if err != nil {
			return nil, fmt.Errorf("request %d of the batch: %w", i, err)
		}
		maps.Copy(body, p.Settings.Body)
		line, err := jsonx.Marshal(map[string]any{"custom_id": strconv.Itoa(i), "method": "POST", "url": b.endpoint, "body": body})
		if err != nil {
			return nil, fmt.Errorf("request %d of the batch: %w", i, err)
		}
		lines.Write(line)
		lines.WriteByte('\n')
	}
	form := httpx.NewForm()
	form.Field("purpose", "batch")
	form.File("file", "batch.jsonl", "application/jsonl", lines.Bytes())
	upload, err := form.Request(httpx.Request{Path: "/files", Model: b.name})
	if err != nil {
		return nil, err
	}
	var file struct {
		ID string `json:"id"`
	}
	if _, err := b.client.JSON(ctx, upload, &file); err != nil {
		return nil, err
	}
	var j job
	_, err = b.client.JSON(ctx, httpx.Request{Path: "/batches", Model: b.name, Body: map[string]any{
		"input_file_id": file.ID, "endpoint": b.endpoint, "completion_window": "24h",
	}}, &j)
	if err != nil {
		return nil, err
	}
	out := b.convert(&j)
	out.Requests = len(prompts) // they are not counted yet
	return out, nil
}

func (b *batcher) job(ctx context.Context, id string) (*job, error) {
	var j job
	_, err := b.client.JSON(ctx, httpx.Request{Method: http.MethodGet, Path: "/batches/" + url.PathEscape(id), Model: b.name}, &j)
	return &j, err
}

// Batch implements [llm.Batcher].
func (b *batcher) Batch(ctx context.Context, id string) (*llm.Batch, error) {
	j, err := b.job(ctx, id)
	if err != nil {
		return nil, err
	}
	return b.convert(j), nil
}

// CancelBatch implements [llm.Batcher].
func (b *batcher) CancelBatch(ctx context.Context, id string) error {
	_, err := b.client.JSON(ctx, httpx.Request{Path: "/batches/" + url.PathEscape(id) + "/cancel", Model: b.name}, nil)
	return err
}

// BatchResults implements [llm.Batcher].
func (b *batcher) BatchResults(ctx context.Context, batch *llm.Batch) iter.Seq2[llm.BatchResult, error] {
	return func(yield func(llm.BatchResult, error) bool) {
		fail := func(err error) { yield(llm.BatchResult{}, err) }
		j, err := b.job(ctx, batch.ID)
		switch {
		case err != nil:
			fail(err)
			return
		case b.convert(j).State != llm.BatchDone:
			fail(fmt.Errorf("batch %s is not done: %s", j.ID, j.Status))
			return
		case j.Endpoint != b.endpoint:
			fail(fmt.Errorf("batch %s was submitted with another API: %s", j.ID, j.Endpoint))
			return
		case j.Status == "failed": // the requests as a whole were refused
			reason := jsontext.Value("{}")
			if len(j.Errors.List) > 0 {
				reason = j.Errors.List[0]
			}
			fail(b.failed(reason, "the batch has failed"))
			return
		}
		answered := make([]bool, max(batch.Requests, j.Counts.Total))
		for _, file := range []string{j.Output, j.Failed} {
			if file == "" {
				continue
			}
			for r, err := range b.lines(ctx, file) {
				if err != nil {
					fail(err)
					return
				}
				if r.Index < len(answered) {
					answered[r.Index] = true
				}
				if !yield(r, nil) {
					return
				}
			}
		}
		for i, ok := range answered {
			if !ok && !yield(llm.BatchResult{Index: i, Err: b.failed([]byte(`{"code":"batch_`+j.Status+`"}`), "the batch ended before this request")}, nil) {
				return
			}
		}
	}
}

// lines reads the results in a file.
func (b *batcher) lines(ctx context.Context, file string) iter.Seq2[llm.BatchResult, error] {
	return func(yield func(llm.BatchResult, error) bool) {
		resp, err := b.client.Do(ctx, httpx.Request{Method: http.MethodGet, Path: "/files/" + url.PathEscape(file) + "/content", Model: b.name})
		if err != nil {
			yield(llm.BatchResult{}, err)
			return
		}
		defer resp.Body.Close()
		for d := jsontext.NewDecoder(resp.Body); ; {
			line, err := d.ReadValue()
			if err == io.EOF {
				return
			}
			var r struct {
				ID       string `json:"custom_id"`
				Response struct {
					Status int            `json:"status_code"`
					Body   jsontext.Value `json:"body"`
				} `json:"response"`
				Error jsontext.Value `json:"error"`
			}
			var out llm.BatchResult
			if err == nil {
				err = jsonx.Unmarshal(line, &r)
			}
			if err == nil {
				out.Index, err = strconv.Atoi(r.ID)
			}
			if err != nil || out.Index < 0 {
				yield(llm.BatchResult{}, fmt.Errorf("%s: reading the results of a batch: %w", b.client.Provider, cmp.Or(err, errors.New("negative ID"))))
				return
			}
			switch {
			case r.Response.Status == 0:
				out.Err = b.failed(r.Error, "the request was not processed")
			case r.Response.Status >= 300:
				out.Err = b.client.Error(r.Response.Status, nil, r.Response.Body, b.name)
			default:
				out.Response, out.Err = b.response(r.Response.Body)
			}
			if !yield(out, nil) {
				return
			}
		}
	}
}

// failed returns the error for requests that have not been processed.
func (b *batcher) failed(reason []byte, message string) error {
	e := &llm.APIError{Provider: b.client.Provider, Model: b.name, Kind: llm.ErrInvalidRequest, Body: reason}
	httpx.Describe(e, reason)
	e.Message = cmp.Or(e.Message, message)
	if e.Code == "batch_expired" {
		e.Kind = llm.ErrTimeout
	}
	return e
}
