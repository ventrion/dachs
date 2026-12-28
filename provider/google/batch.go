package google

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
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// batcher is a model of the Gemini API. Google Cloud processes batches only
// from its own storage.
type batcher struct{ *model }

// batchName marks the jobs of this package. Only their files are deleted.
const batchName = "dachs"

// job is a batch as the API describes it.
type job struct {
	Name     string `json:"name"`
	Metadata struct {
		DisplayName string    `json:"displayName"`
		State       string    `json:"state"`
		Created     time.Time `json:"createTime"`
		Input       struct {
			File string `json:"fileName"`
		} `json:"inputConfig"`
		Output struct {
			File string `json:"responsesFile"`
		} `json:"output"`
		Stats struct {
			Requests string `json:"requestCount"`
		} `json:"batchStats"`
	} `json:"metadata"`
	Error *rpcError `json:"error"`
}

func (m *batcher) convert(j *job) *llm.Batch {
	b := &llm.Batch{ID: j.Name, Provider: m.service.Provider, Model: m.name, Created: j.Metadata.Created, State: llm.BatchRunning}
	b.Requests, _ = strconv.Atoi(j.Metadata.Stats.Requests)
	b.Details = map[string]any{"state": j.Metadata.State}
	switch strings.TrimPrefix(j.Metadata.State, "BATCH_STATE_") {
	case "CANCELLING":
		b.State = llm.BatchCanceling
	case "SUCCEEDED", "PARTIALLY_SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED":
		b.State = llm.BatchDone
	}
	return b
}

// SubmitBatch implements llm.Batcher. A batch has no service tier, and its
// requests have no headers of their own.
func (m *batcher) SubmitBatch(ctx context.Context, prompts []*llm.Prompt) (*llm.Batch, error) {
	var lines bytes.Buffer
	for i, p := range prompts {
		if len(p.Settings.Headers) > 0 {
			return nil, llm.Unsupportedf("headers for a request in a batch")
		}
		body, err := m.body(ctx, p)
		if err != nil {
			return nil, fmt.Errorf("request %d of the batch: %w", i, err)
		}
		maps.Copy(body, p.Settings.Body)
		line, err := jsonx.Marshal(map[string]any{"key": strconv.Itoa(i), "request": body})
		if err != nil {
			return nil, fmt.Errorf("request %d of the batch: %w", i, err)
		}
		lines.Write(line)
		lines.WriteByte('\n')
	}
	file, err := m.upload(ctx, lines.Bytes())
	if err != nil {
		return nil, err
	}
	var j job
	_, err = m.service.JSON(ctx, httpx.Request{
		Path: "/" + resource(m.name, false) + ":batchGenerateContent", Model: m.name,
		Body: map[string]any{"batch": map[string]any{"displayName": batchName, "inputConfig": map[string]any{"fileName": file}}},
	}, &j)
	if err != nil {
		if e, ok := errors.AsType[*llm.APIError](err); ok && e.Status >= 400 && e.Status < 500 {
			m.delete(ctx, file) // after other errors, the job may exist
		}
		return nil, err
	}
	return m.convert(&j), nil
}

// upload stores the input of a batch and returns the name of the file.
func (m *batcher) upload(ctx context.Context, data []byte) (string, error) {
	base := m.service.BaseURL // ends with the version, which "upload" goes before
	i := strings.LastIndex(base, "/")
	resp, err := m.service.Do(ctx, httpx.Request{
		Path: base[:i] + "/upload" + base[i:] + "/files", Model: m.name,
		Header: http.Header{
			"X-Goog-Upload-Protocol": {"resumable"}, "X-Goog-Upload-Command": {"start"},
			"X-Goog-Upload-Header-Content-Length": {strconv.Itoa(len(data))}, "X-Goog-Upload-Header-Content-Type": {"application/jsonl"},
		},
		Body: map[string]any{"file": map[string]any{"displayName": batchName}},
	})
	if err != nil {
		return "", err
	}
	resp.Body.Close()
	target := resp.Header.Get("X-Goog-Upload-Url")
	if target == "" {
		return "", m.badResponse("no address to upload the batch to", nil)
	}
	var out struct {
		File struct {
			Name string `json:"name"`
		} `json:"file"`
	}
	_, err = m.service.JSON(ctx, httpx.Request{
		Path: target, Model: m.name, Body: data, Type: "application/jsonl",
		Header: http.Header{"X-Goog-Upload-Offset": {"0"}, "X-Goog-Upload-Command": {"upload, finalize"}},
	}, &out)
	if err == nil && out.File.Name == "" {
		err = m.badResponse("the uploaded batch has no name", nil)
	}
	return out.File.Name, err
}

// delete removes a file that is no longer needed. If that fails, the file
// expires after two days.
func (m *batcher) delete(ctx context.Context, file string) {
	_, _ = m.service.JSON(ctx, httpx.Request{Method: http.MethodDelete, Path: "/" + file, Model: m.name}, nil)
}

func (m *batcher) job(ctx context.Context, id string) (*job, error) {
	var j job
	_, err := m.service.JSON(ctx, httpx.Request{Method: http.MethodGet, Path: "/" + id, Model: m.name}, &j)
	return &j, err
}

// Batch implements llm.Batcher.
func (m *batcher) Batch(ctx context.Context, id string) (*llm.Batch, error) {
	j, err := m.job(ctx, id)
	if err != nil {
		return nil, err
	}
	return m.convert(j), nil
}

// CancelBatch implements llm.Batcher.
func (m *batcher) CancelBatch(ctx context.Context, id string) error {
	_, err := m.service.JSON(ctx, httpx.Request{Path: "/" + id + ":cancel", Model: m.name}, nil)
	return err
}

// BatchResults implements llm.Batcher. It deletes the requests of the batch
// from Google's file storage; the results stay there for a while.
func (m *batcher) BatchResults(ctx context.Context, b *llm.Batch) iter.Seq2[llm.BatchResult, error] {
	return func(yield func(llm.BatchResult, error) bool) {
		fail := func(err error) { yield(llm.BatchResult{}, err) }
		j, err := m.job(ctx, b.ID)
		if err != nil {
			fail(err)
			return
		}
		state := m.convert(j)
		if state.State != llm.BatchDone {
			fail(fmt.Errorf("batch %s is not done: %s", b.ID, j.Metadata.State))
			return
		}
		if j.Metadata.DisplayName == batchName && j.Metadata.Input.File != "" {
			m.delete(ctx, j.Metadata.Input.File)
		}

		answered := make([]bool, max(b.Requests, state.Requests))
		if j.Metadata.Output.File != "" {
			for r, err := range m.lines(ctx, j.Metadata.Output.File) {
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
		// A job that has ended early leaves out what it did not get to.
		reason := rpcError{Code: 1, Message: "the batch ended without an answer: " + j.Metadata.State}
		if strings.HasSuffix(j.Metadata.State, "_FAILED") && j.Error != nil {
			reason = *j.Error
		}
		for i, ok := range answered {
			if !ok && !yield(llm.BatchResult{Index: i, Err: m.rpcError(reason)}, nil) {
				return
			}
		}
	}
}

// lines reads the results in a file.
func (m *batcher) lines(ctx context.Context, file string) iter.Seq2[llm.BatchResult, error] {
	return func(yield func(llm.BatchResult, error) bool) {
		resp, err := m.service.Do(ctx, httpx.Request{Method: http.MethodGet, Path: "/" + file + ":download", Query: url.Values{"alt": {"media"}}, Model: m.name})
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
				Key      string      `json:"key"`
				Response *generation `json:"response"`
				Error    rpcError    `json:"error"`
			}
			var out llm.BatchResult
			if err == nil {
				err = jsonx.Unmarshal(line, &r)
			}
			if err == nil {
				out.Index, err = strconv.Atoi(r.Key)
			}
			if err != nil || out.Index < 0 {
				yield(llm.BatchResult{}, fmt.Errorf("%s: reading the results of a batch: %w", m.service.Provider, cmp.Or(err, errors.New("negative key"))))
				return
			}
			if r.Response != nil {
				out.Response, out.Err = m.response(r.Response)
			} else {
				out.Err = m.rpcError(r.Error)
			}
			if !yield(out, nil) {
				return
			}
		}
	}
}

// rpcError is the way Google reports errors outside of HTTP.
type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// rpcCodes gives the names and the HTTP equivalents of the codes.
// See https://github.com/googleapis/googleapis/blob/master/google/rpc/code.proto
var rpcCodes = map[int]struct {
	name   string
	status int
}{
	1: {"CANCELLED", 499}, 2: {"UNKNOWN", 500}, 3: {"INVALID_ARGUMENT", 400}, 4: {"DEADLINE_EXCEEDED", 504},
	5: {"NOT_FOUND", 404}, 6: {"ALREADY_EXISTS", 409}, 7: {"PERMISSION_DENIED", 403}, 8: {"RESOURCE_EXHAUSTED", 429},
	9: {"FAILED_PRECONDITION", 400}, 10: {"ABORTED", 409}, 11: {"OUT_OF_RANGE", 400}, 12: {"UNIMPLEMENTED", 501},
	13: {"INTERNAL", 500}, 14: {"UNAVAILABLE", 503}, 15: {"DATA_LOSS", 500}, 16: {"UNAUTHENTICATED", 401},
}

func (m *batcher) rpcError(e rpcError) error {
	c := rpcCodes[e.Code]
	return m.lateError(cmp.Or(c.status, 500), jsonx.MustMarshal(map[string]any{
		"error": map[string]any{"code": e.Code, "status": c.name, "message": e.Message},
	}))
}
