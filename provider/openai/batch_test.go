package openai

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
)

// requestsIn returns the bodies of the requests in an uploaded batch.
func requestsIn(t *testing.T, form string) []map[string]any {
	var list []map[string]any
	for line := range strings.Lines(form) {
		if !strings.HasPrefix(line, "{") {
			continue
		}
		var r struct {
			Method string         `json:"method"`
			URL    string         `json:"url"`
			Body   map[string]any `json:"body"`
		}
		if err := jsonx.Unmarshal([]byte(line), &r); err != nil {
			t.Fatal(err)
		}
		if r.Method != "POST" || r.URL != "/v1/responses" {
			t.Errorf("%s %s", r.Method, r.URL)
		}
		list = append(list, r.Body)
	}
	return list
}

func TestBatchReplay(t *testing.T) {
	ctx := t.Context()
	prompts := func(limits ...int) []*llm.Prompt {
		var list []*llm.Prompt
		for _, n := range limits {
			list = append(list, &llm.Prompt{Messages: llm.History{llm.UserText("Reply with OK.")}, Settings: llm.Settings{MaxTokens: n}})
		}
		return list
	}
	// The recording is not in the order of time, and its requests have names.
	load := func(name, model string, order ...int) (*replay.Tape, llm.Batcher) {
		tape := replay.Load(t, name)
		var kept []replay.Exchange
		for _, i := range order {
			x := tape.Exchanges[i]
			x.Response = []byte(strings.NewReplacer(`\"batch-ok\"`, `\"0\"`, `\"batch-error\"`, `\"1\"`).Replace(string(x.Response)))
			kept = append(kept, x)
		}
		tape.Exchanges = kept
		return tape, Client{Key: "test", HTTP: tape.Client()}.Responses(model).(llm.Batcher)
	}
	compare := func(tape *replay.Tape) {
		t.Helper()
		var recorded string
		if err := jsonx.Unmarshal(tape.Exchanges[0].Request, &recorded); err != nil {
			t.Fatal(err)
		}
		sent, want := requestsIn(t, string(tape.Sent(0))), requestsIn(t, recorded)
		if len(sent) == 0 || !reflect.DeepEqual(sent, want) {
			t.Errorf("sent %v, recorded %v", sent, want)
		}
		if d := tape.Diff(1); len(d) > 0 {
			t.Error(d)
		}
	}

	t.Run("one of two fails", func(t *testing.T) {
		tape, m := load("batch_error", "gpt-4.1-nano", 13, 12, 1, 4, 9, 9, 11, 10)
		b, err := m.SubmitBatch(ctx, prompts(16, 1))
		if err != nil {
			t.Fatal(err)
		}
		if b.State != llm.BatchRunning || b.Requests != 2 || b.Provider != "openai" || b.Created.IsZero() {
			t.Errorf("%+v", b)
		}
		for b.State != llm.BatchDone {
			if b, err = m.Batch(ctx, b.ID); err != nil {
				t.Fatal(err)
			}
		}
		results := map[int]llm.BatchResult{}
		for r, err := range m.BatchResults(ctx, b) {
			if err != nil {
				t.Fatal(err)
			}
			results[r.Index] = r
		}
		if len(results) != 2 || results[0].Response.Text() != "OK" || results[0].Response.Usage.InputTokens != 11 || !errors.Is(results[1].Err, llm.ErrInvalidRequest) {
			t.Errorf("%+v", results)
		}
		compare(tape)
	})
	t.Run("unknown model", func(t *testing.T) {
		tape, m := load("batch_model", "not-a-real-openai-model", 3, 2, 0, 0)
		b, err := m.SubmitBatch(ctx, prompts(16))
		if err == nil {
			b, err = m.Batch(ctx, b.ID)
		}
		if err != nil || b.State != llm.BatchDone {
			t.Fatal(b, err)
		}
		var failure error
		for _, failure = range m.BatchResults(ctx, b) {
		}
		if !errors.Is(failure, llm.ErrNotFound) {
			t.Error(failure)
		}
		compare(tape)
	})
}

// TestChatBatch runs a batch that is cancelled before the last request.
func TestChatBatch(t *testing.T) {
	ctx := t.Context()
	var upload string
	status := "in_progress"
	mux := http.NewServeMux()
	mux.HandleFunc("POST /files", func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		upload = string(data)
		fmt.Fprint(w, `{"id":"file-in"}`)
	})
	job := func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `{"id":"batch_1","status":%q,"endpoint":"/v1/chat/completions","created_at":1792629030,"output_file_id":"file-out","error_file_id":"file-err","request_counts":{"total":3}}`, status)
	}
	mux.HandleFunc("POST /batches", job)
	mux.HandleFunc("GET /batches/batch_1", job)
	mux.HandleFunc("POST /batches/batch_1/cancel", func(w http.ResponseWriter, r *http.Request) { status = "cancelled"; job(w, r) })
	mux.HandleFunc("GET /files/file-out/content", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, `{"custom_id":"1","response":{"status_code":200,"body":{"id":"c1","model":"gpt-4o","choices":[{"message":{"role":"assistant","content":"two"},"finish_reason":"stop"}]}},"error":null}`)
	})
	mux.HandleFunc("GET /files/file-err/content", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, `{"custom_id":"0","response":null,"error":{"code":"batch_expired","message":"This request could not be executed in time."}}`)
	})
	server := httptest.NewServer(mux)
	defer server.Close()

	c := Client{Key: "test", BaseURL: server.URL}
	m, ok := llm.As[llm.Batcher](c.Chat("gpt-4o"))
	if !ok {
		t.Fatal("no batches")
	}
	p := &llm.Prompt{Messages: llm.History{llm.UserText("Count.")}, Settings: llm.Settings{Body: map[string]any{"seed": 7}}}
	b, err := m.SubmitBatch(ctx, []*llm.Prompt{p, p, p})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(upload, `"url":"/v1/chat/completions"`) || !strings.Contains(upload, `"seed":7`) || !strings.Contains(upload, `"custom_id":"2"`) {
		t.Error(upload)
	}
	for _, err := range m.BatchResults(ctx, b) {
		if err == nil {
			t.Error("results of a running batch")
		}
	}
	if err := m.CancelBatch(ctx, b.ID); err != nil {
		t.Fatal(err)
	}
	results := map[int]llm.BatchResult{}
	for r, err := range m.BatchResults(ctx, b) {
		if err != nil {
			t.Fatal(err)
		}
		results[r.Index] = r
	}
	if len(results) != 3 || !errors.Is(results[0].Err, llm.ErrTimeout) || results[1].Response.Text() != "two" || results[2].Err == nil {
		t.Errorf("%+v", results)
	}
	for _, err := range c.Responses("gpt-4o").(llm.Batcher).BatchResults(ctx, b) {
		if err == nil {
			t.Error("a batch of the other API was accepted")
		}
	}

	p.Settings.Headers = http.Header{"X-Test": {"1"}}
	if _, err := m.SubmitBatch(ctx, []*llm.Prompt{p}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	if _, ok := llm.As[llm.Batcher](Client{Describe: func(string) (llm.Profile, Quirks) { return Compatible() }}.Chat("llama")); ok {
		t.Error("batches with a compatible service")
	}
}
