// Package httpx is the HTTP client the provider packages share.
package httpx

import (
	"bufio"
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
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// UserAgent identifies this module to providers.
const UserAgent = "dachs-go"

var shared = &http.Client{Transport: func() http.RoundTripper {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.MaxIdleConnsPerHost = 64
	return t
}()}

// Client talks to one provider.
type Client struct {
	Provider string
	BaseURL  string // without a trailing slash
	HTTP     *http.Client
	Header   http.Header // added to every request
	// Authorize adds credentials. It is called with the final request.
	Authorize func(ctx context.Context, r *http.Request, body []byte) error
	// Classify refines an error. The fields it gets are filled in from the
	// usual places in the body.
	Classify func(e *llm.APIError)
}

// Request describes a call.
type Request struct {
	Method   string // default POST
	Path     string // appended to the base URL, or a complete URL
	Query    url.Values
	Body     any // encoded as JSON unless it is a []byte, io.Reader or *Form
	Type     string
	Header   http.Header
	Settings llm.Settings // for Headers, Body and Timeout
	Model    string       // for error messages
}

// Bearer returns an Authorize function for a key, which is looked up in the
// environment if it is empty.
func Bearer(key string, env ...string) func(context.Context, *http.Request, []byte) error {
	return func(_ context.Context, r *http.Request, _ []byte) error {
		k, err := Key(key, env...)
		if err != nil {
			return err
		}
		r.Header.Set("Authorization", "Bearer "+k)
		return nil
	}
}

// Key returns key, or the first environment variable that is set.
func Key(key string, env ...string) (string, error) {
	if key != "" {
		return key, nil
	}
	for _, name := range env {
		if k := os.Getenv(name); k != "" {
			return k, nil
		}
	}
	return "", fmt.Errorf("%w: no API key; set %s", llm.ErrAuth, strings.Join(env, " or "))
}

// Do sends a request. The caller closes the body of the response, whose status
// is always a success.
func (c *Client) Do(ctx context.Context, req Request) (*http.Response, error) {
	cancel := context.CancelFunc(func() {})
	if t := req.Settings.Timeout; t > 0 {
		ctx, cancel = context.WithTimeoutCause(ctx, t, &llm.APIError{Provider: c.Provider, Model: req.Model, Kind: llm.ErrTimeout, Message: fmt.Sprintf("no response within %v", t)})
	}
	resp, err := c.do(ctx, req)
	if err != nil {
		if ctx.Err() != nil {
			if cause, ok := errors.AsType[*llm.APIError](context.Cause(ctx)); ok {
				err = cause
			}
		}
		cancel()
		return nil, err
	}
	resp.Body = &body{resp.Body, ctx, cancel}
	return resp, nil
}

// body releases the timeout of a request when it is closed, and reports it if
// it has expired.
type body struct {
	io.ReadCloser
	ctx    context.Context
	cancel func()
}

func (b *body) Close() error { defer b.cancel(); return b.ReadCloser.Close() }

func (b *body) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if err != nil && err != io.EOF && b.ctx.Err() != nil {
		err = context.Cause(b.ctx)
	}
	return n, err
}

func (c *Client) do(ctx context.Context, req Request) (*http.Response, error) {
	data, contentType, err := encode(req)
	if err != nil {
		return nil, fmt.Errorf("%s: encoding request: %w", c.Provider, err)
	}
	target := req.Path
	if !strings.Contains(target, "://") {
		target = c.BaseURL + target
	}
	if len(req.Query) > 0 {
		sep := "?"
		if strings.Contains(target, "?") {
			sep = "&"
		}
		target += sep + req.Query.Encode()
	}
	var reader io.Reader
	if data != nil {
		reader = bytes.NewReader(data)
	}
	r, err := http.NewRequestWithContext(ctx, cmp.Or(req.Method, http.MethodPost), target, reader)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", c.Provider, err)
	}
	r.Header.Set("User-Agent", UserAgent)
	if contentType != "" {
		r.Header.Set("Content-Type", contentType)
	}
	for _, h := range []http.Header{c.Header, req.Header, req.Settings.Headers} {
		maps.Copy(r.Header, h)
	}
	if c.Authorize != nil {
		if err := c.Authorize(ctx, r, data); err != nil {
			return nil, fmt.Errorf("%s: %w", c.Provider, err)
		}
	}
	resp, err := Guard(cmp.Or(c.HTTP, shared)).Do(r)
	if err != nil {
		if u, ok := errors.AsType[*url.Error](err); ok {
			err = u.Err // the URL can contain a key
		}
		return nil, fmt.Errorf("%s: %w", c.Provider, err)
	}
	if resp.StatusCode >= 300 {
		defer resp.Body.Close()
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return nil, c.Error(resp.StatusCode, resp.Header, b, req.Model)
	}
	return resp, nil
}

// Guard returns a client that does not send credentials to another host, or what
// is said to the provider, because a server redirects there. What a server has
// stored elsewhere can still be fetched.
func Guard(client *http.Client) *http.Client {
	c := *client
	c.CheckRedirect = func(r *http.Request, via []*http.Request) error {
		from := via[0].URL
		if from.Host != r.URL.Host || from.Scheme != r.URL.Scheme && r.URL.Scheme != "https" {
			if via[0].Method != http.MethodGet {
				return fmt.Errorf("%w: the server redirects to %s", llm.ErrBadResponse, r.URL.Host)
			}
			kept := http.Header{}
			for _, name := range []string{"Accept", "User-Agent", "Range"} {
				if v := r.Header.Values(name); len(v) > 0 {
					kept[name] = v
				}
			}
			clear(r.Header)
			maps.Copy(r.Header, kept)
		}
		if client.CheckRedirect != nil {
			return client.CheckRedirect(r, via)
		}
		if len(via) >= 10 {
			return fmt.Errorf("%w: too many redirects", llm.ErrBadResponse)
		}
		return nil
	}
	return &c
}

func encode(req Request) ([]byte, string, error) {
	contentType := cmp.Or(req.Type, "application/json")
	switch b := req.Body.(type) {
	case nil:
		return nil, "", nil
	case []byte:
		return b, contentType, nil
	case io.Reader:
		data, err := io.ReadAll(b)
		return data, contentType, err
	}
	data, err := jsonx.Marshal(req.Body)
	if err != nil || len(req.Settings.Body) == 0 {
		return data, contentType, err
	}
	var fields map[string]jsontext.Value
	if err := jsonx.Unmarshal(data, &fields); err != nil {
		return nil, "", err
	}
	for k, v := range req.Settings.Body {
		if fields[k], err = jsonx.Marshal(v); err != nil {
			return nil, "", err
		}
	}
	data, err = jsonx.Marshal(fields)
	return data, contentType, err
}

// JSON sends a request and decodes the response into out.
func (c *Client) JSON(ctx context.Context, req Request, out any) (http.Header, error) {
	resp, err := c.Do(ctx, req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("%s: reading response: %w", c.Provider, err)
	}
	if out == nil {
		return resp.Header, nil
	}
	if err := jsonx.Unmarshal(data, out); err != nil {
		return nil, &llm.APIError{Provider: c.Provider, Model: req.Model, Kind: llm.ErrBadResponse, Message: err.Error(), Body: data}
	}
	return resp.Header, nil
}

// Error turns an error response into an *llm.APIError.
func (c *Client) Error(status int, h http.Header, body []byte, model string) error {
	e := &llm.APIError{Provider: c.Provider, Model: model, Status: status, Body: body, Kind: llm.KindOfStatus(status), RetryAfter: RetryAfter(h, time.Now())}
	Describe(e, body)
	if t, _, _ := strings.Cut(h.Get("X-Amzn-ErrorType"), ":"); t != "" {
		e.Code = t // AWS sometimes names the error nowhere else
	}
	if c.Classify != nil {
		c.Classify(e)
	}
	return e
}

// Describe fills in Code and Message from the shapes error bodies commonly have:
// {"error":{"message","type","code"}}, {"error":"…"}, {"message","code"}, lists of
// those, and {"detail":…} with a text, an object or a list of invalid fields.
func Describe(e *llm.APIError, body []byte) {
	var v any
	if jsonx.Unmarshal(body, &v) != nil {
		if s := strings.TrimSpace(string(body)); len(s) <= 500 && !strings.HasPrefix(s, "<") {
			e.Message = s
		}
		return
	}
	if l, ok := v.([]any); ok && len(l) > 0 {
		v = l[0]
	}
	m, _ := v.(map[string]any)
	switch inner := m["error"].(type) {
	case map[string]any:
		m = inner
	case string:
		e.Message = inner
	}
	switch inner := m["detail"].(type) {
	case map[string]any:
		m = inner
	case []any:
		var all []string
		for _, d := range inner {
			d, _ := d.(map[string]any)
			text, ok := d["msg"].(string)
			if !ok {
				continue
			}
			var path []string
			where, _ := d["loc"].([]any)
			for _, w := range where {
				path = append(path, fmt.Sprint(w))
			}
			if len(path) > 0 {
				text = strings.Join(path, ".") + ": " + text
			}
			all = append(all, text)
		}
		if e.Message == "" {
			e.Message = strings.Join(all, "; ")
		}
	}
	for _, k := range []string{"message", "detail", "error_message"} {
		if s, ok := m[k].(string); ok && e.Message == "" {
			e.Message = s
		}
	}
	for _, k := range []string{"code", "type", "status", "error_type"} {
		if s, ok := m[k].(string); ok && s != "" && s != "error" {
			e.Code = s
			break
		}
	}
	lower := strings.ToLower(e.Message + " " + e.Code)
	for _, hint := range []struct {
		text string
		kind error
	}{
		{"context_length_exceeded", llm.ErrContextTooLong}, {"maximum context length", llm.ErrContextTooLong}, {"prompt is too long", llm.ErrContextTooLong},
		{"context window", llm.ErrContextTooLong}, {"input is too long", llm.ErrContextTooLong}, {"exceeds the maximum number of tokens", llm.ErrContextTooLong},
		{"insufficient_quota", llm.ErrQuota}, {"credit balance is too low", llm.ErrQuota}, {"content_filter", llm.ErrContentFiltered},
		{"model_not_found", llm.ErrNotFound},
	} {
		if e.Status < 500 && strings.Contains(lower, hint.text) {
			e.Kind = hint.kind
			break
		}
	}
}

// RetryAfter reads how long the provider asks to wait.
func RetryAfter(h http.Header, now time.Time) time.Duration {
	if ms, err := strconv.ParseFloat(h.Get("Retry-After-Ms"), 64); err == nil {
		return time.Duration(ms * float64(time.Millisecond))
	}
	v := h.Get("Retry-After")
	if s, err := strconv.ParseFloat(v, 64); err == nil {
		return time.Duration(s * float64(time.Second))
	}
	if t, err := http.ParseTime(v); err == nil && t.After(now) {
		return t.Sub(now)
	}
	return 0
}

// Event is a server-sent event.
type Event struct {
	Name string
	ID   string
	Data []byte
}

// maxEvent is the largest size of a server-sent event. Files can be part of it.
var maxEvent = 128 << 20

// readLine returns the next line with its end. It does not read more than max
// bytes.
func readLine(r *bufio.Reader, max int) ([]byte, error) {
	var line []byte
	for {
		part, err := r.ReadSlice('\n')
		if len(line)+len(part) > max {
			return nil, fmt.Errorf("an event is larger than %d bytes", maxEvent)
		}
		line = append(line, part...)
		if err != bufio.ErrBufferFull {
			return line, err
		}
	}
}

// SSE reads server-sent events until the stream ends. If it breaks off, the
// event that is not complete is left out.
func SSE(r io.Reader) iter.Seq2[Event, error] {
	return func(yield func(Event, error) bool) {
		br := bufio.NewReaderSize(r, 64<<10)
		var ev Event
		have := false
		for {
			line, err := readLine(br, maxEvent-len(ev.Data))
			if err != nil && err != io.EOF {
				yield(Event{}, err)
				return
			}
			atEnd := err != nil
			line = bytes.TrimRight(line, "\r\n")
			if len(line) > 0 {
				field, value, _ := bytes.Cut(line, []byte(":"))
				value = bytes.TrimPrefix(value, []byte(" "))
				switch string(field) {
				case "event":
					ev.Name = string(value)
				case "id":
					ev.ID = string(value)
				case "data":
					if have {
						ev.Data = append(ev.Data, '\n')
					}
					ev.Data = append(ev.Data, value...)
					have = true
				}
			}
			if (len(line) == 0 || atEnd) && have {
				if !yield(ev, nil) {
					return
				}
				ev, have = Event{}, false
			}
			if atEnd {
				return
			}
		}
	}
}

// Events sends a request and yields the JSON of the server-sent events of the
// response, up to the marker [DONE].
func (c *Client) Events(ctx context.Context, req Request) iter.Seq2[Event, error] {
	return func(yield func(Event, error) bool) {
		h := http.Header{"Accept": {"text/event-stream"}}
		maps.Copy(h, req.Header)
		req.Header = h
		resp, err := c.Do(ctx, req)
		if err != nil {
			yield(Event{}, err)
			return
		}
		defer resp.Body.Close()
		for ev, err := range SSE(resp.Body) {
			if err != nil {
				if _, ok := errors.AsType[*llm.APIError](err); !ok && ctx.Err() == nil {
					err = &llm.APIError{Provider: c.Provider, Model: req.Model, Kind: llm.ErrBadResponse, Message: "the stream broke off: " + err.Error()}
				}
				yield(Event{}, err)
				return
			}
			if string(ev.Data) == "[DONE]" {
				return
			}
			if !yield(ev, nil) {
				return
			}
		}
	}
}
