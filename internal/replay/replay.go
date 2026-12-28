// Package replay serves recorded provider traffic to tests.
//
// The recordings in testdata directories of the provider packages were made by
// the Pydantic AI project (MIT license, see LICENSE in this directory) against
// the real APIs, and converted with convert.py. A test runs a provider against
// one, which checks two things: that recorded responses are understood, and
// that the requests sent equal the ones the real API has accepted.
package replay

import (
	"bytes"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Exchange is a recorded request with its response.
type Exchange struct {
	Method string `json:"method"`
	URL    string `json:"url"`
	// Request is JSON or a string. Of a form it has the fields, where a file is
	// "name (type)", and of other uploads just the type.
	Request  jsontext.Value    `json:"request,omitempty"`
	Status   int               `json:"status"`
	Header   map[string]string `json:"header,omitempty"`
	Response jsontext.Value    `json:"response,omitempty"` // JSON, or a string
	Base64   bool              `json:"base64,omitzero"`    // Response is a base64 string
}

// Tape is a recording. It is an http.RoundTripper that answers requests with
// the recorded responses in order.
type Tape struct {
	Source    string     `json:"source"`
	Exchanges []Exchange `json:"exchanges"`

	t    testing.TB
	mu   sync.Mutex
	next int
	sent []sent
}

type sent struct {
	url  *url.URL
	kind string // the content type
	body []byte
}

// Load reads testdata/<name>.json. When the test ends it checks that every
// recorded exchange has been used.
func Load(t testing.TB, name string) *Tape {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	tape := &Tape{t: t}
	if err := jsonx.Unmarshal(data, tape); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	t.Cleanup(func() {
		if !t.Failed() && tape.next != len(tape.Exchanges) {
			t.Errorf("%s: only %d of %d recorded exchanges were used", name, tape.next, len(tape.Exchanges))
		}
	})
	return tape
}

// Client returns an HTTP client that plays the tape.
func (t *Tape) Client() *http.Client { return &http.Client{Transport: t} }

// RoundTrip implements http.RoundTripper.
func (t *Tape) RoundTrip(r *http.Request) (*http.Response, error) {
	var body []byte
	if r.Body != nil {
		body, _ = io.ReadAll(r.Body)
		r.Body.Close()
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.next == len(t.Exchanges) {
		return nil, fmt.Errorf("replay: unexpected request %d: %s %s", t.next+1, r.Method, r.URL)
	}
	x := t.Exchanges[t.next]
	t.next++
	t.sent = append(t.sent, sent{r.URL, r.Header.Get("Content-Type"), body})
	want, err := url.Parse(x.URL)
	if err != nil {
		return nil, err
	}
	if r.Method != x.Method || r.URL.Path != want.Path {
		return nil, fmt.Errorf("replay: request %d is %s %s, but %s %s was recorded", t.next, r.Method, r.URL.Path, x.Method, want.Path)
	}
	h := http.Header{}
	for k, v := range x.Header {
		h.Set(k, v)
	}
	data := []byte(x.Response)
	if len(data) > 0 && data[0] == '"' {
		var s string
		if err := jsonx.Unmarshal(data, &s); err != nil {
			return nil, err
		}
		data = []byte(s)
		if x.Base64 {
			if data, err = base64.StdEncoding.DecodeString(s); err != nil {
				return nil, err
			}
		}
	}
	return &http.Response{
		StatusCode: x.Status, Status: http.StatusText(x.Status), Header: h, Request: r, Proto: "HTTP/1.1", ProtoMajor: 1, ProtoMinor: 1,
		Body: io.NopCloser(bytes.NewReader(data)), ContentLength: int64(len(data)),
	}, nil
}

// Sent returns the body of the i-th request, counting from 0.
func (t *Tape) Sent(i int) []byte { return t.sent[i].body }

// value returns the body in the form in which it is recorded.
func (s sent) value() (any, error) {
	kind, params, _ := mime.ParseMediaType(s.kind)
	switch {
	case len(s.body) == 0:
		return nil, nil
	case kind == "" || strings.HasSuffix(kind, "json") || strings.HasPrefix(kind, "text/") || kind == "application/x-www-form-urlencoded":
		var v any
		if jsonx.Unmarshal(s.body, &v) != nil {
			return nil, errors.New("the request is not JSON")
		}
		return v, nil
	case kind != "multipart/form-data":
		return map[string]any{"type": s.kind}, nil
	}
	fields := map[string]any{}
	form := multipart.NewReader(bytes.NewReader(s.body), params["boundary"])
	for {
		part, err := form.NextPart()
		if err == io.EOF {
			return fields, nil
		}
		if err != nil {
			return nil, err
		}
		data, err := io.ReadAll(part)
		if err != nil {
			return nil, err
		}
		var v any = string(data)
		if part.FileName() != "" {
			v = part.FileName() + " (" + part.Header.Get("Content-Type") + ")"
		}
		switch before := fields[part.FormName()].(type) {
		case nil:
			fields[part.FormName()] = v
		case []any:
			fields[part.FormName()] = append(before, v)
		default:
			fields[part.FormName()] = []any{before, v}
		}
	}
}

// query returns the parameters of a URL that matter. Without beta=true, which
// the SDK of Anthropic adds and the API doesn't ask for, and without "false".
func query(u *url.URL) any {
	all := map[string]any{}
	for k, values := range u.Query() {
		if v := values[0]; len(values) == 1 && (v == "false" || k == "beta" && v == "true") {
			continue
		}
		list := make([]any, len(values))
		for i, v := range values {
			list[i] = v
		}
		all[k] = list
	}
	return all
}

// Compare reports every difference between the requests sent and the recorded
// ones as a test error. Differences at the given paths are expected; "*"
// in a path stands for any name or index, and a path covers everything below
// it. Paths look like "messages.0.content" or "tools.*.strict". Leaving
// something out counts as equal to null, false and an empty list. The query of
// the URL is below "?".
func (t *Tape) Compare(expected ...string) {
	t.t.Helper()
	for i := range t.sent {
		for _, d := range t.Diff(i, expected...) {
			t.t.Errorf("%s, request %d: %s", t.Source, i+1, d)
		}
	}
}

// Diff lists the differences between the i-th request and the recorded one.
func (t *Tape) Diff(i int, expected ...string) []string {
	var want any
	got, err := t.sent[i].value()
	if err != nil {
		return []string{err.Error()}
	}
	if len(t.Exchanges[i].Request) > 0 {
		if err := jsonx.Unmarshal(t.Exchanges[i].Request, &want); err != nil {
			return []string{err.Error()}
		}
	}
	recorded, err := url.Parse(t.Exchanges[i].URL)
	if err != nil {
		return []string{err.Error()}
	}
	var out []string
	report := func(path []string, text string) {
		if !slices.ContainsFunc(expected, func(e string) bool { return covers(strings.Split(e, "."), path) }) {
			out = append(out, strings.Join(path, ".")+": "+text)
		}
	}
	diff(nil, got, want, report)
	diff([]string{"?"}, query(t.sent[i].url), query(recorded), report)
	return out
}

func covers(pattern, path []string) bool {
	if len(pattern) > len(path) {
		return false
	}
	for i, p := range pattern {
		if p != "*" && p != path[i] {
			return false
		}
	}
	return true
}

func diff(path []string, got, want any, report func([]string, string)) {
	at := func(k string) []string { return append(slices.Clip(path), k) }
	switch w := want.(type) {
	case map[string]any:
		g, ok := got.(map[string]any)
		if !ok {
			break
		}
		keys := map[string]bool{}
		for k := range g {
			keys[k] = true
		}
		for k := range w {
			keys[k] = true
		}
		sorted := make([]string, 0, len(keys))
		for k := range keys {
			sorted = append(sorted, k)
		}
		sort.Strings(sorted)
		for _, k := range sorted {
			gv, inGot := g[k]
			wv, inWant := w[k]
			switch {
			case (!inWant || !inGot) && isDefault(gv) && isDefault(wv):
			case !inWant:
				report(at(k), "sent "+short(gv)+", but it was not in the recording")
			case !inGot:
				report(at(k), "missing; recorded "+short(wv))
			default:
				diff(at(k), gv, wv, report)
			}
		}
		return
	case []any:
		g, ok := got.([]any)
		if !ok {
			break
		}
		for i := range max(len(g), len(w)) {
			k := fmt.Sprint(i)
			switch {
			case i >= len(w):
				report(at(k), "sent "+short(g[i])+", but it was not in the recording")
			case i >= len(g):
				report(at(k), "missing; recorded "+short(w[i]))
			default:
				diff(at(k), g[i], w[i], report)
			}
		}
		return
	}
	if g, ok := got.(string); ok && g != "" {
		// IDs that Pydantic AI has made up differ in every run.
		if w, ok := want.(string); ok && strings.HasPrefix(w, "pyd_ai_") {
			return
		}
	}
	if !reflect.DeepEqual(got, want) {
		report(path, "sent "+short(got)+", recorded "+short(want))
	}
}

// isDefault reports whether leaving v out means the same as sending it.
func isDefault(v any) bool {
	if l, ok := v.([]any); ok {
		return len(l) == 0
	}
	return v == nil || v == false
}

func short(v any) string {
	b, _ := jsonx.Marshal(v)
	if len(b) > 200 {
		return string(b[:200]) + "…"
	}
	return string(b)
}
