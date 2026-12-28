package httpx

import (
	"bytes"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"testing/iotest"
	"time"

	"github.com/ventrion/dachs/llm"
)

func TestSSE(t *testing.T) {
	const stream = ": comment\n\nevent: a\nid: 7\ndata: one\ndata: two\n\ndata:three\r\n\r\ndata: last"
	for _, r := range []io.Reader{strings.NewReader(stream), iotest.OneByteReader(strings.NewReader(stream))} {
		var got []string
		for ev, err := range SSE(r) {
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, ev.Name+"/"+ev.ID+"/"+string(ev.Data))
		}
		if s := strings.Join(got, "|"); s != "a/7/one\ntwo|//three|//last" {
			t.Errorf("%q", s)
		}
	}
}

func TestSSEBrokenOff(t *testing.T) {
	broken := errors.New("reset")
	var got []string
	for ev, err := range SSE(io.MultiReader(strings.NewReader("data: one\n\ndata: {\"half"), iotest.ErrReader(broken))) {
		if err != nil {
			got = append(got, err.Error())
			break
		}
		got = append(got, string(ev.Data))
	}
	if s := strings.Join(got, "|"); s != "one|reset" {
		t.Errorf("%q", s)
	}
	defer func(n int) { maxEvent = n }(maxEvent)
	maxEvent = 1 << 20
	for _, err := range SSE(io.LimitReader(endless{}, 2<<20)) {
		if err == nil || !strings.Contains(err.Error(), "larger") {
			t.Error(err)
		}
	}
}

// endless is an event that does not end.
type endless struct{}

func (endless) Read(p []byte) (int, error) {
	for i := range p {
		p[i] = 'x'
	}
	return len(p), nil
}

func server(t *testing.T, h http.HandlerFunc) *Client {
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return &Client{Provider: "test", BaseURL: srv.URL}
}

func TestErrors(t *testing.T) {
	for _, c := range []struct {
		status int
		body   string
		kind   error
		code   string
		msg    string
	}{
		{400, `{"error":{"message":"too long","type":"invalid_request_error","code":"context_length_exceeded"}}`, llm.ErrContextTooLong, "context_length_exceeded", "too long"},
		{429, `{"error":{"message":"slow down","type":"rate_limit_error"}}`, llm.ErrRateLimited, "rate_limit_error", "slow down"},
		{401, `{"message":"bad key"}`, llm.ErrAuth, "", "bad key"},
		{503, `<html>nope</html>`, llm.ErrOverloaded, "", ""},
		{404, `[{"error":{"code":404,"message":"no model","status":"NOT_FOUND"}}]`, llm.ErrNotFound, "NOT_FOUND", "no model"},
		{400, `{"error":"plain"}`, llm.ErrInvalidRequest, "", "plain"},
	} {
		client := server(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Retry-After", "2")
			w.WriteHeader(c.status)
			io.WriteString(w, c.body)
		})
		_, err := client.JSON(t.Context(), Request{Path: "/x", Body: map[string]any{}, Model: "m"}, nil)
		var e *llm.APIError
		if !errors.As(err, &e) || !errors.Is(err, c.kind) || e.Code != c.code || e.Message != c.msg || e.RetryAfter != 2*time.Second || e.Model != "m" || e.Status != c.status {
			t.Errorf("%s: %#v", c.body, err)
		}
	}
}

func TestRequest(t *testing.T) {
	client := server(t, func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		io.WriteString(w, `{"got":`+string(b)+`,"auth":"`+r.Header.Get("Authorization")+`","x":"`+r.Header.Get("X-Extra")+`"}`)
	})
	t.Setenv("TEST_KEY", "secret")
	client.Authorize = Bearer("", "NOT_SET", "TEST_KEY")
	var out struct {
		Got  map[string]any `json:"got"`
		Auth string         `json:"auth"`
		X    string         `json:"x"`
	}
	_, err := client.JSON(t.Context(), Request{Path: "/x", Body: map[string]any{"a": 1}, Settings: llm.Settings{
		Headers: http.Header{"X-Extra": {"1"}}, Body: map[string]any{"b": []int{2}},
	}}, &out)
	if err != nil || len(out.Got) != 2 || out.Auth != "Bearer secret" || out.X != "1" {
		t.Errorf("%+v %v", out, err)
	}
	client.Authorize = Bearer("", "NOT_SET")
	if _, err := client.JSON(t.Context(), Request{Path: "/x"}, nil); !errors.Is(err, llm.ErrAuth) || !strings.Contains(err.Error(), "NOT_SET") {
		t.Error(err)
	}
}

// A server cannot send credentials, or what a user has written, elsewhere.
func TestRedirects(t *testing.T) {
	var got []string
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secrets := r.Header.Get("X-Api-Key") + r.Header.Get("Authorization") + r.Header.Get("Referer")
		got = append(got, r.Method+" "+r.URL.Path+" "+secrets+" "+r.Header.Get("Accept"))
		w.Write([]byte(`"file"`))
	}))
	defer other.Close()
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/here":
			http.Redirect(w, r, "/there", http.StatusTemporaryRedirect)
		case r.URL.Path == "/there":
			w.Write([]byte(strconv.Quote(r.Method + " " + r.Header.Get("X-Api-Key"))))
		default:
			http.Redirect(w, r, other.URL+r.URL.Path, http.StatusTemporaryRedirect)
		}
	}))
	defer first.Close()
	asked := 0
	for _, client := range []*http.Client{nil, {CheckRedirect: func(*http.Request, []*http.Request) error { asked++; return nil }}} {
		c := &Client{Provider: "p", BaseURL: first.URL, HTTP: client, Header: http.Header{"X-Api-Key": {"key"}, "Accept": {"a"}}, Authorize: Bearer("token")}
		var out string
		if _, err := c.JSON(t.Context(), Request{Path: "/here", Body: "prompt"}, &out); err != nil || out != "POST key" {
			t.Errorf("the same host: %q, %v", out, err)
		}
		if _, err := c.JSON(t.Context(), Request{Path: "/v1/messages", Body: "prompt"}, &out); !errors.Is(err, llm.ErrBadResponse) || len(got) != 0 {
			t.Errorf("a prompt: %v, %q", err, got)
		}
		if _, err := c.JSON(t.Context(), Request{Method: "GET", Path: "/file"}, &out); err != nil || out != "file" || !slices.Equal(got, []string{"GET /file  a"}) {
			t.Errorf("a file: %q, %v, %q", out, err, got)
		}
		got = nil
	}
	if asked != 2 {
		t.Errorf("the client was asked %d times", asked)
	}
}

func TestTimeoutAndBrokenStream(t *testing.T) {
	client := server(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "data: 1\n\n")
		w.(http.Flusher).Flush()
		if r.URL.Path == "/break" {
			panic(http.ErrAbortHandler)
		}
		<-r.Context().Done()
	})
	for path, kind := range map[string]error{"/hang": llm.ErrTimeout, "/break": llm.ErrBadResponse} {
		n := 0
		var last error
		for _, err := range client.Events(t.Context(), Request{Path: path, Settings: llm.Settings{Timeout: 50 * time.Millisecond}}) {
			n++
			last = err
		}
		if n != 2 || !errors.Is(last, kind) || !llm.IsTransient(last) {
			t.Errorf("%s: %d events, then %v", path, n, last)
		}
	}
}

func TestFormValues(t *testing.T) {
	f := NewForm()
	f.Field("zero", 0.0)
	f.Field("no", false)
	f.Field("empty", "")
	f.Field("nil", nil)
	r, err := f.Request(Request{})
	if err != nil {
		t.Fatal(err)
	}
	_, params, _ := mime.ParseMediaType(r.Type)
	form, err := multipart.NewReader(bytes.NewReader(r.Body.([]byte)), params["boundary"]).ReadForm(1 << 10)
	if err != nil {
		t.Fatal(err)
	}
	if want := map[string][]string{"zero": {"0"}, "no": {"false"}}; !reflect.DeepEqual(form.Value, want) {
		t.Error(form.Value)
	}
}

func TestErrorCodeOfAWS(t *testing.T) {
	c := &Client{Provider: "bedrock"}
	err := c.Error(400, http.Header{"X-Amzn-Errortype": {"ServiceQuotaExceededException:http://internal.amazon.com/"}}, []byte(`{"message":"Too much"}`), "m")
	if e := err.(*llm.APIError); e.Code != "ServiceQuotaExceededException" || e.Message != "Too much" {
		t.Errorf("%+v", e)
	}
}
