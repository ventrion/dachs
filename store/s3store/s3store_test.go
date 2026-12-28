package s3store

import (
	"cmp"
	"crypto/md5"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/internal/awsauth"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/store/storetest"
)

// fake is a bucket named "b", which behaves as the documentation of S3 says.
type fake struct {
	t        *testing.T
	pageSize int
	// before can answer a request instead of the bucket. after can replace the
	// answer once the request has been carried out.
	before, after func(r *http.Request) (status int, code string)

	mu       sync.Mutex
	objects  map[string][]byte
	requests []string
}

func (f *fake) RoundTrip(r *http.Request) (*http.Response, error) {
	w := httptest.NewRecorder()
	f.ServeHTTP(w, r)
	if w.Code == 999 {
		return nil, errors.New("connection lost")
	}
	return w.Result(), nil
}

func fail(w http.ResponseWriter, status int, code string) {
	w.WriteHeader(status)
	fmt.Fprintf(w, `<?xml version="1.0" encoding="UTF-8"?><Error><Code>%s</Code><Message>About %[1]s.</Message></Error>`, code)
}

func (f *fake) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	f.checkSignature(r, body)
	if strings.Contains(r.URL.EscapedPath(), "/./") || strings.Contains(r.URL.EscapedPath(), "/../") || strings.HasSuffix(r.URL.EscapedPath(), "/..") {
		f.t.Errorf("a path with names of dots: %s", r.URL)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.requests = append(f.requests, r.Method+" "+r.URL.Path)
	if f.before != nil {
		if status, code := f.before(r); status != 0 {
			fail(w, status, code)
			return
		}
	}
	if f.after != nil {
		if status, code := f.after(r); status != 0 {
			defer func(real http.ResponseWriter) { fail(real, status, code) }(w)
			w = httptest.NewRecorder()
		}
	}
	key, ok := strings.CutPrefix(r.URL.Path, "/b/")
	if !ok {
		fail(w, 404, "NoSuchBucket")
		return
	}
	if key == "" {
		f.list(w, r.URL.Query())
		return
	}
	old, exists := f.objects[key]
	match, none := r.Header.Get("If-Match"), r.Header.Get("If-None-Match")
	switch r.Method {
	case "GET":
		if !exists {
			fail(w, 404, "NoSuchKey")
			return
		}
		w.Header().Set("ETag", etag(old))
		w.Header().Set("Last-Modified", time.Now().UTC().Format(http.TimeFormat))
		_, _ = w.Write(old)
	case "PUT":
		switch {
		case match != "" && !exists:
			fail(w, 404, "NoSuchKey")
			return
		case match != "" && match != etag(old), none == "*" && exists:
			fail(w, 412, "PreconditionFailed")
			return
		}
		if len(key) > 1024 {
			fail(w, 400, "KeyTooLongError")
			return
		}
		f.objects[key] = body
		w.Header().Set("ETag", etag(body))
	case "DELETE":
		if match != "" && exists && match != etag(old) {
			fail(w, 412, "PreconditionFailed")
			return
		}
		delete(f.objects, key)
		w.WriteHeader(204)
	}
}

func etag(b []byte) string { return fmt.Sprintf("%q", fmt.Sprintf("%x", md5.Sum(b))) }

func (f *fake) list(w http.ResponseWriter, q url.Values) {
	type object struct {
		Key          string
		LastModified string
		ETag         string
	}
	var out struct {
		XMLName               xml.Name `xml:"http://s3.amazonaws.com/doc/2006-03-01/ ListBucketResult"`
		IsTruncated           bool
		Contents              []object
		NextContinuationToken string `xml:",omitempty"`
	}
	limit := f.pageSize
	if s := q.Get("max-keys"); s != "" {
		n, _ := strconv.Atoi(s)
		limit = min(limit, n)
	}
	after := cmp.Or(strings.TrimPrefix(q.Get("continuation-token"), "token:"), q.Get("start-after"))
	for _, k := range slices.Sorted(maps.Keys(f.objects)) {
		if !strings.HasPrefix(k, q.Get("prefix")) || k <= after {
			continue
		}
		if len(out.Contents) == limit {
			out.IsTruncated, out.NextContinuationToken = true, "token:"+after
			break
		}
		after = k
		out.Contents = append(out.Contents, object{url.QueryEscape(k), time.Now().UTC().Format("2006-01-02T15:04:05.000Z"), etag(f.objects[k])})
	}
	_ = xml.NewEncoder(w).Encode(out)
}

var creds = awsauth.Credentials{AccessKeyID: "AKID", SecretAccessKey: "SECRET"}

func (f *fake) checkSignature(r *http.Request, body []byte) {
	at, err := time.Parse("20060102T150405Z", r.Header.Get("X-Amz-Date"))
	again := r.Clone(r.Context())
	again.Header.Del("Authorization")
	awsauth.Sign(again, body, creds, "eu-west-1", "s3", at)
	if err != nil || again.Header.Get("Authorization") != r.Header.Get("Authorization") {
		f.t.Errorf("wrong signature of %s %s", r.Method, r.URL)
	}
}

func bucket(t *testing.T) (*fake, *Store) {
	f := &fake{t: t, pageSize: 7, objects: map[string][]byte{}}
	return f, &Store{Bucket: "b", Region: "eu-west-1", Endpoint: "http://s3.test/", AccessKeyID: creds.AccessKeyID, SecretAccessKey: creds.SecretAccessKey, HTTP: &http.Client{Transport: f}}
}

func TestStore(t *testing.T) {
	storetest.Run(t, func(t *testing.T) store.Store {
		_, s := bucket(t)
		return s
	})
}

// The same over a real connection, which treats paths with less respect.
func TestStoreOverHTTP(t *testing.T) {
	storetest.Run(t, func(t *testing.T) store.Store {
		f, s := bucket(t)
		srv := httptest.NewServer(f)
		t.Cleanup(srv.Close)
		s.Endpoint, s.HTTP = srv.URL, srv.Client()
		return s
	})
}

func TestPassingErrors(t *testing.T) {
	for name, c := range map[string]struct {
		status int
		code   string
	}{"busy": {503, "SlowDown"}, "broken": {500, "InternalError"}, "lost": {999, ""}, "race": {409, "ConditionalRequestConflict"}} {
		for _, carriedOut := range []bool{false, true} {
			t.Run(fmt.Sprint(name, carriedOut), func(t *testing.T) {
				synctest.Test(t, func(t *testing.T) {
					f, s := bucket(t)
					n := 0
					hook := func(r *http.Request) (int, string) {
						if n++; n%3 != 0 {
							return c.status, c.code
						}
						return 0, ""
					}
					if carriedOut {
						f.after = hook
					} else {
						f.before = hook
					}
					// The first attempt may have written the value. That is no conflict.
					rev, err := s.Put(t.Context(), "k", []byte("x"), store.New)
					if err != nil {
						t.Fatal(err)
					}
					if rev, err = s.Put(t.Context(), "k", []byte("y"), rev); err != nil {
						t.Fatal(err)
					}
					item, err := s.Get(t.Context(), "k")
					if err != nil || string(item.Value) != "y" || item.Revision != rev {
						t.Error(item, err)
					}
					if _, err := s.Put(t.Context(), "k", []byte("z"), store.New); !errors.Is(err, store.ErrConflict) {
						t.Error(err)
					}
				})
			})
		}
	}
}

func TestErrors(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f, s := bucket(t)
		ctx := t.Context()

		// Nothing must ever be done to the bucket itself.
		_, err1 := s.Get(ctx, "")
		_, err2 := s.Put(ctx, "", nil, store.Any)
		if err3 := s.Delete(ctx, "", store.Any); err1 == nil || err2 == nil || err3 == nil || len(f.requests) != 0 {
			t.Error(err1, err2, err3, f.requests)
		}
		if _, err := s.Put(ctx, strings.Repeat("k", 1025), nil, store.Any); err == nil || !strings.Contains(err.Error(), "too long") {
			t.Error(err)
		}

		f.objects["foreign"] = []byte("no mark")
		if _, err := s.Get(ctx, "foreign"); err == nil || !strings.Contains(err.Error(), "foreign") {
			t.Error(err)
		}
		n := 0
		for _, err := range s.List(ctx, store.Query{}) {
			if n++; err == nil {
				t.Error("no error for a foreign object")
			}
		}
		if n != 1 {
			t.Error(n)
		}

		for _, c := range []struct{ status, tries int }{{403, 1}, {500, attempts}} {
			f.requests = nil
			f.before = func(*http.Request) (int, string) { return c.status, "Reason" }
			_, err := s.Get(ctx, "k")
			e, ok := errors.AsType[*Error](err)
			if !ok || e.Status != c.status || e.Code != "Reason" || !strings.Contains(err.Error(), "About Reason.") || len(f.requests) != c.tries {
				t.Error(err, len(f.requests))
			}
			for _, err := range s.List(ctx, store.Query{}) {
				if status(err) != c.status {
					t.Error(err)
				}
			}
			if err := s.Delete(ctx, "k", store.Any); status(err) != c.status {
				t.Error(err)
			}
		}
	})
}

func TestMissingBucket(t *testing.T) {
	_, s := bucket(t)
	s.Bucket = "other"
	_, get := s.Get(t.Context(), "k")
	_, put := s.Put(t.Context(), "k", nil, `"x"`)
	for _, err := range []error{get, put, s.Delete(t.Context(), "k", store.Any)} {
		if code(err) != "NoSuchBucket" {
			t.Error(err)
		}
	}
}

func TestAddress(t *testing.T) {
	for _, v := range []string{"AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"} {
		t.Setenv(v, "")
	}
	t.Setenv("AWS_CONFIG_FILE", t.TempDir()+"/none")
	t.Setenv("AWS_SHARED_CREDENTIALS_FILE", t.TempDir()+"/none")
	for _, c := range []struct {
		s    *Store
		want string // or an error
	}{
		{&Store{Bucket: "b", Region: "eu-west-1"}, "https://b.s3.eu-west-1.amazonaws.com"},
		{&Store{Bucket: "b.c", Region: "eu-west-1"}, "https://s3.eu-west-1.amazonaws.com/b.c"},
		{&Store{Bucket: "b", Region: "cn-north-1"}, "https://b.s3.cn-north-1.amazonaws.com.cn"},
		{&Store{Bucket: "b", Endpoint: "http://localhost:9000/x/"}, "http://localhost:9000/x/b"},
		{&Store{Bucket: "b"}, "no AWS region"},
		{&Store{}, "Bucket is not set"},
		{&Store{Bucket: "b", Endpoint: "localhost"}, "not a valid address"},
	} {
		err := c.s.init()
		if err != nil && !strings.Contains(err.Error(), c.want) || err == nil && c.s.base.String() != c.want {
			t.Errorf("%s %v, want %s", c.s.base, err, c.want)
		}
	}
}
