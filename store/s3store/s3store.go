// Package s3store keeps items as objects in a bucket of Amazon S3, or of
// another service with the same API.
//
//	s := &s3store.Store{Bucket: "my-agents"}
//
// The service must support conditional writes (the headers If-Match and
// If-None-Match), or changes made at the same time get lost. Amazon S3 does.
// Before you rely on another one, run the tests of package storetest against it.
//
// Every operation is at least one request, and listing takes another one for
// each value. For data that changes many times a second, such as leases of
// workflows, a database is the better choice.
package s3store

import (
	"bytes"
	"cmp"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"iter"
	"math/rand/v2"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/awsauth"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/store"
)

// Store implements [store.Store]. Only Bucket is needed. It must not be copied
// or changed after its first use.
type Store struct {
	Bucket string
	// Region defaults to AWS_REGION, AWS_DEFAULT_REGION or that of the profile,
	// and to "us-east-1" if there is an Endpoint.
	Region string
	// Endpoint is the address of another service, such as
	// "https://<account>.r2.cloudflarestorage.com" or "http://localhost:9000".
	// The name of the bucket is then a part of the path. The default is
	// AWS_ENDPOINT_URL_S3, or else Amazon S3.
	Endpoint string

	// AccessKeyID, SecretAccessKey and SessionToken are credentials to use as
	// they are. By default they are searched where the AWS SDKs find them.
	AccessKeyID, SecretAccessKey, SessionToken string
	// Profile is the profile of the shared AWS configuration that has the
	// credentials and the region.
	Profile string
	HTTP    *http.Client

	connect sync.Once
	chain   *awsauth.Chain
	region  string
	base    *url.URL
	failed  error
}

// Error is an answer of the service that says what is wrong.
type Error struct {
	Status        int
	Code, Message string // as in the documentation of S3
	RequestID     string
}

func (e *Error) Error() string {
	return fmt.Sprintf("s3store: status %d: %s: %s", e.Status, cmp.Or(e.Code, http.StatusText(e.Status)), e.Message)
}

// parallel is how many values are read at the same time while listing.
const parallel = 16

// attempts is how often a request is made that fails for a passing reason.
const attempts = 5

func (s *Store) init() error {
	s.connect.Do(func() {
		if s.Bucket == "" {
			s.failed = errors.New("s3store: Bucket is not set")
			return
		}
		s.chain = &awsauth.Chain{
			Static:  awsauth.Credentials{AccessKeyID: s.AccessKeyID, SecretAccessKey: s.SecretAccessKey, SessionToken: s.SessionToken},
			Profile: s.Profile, HTTP: s.HTTP,
		}
		other := cmp.Or(s.Endpoint, os.Getenv("AWS_ENDPOINT_URL_S3"), os.Getenv("AWS_ENDPOINT_URL"))
		if s.region = s.Region; s.region == "" {
			var err error
			if s.region, err = s.chain.Region(); err != nil {
				if other == "" {
					s.failed = fmt.Errorf("s3store: %w", err)
					return
				}
				s.region = "us-east-1" // what other services accept
			}
		}
		endpoint := cmp.Or(other, awsauth.Endpoint("s3", s.region))
		base, err := url.Parse(strings.TrimSuffix(endpoint, "/"))
		if err != nil || base.Host == "" {
			s.failed = fmt.Errorf("s3store: %q is not a valid address", endpoint)
			return
		}
		if other == "" && !strings.Contains(s.Bucket, ".") { // a dot would not match the certificate
			base.Host = s.Bucket + "." + base.Host
		} else {
			base.Path += "/" + s.Bucket
		}
		s.base = base
	})
	return s.failed
}

// An object begins with a line that is different each time. Without it, the
// ETag, which serves as the revision, would only depend on the value.

func wrap(value []byte) (body []byte, mark string) {
	mark = store.NewRevision() + "\n"
	return append([]byte(mark), value...), mark
}

func unwrap(body []byte) ([]byte, error) {
	_, value, ok := bytes.Cut(body, []byte("\n"))
	if !ok {
		return nil, errors.New("s3store: the object was not written by this package")
	}
	return value, nil
}

// objectName returns the name of the object for a key. They are the same,
// except that a name "." or ".." would be taken for a directory by some clients
// and services. Names of dots only get four times as many.
func objectName(key string) string { return dots(key, func(n int) int { return 4 * n }) }

func keyOf(object string) string { return dots(object, func(n int) int { return n / 4 }) }

func dots(path string, count func(int) int) string {
	names := strings.Split(path, "/")
	for i, n := range names {
		if n != "" && strings.Trim(n, ".") == "" {
			names[i] = strings.Repeat(".", count(len(n)))
		}
	}
	return strings.Join(names, "/")
}

// errNoKey protects the bucket: a request without a key would be about the
// bucket itself, and could delete it.
var errNoKey = errors.New("s3store: the key is empty")

// Get implements [store.Store].
func (s *Store) Get(ctx context.Context, key string) (store.Item, error) {
	if key == "" {
		return store.Item{}, errNoKey
	}
	r, err := s.do(ctx, http.MethodGet, key, nil, nil, nil)
	if status(err) == http.StatusNotFound && code(err) != "NoSuchBucket" {
		return store.Item{}, store.ErrNotFound
	}
	if err != nil {
		return store.Item{}, err
	}
	value, err := unwrap(r.body)
	if err != nil {
		return store.Item{}, fmt.Errorf("%w: %s", err, key)
	}
	updated, _ := http.ParseTime(r.header.Get("Last-Modified"))
	return store.Item{Key: key, Value: value, Revision: r.header.Get("ETag"), Updated: updated}, nil
}

// Put implements [store.Store].
func (s *Store) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	if key == "" {
		return "", errNoKey
	}
	if n := len(objectName(key)); n > 1024 {
		return "", fmt.Errorf("s3store: the key %.50s… is too long: %d bytes, S3 allows 1024", key, n)
	}
	header := http.Header{"Content-Type": {"application/octet-stream"}}
	switch revision {
	case store.Any:
	case store.New:
		header.Set("If-None-Match", "*")
	default:
		header.Set("If-Match", revision)
	}
	body, mark := wrap(value)
	r, err := s.do(ctx, http.MethodPut, key, nil, header, body)
	if err == nil {
		return r.header.Get("ETag"), nil
	}
	conflict := status(err) == http.StatusPreconditionFailed || status(err) == http.StatusNotFound && header.Get("If-Match") != "" && code(err) != "NoSuchBucket"
	if !conflict {
		return "", err
	}
	if r.tries > 1 {
		// An earlier attempt may have been successful without us getting to know.
		if now, err := s.do(ctx, http.MethodGet, key, nil, nil, nil); err == nil && bytes.HasPrefix(now.body, []byte(mark)) {
			return now.header.Get("ETag"), nil
		}
	}
	return "", store.ErrConflict
}

// Delete implements [store.Store].
func (s *Store) Delete(ctx context.Context, key, revision string) error {
	if key == "" {
		return errNoKey
	}
	header := http.Header{}
	if revision != store.Any {
		header.Set("If-Match", revision)
	}
	_, err := s.do(ctx, http.MethodDelete, key, nil, header, nil)
	switch {
	case status(err) == http.StatusPreconditionFailed:
		return store.ErrConflict
	case status(err) == http.StatusNotFound && code(err) != "NoSuchBucket":
		return nil
	}
	return err
}

type listing struct {
	Contents []struct {
		Key          string
		LastModified time.Time
		ETag         string
	}
	IsTruncated           bool
	NextContinuationToken string
}

// List implements [store.Store]. Keys with a name that consists only of dots
// can be out of order.
func (s *Store) List(ctx context.Context, q store.Query) iter.Seq2[store.Item, error] {
	return func(yield func(store.Item, error) bool) {
		query := url.Values{"list-type": {"2"}, "encoding-type": {"url"}}
		// The last name of the prefix can be incomplete.
		dir, name := "", q.Prefix
		if i := strings.LastIndexByte(q.Prefix, '/'); i >= 0 {
			dir, name = q.Prefix[:i+1], q.Prefix[i+1:]
		}
		if prefix := objectName(dir) + name; prefix != "" {
			query.Set("prefix", prefix)
		}
		if q.After != "" {
			query.Set("start-after", objectName(q.After))
		}
		for left := q.Limit; ; {
			if q.Limit > 0 {
				query.Set("max-keys", strconv.Itoa(min(left, 1000)))
			}
			page, err := s.page(ctx, query)
			if err != nil {
				yield(store.Item{}, err)
				return
			}
			var items []store.Item
			for _, o := range page.Contents {
				object, err := url.QueryUnescape(o.Key)
				if err != nil {
					yield(store.Item{}, fmt.Errorf("s3store: the key %q in a listing: %w", o.Key, err))
					return
				}
				if key := keyOf(object); strings.HasPrefix(key, q.Prefix) {
					items = append(items, store.Item{Key: key, Revision: o.ETag, Updated: o.LastModified})
				}
			}
			for item, err := range s.values(ctx, items, q.KeysOnly) {
				if !yield(item, err) || err != nil {
					return
				}
				if left--; left == 0 {
					return
				}
			}
			if !page.IsTruncated || page.NextContinuationToken == "" {
				return
			}
			query.Set("continuation-token", page.NextContinuationToken)
		}
	}
}

func (s *Store) page(ctx context.Context, query url.Values) (*listing, error) {
	r, err := s.do(ctx, http.MethodGet, "", query, nil, nil)
	if err != nil {
		return nil, err
	}
	var page listing
	if err := xml.Unmarshal(r.body, &page); err != nil {
		return nil, fmt.Errorf("s3store: reading a listing: %w", err)
	}
	return &page, nil
}

// values yields the items with their values. Those that have been deleted
// since they were listed are left out.
func (s *Store) values(ctx context.Context, items []store.Item, keysOnly bool) iter.Seq2[store.Item, error] {
	return func(yield func(store.Item, error) bool) {
		for len(items) > 0 {
			n := min(len(items), parallel)
			batch, errs := items[:n], make([]error, n)
			items = items[n:]
			if !keysOnly {
				var wg sync.WaitGroup
				for i := range batch {
					wg.Go(func() { batch[i], errs[i] = s.Get(ctx, batch[i].Key) })
				}
				wg.Wait()
			}
			for i, item := range batch {
				if errors.Is(errs[i], store.ErrNotFound) {
					continue
				}
				if !yield(item, errs[i]) || errs[i] != nil {
					return
				}
			}
		}
	}
}

type response struct {
	header http.Header
	body   []byte
	tries  int
}

// do makes a request, again if it fails for a passing reason. An error of the
// service is an *Error; tries is set even then.
func (s *Store) do(ctx context.Context, method, key string, query url.Values, header http.Header, body []byte) (response, error) {
	if err := s.init(); err != nil {
		return response{}, err
	}
	for try := 1; ; try++ {
		r, err := s.once(ctx, method, key, query, header, body)
		r.tries = try
		if err == nil || try == attempts || ctx.Err() != nil || !passing(err) {
			return r, err
		}
		pause := 50 * time.Millisecond << try
		select {
		case <-time.After(pause/2 + rand.N(pause/2)):
		case <-ctx.Done():
			return r, ctx.Err()
		}
	}
}

// refused marks errors that happen before a request is sent.
type refused struct{ error }

func (r refused) Unwrap() error { return r.error }

func passing(err error) bool {
	if _, ok := errors.AsType[refused](err); ok {
		return false
	}
	e, ok := errors.AsType[*Error](err)
	return !ok || e.Status >= 500 || e.Status == http.StatusTooManyRequests || e.Status == http.StatusRequestTimeout ||
		e.Code == "ConditionalRequestConflict" || e.Code == "RequestTimeout"
}

func (s *Store) once(ctx context.Context, method, key string, query url.Values, header http.Header, body []byte) (response, error) {
	creds, err := s.chain.Credentials(ctx)
	if err != nil {
		return response{}, refused{fmt.Errorf("s3store: %w", err)}
	}
	u := *s.base
	u.Path += "/" + objectName(key)
	u.RawPath = awsauth.EscapePath(u.Path)
	u.RawQuery = strings.ReplaceAll(query.Encode(), "+", "%20")
	r, err := http.NewRequestWithContext(ctx, method, u.String(), bytes.NewReader(body))
	if err != nil {
		return response{}, refused{fmt.Errorf("s3store: %w", err)}
	}
	r.URL = &u
	for k, v := range header {
		r.Header[k] = v
	}
	r.Header.Set("User-Agent", httpx.UserAgent)
	awsauth.Sign(r, body, creds, s.region, "s3", time.Now())
	resp, err := cmp.Or(s.HTTP, http.DefaultClient).Do(r)
	if err != nil {
		return response{}, fmt.Errorf("s3store: %w", err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return response{}, fmt.Errorf("s3store: %w", err)
	}
	if resp.StatusCode/100 != 2 {
		e := &Error{Status: resp.StatusCode, RequestID: resp.Header.Get("X-Amz-Request-Id")}
		var doc struct{ Code, Message string }
		if xml.Unmarshal(data, &doc) == nil {
			e.Code, e.Message = doc.Code, doc.Message
		}
		return response{}, e
	}
	return response{header: resp.Header, body: data}, nil
}

func status(err error) int {
	if e, ok := errors.AsType[*Error](err); ok {
		return e.Status
	}
	return 0
}

func code(err error) string {
	if e, ok := errors.AsType[*Error](err); ok {
		return e.Code
	}
	return ""
}
