package awsauth

import (
	"cmp"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strings"
	"time"
)

// Credentials authenticate a caller to AWS.
type Credentials struct {
	AccessKeyID     string
	SecretAccessKey string
	SessionToken    string    // only with temporary credentials
	Expires         time.Time // zero if they do not expire
}

// Sign adds the headers of Signature Version 4 to r. It covers the method, the
// URL, the body, and the headers Host, Content-Type and X-Amz-*, so none of
// them may change afterwards.
func Sign(r *http.Request, body []byte, c Credentials, region, service string, now time.Time) {
	stamp := now.UTC().Format("20060102T150405Z")
	r.Header.Set("X-Amz-Date", stamp)
	if c.SessionToken != "" {
		r.Header.Set("X-Amz-Security-Token", c.SessionToken)
	}

	if service == "s3" {
		r.Header.Set("X-Amz-Content-Sha256", hash(body))
	}

	headers := map[string]string{"host": cmp.Or(r.Host, r.URL.Host)}
	for name, values := range r.Header {
		name = strings.ToLower(name)
		if name != "content-type" && !strings.HasPrefix(name, "x-amz-") {
			continue
		}
		var trimmed []string
		for _, v := range values {
			trimmed = append(trimmed, strings.Join(strings.Fields(v), " "))
		}
		headers[name] = strings.Join(trimmed, ",")
	}
	names := slices.Sorted(maps.Keys(headers))
	signed := strings.Join(names, ";")

	// The path is escaped a second time, on top of the escapes that are sent.
	// All services except S3 want it like that.
	path := r.URL.EscapedPath()
	if service != "s3" {
		path = escape(path, "/")
	}
	canonical := r.Method + "\n" + cmp.Or(path, "/") + "\n" + canonicalQuery(r) + "\n"
	for _, name := range names {
		canonical += name + ":" + headers[name] + "\n"
	}
	canonical += "\n" + signed + "\n" + hash(body)

	scope := stamp[:8] + "/" + region + "/" + service + "/aws4_request"
	key := []byte("AWS4" + c.SecretAccessKey)
	for part := range strings.SplitSeq(scope, "/") {
		key = mac(key, part)
	}
	signature := mac(key, "AWS4-HMAC-SHA256\n"+stamp+"\n"+scope+"\n"+hash([]byte(canonical)))
	r.Header.Set("Authorization", fmt.Sprintf("AWS4-HMAC-SHA256 Credential=%s/%s, SignedHeaders=%s, Signature=%x", c.AccessKeyID, scope, signed, signature))
}

func canonicalQuery(r *http.Request) string {
	escaped := map[string][]string{}
	for name, values := range r.URL.Query() {
		for _, v := range values {
			escaped[escape(name, "")] = append(escaped[escape(name, "")], escape(v, ""))
		}
	}
	var pairs []string
	for _, name := range slices.Sorted(maps.Keys(escaped)) {
		for _, v := range slices.Sorted(slices.Values(escaped[name])) {
			pairs = append(pairs, name+"="+v)
		}
	}
	return strings.Join(pairs, "&")
}

func hash(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func mac(key []byte, data string) []byte {
	h := hmac.New(sha256.New, key)
	h.Write([]byte(data))
	return h.Sum(nil)
}

// escape is the percent-encoding AWS prescribes, which differs from that of
// package url in the characters it leaves alone.
func escape(s, keep string) string {
	var b strings.Builder
	for _, c := range []byte(s) {
		if 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || '0' <= c && c <= '9' || strings.IndexByte("-._~", c) >= 0 || strings.IndexByte(keep, c) >= 0 {
			b.WriteByte(c)
		} else {
			fmt.Fprintf(&b, "%%%02X", c)
		}
	}
	return b.String()
}

// EscapePath escapes a path in the way that S3 expects it in a signature. Set
// it as the RawPath of a URL.
func EscapePath(path string) string { return escape(path, "/") }
