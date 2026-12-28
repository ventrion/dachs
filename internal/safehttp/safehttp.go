// Package safehttp fetches URLs that a model or a user has chosen, without
// letting them reach the network the program runs in.
package safehttp

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"mime"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"strings"
	"syscall"
	"time"
)

// ErrBlocked is returned for addresses that must not be reached.
var ErrBlocked = errors.New("address is not public")

// Fetcher downloads files. The zero value is ready to use.
type Fetcher struct {
	// Client replaces the guarded client, for tests.
	Client *http.Client
	// AllowPrivate permits private networks. Addresses of cloud metadata
	// services stay blocked.
	AllowPrivate bool
	// AllowURL can refuse a URL. It is asked again after every redirect.
	AllowURL func(*url.URL) error
	MaxBytes int64 // default 50 MiB
	Timeout  time.Duration
	Header   http.Header
}

// File is a downloaded file.
type File struct {
	URL       string // after redirects
	MediaType string
	Charset   string
	Data      []byte
}

// StatusError reports a response that is not a success.
type StatusError struct {
	URL    string
	Status int
}

func (e *StatusError) Error() string {
	return fmt.Sprintf("fetching %s: HTTP status %d", e.URL, e.Status)
}

var guarded = [2]*http.Client{newClient(false), newClient(true)}

// Client returns a client for requests to addresses that somebody else has
// chosen. It follows no redirects.
func Client() *http.Client {
	c := *guarded[0]
	c.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return &c
}

func newClient(private bool) *http.Client {
	d := &net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}
	// Control sees the address after name resolution, so a name that resolves
	// to a private address, now or on a second look, does not get through.
	d.Control = func(_, address string, _ syscall.RawConn) error {
		ap, err := netip.ParseAddrPort(address)
		if err != nil {
			return err
		}
		if !Allowed(ap.Addr(), private) {
			return fmt.Errorf("%w: %s", ErrBlocked, ap.Addr())
		}
		return nil
	}
	return &http.Client{Transport: &http.Transport{
		DialContext: d.DialContext, ForceAttemptHTTP2: true, MaxIdleConns: 50,
		IdleConnTimeout: 60 * time.Second, TLSHandshakeTimeout: 10 * time.Second, ResponseHeaderTimeout: 30 * time.Second,
	}}
}

var special = []netip.Prefix{
	netip.MustParsePrefix("0.0.0.0/8"), netip.MustParsePrefix("100.64.0.0/10"), netip.MustParsePrefix("192.0.0.0/24"),
	netip.MustParsePrefix("192.0.2.0/24"), netip.MustParsePrefix("198.18.0.0/15"), netip.MustParsePrefix("198.51.100.0/24"),
	netip.MustParsePrefix("203.0.113.0/24"), netip.MustParsePrefix("240.0.0.0/4"), netip.MustParsePrefix("2001:db8::/32"),
	netip.MustParsePrefix("64:ff9b:1::/48"), netip.MustParsePrefix("100::/64"), netip.MustParsePrefix("2001::/23"),
	netip.MustParsePrefix("3fff::/20"), netip.MustParsePrefix("5f00::/16"), netip.MustParsePrefix("fec0::/10"),
}

// Allowed reports whether an address may be contacted.
func Allowed(a netip.Addr, private bool) bool {
	a = a.Unmap().WithZone("") // prefixes contain no address with a zone
	// Some addresses lead to the IPv4 address they contain, as with NAT64 and 6to4.
	if b := a.As16(); a.Is6() {
		switch {
		case netip.MustParsePrefix("::/96").Contains(a) && !a.IsLoopback() && !a.IsUnspecified():
			return Allowed(netip.AddrFrom4([4]byte(b[12:16])), private)
		case netip.MustParsePrefix("64:ff9b::/96").Contains(a):
			return Allowed(netip.AddrFrom4([4]byte(b[12:16])), private)
		case netip.MustParsePrefix("2002::/16").Contains(a):
			return Allowed(netip.AddrFrom4([4]byte(b[2:6])), private)
		}
	}
	switch a.String() {
	case "169.254.169.254", "169.254.170.2", "168.63.129.16", "100.100.100.200", "192.0.0.192", "fd00:ec2::254", "fd00:ec2::23", "fd20:ce::254":
		return false
	}
	if a.IsLinkLocalUnicast() || a.IsMulticast() || a.IsUnspecified() || a.IsLinkLocalMulticast() || a.IsInterfaceLocalMulticast() {
		return false
	}
	if private {
		return true
	}
	if a.IsPrivate() || a.IsLoopback() || !a.IsGlobalUnicast() {
		return false
	}
	for _, p := range special {
		if p.Contains(a) {
			return false
		}
	}
	return true
}

// Get downloads the file at rawURL.
func (f *Fetcher) Get(ctx context.Context, rawURL string) (*File, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("fetching: %w", err)
	}
	if err := f.check(u); err != nil {
		return nil, err
	}
	client := f.Client
	if client == nil {
		client = guarded[0]
		if f.AllowPrivate {
			client = guarded[1]
		}
	}
	c := *client
	c.CheckRedirect = func(r *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("too many redirects")
		}
		if via[0].URL.Host != r.URL.Host {
			for k := range f.Header {
				r.Header.Del(k)
			}
		}
		return f.check(r.URL)
	}
	ctx, cancel := context.WithTimeout(ctx, cmp.Or(f.Timeout, time.Minute))
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "dachs-go")
	for k, v := range f.Header {
		req.Header[k] = v
	}
	resp, err := c.Do(req)
	if err != nil {
		return nil, fmt.Errorf("fetching: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, &StatusError{u.Redacted(), resp.StatusCode}
	}
	limit := cmp.Or(f.MaxBytes, 50<<20)
	data, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return nil, fmt.Errorf("fetching %s: %w", u.Redacted(), err)
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("fetching %s: larger than %d bytes", u.Redacted(), limit)
	}
	media, params, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if media == "" {
		media, _, _ = mime.ParseMediaType(http.DetectContentType(data))
	}
	return &File{URL: resp.Request.URL.String(), MediaType: media, Charset: strings.ToLower(params["charset"]), Data: data}, nil
}

func (f *Fetcher) check(u *url.URL) error {
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf("fetching %s: only http and https are allowed", u.Redacted())
	}
	if u.Hostname() == "" {
		return errors.New("fetching: the URL has no host")
	}
	if f.AllowURL != nil {
		return f.AllowURL(u)
	}
	return nil
}
