package safehttp

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"strings"
	"testing"
)

func TestAllowed(t *testing.T) {
	for addr, want := range map[string][2]bool{ // public only, private allowed
		"93.184.215.14": {true, true}, "2606:4700::1111": {true, true},
		"127.0.0.1": {false, true}, "10.1.2.3": {false, true}, "192.168.0.1": {false, true}, "::1": {false, true}, "fd12::1": {false, true}, "100.64.1.1": {false, true},
		"169.254.169.254": {false, false}, "::ffff:169.254.169.254": {false, false}, "fd00:ec2::254": {false, false}, "0.0.0.0": {false, false}, "224.0.0.1": {false, false},
		"::ffff:127.0.0.1": {false, true}, "64:ff9b::7f00:1": {false, true}, "2002:7f00:1::": {false, true}, "64:ff9b::a9fe:a9fe": {false, false},
		"192.0.0.192": {false, false}, "fd20:ce::254": {false, false}, "fd00:ec2::23": {false, false}, "fd00:ec2::254%eth0": {false, false},
		"::127.0.0.1": {false, true}, "::169.254.169.254": {false, false}, "::": {false, false}, "64:ff9b::7f00:1%1": {false, true}, "2001:db8::1%1": {false, true},
		"2001:0:7f00:1::": {false, true}, "fec0::1": {false, true}, "2001:4860:4860::8888": {true, true},
	} {
		a := netip.MustParseAddr(addr)
		if got := [2]bool{Allowed(a, false), Allowed(a, true)}; got != want {
			t.Errorf("%s: %v, want %v", addr, got, want)
		}
	}
}

func TestGet(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/file":
			w.Header().Set("Content-Type", "text/plain; charset=UTF-8")
			w.Write([]byte("hello"))
		case "/away":
			http.Redirect(w, r, "ftp://example.com/x", http.StatusFound)
		case "/on":
			http.Redirect(w, r, "/file", http.StatusFound)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	if _, err := (&Fetcher{}).Get(t.Context(), srv.URL+"/file"); !errors.Is(err, ErrBlocked) {
		t.Errorf("reached the loopback interface: %v", err)
	}
	f := &Fetcher{AllowPrivate: true}
	got, err := f.Get(t.Context(), srv.URL+"/on")
	if err != nil || string(got.Data) != "hello" || got.MediaType != "text/plain" || got.Charset != "utf-8" || !strings.HasSuffix(got.URL, "/file") {
		t.Errorf("%+v %v", got, err)
	}
	if _, err := f.Get(t.Context(), srv.URL+"/away"); err == nil {
		t.Error("followed a redirect to ftp")
	}
	var status *StatusError
	if _, err := f.Get(t.Context(), srv.URL+"/nope"); !errors.As(err, &status) || status.Status != 404 {
		t.Error(err)
	}
	f.MaxBytes = 3
	if _, err := f.Get(t.Context(), srv.URL+"/file"); err == nil || !strings.Contains(err.Error(), "larger than") {
		t.Error(err)
	}
	f.AllowURL = func(u *url.URL) error { return errors.New("no " + u.Path) }
	if _, err := f.Get(t.Context(), srv.URL+"/file"); err == nil || err.Error() != "no /file" {
		t.Error(err)
	}
}
