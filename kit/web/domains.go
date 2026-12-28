package web

import (
	"cmp"
	"errors"
	"fmt"
	"net/netip"
	"net/url"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/safehttp"
)

// Domains says which sites may be used. An entry is the name of a host, such as
// "example.com", and covers its subdomains too. What is blocked stays blocked
// if it is also allowed.
type Domains struct {
	// Allowed are the only sites that may be used. Without any, all may.
	Allowed []string
	Blocked []string
	// Private permits addresses that are not public, such as those of the network
	// the program runs in. Those of cloud metadata services stay blocked.
	Private bool
}

// Valid reports entries that would never match anything.
func (d Domains) Valid() error {
	for _, e := range slices.Concat(d.Allowed, d.Blocked) {
		if h := host(e); h == "" || !ascii(h) || strings.ContainsAny(h, "*/:@ ") || h[0] == '.' {
			return fmt.Errorf("%q is not a domain; write it like example.com, which includes its subdomains, and names with special letters in their xn-- form", e)
		}
	}
	return nil
}

// Check returns an error that explains why a URL may not be used, or nil. It
// judges the host as it is written: that a name leads to a private address
// shows only when somebody connects to it.
func (d Domains) Check(u *url.URL) error {
	name := host(u.Hostname())
	switch {
	case u.Scheme != "http" && u.Scheme != "https":
		return errors.New("only addresses that start with http:// or https:// can be used")
	case name == "":
		return errors.New("the address has no host")
	case u.User != nil:
		return errors.New("addresses with a user name or password are not allowed")
	case !d.Private && !public(name):
		return fmt.Errorf("%s is not a public address", name)
	case !ascii(name) && len(d.Allowed)+len(d.Blocked) > 0:
		return fmt.Errorf("the name %s has to be written in its xn-- form", name)
	case d.covers(d.Blocked, name), len(d.Allowed) > 0 && !d.covers(d.Allowed, name):
		return fmt.Errorf("%s is not among the sites that may be used", name)
	}
	return nil
}

func (d Domains) covers(list []string, name string) bool {
	return slices.ContainsFunc(list, func(e string) bool {
		e = host(e)
		return name == e || strings.HasSuffix(name, "."+e)
	})
}

func host(s string) string { return strings.TrimSuffix(strings.ToLower(strings.TrimSpace(s)), ".") }

func ascii(s string) bool {
	return !strings.ContainsFunc(s, func(r rune) bool { return r <= ' ' || r > '~' })
}

// public reports whether a host can be on the internet, going by its name.
func public(name string) bool {
	if a, err := netip.ParseAddr(name); err == nil {
		return safehttp.Allowed(a, false)
	}
	last := name[strings.LastIndexByte(name, '.')+1:]
	// 127.1 and 0x7f000001 are addresses as well, in a notation nobody needs.
	number := last != "" && strings.Trim(last, "0123456789") == "" || strings.HasPrefix(last, "0x")
	return !number && last != name && !slices.Contains([]string{"localhost", "local", "internal", "lan", "intranet", "corp", "home"}, last) &&
		!strings.HasSuffix(name, ".home.arpa")
}

// parse reads an address the model has written.
func (d Domains) parse(raw string) (*url.URL, error) {
	raw = strings.TrimSpace(raw)
	if strings.ContainsFunc(raw, func(r rune) bool { return r <= ' ' || r == '\\' || r == 0x7f }) {
		return nil, errors.New("the address contains characters that are not allowed there")
	}
	u, err := url.Parse(raw)
	if err != nil {
		return nil, errors.New("this is not an address")
	}
	u.Fragment, u.RawFragment = "", ""
	u.Path = cmp.Or(u.Path, "/")
	return u, d.Check(u)
}
