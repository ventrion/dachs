package browser

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"net/netip"
	"net/url"
	"strconv"
	"sync"
	"syscall"
	"time"

	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/kit/web"
)

// proxy is the only way out for a browser: a SOCKS5 server on this machine
// that connects to what the rules allow. The browser leaves it to the proxy to
// look up names, so the address that is checked is the one that is used. It
// makes no difference who makes a request, a page, a frame, a worker or the
// browser itself, or what for.
type proxy struct {
	listener net.Listener
	domains  web.Domains
	refused  func(host string, err error)
	ctx      context.Context
	stop     context.CancelFunc
	wg       sync.WaitGroup
}

func startProxy(domains web.Domains, refused func(host string, err error)) (*proxy, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	p := &proxy{listener: l, domains: domains, refused: refused}
	p.ctx, p.stop = context.WithCancel(context.Background())
	p.wg.Go(func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			p.wg.Go(func() { p.serve(c) })
		}
	})
	return p, nil
}

func (p *proxy) url() string { return "socks5://" + p.listener.Addr().String() }

func (p *proxy) close() {
	p.stop()
	p.listener.Close()
	p.wg.Wait()
}

func (p *proxy) serve(c net.Conn) {
	defer c.Close()
	defer context.AfterFunc(p.ctx, func() { c.Close() })()
	c.SetDeadline(time.Now().Add(30 * time.Second))
	host, port, err := destination(c)
	if err != nil {
		return
	}
	to, err := p.connect(host, port)
	if err != nil {
		if r, ok := errors.AsType[refusal](err); ok {
			p.refused(host, r)
		}
		c.Write([]byte{5, 2, 0, 1, 0, 0, 0, 0, 0, 0}) // not allowed
		return
	}
	defer to.Close()
	defer context.AfterFunc(p.ctx, func() { to.Close() })()
	if _, err := c.Write([]byte{5, 0, 0, 1, 0, 0, 0, 0, 0, 0}); err != nil {
		return
	}
	c.SetDeadline(time.Time{})
	p.wg.Go(func() {
		io.Copy(to, c)
		to.Close()
	})
	io.Copy(c, to)
}

// refusal is the reason why the rules do not allow a connection.
type refusal struct{ error }

func (p *proxy) connect(host string, port uint16) (net.Conn, error) {
	address := net.JoinHostPort(host, strconv.Itoa(int(port)))
	if err := p.domains.Check(&url.URL{Scheme: "https", Host: address}); err != nil {
		return nil, refusal{err}
	}
	d := net.Dialer{Timeout: 15 * time.Second, Control: func(_, address string, _ syscall.RawConn) error {
		if a, err := netip.ParseAddrPort(address); err != nil || !safehttp.Allowed(a.Addr(), p.domains.Private) {
			return refusal{fmt.Errorf("%s does not have a public address", host)}
		}
		return nil
	}}
	return d.DialContext(p.ctx, "tcp", address)
}

// destination reads what a SOCKS5 client wants to be connected to.
func destination(c net.Conn) (host string, port uint16, err error) {
	read := func(n int) []byte {
		b := make([]byte, n)
		if err == nil {
			_, err = io.ReadFull(c, b)
		}
		return b
	}
	head := read(2)
	if err != nil || head[0] != 5 {
		return "", 0, errors.New("not a SOCKS5 client")
	}
	read(int(head[1]))
	c.Write([]byte{5, 0}) // no authentication
	request := read(4)
	switch request[3] {
	case 1:
		host = netip.AddrFrom4([4]byte(read(4))).String()
	case 3:
		host = string(read(int(read(1)[0])))
	case 4:
		host = netip.AddrFrom16([16]byte(read(16))).String()
	}
	port = binary.BigEndian.Uint16(read(2))
	if err == nil && (request[1] != 1 || host == "") {
		err = errors.New("only connections are supported")
	}
	return host, port, err
}
