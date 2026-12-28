package browser

import (
	"context"
	"time"

	"github.com/ventrion/dachs/kit/web"
)

// SetCommandTime changes how long a page may not respond, until the test ends.
func SetCommandTime(t interface{ Cleanup(func()) }, d time.Duration) {
	old := commandTime
	commandTime = d
	t.Cleanup(func() { commandTime = old })
}

// Dial opens a WebSocket.
func Dial(ctx context.Context, address string) (read func() ([]byte, error), write func([]byte) error, end func() error, err error) {
	w, err := dial(ctx, address)
	if err != nil {
		return nil, nil, nil, err
	}
	return w.read, w.write, w.close, nil
}

// StartProxy returns the address of a proxy.
func StartProxy(domains web.Domains, refused func(host string, err error)) (address string, end func(), err error) {
	p, err := startProxy(domains, refused)
	if err != nil {
		return "", nil, err
	}
	return p.listener.Addr().String(), p.close, nil
}

// Navigate opens an address in a new browser without asking whether that is
// allowed, and returns why the browser has not done it.
func Navigate(ctx context.Context, o Options, address string) (refused string, err error) {
	s, err := open(ctx, o)
	if err != nil {
		return "", err
	}
	defer s.close()
	t, err := s.newTab(ctx)
	if err != nil {
		return "", err
	}
	var answer struct {
		Error string `json:"errorText"`
	}
	err = s.conn.call(ctx, t.session, "Page.navigate", map[string]any{"url": address}, &answer)
	return answer.Error, err
}
