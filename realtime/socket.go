package realtime

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"sync"
	"time"

	"github.com/coder/websocket"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

const (
	setupTimeout = 30 * time.Second
	writeTimeout = 30 * time.Second
	pingEvery    = 20 * time.Second
	pingTimeout  = time.Minute
	closeTimeout = time.Second
	// unsureFor is how long it can take until a provider says what it makes of
	// the last message or the last speech.
	unsureFor = time.Second
	// renewBefore is how long before the end of a connection the session begins
	// to look for a pause in which it can be replaced.
	renewBefore = 5 * time.Minute
	// maxMessage is far more than providers send at once.
	maxMessage = 32 << 20
)

// socket is a WebSocket whose messages are JSON.
type socket struct {
	ws     *websocket.Conn
	client *httpx.Client
	name   string // of the model
	// incoming are the messages. Receiving must not be tied to a context of its
	// own, because the WebSocket is closed when that ends.
	incoming chan []byte

	ctx   context.Context // ends when the socket is closed
	abort context.CancelCauseFunc
	once  sync.Once
	wg    sync.WaitGroup
}

// dial connects to a URL. The headers are added to those of the client.
func dial(ctx context.Context, c *httpx.Client, target string, query url.Values, h http.Header, model string) (*socket, error) {
	if len(query) > 0 {
		target += "?" + query.Encode()
	}
	r, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", c.Provider, err)
	}
	r.Header.Set("User-Agent", httpx.UserAgent)
	maps.Copy(r.Header, c.Header)
	maps.Copy(r.Header, h)
	if err := c.Authorize(ctx, r, nil); err != nil {
		return nil, fmt.Errorf("%s: %w", c.Provider, err)
	}
	ws, resp, err := websocket.Dial(ctx, r.URL.String(), &websocket.DialOptions{HTTPClient: httpx.Guard(cmp.Or(c.HTTP, http.DefaultClient)), HTTPHeader: r.Header})
	if err != nil {
		if errors.Is(err, websocket.ErrBadStatus) {
			body, _ := io.ReadAll(resp.Body)
			return nil, c.Error(resp.StatusCode, resp.Header, body, model)
		}
		if u, ok := errors.AsType[*url.Error](err); ok {
			err = u.Err // the URL can contain a key
		}
		return nil, fmt.Errorf("%s: %w", c.Provider, err)
	}
	ws.SetReadLimit(maxMessage)
	s := &socket{ws: ws, client: c, name: model, incoming: make(chan []byte)}
	s.ctx, s.abort = context.WithCancelCause(context.Background())
	s.wg.Go(s.read)
	return s, nil
}

func (s *socket) read() {
	for {
		_, data, err := s.ws.Read(s.ctx)
		if err != nil {
			if errors.Is(err, io.EOF) { // without saying goodbye, or else it would mean that they have hung up
				err = io.ErrUnexpectedEOF
			}
			if _, closed := errors.AsType[websocket.CloseError](err); !closed {
				err = fmt.Errorf("%s: %w", s.client.Provider, err)
			}
			s.abort(err)
			return
		}
		select {
		case s.incoming <- data:
		case <-s.ctx.Done():
			return
		}
	}
}

// keepAlive notices when the other side is gone. beat, if it is set, does what
// else the provider needs to keep the conversation open.
func (s *socket) keepAlive(beat func(ctx context.Context)) {
	s.wg.Go(func() {
		tick := time.NewTicker(pingEvery)
		defer tick.Stop()
		for {
			select {
			case <-s.ctx.Done():
				return
			case <-tick.C:
			}
			ctx, cancel := context.WithTimeout(s.ctx, pingTimeout)
			err := s.ws.Ping(ctx)
			silent := ctx.Err() != nil
			cancel()
			if err != nil {
				if silent { // otherwise read knows better what has happened
					s.abort(fmt.Errorf("%s: no sign of life for %v", s.client.Provider, pingTimeout))
				}
				return
			}
			if beat != nil {
				beat(s.ctx)
			}
		}
	})
}

func (s *socket) send(ctx context.Context, v any) error {
	data, err := jsonx.Marshal(v)
	if err != nil {
		return fmt.Errorf("%s: %w: %w", s.client.Provider, llm.ErrInvalidRequest, err)
	}
	ctx, cancel := context.WithTimeout(ctx, writeTimeout)
	defer cancel()
	if err := s.ws.Write(ctx, websocket.MessageText, data); err != nil {
		return fmt.Errorf("%s: %w", s.client.Provider, err)
	}
	return nil
}

func (s *socket) receive(ctx context.Context) ([]byte, error) {
	select {
	case data := <-s.incoming:
		return data, nil
	case <-s.ctx.Done():
		return nil, context.Cause(s.ctx)
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// closed reports whether an error of receive says that the other side has ended
// the conversation in good order.
func closed(err error) bool {
	c, ok := errors.AsType[websocket.CloseError](err)
	return ok && (c.Code == websocket.StatusNormalClosure || c.Code == websocket.StatusGoingAway)
}

// refused turns an error of receive during the setup into one with a kind.
// There, a closed connection is how some providers reject a request.
func (s *socket) refused(err error) error {
	c, ok := errors.AsType[websocket.CloseError](err)
	if !ok {
		return err
	}
	e := &llm.APIError{Provider: s.client.Provider, Model: s.name, Code: fmt.Sprint(int(c.Code)), Message: c.Reason, Kind: llm.ErrOverloaded}
	if c.Code == websocket.StatusInvalidFramePayloadData || c.Code == websocket.StatusPolicyViolation {
		e.Kind = llm.ErrInvalidRequest
	}
	if s.client.Classify != nil {
		s.client.Classify(e)
	}
	return e
}

// Close says goodbye, but does not wait long for an answer.
func (s *socket) Close() error {
	s.once.Do(func() {
		timer := time.AfterFunc(closeTimeout, func() { s.abort(io.ErrClosedPipe) })
		s.ws.Close(websocket.StatusNormalClosure, "")
		timer.Stop()
		s.abort(io.ErrClosedPipe)
		s.ws.CloseNow()
		s.wg.Wait()
	})
	return nil
}

// unreadable reports a message that cannot be read. The conversation goes on.
func (s *socket) unreadable(data []byte, err error) *Signal {
	return &Signal{Kind: Problem, Err: &llm.APIError{Provider: s.client.Provider, Model: s.name, Kind: llm.ErrBadResponse,
		Message: err.Error(), Body: bytes.Clone(data[:min(len(data), 4096)])}}
}
