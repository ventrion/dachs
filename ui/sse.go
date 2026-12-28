package ui

import (
	"encoding/json/jsontext"
	"errors"
	"io"
	"mime"
	"net/http"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Read decodes the JSON body of a POST request into v. Its errors are meant for
// [Options.Fail].
func (o *Options) Read(w http.ResponseWriter, r *http.Request, v any) error {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		return Refuse(http.StatusMethodNotAllowed, "Use POST.")
	}
	// Other types can be sent by any web site without the browser asking first.
	if t, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); t != "application/json" {
		return Refuse(http.StatusUnsupportedMediaType, "The content type has to be application/json.")
	}
	limit := o.MaxBytes
	if limit <= 0 {
		limit = 32 << 20
	}
	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, limit))
	if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
		return Refuse(http.StatusRequestEntityTooLarge, "The request is larger than %d bytes.", limit)
	} else if err != nil {
		return Refuse(http.StatusBadRequest, "The request could not be read.")
	}
	if err := jsonx.Unmarshal(data, v, jsontext.AllowDuplicateNames(false)); err != nil {
		if e, ok := errors.AsType[*Error](err); ok {
			return e
		}
		return Refuse(http.StatusBadRequest, "The request is malformed: %v", err)
	}
	return nil
}

// WriteJSON answers a request with v.
func WriteJSON(w http.ResponseWriter, status int, v any) {
	data, err := jsonx.Marshal(v)
	if err != nil {
		status, data = http.StatusInternalServerError, []byte(`{"error":"The answer could not be encoded."}`)
	}
	h := w.Header()
	h.Set("Content-Type", "application/json")
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	w.Write(data)
}

// writeTimeout is how long a client may take to accept an event.
const writeTimeout = time.Minute

// SSE sends server-sent events. Every event is flushed.
type SSE struct {
	w      http.ResponseWriter
	rc     *http.ResponseController
	detach bool
	quit   chan struct{}
	done   sync.WaitGroup

	mu   sync.Mutex
	last time.Time // when something was sent
	err  error
}

// SSE starts a response made of server-sent events. Set further headers before.
// Close it when the handler returns.
func (o *Options) SSE(w http.ResponseWriter) *SSE {
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache, no-transform")
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("X-Accel-Buffering", "no") // nginx would hold events back
	s := &SSE{w: w, rc: http.NewResponseController(w), detach: o.Detach, quit: make(chan struct{})}
	w.WriteHeader(http.StatusOK)
	s.write(nil)

	every := o.KeepAlive
	if every == 0 {
		every = 15 * time.Second
	}
	if every > 0 {
		s.done.Go(func() { s.keepAlive(every) })
	}
	return s
}

func (s *SSE) keepAlive(every time.Duration) {
	t := time.NewTimer(every)
	defer t.Stop()
	for {
		select {
		case <-s.quit:
			return
		case <-t.C:
		}
		s.mu.Lock()
		if time.Since(s.last) >= every {
			s.write([]byte(": keepalive\n\n"))
		}
		t.Reset(every - time.Since(s.last))
		s.mu.Unlock()
	}
}

// write sends data and flushes it. The caller holds mu, or is the only one that
// knows s.
func (s *SSE) write(data []byte) {
	s.last = time.Now()
	if s.err != nil {
		return
	}
	// A client that does not read must not block the run for ever. Not every
	// ResponseWriter supports deadlines or needs flushing.
	s.rc.SetWriteDeadline(s.last.Add(writeTimeout))
	if len(data) > 0 {
		_, s.err = s.w.Write(data)
	}
	if err := s.rc.Flush(); s.err == nil && !errors.Is(err, http.ErrNotSupported) {
		s.err = err
	}
}

// Send sends v as JSON. An error means that the client has gone, or that v
// cannot be encoded. With Options.Detach the first is not an error.
func (s *SSE) Send(v any) error {
	data, err := jsonx.Marshal(v)
	if err != nil {
		return err
	}
	return s.SendRaw(string(data))
}

// SendRaw sends data, which must not contain line breaks.
func (s *SSE) SendRaw(data string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.write([]byte("data: " + data + "\n\n"))
	if s.detach {
		return nil
	}
	return s.err
}

// Close ends the stream.
func (s *SSE) Close() {
	close(s.quit)
	s.done.Wait()
	s.rc.SetWriteDeadline(time.Time{}) // the connection may serve further requests
}
