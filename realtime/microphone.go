package realtime

import (
	"context"
	"io"
	"slices"
	"sync"
	"time"
)

// maxHeld is how much of what the person says while there is no connection is
// sent afterwards.
const maxHeld = 10 * time.Second

// maxKept is how much of a turn of the person can be in the history as audio.
const maxKept = 10 * time.Minute

// microphone passes on what the person says.
type microphone struct {
	ctx    context.Context
	cancel context.CancelFunc

	// sending is full while audio is sent, which keeps its order. That can take
	// long, so the session must not wait for it.
	sending chan struct{}

	mu      sync.Mutex
	ended   bool
	conn    Conn   // nil while there is no connection
	held    []byte // what was said in the meantime
	format  Format
	convert *converter

	// For Options.KeepAudio: the audio since the last turn, and where in the
	// audio of this connection it begins.
	keep  bool
	kept  []byte
	begin int
}

// use sends the audio to conn from now on, or keeps it if conn is nil. What has
// been kept goes there with the next call of flush or Write.
func (m *microphone) use(conn Conn) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.convert != nil { // the rest of a sample can still come
		m.held = append(m.convert.rest, m.held...)
	}
	m.conn, m.convert, m.kept, m.begin = conn, nil, nil, 0
	if conn != nil {
		if hears, _, ok := conn.Formats(); ok {
			m.convert = newConverter(m.format, hears)
		}
	}
}

func (m *microphone) end() {
	m.cancel() // what is being written
	m.mu.Lock()
	defer m.mu.Unlock()
	m.conn, m.ended = nil, true
}

func (m *microphone) flush() {
	m.sending <- struct{}{}
	defer func() { <-m.sending }()
	m.send(nil)
}

func (m *microphone) Write(b []byte) (int, error) {
	m.sending <- struct{}{}
	defer func() { <-m.sending }()
	switch err := m.send(b); {
	case unusable(err):
		return 0, err
	case err != nil && m.ctx.Err() != nil:
		return 0, io.ErrClosedPipe
	}
	// If the connection is lost, the session finds out when it receives.
	return len(b), nil
}

func (m *microphone) send(b []byte) error {
	conn, audio, piece, err := m.next(b)
	if err != nil || len(audio) == 0 {
		return err
	}
	for a := range slices.Chunk(audio, piece) {
		if err := conn.Audio(m.ctx, a); err != nil {
			return err
		}
	}
	return nil
}

// next returns what has to be sent now that the person has said b, and in
// pieces of which size.
func (m *microphone) next(b []byte) (conn Conn, audio []byte, piece int, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	switch {
	case m.ended:
		return nil, nil, 0, io.ErrClosedPipe
	case m.conn == nil:
		m.held = append(m.held, b...)
		if spare := len(m.held) - m.format.Bytes(maxHeld); spare > 0 {
			m.held = append([]byte(nil), m.held[spare+spare%m.format.width():]...)
		}
		return nil, nil, 0, nil
	case m.convert == nil && len(b) == 0:
		return nil, nil, 0, nil
	case m.convert == nil:
		return nil, nil, 0, llmUnsupported("audio through the session, because it goes from the person to the provider directly")
	}
	some := len(m.held) > 0
	if some {
		b, m.held = append(m.held, b...), nil
	}
	if m.keep {
		if len(m.kept) > m.format.Bytes(maxKept) {
			m.forget(m.format.Bytes(time.Minute))
		}
		m.kept = append(m.kept, b...)
	}
	audio = m.convert.convert(b)
	if some {
		return m.conn, audio, m.convert.to.Bytes(maxRead), nil
	}
	return m.conn, audio, max(1, len(audio)), nil
}

// take returns the audio between two points of the connection's audio, and
// forgets everything before the second. If end is zero, it is now.
func (m *microphone) take(start, end time.Duration) []byte {
	m.mu.Lock()
	defer m.mu.Unlock()
	to := len(m.kept)
	if end > 0 {
		to = max(0, min(to, m.format.Bytes(end)-m.begin))
	}
	from := max(0, min(to, m.format.Bytes(start)-m.begin))
	audio := append([]byte(nil), m.kept[from:to]...)
	m.forget(to)
	return audio
}

// quiet forgets audio in which nobody speaks, except for the last second,
// because speech is noticed a little late.
func (m *microphone) quiet() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if spare := len(m.kept) - m.format.Bytes(time.Second); spare > m.format.Bytes(10*time.Second) {
		m.forget(spare)
	}
}

func (m *microphone) forget(n int) {
	m.kept = append([]byte(nil), m.kept[n:]...)
	m.begin += n
}

// now is the position in the audio of the connection.
func (m *microphone) now() time.Duration {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.format.Duration(m.begin + len(m.kept))
}
