package bedrock

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
)

// frame is a message in the format application/vnd.amazon.eventstream, which
// is specified at https://smithy.io/2.0/aws/amazon-eventstream.html.
type frame struct {
	kind    string // event, exception, or error if it is not one of the documented exceptions
	name    string // the type of the event or exception, or the error code
	message string // only of errors
	payload []byte
}

// readFrame reads the next frame. It returns io.EOF only between two frames.
func readFrame(r io.Reader) (frame, error) {
	var prelude [12]byte // length of the frame, length of its headers, checksum of both
	if _, err := io.ReadFull(r, prelude[:]); err != nil {
		return frame{}, err
	}
	size, headers := int64(binary.BigEndian.Uint32(prelude[0:])), int64(binary.BigEndian.Uint32(prelude[4:]))
	if crc32.ChecksumIEEE(prelude[:8]) != binary.BigEndian.Uint32(prelude[8:]) {
		return frame{}, errors.New("event stream: the checksum of a prelude is wrong")
	}
	const overhead = 12 + 4 // prelude and trailing checksum
	if size < overhead+headers {
		return frame{}, errors.New("event stream: a frame is shorter than its headers")
	}
	rest, err := io.ReadAll(io.LimitReader(r, size-12)) // grows with what arrives, not with what was announced
	if err != nil {
		return frame{}, err
	}
	if int64(len(rest)) < size-12 {
		return frame{}, io.ErrUnexpectedEOF
	}
	body, sum := rest[:len(rest)-4], binary.BigEndian.Uint32(rest[len(rest)-4:])
	if crc32.Update(crc32.ChecksumIEEE(prelude[:]), crc32.IEEETable, body) != sum {
		return frame{}, errors.New("event stream: the checksum of a frame is wrong")
	}
	f := frame{payload: body[headers:]}
	return f, f.readHeaders(body[:headers])
}

func (f *frame) readHeaders(b []byte) error {
	next := func(n int) []byte { // nil if there are fewer bytes
		if n > len(b) {
			b = nil
			return nil
		}
		v := b[:n:n]
		b = b[n:]
		return v
	}
	// The sizes of the types true, false, byte, short, integer, long, byte
	// array, string, timestamp and UUID; -1 stands for a length of two bytes in
	// front of the value.
	sizes := [...]int{0, 0, 1, 2, 4, 8, -1, -1, 8, 16}
	const text = 7
	for len(b) > 0 {
		name := next(int(next(1)[0]))
		kind := next(1)
		if kind == nil || int(kind[0]) >= len(sizes) {
			return errors.New("event stream: malformed header")
		}
		size := sizes[kind[0]]
		if size < 0 {
			prefix := next(2)
			if prefix == nil {
				return errors.New("event stream: malformed header")
			}
			size = int(binary.BigEndian.Uint16(prefix))
		}
		value := next(size)
		if value == nil {
			return fmt.Errorf("event stream: header %s is cut off", name)
		}
		if kind[0] != text {
			continue
		}
		switch string(name) {
		case ":message-type":
			f.kind = string(value)
		case ":event-type", ":exception-type", ":error-code":
			f.name = string(value)
		case ":error-message":
			f.message = string(value)
		}
	}
	return nil
}
