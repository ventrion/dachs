package bedrock

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"hash/crc32"
	"io"
	"slices"
	"strings"
	"testing"
)

// encodeFrame builds a frame with string headers, given as name and value in turn.
func encodeFrame(payload string, headers ...string) []byte {
	var h []byte
	for pair := range slices.Chunk(headers, 2) {
		h = append(append(h, byte(len(pair[0]))), pair[0]...)
		h = append(binary.BigEndian.AppendUint16(append(h, 7), uint16(len(pair[1]))), pair[1]...)
	}
	b := binary.BigEndian.AppendUint32(nil, uint32(16+len(h)+len(payload)))
	b = binary.BigEndian.AppendUint32(b, uint32(len(h)))
	b = binary.BigEndian.AppendUint32(b, crc32.ChecksumIEEE(b))
	b = append(append(b, h...), payload...)
	return binary.BigEndian.AppendUint32(b, crc32.ChecksumIEEE(b))
}

func TestReadFrame(t *testing.T) {
	stream := append(encodeFrame(`{"a":1}`, ":message-type", "event", ":event-type", "messageStart"), encodeFrame("", ":message-type", "error", ":error-code", "x", ":error-message", "y")...)
	r := bytes.NewReader(stream)
	if f, err := readFrame(r); err != nil || f.kind != "event" || f.name != "messageStart" || string(f.payload) != `{"a":1}` {
		t.Error(f, err)
	}
	if f, err := readFrame(r); err != nil || f.kind != "error" || f.name != "x" || f.message != "y" || len(f.payload) != 0 {
		t.Error(f, err)
	}
	if _, err := readFrame(r); err != io.EOF {
		t.Error(err)
	}
	if _, err := readFrame(bytes.NewReader(stream[:40])); err != io.ErrUnexpectedEOF {
		t.Error(err)
	}
	for _, i := range []int{3, 9, 15, 60} {
		broken := bytes.Clone(stream)
		broken[i] ^= 1
		if _, err := readFrame(bytes.NewReader(broken)); err == nil || !strings.Contains(err.Error(), "checksum") {
			t.Errorf("byte %d: %v", i, err)
		}
	}
}

func TestReadFrameHeaderTypes(t *testing.T) {
	// A header of every type, followed by one that matters.
	var h []byte
	for kind, value := range []string{"", "", "01", "0102", "01020304", "0102030405060708", "0002aabb", "000161", "0102030405060708", "000102030405060708090a0b0c0d0e0f"} {
		v, _ := hex.DecodeString(value)
		h = append(append(h, 1, 'a'+byte(kind), byte(kind)), v...)
	}
	h = append(h, "\x0d:message-type\x07\x00\x05event"...)
	var f frame
	if err := f.readHeaders(h); err != nil || f.kind != "event" {
		t.Error(f, err)
	}
	for n := range h {
		_ = new(frame).readHeaders(h[:n]) // must not panic
	}
	if err := f.readHeaders([]byte("\x01a\x0a")); err == nil {
		t.Error("an unknown type was accepted")
	}
}
