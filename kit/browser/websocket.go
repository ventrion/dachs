package browser

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
)

// websocket is the client side of a WebSocket (RFC 6455), as far as it takes
// to talk to a browser: it reads messages of any kind and writes text.
type websocket struct {
	in   *bufio.Reader
	conn io.ReadWriteCloser
	mu   sync.Mutex // for writing: a ping is answered while something else is written
}

// The kinds of frames.
const (
	frameContinuation = 0
	frameText         = 1
	frameBinary       = 2
	frameClose        = 8
	framePing         = 9
	framePong         = 10
)

// dial opens a WebSocket at a ws or wss address.
func dial(ctx context.Context, address string) (*websocket, error) {
	address, ok := strings.CutPrefix(address, "ws")
	if !ok {
		return nil, errors.New("not the address of a WebSocket")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http"+address, nil)
	if err != nil {
		return nil, err
	}
	nonce := make([]byte, 16)
	rand.Read(nonce)
	key := base64.StdEncoding.EncodeToString(nonce)
	req.Header = http.Header{"Connection": {"Upgrade"}, "Upgrade": {"websocket"}, "Sec-Websocket-Version": {"13"}, "Sec-Websocket-Key": {key}}
	var protocols http.Protocols
	protocols.SetHTTP1(true)
	client := http.Client{
		Transport:     &http.Transport{Protocols: &protocols, DisableKeepAlives: true, Proxy: http.ProxyFromEnvironment},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	conn, ok := resp.Body.(io.ReadWriteCloser)
	if resp.StatusCode != http.StatusSwitchingProtocols || !ok || resp.Header.Get("Sec-Websocket-Accept") != base64.StdEncoding.EncodeToString(sum[:]) {
		resp.Body.Close()
		return nil, fmt.Errorf("the server does not open a WebSocket (HTTP status %d)", resp.StatusCode)
	}
	return &websocket{in: bufio.NewReaderSize(conn, 64<<10), conn: conn}, nil
}

func (w *websocket) read() ([]byte, error) {
	var data []byte
	started := false
	for {
		var head [2]byte
		if _, err := io.ReadFull(w.in, head[:]); err != nil {
			return nil, err
		}
		last, kind, size := head[0]&0x80 != 0, head[0]&0x0f, uint64(head[1])
		control := kind >= frameClose
		switch {
		case head[0]&0x70 != 0, head[1]&0x80 != 0, control && (!last || size > 125):
			return nil, errors.New("the browser has sent a malformed WebSocket frame")
		case size == 126:
			var b [2]byte
			if _, err := io.ReadFull(w.in, b[:]); err != nil {
				return nil, err
			}
			size = uint64(binary.BigEndian.Uint16(b[:]))
		case size == 127:
			var b [8]byte
			if _, err := io.ReadFull(w.in, b[:]); err != nil {
				return nil, err
			}
			size = binary.BigEndian.Uint64(b[:])
		}
		if size > maxMessage || len(data)+int(size) > maxMessage {
			return nil, errTooLarge
		}
		start := len(data)
		data = append(data, make([]byte, size)...)
		if _, err := io.ReadFull(w.in, data[start:]); err != nil {
			return nil, err
		}
		switch kind {
		case framePing, framePong, frameClose:
			payload := data[start:]
			data = data[:start:start]
			if kind == frameClose {
				w.send(frameClose, payload[:min(len(payload), 2)])
				return nil, io.EOF
			}
			if kind == framePing {
				if err := w.send(framePong, payload); err != nil {
					return nil, err
				}
			}
			continue
		case frameContinuation:
			if !started {
				return nil, errors.New("the browser has continued a message that it has not started")
			}
		case frameText, frameBinary:
			if started {
				return nil, errors.New("the browser has started a message before the last one was complete")
			}
			started = true
		default:
			return nil, fmt.Errorf("the browser has sent a WebSocket frame of the unknown kind %d", kind)
		}
		if last {
			return data, nil
		}
	}
}

func (w *websocket) write(data []byte) error { return w.send(frameText, data) }

// send writes one frame. What a client sends has to be masked.
func (w *websocket) send(kind byte, data []byte) error {
	frame := []byte{0x80 | kind}
	switch n := len(data); {
	case n < 126:
		frame = append(frame, 0x80|byte(n))
	case n < 1<<16:
		frame = binary.BigEndian.AppendUint16(append(frame, 0x80|126), uint16(n))
	default:
		frame = binary.BigEndian.AppendUint64(append(frame, 0x80|127), uint64(n))
	}
	var mask [4]byte
	rand.Read(mask[:])
	frame = append(frame, mask[:]...)
	for i, b := range data {
		frame = append(frame, b^mask[i%4])
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	_, err := w.conn.Write(frame)
	return err
}

func (w *websocket) close() error { return w.conn.Close() }
