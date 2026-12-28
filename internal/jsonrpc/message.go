// Package jsonrpc has the messages of JSON-RPC 2.0, and connections over which
// both sides send requests, one message per line. The Agent Client Protocol
// uses them over the stdin and stdout of a program.
package jsonrpc

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Codes of errors that all protocols share.
const (
	CodeParse          = -32700 // not JSON
	CodeInvalidRequest = -32600
	CodeUnknownMethod  = -32601
	CodeInvalidParams  = -32602
	CodeInternal       = -32603
	CodeCancelled      = -32800 // of the Language Server Protocol and those that follow it
)

// Error is an error that is sent to the other side, or comes from there.
type Error struct {
	Code    int            `json:"code"`
	Message string         `json:"message"`
	Data    jsontext.Value `json:"data,omitzero"`
}

// Error implements error.
func (e *Error) Error() string { return fmt.Sprintf("%s (code %d)", e.Message, e.Code) }

// Errorf returns an [*Error].
func Errorf(code int, format string, args ...any) *Error {
	return &Error{Code: code, Message: fmt.Sprintf(format, args...)}
}

// With returns a copy of e with data for programs.
func (e *Error) With(data any) *Error {
	c := *e
	c.Data = jsonx.MustMarshal(data)
	return &c
}

// AsError returns the error to send for err. What is not an [*Error] stays here,
// since it may contain things that are not meant for others.
func AsError(err error) *Error {
	if e, ok := errors.AsType[*Error](err); ok {
		return e
	}
	if errors.Is(err, context.Canceled) {
		return Errorf(CodeCancelled, "Request cancelled")
	}
	return Errorf(CodeInternal, "Internal error")
}

// Message is a request if it has a method and an ID, a notification if it only
// has a method, and otherwise a response.
type Message struct {
	Version string         `json:"jsonrpc"`
	ID      jsontext.Value `json:"id,omitzero"`
	Method  string         `json:"method,omitzero"`
	Params  jsontext.Value `json:"params,omitzero"`
	Result  jsontext.Value `json:"result,omitzero"`
	Error   *Error         `json:"error,omitzero"`
}

// Parse decodes a message. If the error is not nil it is the answer to send, with
// the ID of the message that is returned.
func Parse(data []byte) (*Message, *Error) {
	none := &Message{ID: jsontext.Value("null")}
	value := jsontext.Value(bytes.TrimSpace(data))
	if !value.IsValid(jsontext.AllowInvalidUTF8(true)) {
		return none, Errorf(CodeParse, "Parse error")
	}
	if value.Kind() != '{' {
		return none, Errorf(CodeInvalidRequest, "Invalid request: not an object")
	}
	m := &Message{}
	if err := jsonx.Unmarshal(value, m, jsontext.AllowDuplicateNames(false)); err != nil {
		return none, Errorf(CodeInvalidRequest, "Invalid request: %v", err)
	}
	switch m.ID.Kind() {
	case jsontext.KindInvalid, '"', '0', 'n':
	default:
		return none, Errorf(CodeInvalidRequest, "Invalid request: an ID is a string or a number")
	}
	if m.Version != "2.0" {
		if m.ID == nil || m.Method == "" { // the ID of a response is one of ours
			m = none
		}
		return m, Errorf(CodeInvalidRequest, "Invalid request: not JSON-RPC 2.0")
	}
	return m, nil
}

// Decode reads the parameters into v. Missing ones are like an empty object.
func (m *Message) Decode(v any) error {
	params := m.Params
	if k := params.Kind(); k == jsontext.KindInvalid || k == 'n' {
		params = jsontext.Value("{}")
	}
	if err := jsonx.Unmarshal(params, v); err != nil {
		return Errorf(CodeInvalidParams, "Invalid params: %v", err)
	}
	return nil
}

// Respond returns the response to the request with an ID.
func Respond(id jsontext.Value, result any, err error) *Message {
	m := &Message{Version: "2.0", ID: id}
	if err == nil {
		m.Result, err = jsonx.Marshal(result)
	}
	if err != nil {
		m.Result, m.Error = nil, AsError(err)
	}
	return m
}
