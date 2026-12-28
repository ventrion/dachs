// Package jsonx fixes one JSON dialect for the whole module, so that the
// schemas shown to a model, the arguments decoded from it and the values sent
// back to it always agree.
//
// The dialect is encoding/json/v2 with three choices made explicit: durations
// are Go duration strings ("1m30s"), map keys are written in sorted order, and
// input produced by a model is read leniently (duplicate names and invalid
// UTF-8 do not fail a whole response).
package jsonx

import (
	"encoding/json/jsontext"
	json "encoding/json/v2"
	"fmt"
	"io"
	"time"
)

var marshalers = json.MarshalToFunc(func(enc *jsontext.Encoder, d time.Duration) error {
	return enc.WriteToken(jsontext.String(d.String()))
})

var unmarshalers = json.UnmarshalFromFunc(func(dec *jsontext.Decoder, d *time.Duration) error {
	tok, err := dec.ReadToken()
	if err != nil {
		return err
	}
	if tok.Kind() != '"' {
		return fmt.Errorf("expected a duration string such as \"1m30s\"")
	}
	v, err := time.ParseDuration(tok.String())
	if err != nil {
		return err
	}
	*d = v
	return nil
})

// Encode and Decode are the options of the dialect.
var (
	Encode = json.JoinOptions(json.WithMarshalers(marshalers), json.Deterministic(true), jsontext.AllowInvalidUTF8(true))
	Decode = json.JoinOptions(json.WithUnmarshalers(unmarshalers), jsontext.AllowInvalidUTF8(true), jsontext.AllowDuplicateNames(true))
)

// Strict refuses names that the destination does not have.
var Strict = json.RejectUnknownMembers(true)

// Marshal encodes v.
func Marshal(v any, opts ...json.Options) ([]byte, error) {
	return json.Marshal(v, append([]json.Options{Encode}, opts...)...)
}

// MustMarshal encodes a value that is known to be encodable.
func MustMarshal(v any) []byte {
	b, err := Marshal(v)
	if err != nil {
		panic("jsonx: " + err.Error())
	}
	return b
}

// Unmarshal decodes data into v.
func Unmarshal(data []byte, v any, opts ...json.Options) error {
	return json.Unmarshal(data, v, append([]json.Options{Decode}, opts...)...)
}

// Read decodes a single JSON value from r into v.
func Read(r io.Reader, v any) error { return json.UnmarshalRead(r, v, Decode) }

// Convert re-encodes from into to, which is how loosely typed data (a decoded
// spec, a provider option map) becomes a struct.
func Convert(from, to any) error {
	b, err := Marshal(from)
	if err != nil {
		return err
	}
	return Unmarshal(b, to)
}
