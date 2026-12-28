package llm

import (
	"encoding/json/jsontext"
	"fmt"
	"reflect"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Parts, contents and messages are encoded as objects whose "kind" member
// names the type.

var partKinds = map[string]func() any{
	"system":        func() any { return new(SystemPart) },
	"user":          func() any { return new(UserPart) },
	"tool_result":   func() any { return new(ToolResultPart) },
	"retry":         func() any { return new(RetryPart) },
	"context":       func() any { return new(ContextPart) },
	"text":          func() any { return new(TextPart) },
	"thinking":      func() any { return new(ThinkingPart) },
	"tool_call":     func() any { return new(ToolCallPart) },
	"native_call":   func() any { return new(NativeCallPart) },
	"native_result": func() any { return new(NativeResultPart) },
	"file":          func() any { return new(FilePart) },
	"speech":        func() any { return new(SpeechPart) },
	"compaction":    func() any { return new(CompactionPart) },
}

var contentKinds = map[string]func() any{
	"text":        func() any { return new(textContent) },
	"file":        func() any { return new(File) },
	"cache_point": func() any { return new(CachePoint) },
}

type textContent struct {
	Text Text `json:"text"`
}

var kindNames = func() map[reflect.Type]string {
	names := map[reflect.Type]string{}
	for _, kinds := range []map[string]func() any{partKinds, contentKinds} {
		for name, make := range kinds {
			names[reflect.TypeOf(make())] = name
		}
	}
	return names
}()

// encodeKind encodes v, a pointer to a struct, with its kind as the first member.
func encodeKind(kind string, v any) (jsontext.Value, error) {
	body, err := jsonx.Marshal(v)
	if err != nil {
		return nil, err
	}
	out := append([]byte(`{"kind":"`), kind...)
	out = append(out, '"')
	if string(body) != "{}" {
		out = append(out, ',')
	}
	return append(out, body[1:]...), nil
}

func encodeAll[T any](items []T) ([]jsontext.Value, error) {
	out := make([]jsontext.Value, len(items))
	for i, item := range items {
		var v any = item
		switch c := v.(type) {
		case Text:
			v = &textContent{c}
		case CachePoint:
			v = &c
		}
		kind, ok := kindNames[reflect.TypeOf(v)]
		if !ok {
			return nil, fmt.Errorf("llm: cannot encode %T", item)
		}
		var err error
		if out[i], err = encodeKind(kind, v); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func decodeAll[T any](items []jsontext.Value, kinds map[string]func() any) ([]T, error) {
	out := make([]T, len(items))
	for i, raw := range items {
		var head struct {
			Kind string `json:"kind"`
		}
		if err := jsonx.Unmarshal(raw, &head); err != nil {
			return nil, err
		}
		make, ok := kinds[head.Kind]
		if !ok {
			return nil, fmt.Errorf("llm: unknown kind %q", head.Kind)
		}
		v := make()
		if err := jsonx.Unmarshal(raw, v); err != nil {
			return nil, fmt.Errorf("llm: %s: %w", head.Kind, err)
		}
		switch c := v.(type) {
		case *textContent:
			v = c.Text
		case *CachePoint:
			v = *c
		}
		if out[i], ok = v.(T); !ok {
			return nil, fmt.Errorf("llm: a %s part does not belong in this message", head.Kind)
		}
	}
	return out, nil
}

type (
	plainRequest  Request
	plainResponse Response
	plainUserPart UserPart

	requestJSON struct {
		*plainRequest
		Parts []jsontext.Value `json:"parts"`
	}
	responseJSON struct {
		*plainResponse
		Parts []jsontext.Value `json:"parts"`
	}
	userPartJSON struct {
		*plainUserPart
		Content []jsontext.Value `json:"content"`
	}
)

// MarshalJSON implements json.Marshaler.
func (r *Request) MarshalJSON() ([]byte, error) {
	parts, err := encodeAll(r.Parts)
	if err != nil {
		return nil, err
	}
	return jsonx.Marshal(requestJSON{(*plainRequest)(r), parts})
}

// UnmarshalJSON implements json.Unmarshaler.
func (r *Request) UnmarshalJSON(data []byte) error {
	aux := requestJSON{plainRequest: (*plainRequest)(r)}
	if err := jsonx.Unmarshal(data, &aux); err != nil {
		return err
	}
	var err error
	r.Parts, err = decodeAll[RequestPart](aux.Parts, partKinds)
	return err
}

// MarshalJSON implements json.Marshaler.
func (r *Response) MarshalJSON() ([]byte, error) {
	parts, err := encodeAll(r.Parts)
	if err != nil {
		return nil, err
	}
	return jsonx.Marshal(responseJSON{(*plainResponse)(r), parts})
}

// UnmarshalJSON implements json.Unmarshaler.
func (r *Response) UnmarshalJSON(data []byte) error {
	aux := responseJSON{plainResponse: (*plainResponse)(r)}
	if err := jsonx.Unmarshal(data, &aux); err != nil {
		return err
	}
	var err error
	r.Parts, err = decodeAll[ResponsePart](aux.Parts, partKinds)
	return err
}

// MarshalJSON implements json.Marshaler.
func (p *UserPart) MarshalJSON() ([]byte, error) {
	content, err := encodeAll(p.Content)
	if err != nil {
		return nil, err
	}
	return jsonx.Marshal(userPartJSON{(*plainUserPart)(p), content})
}

// UnmarshalJSON implements json.Unmarshaler.
func (p *UserPart) UnmarshalJSON(data []byte) error {
	aux := userPartJSON{plainUserPart: (*plainUserPart)(p)}
	if err := jsonx.Unmarshal(data, &aux); err != nil {
		return err
	}
	var err error
	p.Content, err = decodeAll[Content](aux.Content, contentKinds)
	return err
}

// MarshalJSON implements json.Marshaler.
func (h History) MarshalJSON() ([]byte, error) {
	out := make([]jsontext.Value, len(h))
	for i, m := range h {
		kind := "request"
		if _, ok := m.(*Response); ok {
			kind = "response"
		}
		var err error
		if out[i], err = encodeKind(kind, m); err != nil {
			return nil, err
		}
	}
	return jsonx.Marshal(out)
}

// UnmarshalJSON implements json.Unmarshaler.
func (h *History) UnmarshalJSON(data []byte) error {
	var raw []jsontext.Value
	if err := jsonx.Unmarshal(data, &raw); err != nil {
		return err
	}
	list, err := decodeAll[Message](raw, map[string]func() any{
		"request":  func() any { return new(Request) },
		"response": func() any { return new(Response) },
	})
	*h = list
	return err
}
