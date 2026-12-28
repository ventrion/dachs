package codemode

import (
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"math"
	"math/big"
	"strconv"
	"strings"

	"go.starlark.net/starlark"

	"github.com/ventrion/dachs/jsonschema"
)

// maxNesting is how deep values can be nested that go in or out of a program.
const maxNesting = 200

// encode appends a value as JSON.
func encode(b []byte, v starlark.Value, depth int) ([]byte, error) {
	if depth > maxNesting {
		return nil, fmt.Errorf("a value is nested more than %d levels deep, or contains itself", maxNesting)
	}
	switch v := v.(type) {
	case starlark.NoneType:
		return append(b, "null"...), nil
	case starlark.Bool:
		return strconv.AppendBool(b, bool(v)), nil
	case starlark.Int:
		return append(b, v.String()...), nil
	case starlark.Float:
		return encodeFloat(b, float64(v))
	case starlark.String:
		return encodeString(b, string(v))
	case *starlark.List:
		return encodeList(b, v, depth)
	case starlark.Tuple:
		return encodeList(b, v, depth)
	case *starlark.Set:
		return encodeList(b, v, depth)
	case *starlark.Dict:
		b = append(b, '{')
		first := true
		for k, x := range v.Entries() {
			if !first {
				b = append(b, ',')
			}
			first = false
			var err error
			if b, err = encodeKey(b, k); err != nil {
				return nil, err
			}
			b = append(b, ':')
			if b, err = encode(b, x, depth+1); err != nil {
				return nil, err
			}
		}
		return append(b, '}'), nil
	}
	return nil, fmt.Errorf("a value of type %s cannot be expressed as JSON", v.Type())
}

func encodeList(b []byte, list starlark.Iterable, depth int) ([]byte, error) {
	b = append(b, '[')
	it := list.Iterate()
	defer it.Done()
	for i, x := 0, starlark.Value(nil); it.Next(&x); i++ {
		if i > 0 {
			b = append(b, ',')
		}
		var err error
		if b, err = encode(b, x, depth+1); err != nil {
			return nil, err
		}
	}
	return append(b, ']'), nil
}

// encodeKey does with keys that are not strings what Python does.
func encodeKey(b []byte, k starlark.Value) ([]byte, error) {
	switch k := k.(type) {
	case starlark.String:
		return encodeString(b, string(k))
	case starlark.NoneType, starlark.Bool, starlark.Int, starlark.Float:
		text, err := encode(nil, k, 0)
		if err != nil {
			return nil, err
		}
		return encodeString(b, string(text))
	}
	return nil, fmt.Errorf("a dict with keys of type %s cannot be expressed as JSON", k.Type())
}

func encodeString(b []byte, s string) ([]byte, error) {
	return jsontext.AppendQuote(b, strings.ToValidUTF8(s, "\uFFFD")) // half a character is easily made
}

func encodeFloat(b []byte, f float64) ([]byte, error) {
	switch {
	case math.IsNaN(f) || math.IsInf(f, 0):
		return nil, fmt.Errorf("the number %v cannot be expressed as JSON", f)
	case f == math.Trunc(f) && math.Abs(f) < 1<<53: // so that 10/2 can be given to a function that wants an int
		return strconv.AppendInt(b, int64(f), 10), nil
	}
	return strconv.AppendFloat(b, f, 'g', -1, 64), nil
}

// decode returns the value of a JSON text.
func (m *meter) decode(text string) (starlark.Value, error) {
	if err := m.pay(len(text) / 4); err != nil {
		return nil, err
	}
	d := jsontext.NewDecoder(strings.NewReader(text))
	v, err := m.decodeNext(d)
	if err != nil {
		return nil, err
	}
	if _, err := d.ReadToken(); err == nil {
		return nil, errors.New("there is more after the end of the JSON value")
	}
	return v, nil
}

func (m *meter) decodeNext(d *jsontext.Decoder) (starlark.Value, error) {
	if d.StackDepth() > maxNesting {
		return nil, fmt.Errorf("a value is nested more than %d levels deep", maxNesting)
	}
	t, err := d.ReadToken()
	if err != nil {
		return nil, err
	}
	switch t.Kind() {
	case 't', 'f':
		return starlark.Bool(t.Bool()), nil
	case '"':
		return starlark.String(t.String()), nil
	case '0':
		return decodeNumber(t.String())
	case '[':
		var list []starlark.Value
		for d.PeekKind() != ']' {
			x, err := m.decodeNext(d)
			if err != nil {
				return nil, err
			}
			list = append(list, x)
		}
		_, err := d.ReadToken()
		return starlark.NewList(list), err
	case '{':
		dict := &starlark.Dict{}
		if err := m.made(dict); err != nil {
			return nil, err
		}
		for d.PeekKind() != '}' {
			k, err := d.ReadToken()
			if err != nil {
				return nil, err
			}
			name := starlark.String(k.String()) // the token is only valid until the next one
			if err := m.key(name); err != nil {
				return nil, err
			}
			x, err := m.decodeNext(d)
			if err != nil {
				return nil, err
			}
			if err := dict.SetKey(name, x); err != nil {
				return nil, err
			}
		}
		_, err := d.ReadToken()
		return dict, err
	}
	return starlark.None, nil
}

func decodeNumber(s string) (starlark.Value, error) {
	if !strings.ContainsAny(s, ".eE") {
		if i, err := strconv.ParseInt(s, 10, 64); err == nil {
			return starlark.MakeInt64(i), nil
		}
		if len(s) < maxIntBits/4 {
			if i, ok := new(big.Int).SetString(s, 10); ok {
				return starlark.MakeBigInt(i), nil
			}
		}
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return nil, fmt.Errorf("the number %.20s… is too large", s)
	}
	return starlark.Float(f), nil
}

// fromResult returns what a program gets for the text of a result. It depends on
// nothing else, since the text is all that is left of a result when a program
// is run again.
func (m *meter) fromResult(text string, f *function) (starlark.Value, error) {
	returns := f.returns
	if err := m.pay(len(text) / 64); err != nil {
		return nil, err
	}
	switch {
	case f.saved(): // the result of a program is always JSON
	case returns != nil && returns.Is("string"):
		return starlark.String(text), nil
	case nothing(returns) && text == "Done.":
		return starlark.None, nil
	case returns == nil || len(returns.Types) == 0 && returns.Const == nil && len(returns.Enum)+len(returns.AnyOf)+len(returns.OneOf) == 0:
		// It may be text that happens to be a number, but hardly one that happens
		// to be an object.
		if s := strings.TrimSpace(text); s == "" || s[0] != '{' && s[0] != '[' {
			return starlark.String(text), nil
		}
	}
	v, err := m.decode(text)
	if err != nil {
		return starlark.String(text), m.dead
	}
	return v, nil
}

// nothing reports whether a tool returns no data.
func nothing(returns *jsonschema.Schema) bool {
	return returns != nil && returns.Is("object") && len(returns.Properties)+len(returns.PatternProperties) == 0 &&
		(returns.AdditionalProperties == nil || returns.AdditionalProperties.Bool != nil && !*returns.AdditionalProperties.Bool)
}
