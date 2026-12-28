package jsonschema_test

import (
	"testing"

	"github.com/ventrion/dachs/jsonschema"
)

type level int

func (level) JSONSchema() *jsonschema.Schema {
	return jsonschema.MustParse(`{"type":"integer","maximum":3}`)
}

// The names of a map are described by the type of its keys.
func TestMapKeys(t *testing.T) {
	s, err := jsonschema.For[map[Color]bool]()
	if err != nil {
		t.Fatal(err)
	}
	if got, want := s.String(), `{"type":"object","additionalProperties":{"type":"boolean"},"propertyNames":{"type":"string","enum":["red","green"]}}`; got != want {
		t.Errorf("got  %s\nwant %s", got, want)
	}
	if _, err := s.ValidateJSON([]byte(`{"red":true}`)); err != nil {
		t.Error(err)
	}
	if _, err := s.ValidateJSON([]byte(`{"blue":true}`)); err == nil {
		t.Error("blue is no color")
	}
	for _, open := range []func() (*jsonschema.Schema, error){jsonschema.For[map[level]bool], jsonschema.For[map[string]bool]} {
		if s, err := open(); err != nil || s.PropertyNames != nil {
			t.Error(s, err)
		}
	}
}
