package jsonschema_test

import (
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
)

type Color string

func (Color) JSONSchema() *jsonschema.Schema { return jsonschema.Enum("red", "green") }

type Base struct {
	ID int `json:"id" description:"Identifier"`
}

type Node struct {
	Name     string  `json:"name"`
	Children []*Node `json:"children,omitempty"`
}

type Everything struct {
	_ struct{} `description:"Everything at once."`
	Base
	Query    string            `json:"query" description:"What to find" minLength:"1" maxLength:"20"`
	Sort     string            `json:"sort,omitzero" enum:"price,rating" default:"rating"`
	Limit    int               `json:"limit,omitzero" minimum:"1" maximum:"50"`
	Tags     []string          `json:"tags" enum:"a,b" maxItems:"2" uniqueItems:"true"`
	Color    Color             `json:"color"`
	Maybe    *float64          `json:"maybe"`
	Labels   map[string]string `json:"labels,omitempty"`
	When     time.Time         `json:"when,omitzero"`
	For      time.Duration     `json:"for,omitzero"`
	Raw      jsontext.Value    `json:"raw,omitzero"`
	Data     []byte            `json:"data,omitempty"`
	Pair     [2]int            `json:"pair,omitzero"`
	Hidden   string            `json:"-"`
	internal string
}

func TestFor(t *testing.T) {
	s, err := jsonschema.For[Everything]()
	if err != nil {
		t.Fatal(err)
	}
	want := `{"type":"object","description":"Everything at once.","properties":{` +
		`"id":{"type":"integer","description":"Identifier"},` +
		`"query":{"type":"string","description":"What to find","minLength":1,"maxLength":20},` +
		`"sort":{"type":"string","enum":["price","rating"],"default":"rating"},` +
		`"limit":{"type":"integer","minimum":1,"maximum":50},` +
		`"tags":{"type":"array","items":{"type":"string","enum":["a","b"]},"maxItems":2,"uniqueItems":true},` +
		`"color":{"type":"string","enum":["red","green"]},` +
		`"maybe":{"type":"number"},` +
		`"labels":{"type":"object","additionalProperties":{"type":"string"}},` +
		`"when":{"type":"string","format":"date-time"},` +
		`"for":{"type":"string","description":"A duration such as \"1h30m\" or \"250ms\""},` +
		`"raw":{},"data":{"type":"string","contentEncoding":"base64"},` +
		`"pair":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2}},` +
		`"required":["id","query","tags","color"],"additionalProperties":false}`
	if got := s.String(); got != want {
		t.Errorf("schema\n got %s\nwant %s", got, want)
	}
}

func TestRecursiveTypes(t *testing.T) {
	s, err := jsonschema.For[Node]()
	if err != nil {
		t.Fatal(err)
	}
	if !s.Is("object") || s.Defs["Node"] == nil {
		t.Fatalf("recursive root should stay an object with a definition: %s", s)
	}
	ok := map[string]any{"name": "a", "children": []any{map[string]any{"name": "b"}}}
	if err := s.Validate(ok); err != nil {
		t.Error(err)
	}
	bad := map[string]any{"name": "a", "children": []any{map[string]any{"name": 1.0}}}
	if err := s.Validate(bad); err == nil || !strings.Contains(err.Error(), "children[0].name must be a string") {
		t.Errorf("nested problem not located: %v", err)
	}
	if _, ok := jsonschema.Inline(s); ok {
		t.Error("a recursive schema cannot be inlined")
	}
}

func TestUnsupportedType(t *testing.T) {
	_, err := jsonschema.For[struct {
		C chan int `json:"c"`
	}]()
	if err == nil || !strings.Contains(err.Error(), "field C: chan int has no JSON representation") {
		t.Errorf("got %v", err)
	}
}

func TestValidate(t *testing.T) {
	s, err := jsonschema.For[Everything]()
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct{ name, in, want string }{
		{"valid", `{"id":1,"query":"x","tags":["a"],"color":"red"}`, ""},
		{"missing", `{"id":1,"query":"x","tags":[]}`, "color is required"},
		{"wrong type", `{"id":"1","query":"x","tags":[],"color":"red"}`, "id must be an integer, not a string"},
		{"fraction", `{"id":1.5,"query":"x","tags":[],"color":"red"}`, "id must be an integer, not a number"},
		{"enum", `{"id":1,"query":"x","tags":["z"],"color":"red"}`, `tags[0] must be one of "a", "b", not "z"`},
		{"range", `{"id":1,"query":"x","tags":[],"color":"red","limit":51}`, "limit must be at most 50, not 51"},
		{"length", `{"id":1,"query":"","tags":[],"color":"red"}`, "query must have at least 1 characters, not 0"},
		{"unknown", `{"id":1,"query":"x","tags":[],"color":"red","nope":1}`, "nope is not a known property"},
		{"duplicates", `{"id":1,"query":"x","tags":["a","a"],"color":"red"}`, "tags must not repeat items"},
		{"syntax", `{"id":`, "invalid JSON"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := s.ValidateJSON([]byte(tt.in))
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("unexpected: %v", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("got %v, want %q", err, tt.want)
			}
		})
	}
}

func TestDefaults(t *testing.T) {
	s, _ := jsonschema.For[Everything]()
	out, err := s.ValidateJSON([]byte(`{"id":1,"query":"x","tags":[],"color":"red"}`))
	if err != nil {
		t.Fatal(err)
	}
	var v Everything
	if err := jsonx.Unmarshal(out, &v); err != nil {
		t.Fatal(err)
	}
	if v.Sort != "rating" {
		t.Errorf("default not applied: %+v", v)
	}
}

// The rest of a document stays as it is when defaults are added.
func TestDefaultsKeepDocument(t *testing.T) {
	s := jsonschema.MustParse(`{"$defs":{"item":{"type":"object","properties":{"n":{"type":"integer"},"kind":{"type":"string","default":"full"}}}},
		"type":"object","properties":{"z":{"type":"integer"},"items":{"type":"array","items":{"$ref":"#/$defs/item"}},"a\"b":{"default":[1,{"x":null}]},"kind":{"default":"k"}}}`)
	for in, want := range map[string]string{
		`{"z":1234567890123456789, "items":[{"n":1e2},{"kind":"x","n":1.0},{}]}`: `{"z":1234567890123456789,"items":[{"n":1e2,"kind":"full"},{"kind":"x","n":1.0},{"kind":"full"}],"a\"b":[1,{"x":null}],"kind":"k"}`,
		`{"other":{"z":[]},"kind":null,"a\u0022b":2}`:                            `{"other":{"z":[]},"kind":null,"a\u0022b":2}`,
		`{}`: `{"a\"b":[1,{"x":null}],"kind":"k"}`,
	} {
		if out, err := s.ValidateJSON([]byte(in)); err != nil || string(out) != want {
			t.Errorf("%s: %v\n%s\n%s", in, err, out, want)
		}
	}
	if _, err := s.ValidateJSON([]byte(`{"items":[{"n":"x"}]}`)); err == nil {
		t.Error("the type of n is not checked")
	}
}

func TestCombinators(t *testing.T) {
	s := jsonschema.MustParse(`{"anyOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"null"}]}`)
	if err := s.Validate(nil); err != nil {
		t.Error(err)
	}
	err := s.Validate(map[string]any{"a": "x"})
	if err == nil || err.Error() != "a must be an integer, not a string" {
		t.Errorf("anyOf should explain the closest alternative, got %v", err)
	}
	if err := s.Validate("x"); err == nil || !strings.Contains(err.Error(), "must be an object or null, not a string") {
		t.Errorf("got %v", err)
	}
	one := jsonschema.MustParse(`{"oneOf":[{"type":"integer"},{"type":"number"}]}`)
	if err := one.Validate(1.5); err != nil {
		t.Error(err)
	}
	if err := one.Validate(1.0); err == nil {
		t.Error("1 matches both alternatives")
	}
	if err := jsonschema.MustParse(`{"multipleOf":0.1}`).Validate(0.3); err != nil {
		t.Error(err)
	}
}

func TestRoundTrip(t *testing.T) {
	const doc = `{"type":["string","null"],"title":"T","x-vendor":{"a":1},"not":{"const":"no"},"minLength":2,"$defs":{"d":true}}`
	s := jsonschema.MustParse(doc)
	const want = `{"type":["string","null"],"title":"T","not":{"const":"no"},"minLength":2,"x-vendor":{"a":1},"$defs":{"d":true}}`
	if got := s.String(); got != want {
		t.Errorf("got %s\nwant %s", got, want)
	}
	if got := s.Clone().String(); got != want {
		t.Errorf("clone differs: %s", got)
	}
}

func TestStrict(t *testing.T) {
	s, _ := jsonschema.For[struct {
		A string  `json:"a"`
		B *int    `json:"b" description:"maybe"`
		C *string `json:"c" enum:"x,y"`
	}]()
	strict, ok := jsonschema.Strict(s)
	if !ok {
		t.Fatal("should be expressible")
	}
	want := `{"type":"object","properties":{"a":{"type":"string"},"b":{"type":["integer","null"],"description":"maybe"},` +
		`"c":{"anyOf":[{"type":"string","enum":["x","y"]},{"type":"null"}]}},"required":["a","b","c"],"additionalProperties":false}`
	if got := strict.String(); got != want {
		t.Errorf("got  %s\nwant %s", got, want)
	}
	if len(s.Required) != 1 {
		t.Error("Strict changed its input")
	}
	open, _ := jsonschema.For[map[string]int]()
	if _, ok := jsonschema.Strict(open); ok {
		t.Error("arbitrary keys are not strict")
	}
}

func TestInline(t *testing.T) {
	s := jsonschema.MustParse(`{"type":"object","properties":{"p":{"$ref":"#/$defs/P","description":"outer"}},"$defs":{"P":{"type":"string","description":"inner"}}}`)
	got, ok := jsonschema.Inline(s)
	if !ok || got.String() != `{"type":"object","properties":{"p":{"type":"string","description":"outer"}}}` {
		t.Errorf("got %s %v", got, ok)
	}
}

func FuzzParse(f *testing.F) {
	f.Add(`{"type":"object","properties":{"a":{"type":"string"}},"$ref":"#/$defs/x"}`, `{"a":1}`)
	f.Add(`{"$ref":"#","anyOf":[{"$ref":"#"}]}`, `[]`)
	f.Fuzz(func(t *testing.T, schema, value string) {
		s, err := jsonschema.Parse([]byte(schema))
		if err != nil {
			return
		}
		again, err := jsonschema.Parse([]byte(s.String()))
		if err != nil {
			t.Fatalf("does not survive a round trip: %v\n%s", err, s)
		}
		if again.String() != s.String() {
			t.Fatalf("unstable encoding:\n%s\n%s", s, again)
		}
		_, _ = s.ValidateJSON([]byte(value))
		jsonschema.Strict(s)
		jsonschema.Inline(s)
	})
}

func ExampleFor() {
	type Search struct {
		Query string `json:"query" description:"What to look for"`
		Limit int    `json:"limit,omitzero" maximum:"50"`
	}
	s, err := jsonschema.For[Search]()
	if err != nil {
		panic(err)
	}
	fmt.Println(s)

	_, err = s.ValidateJSON([]byte(`{"limit": 80}`))
	if e, ok := errors.AsType[*jsonschema.ValidationError](err); ok {
		for _, p := range e.Problems {
			fmt.Println("-", p)
		}
	}
	// Output:
	// {"type":"object","properties":{"query":{"type":"string","description":"What to look for"},"limit":{"type":"integer","maximum":50}},"required":["query"],"additionalProperties":false}
	// - query is required
	// - limit must be at most 50, not 80
}

func TestNullableOptions(t *testing.T) {
	options := []*jsonschema.Schema{{Const: "a", Description: "First."}, {Const: "b"}}
	for _, s := range []*jsonschema.Schema{{Types: []string{"string"}, OneOf: options}, {Types: []string{"string"}, AnyOf: options}, {OneOf: options}} {
		n := jsonschema.Nullable(s)
		for v, want := range map[any]bool{nil: true, "a": true, "c": false} {
			if err := n.Validate(v); (err == nil) != want {
				t.Errorf("%v: got %v", v, err)
			}
		}
	}
}
