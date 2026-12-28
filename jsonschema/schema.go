// Package jsonschema describes Go types as JSON Schema and checks JSON values
// against a schema.
//
// Models are told what a tool or an output looks like through a JSON Schema, so
// this package is the bridge between Go types and what a model may write. A
// schema is derived from a type with [For]; constraints are written as struct
// tags whose keys are the JSON Schema keywords themselves:
//
//	type Search struct {
//		_     struct{} `description:"Search the product catalogue."`
//		Query string   `json:"query" description:"What to look for" minLength:"1"`
//		Sort  string   `json:"sort,omitzero" enum:"price,rating" default:"rating"`
//		Limit int      `json:"limit,omitzero" minimum:"1" maximum:"50"`
//	}
//
// A field is required unless it is a pointer or is tagged omitempty or omitzero.
// Property order follows field order, which matters: models fill in properties
// in the order they are listed.
package jsonschema

import (
	"encoding/json/jsontext"
	json "encoding/json/v2"
	"fmt"
	"maps"
	"slices"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Schema is a JSON Schema (draft 2020-12). The zero value accepts anything.
type Schema struct {
	// Types holds the allowed JSON types; one is encoded as a string, several as an array.
	Types       []string
	Title       string
	Description string
	Format      string

	// Properties keeps its order when encoded.
	Properties []Property
	Required   []string
	// AdditionalProperties constrains members not listed in Properties. Use
	// [Never] to forbid them.
	AdditionalProperties *Schema
	// PatternProperties constrains members whose name matches a regular expression.
	PatternProperties map[string]*Schema
	PropertyNames     *Schema

	Items       *Schema
	PrefixItems []*Schema

	Enum  []any
	Const any // nil means no const

	AnyOf []*Schema
	OneOf []*Schema
	AllOf []*Schema
	Not   *Schema
	// If, Then and Else apply Then or Else depending on whether a value matches If.
	If, Then, Else *Schema

	Ref  string
	Defs map[string]*Schema

	Default  any
	Examples []any

	Minimum, Maximum                   *float64
	ExclusiveMinimum, ExclusiveMaximum *float64
	MultipleOf                         *float64
	MinLength, MaxLength               *int
	MinItems, MaxItems                 *int
	Pattern                            string
	UniqueItems                        bool

	// Extra holds keywords this package does not interpret. They survive a
	// decode and encode round trip.
	Extra map[string]any

	// Bool is set for the boolean schemas true and false.
	Bool *bool
}

// Property is a named member of an object schema.
type Property struct {
	Name   string
	Schema *Schema
}

// Never returns the schema false, which no value satisfies.
func Never() *Schema { return &Schema{Bool: new(false)} }

// Object returns an object schema with the given properties, all required, that
// allows no others.
func Object(props ...Property) *Schema {
	s := &Schema{Types: []string{"object"}, Properties: props, AdditionalProperties: Never()}
	for _, p := range props {
		s.Required = append(s.Required, p.Name)
	}
	return s
}

// Prop is shorthand for a [Property].
func Prop(name string, s *Schema) Property { return Property{Name: name, Schema: s} }

// String returns a string schema with a description.
func String(description string) *Schema {
	return &Schema{Types: []string{"string"}, Description: description}
}

// Enum returns a schema that allows exactly the given values. Types with a
// fixed set of values usually return it from their JSONSchema method.
func Enum[T any](values ...T) *Schema {
	s := &Schema{}
	for _, v := range values {
		var decoded any
		if err := jsonx.Convert(v, &decoded); err != nil {
			decoded = fmt.Sprint(v)
		}
		if t := typeOf(decoded); t != "" && !slices.Contains(s.Types, t) {
			s.Types = append(s.Types, t)
		}
		s.Enum = append(s.Enum, decoded)
	}
	return s
}

// Property returns the schema of the named property, or nil.
func (s *Schema) Property(name string) *Schema {
	for _, p := range s.Properties {
		if p.Name == name {
			return p.Schema
		}
	}
	return nil
}

// Is reports whether s is limited to the single JSON type t.
func (s *Schema) Is(t string) bool { return len(s.Types) == 1 && s.Types[0] == t }

// Clone returns a deep copy of s.
func (s *Schema) Clone() *Schema {
	if s == nil {
		return nil
	}
	c := *s
	c.Types = slices.Clone(s.Types)
	c.Required = slices.Clone(s.Required)
	c.Enum = slices.Clone(s.Enum)
	c.Examples = slices.Clone(s.Examples)
	c.Extra = maps.Clone(s.Extra)
	c.Properties = slices.Clone(s.Properties)
	for i, p := range c.Properties {
		c.Properties[i].Schema = p.Schema.Clone()
	}
	c.AdditionalProperties = s.AdditionalProperties.Clone()
	c.Items = s.Items.Clone()
	c.Not = s.Not.Clone()
	c.PropertyNames = s.PropertyNames.Clone()
	c.If, c.Then, c.Else = s.If.Clone(), s.Then.Clone(), s.Else.Clone()
	c.PrefixItems = cloneAll(s.PrefixItems)
	c.AnyOf = cloneAll(s.AnyOf)
	c.OneOf = cloneAll(s.OneOf)
	c.AllOf = cloneAll(s.AllOf)
	c.Defs = cloneMap(s.Defs)
	c.PatternProperties = cloneMap(s.PatternProperties)
	return &c
}

func cloneMap(in map[string]*Schema) map[string]*Schema {
	if in == nil {
		return nil
	}
	out := make(map[string]*Schema, len(in))
	for k, v := range in {
		out[k] = v.Clone()
	}
	return out
}

func cloneAll(in []*Schema) []*Schema {
	if in == nil {
		return nil
	}
	out := make([]*Schema, len(in))
	for i, s := range in {
		out[i] = s.Clone()
	}
	return out
}

// Children calls fn for every direct subschema of s, definitions included.
func (s *Schema) Children(fn func(*Schema)) {
	each := func(list []*Schema) {
		for _, c := range list {
			fn(c)
		}
	}
	for _, p := range s.Properties {
		fn(p.Schema)
	}
	for _, c := range []*Schema{s.AdditionalProperties, s.PropertyNames, s.Items, s.Not, s.If, s.Then, s.Else} {
		if c != nil {
			fn(c)
		}
	}
	each(s.PrefixItems)
	each(s.AnyOf)
	each(s.OneOf)
	each(s.AllOf)
	for _, m := range []map[string]*Schema{s.PatternProperties, s.Defs} {
		for _, name := range slices.Sorted(maps.Keys(m)) {
			fn(m[name])
		}
	}
}

// Walk calls fn for s and then for everything below it. fn may modify the
// schema it is given; [Schema.Clone] first to keep the original.
func (s *Schema) Walk(fn func(*Schema)) {
	fn(s)
	s.Children(func(c *Schema) { c.Walk(fn) })
}

// String returns the schema as compact JSON.
func (s *Schema) String() string {
	b, err := json.Marshal(s)
	if err != nil {
		return "invalid schema: " + err.Error()
	}
	return string(b)
}

// MarshalJSONTo implements json.MarshalerTo.
func (s *Schema) MarshalJSONTo(enc *jsontext.Encoder) error {
	if s == nil {
		return enc.WriteToken(jsontext.True)
	}
	if s.Bool != nil {
		return enc.WriteToken(jsontext.Bool(*s.Bool))
	}
	w := objectWriter{enc: enc}
	w.token(jsontext.BeginObject)
	switch len(s.Types) {
	case 0:
	case 1:
		w.member("type", s.Types[0])
	default:
		w.member("type", s.Types)
	}
	w.str("title", s.Title)
	w.str("description", s.Description)
	w.str("$ref", s.Ref)
	if s.Properties != nil {
		w.token(jsontext.String("properties"))
		w.token(jsontext.BeginObject)
		for _, p := range s.Properties {
			w.member(p.Name, p.Schema)
		}
		w.token(jsontext.EndObject)
	}
	if s.Required != nil {
		w.member("required", s.Required)
	}
	w.schema("additionalProperties", s.AdditionalProperties)
	w.schemaMap("patternProperties", s.PatternProperties)
	w.schema("propertyNames", s.PropertyNames)
	w.schema("items", s.Items)
	w.schemas("prefixItems", s.PrefixItems)
	if s.Enum != nil {
		w.member("enum", s.Enum)
	}
	if s.Const != nil {
		w.member("const", s.Const)
	}
	w.schemas("anyOf", s.AnyOf)
	w.schemas("oneOf", s.OneOf)
	w.schemas("allOf", s.AllOf)
	w.schema("not", s.Not)
	w.schema("if", s.If)
	w.schema("then", s.Then)
	w.schema("else", s.Else)
	w.str("format", s.Format)
	w.str("pattern", s.Pattern)
	w.number("minimum", s.Minimum)
	w.number("maximum", s.Maximum)
	w.number("exclusiveMinimum", s.ExclusiveMinimum)
	w.number("exclusiveMaximum", s.ExclusiveMaximum)
	w.number("multipleOf", s.MultipleOf)
	w.integer("minLength", s.MinLength)
	w.integer("maxLength", s.MaxLength)
	w.integer("minItems", s.MinItems)
	w.integer("maxItems", s.MaxItems)
	if s.UniqueItems {
		w.member("uniqueItems", true)
	}
	if s.Default != nil {
		w.member("default", s.Default)
	}
	if s.Examples != nil {
		w.member("examples", s.Examples)
	}
	for _, k := range slices.Sorted(maps.Keys(s.Extra)) {
		w.member(k, s.Extra[k])
	}
	w.schemaMap("$defs", s.Defs)
	w.token(jsontext.EndObject)
	return w.err
}

// objectWriter keeps the first error, so encoding reads as a list of members.
type objectWriter struct {
	enc *jsontext.Encoder
	err error
}

func (w *objectWriter) token(t jsontext.Token) {
	if w.err == nil {
		w.err = w.enc.WriteToken(t)
	}
}

func (w *objectWriter) member(name string, v any) {
	w.token(jsontext.String(name))
	if w.err == nil {
		w.err = json.MarshalEncode(w.enc, v, jsonx.Encode)
	}
}

func (w *objectWriter) str(name, v string) {
	if v != "" {
		w.member(name, v)
	}
}

func (w *objectWriter) number(name string, v *float64) {
	if v != nil {
		w.member(name, *v)
	}
}

func (w *objectWriter) integer(name string, v *int) {
	if v != nil {
		w.member(name, *v)
	}
}

func (w *objectWriter) schema(name string, s *Schema) {
	if s != nil {
		w.member(name, s)
	}
}

func (w *objectWriter) schemaMap(name string, m map[string]*Schema) {
	if m == nil {
		return
	}
	w.token(jsontext.String(name))
	w.token(jsontext.BeginObject)
	for _, key := range slices.Sorted(maps.Keys(m)) {
		w.member(key, m[key])
	}
	w.token(jsontext.EndObject)
}

func (w *objectWriter) schemas(name string, list []*Schema) {
	if list != nil {
		w.member(name, list)
	}
}

// Parse decodes a JSON Schema document.
func Parse(data []byte) (*Schema, error) {
	s := new(Schema)
	if err := jsonx.Unmarshal(data, s); err != nil {
		return nil, fmt.Errorf("jsonschema: %w", err)
	}
	return s, nil
}

// MustParse is like [Parse] but panics on error. It is meant for schemas written as literals.
func MustParse(text string) *Schema {
	s, err := Parse([]byte(text))
	if err != nil {
		panic(err)
	}
	return s
}

// UnmarshalJSONFrom implements json.UnmarshalerFrom.
func (s *Schema) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	*s = Schema{}
	switch dec.PeekKind() {
	case 't', 'f':
		tok, err := dec.ReadToken()
		if err != nil {
			return err
		}
		s.Bool = new(tok.Bool())
		return nil
	case '{':
	default:
		v, err := dec.ReadValue()
		if err != nil {
			return err
		}
		return fmt.Errorf("a schema must be an object or a boolean, not %s", v)
	}
	return readObject(dec, func(name string) error {
		read := func(v any) error { return json.UnmarshalDecode(dec, v, jsonx.Decode) }
		switch name {
		case "type":
			if dec.PeekKind() == '[' {
				return read(&s.Types)
			}
			var t string
			err := read(&t)
			s.Types = []string{t}
			return err
		case "title":
			return read(&s.Title)
		case "description":
			return read(&s.Description)
		case "format":
			return read(&s.Format)
		case "properties":
			props, err := readSchemas(dec)
			s.Properties = props
			return err
		case "required":
			return read(&s.Required)
		case "additionalProperties":
			return read(&s.AdditionalProperties)
		case "patternProperties":
			return readSchemaMap(dec, &s.PatternProperties)
		case "propertyNames":
			return read(&s.PropertyNames)
		case "if":
			return read(&s.If)
		case "then":
			return read(&s.Then)
		case "else":
			return read(&s.Else)
		case "items":
			if dec.PeekKind() == '[' { // draft 7 tuples
				return read(&s.PrefixItems)
			}
			return read(&s.Items)
		case "prefixItems":
			return read(&s.PrefixItems)
		case "enum":
			return read(&s.Enum)
		case "const":
			return read(&s.Const)
		case "anyOf":
			return read(&s.AnyOf)
		case "oneOf":
			return read(&s.OneOf)
		case "allOf":
			return read(&s.AllOf)
		case "not":
			return read(&s.Not)
		case "$ref":
			return read(&s.Ref)
		case "$defs", "definitions":
			return readSchemaMap(dec, &s.Defs)
		case "default":
			return read(&s.Default)
		case "examples":
			if dec.PeekKind() == '[' {
				return read(&s.Examples)
			}
		case "minimum":
			return read(&s.Minimum)
		case "maximum":
			return read(&s.Maximum)
		case "exclusiveMinimum":
			if dec.PeekKind() == '0' {
				return read(&s.ExclusiveMinimum)
			}
		case "exclusiveMaximum":
			if dec.PeekKind() == '0' {
				return read(&s.ExclusiveMaximum)
			}
		case "multipleOf":
			return read(&s.MultipleOf)
		case "minLength":
			return readInt(dec, &s.MinLength)
		case "maxLength":
			return readInt(dec, &s.MaxLength)
		case "minItems":
			return readInt(dec, &s.MinItems)
		case "maxItems":
			return readInt(dec, &s.MaxItems)
		case "pattern":
			return read(&s.Pattern)
		case "uniqueItems":
			return read(&s.UniqueItems)
		}
		var v any
		if err := read(&v); err != nil {
			return err
		}
		if s.Extra == nil {
			s.Extra = map[string]any{}
		}
		s.Extra[name] = v
		return nil
	})
}

// readInt accepts integral floats such as 1.0, which some generators write.
func readInt(dec *jsontext.Decoder, out **int) error {
	var f float64
	if err := json.UnmarshalDecode(dec, &f); err != nil {
		return err
	}
	*out = new(int(f))
	return nil
}

func readSchemas(dec *jsontext.Decoder) ([]Property, error) {
	props := []Property{}
	err := readObject(dec, func(name string) error {
		p := Property{Name: name, Schema: new(Schema)}
		if err := json.UnmarshalDecode(dec, p.Schema, jsonx.Decode); err != nil {
			return err
		}
		props = append(props, p)
		return nil
	})
	return props, err
}

func readSchemaMap(dec *jsontext.Decoder, out *map[string]*Schema) error {
	list, err := readSchemas(dec)
	if *out == nil {
		*out = make(map[string]*Schema, len(list))
	}
	for _, p := range list {
		(*out)[p.Name] = p.Schema
	}
	return err
}

func readObject(dec *jsontext.Decoder, member func(name string) error) error {
	tok, err := dec.ReadToken()
	if err != nil {
		return err
	}
	if tok.Kind() != '{' {
		return fmt.Errorf("expected an object, found %v", tok.Kind())
	}
	for dec.PeekKind() != '}' {
		tok, err := dec.ReadToken()
		if err != nil {
			return err
		}
		if err := member(tok.String()); err != nil {
			return err
		}
	}
	_, err = dec.ReadToken()
	return err
}
