package jsonschema

import (
	"encoding"
	"encoding/json/jsontext"
	"fmt"
	"math/big"
	"net/url"
	"reflect"
	"strconv"
	"strings"
	"time"
	"uuid"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Schemer is implemented by types that describe themselves. The method is
// called on a zero value.
type Schemer interface {
	JSONSchema() *Schema
}

var (
	schemerType       = reflect.TypeFor[Schemer]()
	textMarshalerType = reflect.TypeFor[encoding.TextMarshaler]()

	known = map[reflect.Type]func() *Schema{
		reflect.TypeFor[time.Time]():      func() *Schema { return &Schema{Types: []string{"string"}, Format: "date-time"} },
		reflect.TypeFor[time.Duration]():  func() *Schema { return String(`A duration such as "1h30m" or "250ms"`) },
		reflect.TypeFor[uuid.UUID]():      func() *Schema { return &Schema{Types: []string{"string"}, Format: "uuid"} },
		reflect.TypeFor[url.URL]():        func() *Schema { return &Schema{Types: []string{"string"}, Format: "uri"} },
		reflect.TypeFor[big.Int]():        func() *Schema { return &Schema{Types: []string{"integer"}} },
		reflect.TypeFor[jsontext.Value](): func() *Schema { return &Schema{} },
		reflect.TypeFor[Schema]():         func() *Schema { return &Schema{Types: []string{"object"}} },
	}
)

// For returns the schema of T.
func For[T any]() (*Schema, error) { return ForType(reflect.TypeFor[T]()) }

// ForType returns the schema of t. Types that refer to themselves are described
// with $defs; everything else is written inline, which every provider accepts.
func ForType(t reflect.Type) (*Schema, error) {
	g := generator{active: map[reflect.Type]bool{}, named: map[reflect.Type]string{}, defs: map[string]*Schema{}}
	s, err := g.schema(t)
	if err != nil {
		return nil, fmt.Errorf("jsonschema: %s: %w", t, err)
	}
	if len(g.defs) > 0 {
		if s.Ref != "" { // a recursive root is expanded once so that it is still an object
			s = g.defs[strings.TrimPrefix(s.Ref, "#/$defs/")].Clone()
		}
		s.Defs = g.defs
	}
	return s, nil
}

type generator struct {
	active map[reflect.Type]bool   // structs being described, to notice recursion
	named  map[reflect.Type]string // recursive structs and their definition names
	defs   map[string]*Schema
}

func (g *generator) schema(t reflect.Type) (*Schema, error) {
	if t.Kind() == reflect.Pointer {
		if t.Implements(schemerType) && !t.Elem().Implements(schemerType) {
			return described(reflect.New(t.Elem()))
		}
		return g.schema(t.Elem())
	}
	if t.Implements(schemerType) && t.Kind() != reflect.Interface {
		return described(reflect.New(t).Elem())
	}
	if reflect.PointerTo(t).Implements(schemerType) && t.Kind() != reflect.Interface {
		return described(reflect.New(t))
	}
	if f, ok := known[t]; ok {
		return f(), nil
	}
	if t.Implements(textMarshalerType) || reflect.PointerTo(t).Implements(textMarshalerType) {
		return &Schema{Types: []string{"string"}}, nil
	}
	switch t.Kind() {
	case reflect.String:
		return &Schema{Types: []string{"string"}}, nil
	case reflect.Bool:
		return &Schema{Types: []string{"boolean"}}, nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return &Schema{Types: []string{"integer"}}, nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return &Schema{Types: []string{"integer"}, Minimum: new(0.0)}, nil
	case reflect.Float32, reflect.Float64:
		return &Schema{Types: []string{"number"}}, nil
	case reflect.Interface:
		return &Schema{}, nil
	case reflect.Slice, reflect.Array:
		if t.Elem().Kind() == reflect.Uint8 {
			return &Schema{Types: []string{"string"}, Extra: map[string]any{"contentEncoding": "base64"}}, nil
		}
		items, err := g.schema(t.Elem())
		if err != nil {
			return nil, err
		}
		s := &Schema{Types: []string{"array"}, Items: items}
		if t.Kind() == reflect.Array {
			s.MinItems, s.MaxItems = new(t.Len()), new(t.Len())
		}
		return s, nil
	case reflect.Map:
		if k := t.Key(); k.Kind() != reflect.String && !k.Implements(textMarshalerType) && !isInteger(k) {
			return nil, fmt.Errorf("map key %s cannot be a JSON object name", k)
		}
		values, err := g.schema(t.Elem())
		if err != nil {
			return nil, err
		}
		s := &Schema{Types: []string{"object"}, AdditionalProperties: values}
		if t.Key().Implements(schemerType) || reflect.PointerTo(t.Key()).Implements(schemerType) {
			if names, err := g.schema(t.Key()); err != nil {
				return nil, err
			} else if names.Is("string") { // numbers are quoted as names
				s.PropertyNames = names
			}
		}
		return s, nil
	case reflect.Struct:
		return g.structure(t)
	}
	return nil, fmt.Errorf("%s has no JSON representation", t)
}

func isInteger(t reflect.Type) bool { return t.Kind() >= reflect.Int && t.Kind() <= reflect.Uintptr }

func described(v reflect.Value) (*Schema, error) {
	s := v.Interface().(Schemer).JSONSchema()
	if s == nil {
		return nil, fmt.Errorf("JSONSchema returned nil")
	}
	return s.Clone(), nil
}

func (g *generator) structure(t reflect.Type) (*Schema, error) {
	if g.active[t] {
		name, ok := g.named[t]
		if !ok {
			name = t.Name()
			if i := strings.IndexByte(name, '['); i >= 0 {
				name = name[:i]
			}
			for n := 2; g.defs[name] != nil; n++ {
				name = t.Name() + strconv.Itoa(n)
			}
			g.named[t] = name
			g.defs[name] = &Schema{} // reserve the name; filled in below
		}
		return &Schema{Ref: "#/$defs/" + name}, nil
	}
	g.active[t] = true
	defer delete(g.active, t)

	s := &Schema{Types: []string{"object"}, Properties: []Property{}, AdditionalProperties: Never()}
	if err := g.fields(t, s); err != nil {
		return nil, err
	}
	if name, ok := g.named[t]; ok {
		g.defs[name] = s
		return &Schema{Ref: "#/$defs/" + name}, nil
	}
	return s, nil
}

func (g *generator) fields(t reflect.Type, s *Schema) error {
	for f := range t.Fields() {
		if f.Name == "_" { // carries tags for the struct itself
			if err := applyTags(s, f.Tag); err != nil {
				return err
			}
			continue
		}
		name, opts, _ := strings.Cut(f.Tag.Get("json"), ",")
		if name == "-" && opts == "" || !f.IsExported() && !f.Anonymous {
			continue
		}
		name = strings.Trim(name, "'")
		has := func(opt string) bool {
			for o := range strings.SplitSeq(opts, ",") {
				if o == opt {
					return true
				}
			}
			return false
		}
		ft := f.Type
		if ft.Kind() == reflect.Pointer {
			ft = ft.Elem()
		}
		if f.Anonymous && name == "" && ft.Kind() == reflect.Struct || has("inline") {
			switch ft.Kind() {
			case reflect.Struct:
				if err := g.fields(ft, s); err != nil {
					return err
				}
			default: // a map or raw value collecting the remaining members
				s.AdditionalProperties = nil
			}
			continue
		}
		if !f.IsExported() {
			continue
		}
		if name == "" {
			name = f.Name
		}
		p, err := g.schema(f.Type)
		if err != nil {
			return fmt.Errorf("field %s: %w", f.Name, err)
		}
		if has("string") {
			p = &Schema{Types: []string{"string"}}
		}
		if p.Ref != "" && hasSchemaTag(f.Tag) { // keywords beside $ref are ignored by some providers
			p = &Schema{AllOf: []*Schema{p}}
		}
		if err := applyTags(p, f.Tag); err != nil {
			return fmt.Errorf("field %s: %w", f.Name, err)
		}
		s.set(name, p)
		if f.Type.Kind() != reflect.Pointer && !has("omitempty") && !has("omitzero") && p.Default == nil {
			s.Required = append(s.Required, name)
		}
	}
	return nil
}

// set replaces a property of the same name, as an outer field shadows an embedded one.
func (s *Schema) set(name string, p *Schema) {
	for i := range s.Properties {
		if s.Properties[i].Name == name {
			s.Properties[i].Schema = p
			return
		}
	}
	s.Properties = append(s.Properties, Property{name, p})
}

var tagKeywords = []string{
	"title", "description", "format", "pattern", "enum", "default", "example",
	"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
	"minLength", "maxLength", "minItems", "maxItems", "uniqueItems",
}

func hasSchemaTag(tag reflect.StructTag) bool {
	for _, k := range tagKeywords {
		if _, ok := tag.Lookup(k); ok {
			return true
		}
	}
	return false
}

func applyTags(s *Schema, tag reflect.StructTag) error {
	for _, key := range tagKeywords {
		text, ok := tag.Lookup(key)
		if !ok {
			continue
		}
		if err := applyTag(s, key, text); err != nil {
			return fmt.Errorf("tag %s:%q: %w", key, text, err)
		}
	}
	return nil
}

func applyTag(s *Schema, key, text string) error {
	number := func(out **float64) error {
		f, err := strconv.ParseFloat(text, 64)
		*out = &f
		return err
	}
	integer := func(out **int) error {
		n, err := strconv.Atoi(text)
		*out = &n
		return err
	}
	switch key {
	case "title":
		s.Title = text
	case "description":
		s.Description = text
	case "format":
		s.Format = text
	case "pattern":
		s.Pattern = text
	case "enum":
		target := s
		if s.Is("array") && s.Items != nil { // the values of a list, not the list
			target = s.Items
		}
		target.Enum = nil
		for v := range strings.SplitSeq(text, ",") {
			parsed, err := literal(target, strings.TrimSpace(v))
			if err != nil {
				return err
			}
			target.Enum = append(target.Enum, parsed)
		}
	case "default":
		v, err := literal(s, text)
		s.Default = v
		return err
	case "example":
		v, err := literal(s, text)
		s.Examples = []any{v}
		return err
	case "minimum":
		return number(&s.Minimum)
	case "maximum":
		return number(&s.Maximum)
	case "exclusiveMinimum":
		return number(&s.ExclusiveMinimum)
	case "exclusiveMaximum":
		return number(&s.ExclusiveMaximum)
	case "multipleOf":
		return number(&s.MultipleOf)
	case "minLength":
		return integer(&s.MinLength)
	case "maxLength":
		return integer(&s.MaxLength)
	case "minItems":
		return integer(&s.MinItems)
	case "maxItems":
		return integer(&s.MaxItems)
	case "uniqueItems":
		b, err := strconv.ParseBool(text)
		s.UniqueItems = b
		return err
	}
	return nil
}

// literal reads a tag value as the type the schema asks for: strings as they
// are, everything else as JSON.
func literal(s *Schema, text string) (any, error) {
	if s.Is("string") {
		return text, nil
	}
	var v any
	if err := jsonx.Unmarshal([]byte(text), &v); err != nil {
		return nil, err
	}
	return v, nil
}
