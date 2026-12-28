package google

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/jsonschema"
)

// extraKeywords are the keywords Gemini knows that package jsonschema does not.
var extraKeywords = map[string]bool{"$id": true, "$anchor": true, "propertyOrdering": true}

// translate returns s with the keywords replaced that Gemini does not know.
func translate(s *jsonschema.Schema) *jsonschema.Schema {
	if s == nil {
		return jsonschema.Object()
	}
	s = s.Clone()
	s.Walk(func(n *jsonschema.Schema) {
		n.Title, n.Examples = "", nil
		maps.DeleteFunc(n.Extra, func(k string, _ any) bool { return !extraKeywords[k] })
		if n.Const != nil {
			single := jsonschema.Enum(n.Const)
			n.Enum, n.Const = single.Enum, nil
			if n.Types == nil {
				n.Types = single.Types
			}
		}
		if n.Format != "" && slices.Contains(n.Types, "string") {
			note(n, "format: "+n.Format)
			n.Format = ""
		}
		if n.ExclusiveMinimum != nil {
			note(n, fmt.Sprintf("greater than %v", *n.ExclusiveMinimum))
			n.ExclusiveMinimum = nil
		}
		if n.ExclusiveMaximum != nil {
			note(n, fmt.Sprintf("less than %v", *n.ExclusiveMaximum))
			n.ExclusiveMaximum = nil
		}
	})
	s.Walk(foldOptions)
	return s
}

// note moves a constraint to the description, where the model still reads it.
func note(s *jsonschema.Schema, text string) {
	if s.Description == "" {
		s.Description = strings.ToUpper(text[:1]) + text[1:]
		return
	}
	s.Description += " (" + text + ")"
}

// foldOptions turns a choice between single values, each with a description,
// into an enum. Gemini accepts the choice but does not keep to it.
func foldOptions(s *jsonschema.Schema) {
	if len(s.AnyOf) == 0 || s.Enum != nil {
		return
	}
	kind := s.AnyOf[0].Types
	if len(kind) != 1 || len(s.Types) > 0 && !s.Is(kind[0]) {
		return
	}
	var values []any
	var described []string
	for _, o := range s.AnyOf {
		if len(o.Enum) != 1 || !o.Is(kind[0]) || o.Ref != "" {
			return
		}
		values = append(values, o.Enum[0])
		if o.Description != "" {
			described = append(described, fmt.Sprintf("%v: %s", o.Enum[0], o.Description))
		}
	}
	s.Types, s.Enum, s.AnyOf = kind, values, nil
	if described != nil {
		s.Describe(strings.Join(described, "\n"))
	}
}
