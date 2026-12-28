package jsonschema

import (
	"slices"
	"strings"
)

// Strict returns a copy of s in the form that constrained decoding expects:
// every object is closed and lists all of its properties as required, and what
// used to be optional accepts null instead. ok is false when s cannot be
// expressed that way, for example because an object allows arbitrary keys.
func Strict(s *Schema) (strict *Schema, ok bool) {
	c := s.Clone()
	ok = true
	c.Walk(func(n *Schema) {
		if n.Bool != nil {
			return
		}
		if n.Default != nil {
			n.Default = nil
		}
		if !slices.Contains(n.Types, "object") {
			if len(n.Types) == 0 && n.Ref == "" && n.Enum == nil && n.Const == nil && n.AnyOf == nil && n.OneOf == nil && n.AllOf == nil {
				ok = false // accepts anything
			}
			return
		}
		if n.AdditionalProperties == nil && len(n.Properties) == 0 ||
			n.AdditionalProperties != nil && (n.AdditionalProperties.Bool == nil || *n.AdditionalProperties.Bool) {
			ok = false
			return
		}
		if n.PatternProperties != nil {
			ok = false
			return
		}
		n.AdditionalProperties = Never()
		required := make([]string, 0, len(n.Properties))
		for i, p := range n.Properties {
			required = append(required, p.Name)
			if !slices.Contains(n.Required, p.Name) {
				n.Properties[i].Schema = Nullable(p.Schema)
			}
		}
		n.Required = required
	})
	return c, ok
}

// Nullable returns a schema that accepts null besides what s accepts.
func Nullable(s *Schema) *Schema {
	if s.Bool != nil || slices.Contains(s.Types, "null") {
		return s
	}
	// With any of these it takes more than another type for null to be valid.
	restricted := s.Enum != nil || s.Const != nil || s.AnyOf != nil || s.OneOf != nil || s.AllOf != nil || s.Not != nil
	if len(s.Types) > 0 && !restricted {
		c := *s
		c.Types = append(slices.Clone(s.Types), "null")
		return &c
	}
	if len(s.Types) == 0 && s.Ref == "" && !restricted {
		return s
	}
	c := *s
	c.Description = ""
	return &Schema{Description: s.Description, AnyOf: []*Schema{&c, {Types: []string{"null"}}}}
}

// Inline returns a copy of s with local references replaced by what they refer
// to, for providers without $ref support. ok is false when s is recursive;
// recursive references are then left as schemas that accept anything.
func Inline(s *Schema) (inlined *Schema, ok bool) {
	ok = true
	var expand func(n *Schema, active []string)
	expand = func(n *Schema, active []string) {
		if n.Ref != "" {
			ref := n.Ref
			target := n.resolve(s)
			if target == n || slices.Contains(active, ref) {
				ok = false
				description := n.Description
				*n = Schema{Description: description}
				return
			}
			description := n.Description
			*n = *target.Clone()
			if description != "" {
				n.Description = description
			}
			active = append(slices.Clip(active), ref)
		}
		n.Children(func(c *Schema) { expand(c, active) })
	}
	c := s.Clone()
	c.Defs = nil
	expand(c, nil)
	c.Walk(func(n *Schema) { n.Defs = nil })
	return c, ok
}

// Describe adds text to the description of s.
func (s *Schema) Describe(text string) {
	s.Description = strings.TrimSpace(s.Description + "\n" + text)
}
