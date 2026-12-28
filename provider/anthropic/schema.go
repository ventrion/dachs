package anthropic

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

var enforcedFormats = []string{"date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"}

// enforceable returns the form of s that Claude accepts for constrained
// decoding. Keywords that it does not enforce move to the descriptions, where
// the model can read them. It returns an error if s allows something that
// cannot be expressed.
func enforceable(s *jsonschema.Schema) (*jsonschema.Schema, error) {
	out := s.Clone()
	var problem error
	out.Walk(func(n *jsonschema.Schema) {
		untyped := len(n.Types) == 0 && n.Ref == "" && n.Enum == nil && n.Const == nil && n.AnyOf == nil && n.OneOf == nil && n.AllOf == nil
		switch {
		case n.Bool != nil && *n.Bool, n.Bool == nil && untyped, n.Is("array") && n.Items == nil:
			problem = llm.Unsupportedf("enforcing a schema that allows any value")
		case n.Not != nil || n.If != nil || n.PropertyNames != nil || len(n.PatternProperties) > 0 || len(n.PrefixItems) > 0:
			problem = llm.Unsupportedf("enforcing a schema with conditions, tuples or patterns for names")
		case n.AnyOf != nil && (n.OneOf != nil || len(n.Types) > 0):
			problem = llm.Unsupportedf("enforcing a schema that combines alternatives with other rules")
		case n.AdditionalProperties != nil && (n.AdditionalProperties.Bool == nil || *n.AdditionalProperties.Bool):
			problem = llm.Unsupportedf("enforcing a schema that allows properties with any name")
		case n.Is("object") && len(n.Properties) == 0 && n.AdditionalProperties == nil:
			problem = llm.Unsupportedf("enforcing a schema that allows any object")
		}

		var lost []string
		lose := func(set bool, keyword string, value any) {
			if set {
				lost = append(lost, fmt.Sprintf("%s=%s", keyword, jsonx.MustMarshal(value)))
			}
		}
		lose(n.Minimum != nil, "minimum", n.Minimum)
		lose(n.Maximum != nil, "maximum", n.Maximum)
		lose(n.ExclusiveMinimum != nil, "exclusiveMinimum", n.ExclusiveMinimum)
		lose(n.ExclusiveMaximum != nil, "exclusiveMaximum", n.ExclusiveMaximum)
		lose(n.MultipleOf != nil, "multipleOf", n.MultipleOf)
		lose(n.MinLength != nil, "minLength", n.MinLength)
		lose(n.MaxLength != nil, "maxLength", n.MaxLength)
		lose(n.MaxItems != nil, "maxItems", n.MaxItems)
		lose(n.UniqueItems, "uniqueItems", true)
		n.Minimum, n.Maximum, n.ExclusiveMinimum, n.ExclusiveMaximum, n.MultipleOf = nil, nil, nil, nil, nil
		n.MinLength, n.MaxLength, n.MaxItems, n.UniqueItems = nil, nil, nil, false
		if n.MinItems != nil && *n.MinItems > 1 {
			lose(true, "minItems", n.MinItems)
			n.MinItems = new(1)
		}
		if n.Format != "" && !slices.Contains(enforcedFormats, n.Format) {
			lose(true, "format", n.Format)
			n.Format = ""
		}
		if unusualPattern(n.Pattern) {
			lose(true, "pattern", n.Pattern)
			n.Pattern = ""
		}
		for _, k := range slices.Sorted(maps.Keys(n.Extra)) {
			lose(!strings.HasPrefix(k, "$"), k, n.Extra[k]) // $schema, $id and $comment mean nothing to a model
		}
		n.Extra, n.Title, n.Examples = nil, "", nil
		if n.AnyOf == nil { // oneOf is not supported, and rarely different
			n.AnyOf, n.OneOf = n.OneOf, nil
		}
		if n.Is("object") || len(n.Properties) > 0 {
			n.AdditionalProperties = jsonschema.Never()
		}
		if len(lost) > 0 {
			n.Describe("(" + strings.Join(lost, ", ") + ")")
		}
	})
	if problem == nil && recursive(out, out, nil) {
		problem = llm.Unsupportedf("enforcing a recursive schema")
	}
	return out, problem
}

// unusualPattern reports whether a regular expression uses what Claude does not
// support: lookaround, backreferences and word boundaries.
func unusualPattern(p string) bool {
	for i := 0; i+1 < len(p); i++ {
		switch {
		case p[i] == '\\':
			if i++; strings.IndexByte("123456789bBk", p[i]) >= 0 {
				return true
			}
		case strings.HasPrefix(p[i:], "(?=") || strings.HasPrefix(p[i:], "(?!") || strings.HasPrefix(p[i:], "(?<"):
			return true
		}
	}
	return false
}

// recursive reports whether s contains itself. The path holds the references
// that lead to s.
func recursive(s, root *jsonschema.Schema, path []string) bool {
	if s.Ref != "" {
		if s.Ref == "#" || slices.Contains(path, s.Ref) {
			return true
		}
		name := s.Ref[strings.LastIndexByte(s.Ref, '/')+1:]
		if d := root.Defs[name]; d != nil && recursive(d, root, append(slices.Clip(path), s.Ref)) {
			return true
		}
	}
	found := false
	s.Children(func(c *jsonschema.Schema) { found = found || recursive(c, root, path) })
	return found
}

// complexity counts what the API limits over all schemas of a request that are
// to be enforced.
type complexity struct{ tools, optional, unions int }

func (c complexity) add(s *jsonschema.Schema) complexity {
	s.Walk(func(n *jsonschema.Schema) {
		c.optional += len(n.Properties) - len(n.Required)
		if len(n.Types) > 1 || len(n.AnyOf) > 0 {
			c.unions++
		}
	})
	return c
}

func (c complexity) fits(t trait) bool {
	if t.has(fewLimits) {
		return c.tools <= 256
	}
	return c.tools <= 20 && c.optional <= 24 && c.unions <= 16
}
