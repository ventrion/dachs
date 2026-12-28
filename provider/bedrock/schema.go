package bedrock

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// enforceable returns the form of s that Bedrock accepts for constrained
// decoding: objects are closed, and keywords that it refuses move to the
// descriptions, where the model can read them. It returns an error if s cannot
// be expressed like that.
func enforceable(s *jsonschema.Schema) (*jsonschema.Schema, error) {
	if _, ok := jsonschema.Inline(s); !ok {
		return nil, llm.Unsupportedf("enforcing a recursive schema with Bedrock")
	}
	out := s.Clone()
	var problem error
	out.Walk(func(n *jsonschema.Schema) {
		if n.Is("object") || len(n.Properties) > 0 {
			open := n.AdditionalProperties != nil && (n.AdditionalProperties.Bool == nil || *n.AdditionalProperties.Bool)
			if open || len(n.PatternProperties) > 0 || len(n.Properties) == 0 && n.AdditionalProperties == nil {
				problem = llm.Unsupportedf("enforcing a schema that allows properties with any name with Bedrock")
			}
			n.AdditionalProperties = jsonschema.Never()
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
		n.Minimum, n.Maximum, n.ExclusiveMinimum, n.ExclusiveMaximum, n.MultipleOf = nil, nil, nil, nil, nil
		if n.MinItems != nil && *n.MinItems > 1 {
			lose(true, "minItems", n.MinItems)
			n.MinItems = new(1)
		}
		lose(n.MaxItems != nil, "maxItems", n.MaxItems)
		lose(n.UniqueItems, "uniqueItems", true)
		n.MaxItems, n.UniqueItems = nil, false
		if unusualPattern(n.Pattern) {
			lose(true, "pattern", n.Pattern)
			n.Pattern = ""
		}
		for _, k := range slices.Sorted(maps.Keys(n.Extra)) {
			lose(!strings.HasPrefix(k, "$"), k, n.Extra[k])
		}
		n.Extra = nil
		if len(lost) > 0 {
			n.Describe("(" + strings.Join(lost, ", ") + ")")
		}
	})
	return out, problem
}

// unusualPattern reports whether a regular expression uses lookaround or
// backreferences, which Bedrock refuses.
func unusualPattern(p string) bool {
	for i := 0; i+1 < len(p); i++ {
		switch {
		case p[i] == '\\':
			if i++; p[i] >= '1' && p[i] <= '9' || p[i] == 'k' {
				return true
			}
		case strings.HasPrefix(p[i:], "(?=") || strings.HasPrefix(p[i:], "(?!") || strings.HasPrefix(p[i:], "(?<") || strings.HasPrefix(p[i:], "(?P="):
			return true
		}
	}
	return false
}
