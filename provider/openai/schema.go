package openai

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

var strictFormats = []string{"date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid"}

// Parameters returns the schema to send for s, and whether constrained
// decoding can be used with it. If strict is nil, that is so only if nothing
// is lost by it: all properties are required and all keywords are supported.
func Parameters(s *jsonschema.Schema, strict *bool, q Quirks) (*jsonschema.Schema, bool) {
	if s == nil {
		s = jsonschema.Object()
	}
	if q.InlineRefs {
		s, _ = jsonschema.Inline(s)
	}
	if q.PlainSchema {
		return plainSchema(s), false
	}
	if q.NoStrict || strict != nil && !*strict {
		return s, false
	}
	out, ok := jsonschema.Strict(s)
	lossless := ok
	out.Walk(func(n *jsonschema.Schema) {
		var lost []string
		note := func(set bool, text string, args ...any) {
			if set {
				lost = append(lost, fmt.Sprintf(text, args...))
			}
		}
		note(n.MinLength != nil, "minLength=%v", deref(n.MinLength))
		note(n.MaxLength != nil, "maxLength=%v", deref(n.MaxLength))
		note(n.UniqueItems, "uniqueItems=true")
		for _, k := range slices.Sorted(maps.Keys(n.Extra)) {
			note(true, "%s=%v", k, n.Extra[k])
		}
		note(n.Format != "" && !slices.Contains(strictFormats, n.Format), "format=%s", n.Format)
		lookaround := n.Pattern != "" && (strings.Contains(n.Pattern, "(?=") || strings.Contains(n.Pattern, "(?!") || strings.Contains(n.Pattern, "(?<"))
		note(lookaround, "pattern=%s", n.Pattern)
		if n.OneOf != nil && n.AnyOf == nil { // not supported, and rarely different
			n.AnyOf, n.OneOf = n.OneOf, nil
		}
		if n.PropertyNames != nil || n.If != nil || n.Not != nil || len(n.AllOf) > 0 || len(n.PrefixItems) > 0 {
			ok = false
		}
		if len(lost) == 0 {
			return
		}
		lossless = false
		n.MinLength, n.MaxLength, n.UniqueItems, n.Extra = nil, nil, false, nil
		if !slices.Contains(strictFormats, n.Format) {
			n.Format = ""
		}
		if lookaround {
			n.Pattern = ""
		}
		n.Describe("(" + strings.Join(lost, ", ") + ")")
	})
	if strict == nil {
		s.Walk(func(n *jsonschema.Schema) {
			if len(n.Required) != len(n.Properties) {
				lossless = false
			}
		})
		ok = ok && lossless
	}
	if !ok {
		return s, false
	}
	return out, true
}

// plainSchema expresses null, constants, unions and limits in the way Google did
// before it understood JSON schemas. What cannot be said that way becomes part
// of the description.
func plainSchema(s *jsonschema.Schema) *jsonschema.Schema {
	s = s.Clone()
	s.Walk(func(n *jsonschema.Schema) {
		if n.OneOf != nil && n.AnyOf == nil {
			n.AnyOf, n.OneOf = n.OneOf, nil
		}
		options := slices.DeleteFunc(slices.Clone(n.AnyOf), func(o *jsonschema.Schema) bool { return o.Is("null") })
		types := slices.DeleteFunc(slices.Clone(n.Types), func(t string) bool { return t == "null" })
		nullable := len(options) < len(n.AnyOf) || len(types) > 0 && len(types) < len(n.Types)
		if n.AnyOf = options; nullable && len(options) == 1 {
			description := n.Description
			*n = *options[0]
			n.Description = cmp.Or(description, n.Description)
		} else if nullable {
			n.Types = types
		}
		if nullable {
			n.Extra = maps.Clone(n.Extra)
			if n.Extra == nil {
				n.Extra = map[string]any{}
			}
			n.Extra["nullable"] = true
		}
		if n.Const != nil {
			n.Enum, n.Const = []any{n.Const}, nil
		}
		if slices.ContainsFunc(n.Enum, func(v any) bool { _, ok := v.(string); return !ok }) {
			n.Describe(fmt.Sprintf("(one of %v)", n.Enum))
			n.Enum = nil
		}
		for _, limit := range []struct {
			sign  string
			value **float64
		}{{">", &n.ExclusiveMinimum}, {"<", &n.ExclusiveMaximum}} {
			if *limit.value != nil {
				n.Describe(fmt.Sprintf("(%s %v)", limit.sign, **limit.value))
				*limit.value = nil
			}
		}
		if n.Format != "" {
			n.Describe("(format: " + n.Format + ")")
		}
		n.Format, n.Title, n.Examples = "", "", nil
	})
	return s
}

func deref(p *int) int {
	if p == nil {
		return 0
	}
	return *p
}

// always is strictness for output, where a schema that needs changes is still
// better enforced than not.
func always(s *bool) *bool {
	if s == nil {
		return new(true)
	}
	return s
}

func toolStrict(t llm.ToolSpec) *bool {
	if t.Output {
		return always(t.Strict)
	}
	return t.Strict
}
