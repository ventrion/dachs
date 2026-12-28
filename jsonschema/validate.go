package jsonschema

import (
	"bytes"
	"encoding/json/jsontext"
	"fmt"
	"maps"
	"math"
	"math/big"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Problem is one way in which a value does not match a schema.
type Problem struct {
	// Path locates the value, such as "items[2].price". It is empty for the root.
	Path string
	// Message completes the sentence "<path> ...", such as "must be a string, not a number".
	Message string
}

func (p Problem) String() string {
	if p.Path == "" {
		return "the value " + p.Message
	}
	return p.Path + " " + p.Message
}

// ValidationError lists everything wrong with a value, so that a model can fix
// all of it in one attempt.
type ValidationError struct{ Problems []Problem }

func (e *ValidationError) Error() string {
	lines := make([]string, len(e.Problems))
	for i, p := range e.Problems {
		lines[i] = p.String()
	}
	return strings.Join(lines, "; ")
}

// Validate checks a decoded JSON value (nil, bool, float64, string, []any or
// map[string]any). It returns a [*ValidationError] when the value does not match.
func (s *Schema) Validate(value any) error {
	v := validator{root: s}
	v.check(s, value, "", 0)
	if len(v.problems) == 0 {
		return nil
	}
	return &ValidationError{v.problems}
}

// ValidateJSON decodes data, fills in defaults for absent members and checks
// the result. It returns the completed document.
func (s *Schema) ValidateJSON(data []byte) ([]byte, error) {
	var value any
	if err := jsonx.Unmarshal(data, &value); err != nil {
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}
	completed, changed, err := s.complete(data, s, 0)
	if err != nil {
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}
	if changed {
		data, value = completed, nil
		if err := jsonx.Unmarshal(data, &value); err != nil {
			return nil, err
		}
	}
	return data, s.Validate(value)
}

const maxDepth = 200 // bounds recursive schemas against deeply nested input

// complete adds the defaults of absent members to data, which is valid JSON. The
// rest stays as it is, down to the digits of numbers.
func (s *Schema) complete(data jsontext.Value, root *Schema, depth int) (_ jsontext.Value, changed bool, err error) {
	if s == nil || depth > maxDepth {
		return data, false, nil
	}
	s = s.resolve(root)
	kind := data.Kind()
	if kind != '{' && (kind != '[' || s.Items == nil) || kind == '{' && len(s.Properties) == 0 {
		return data, false, nil
	}
	dec := jsontext.NewDecoder(bytes.NewReader(data), jsonx.Decode)
	if _, err := dec.ReadToken(); err != nil {
		return nil, false, err
	}
	out := []byte{byte(kind)}
	seen := map[string]bool{}
	for dec.PeekKind() != '}' && dec.PeekKind() != ']' {
		child := s.Items
		if kind == '{' {
			name, err := dec.ReadValue()
			if err != nil {
				return nil, false, err
			}
			if len(out) > 1 {
				out = append(out, ',')
			}
			out = append(append(out, name...), ':')
			unquoted, err := jsontext.AppendUnquote(nil, name)
			if err != nil {
				return nil, false, err
			}
			seen[string(unquoted)] = true
			child = s.Property(string(unquoted))
		} else if len(out) > 1 {
			out = append(out, ',')
		}
		v, err := dec.ReadValue()
		if err != nil {
			return nil, false, err
		}
		v, inner, err := child.complete(slices.Clone(v), root, depth+1)
		if err != nil {
			return nil, false, err
		}
		out, changed = append(out, v...), changed || inner
	}
	if kind == '[' {
		return append(out, ']'), changed, nil
	}
	for _, p := range s.Properties {
		if seen[p.Name] || p.Schema.Default == nil {
			continue
		}
		v, err := jsonx.Marshal(p.Schema.Default)
		if err != nil {
			return nil, false, err
		}
		if len(out) > 1 {
			out = append(out, ',')
		}
		if out, err = jsontext.AppendQuote(out, p.Name); err != nil {
			return nil, false, err
		}
		out, changed = append(append(out, ':'), v...), true
	}
	return append(out, '}'), changed, nil
}

// resolve follows local references. Unknown references resolve to s itself.
func (s *Schema) resolve(root *Schema) *Schema {
	for range 16 {
		switch {
		case s.Ref == "":
			return s
		case s.Ref == "#":
			return root
		}
		_, name, ok := strings.Cut(s.Ref, "/$defs/")
		if !ok {
			_, name, ok = strings.Cut(s.Ref, "/definitions/")
		}
		target := root.Defs[name]
		if !ok || target == nil {
			return s
		}
		s = target
	}
	return s
}

type validator struct {
	root     *Schema
	problems []Problem
}

func (v *validator) fail(path, format string, args ...any) {
	v.problems = append(v.problems, Problem{path, fmt.Sprintf(format, args...)})
}

// matches reports whether value satisfies s, without recording problems.
func (v *validator) matches(s *Schema, value any, depth int) bool {
	sub := validator{root: v.root}
	sub.check(s, value, "", depth)
	return len(sub.problems) == 0
}

func (v *validator) check(s *Schema, value any, path string, depth int) {
	if s == nil {
		return
	}
	if depth > maxDepth {
		v.fail(path, "is nested too deeply")
		return
	}
	if s.Bool != nil {
		if !*s.Bool {
			v.fail(path, "is not allowed")
		}
		return
	}
	if s.Ref != "" {
		if target := s.resolve(v.root); target != s {
			v.check(target, value, path, depth+1)
		}
	}
	if len(s.Types) > 0 && !slices.ContainsFunc(s.Types, func(t string) bool { return hasType(value, t) }) {
		v.fail(path, "must be %s, not %s", describeTypes(s.Types), article(typeOf(value)))
		return
	}
	if s.Enum != nil && !slices.ContainsFunc(s.Enum, func(e any) bool { return equal(e, value) }) {
		v.fail(path, "must be one of %s, not %s", list(s.Enum), brief(value))
	}
	if s.Const != nil && !equal(s.Const, value) {
		v.fail(path, "must be %s, not %s", brief(s.Const), brief(value))
	}
	switch value := value.(type) {
	case string:
		v.checkString(s, value, path)
	case map[string]any:
		v.checkObject(s, value, path, depth)
	case []any:
		v.checkArray(s, value, path, depth)
	default:
		if n, ok := number(value); ok {
			v.checkNumber(s, n, path)
		}
	}
	for _, sub := range s.AllOf {
		v.check(sub, value, path, depth+1)
	}
	if len(s.AnyOf) > 0 {
		v.checkAny(s.AnyOf, value, path, depth)
	}
	if len(s.OneOf) > 0 {
		n := 0
		for _, sub := range s.OneOf {
			if v.matches(sub, value, depth+1) {
				n++
			}
		}
		if n == 0 {
			v.checkAny(s.OneOf, value, path, depth)
		} else if n > 1 {
			v.fail(path, "matches %d alternatives but must match exactly one", n)
		}
	}
	if s.If != nil {
		if v.matches(s.If, value, depth+1) {
			v.check(s.Then, value, path, depth+1)
		} else {
			v.check(s.Else, value, path, depth+1)
		}
	}
	if s.Not != nil && v.matches(s.Not, value, depth+1) {
		v.fail(path, "has a value that is not allowed")
	}
}

// checkAny reports the problems of the closest alternative, which tells a
// model more than "matches no alternative".
func (v *validator) checkAny(options []*Schema, value any, path string, depth int) {
	var best []Problem
	bestScore := math.MaxInt
	for _, sub := range options {
		attempt := validator{root: v.root}
		attempt.check(sub, value, path, depth+1)
		if len(attempt.problems) == 0 {
			return
		}
		score := len(attempt.problems)
		if t := sub.resolve(v.root).Types; len(t) > 0 && !slices.ContainsFunc(t, func(t string) bool { return hasType(value, t) }) {
			score += 1000 // the wrong type altogether
		}
		if score < bestScore {
			best, bestScore = attempt.problems, score
		}
	}
	if bestScore >= 1000 && len(options) > 1 {
		var types []string
		for _, sub := range options {
			types = append(types, sub.resolve(v.root).Types...)
		}
		if len(types) > 0 {
			v.fail(path, "must be %s, not %s", describeTypes(types), article(typeOf(value)))
			return
		}
	}
	v.problems = append(v.problems, best...)
}

var patterns sync.Map // pattern source to *regexp.Regexp, or nil when Go cannot compile it

func (v *validator) checkString(s *Schema, value, path string) {
	n := utf8.RuneCountInString(value)
	if s.MinLength != nil && n < *s.MinLength {
		v.fail(path, "must have at least %d characters, not %d", *s.MinLength, n)
	}
	if s.MaxLength != nil && n > *s.MaxLength {
		v.fail(path, "must have at most %d characters, not %d", *s.MaxLength, n)
	}
	if s.Pattern != "" && !matchPattern(s.Pattern, value, true) {
		v.fail(path, "must match the pattern %s", s.Pattern)
	}
}

// matchPattern reports whether text matches pattern, or fallback for ECMA
// syntax that Go's regexp package cannot compile.
func matchPattern(pattern, text string, fallback bool) bool {
	cached, ok := patterns.Load(pattern)
	if !ok {
		re, _ := regexp.Compile(pattern)
		cached, _ = patterns.LoadOrStore(pattern, re)
	}
	if re := cached.(*regexp.Regexp); re != nil {
		return re.MatchString(text)
	}
	return fallback
}

func (v *validator) checkNumber(s *Schema, n float64, path string) {
	if s.Minimum != nil && n < *s.Minimum {
		v.fail(path, "must be at least %s, not %s", num(*s.Minimum), num(n))
	}
	if s.Maximum != nil && n > *s.Maximum {
		v.fail(path, "must be at most %s, not %s", num(*s.Maximum), num(n))
	}
	if s.ExclusiveMinimum != nil && n <= *s.ExclusiveMinimum {
		v.fail(path, "must be greater than %s, not %s", num(*s.ExclusiveMinimum), num(n))
	}
	if s.ExclusiveMaximum != nil && n >= *s.ExclusiveMaximum {
		v.fail(path, "must be less than %s, not %s", num(*s.ExclusiveMaximum), num(n))
	}
	if m := s.MultipleOf; m != nil && *m > 0 && !multipleOf(n, *m) {
		v.fail(path, "must be a multiple of %s, not %s", num(*m), num(n))
	}
}

// multipleOf works on the decimal text of both numbers, because 0.3 is a
// multiple of 0.1 to everyone but a float64.
func multipleOf(n, m float64) bool {
	a, ok1 := new(big.Rat).SetString(num(n))
	b, ok2 := new(big.Rat).SetString(num(m))
	return ok1 && ok2 && new(big.Rat).Quo(a, b).IsInt()
}

func (v *validator) checkObject(s *Schema, value map[string]any, path string, depth int) {
	for _, name := range s.Required {
		if _, ok := value[name]; !ok {
			v.fail(join(path, name), "is required")
		}
	}
	for _, p := range s.Properties {
		if child, ok := value[p.Name]; ok {
			v.check(p.Schema, child, join(path, p.Name), depth+1)
		}
	}
	if s.AdditionalProperties == nil && s.PatternProperties == nil && s.PropertyNames == nil {
		return
	}
	for _, name := range slices.Sorted(maps.Keys(value)) {
		v.check(s.PropertyNames, name, join(path, name), depth+1)
		known := s.Property(name) != nil
		for pattern, sub := range s.PatternProperties {
			if matchPattern(pattern, name, false) {
				known = true
				v.check(sub, value[name], join(path, name), depth+1)
			}
		}
		if known || s.AdditionalProperties == nil {
			continue
		}
		if b := s.AdditionalProperties.Bool; b != nil && !*b {
			v.fail(join(path, name), "is not a known property%s", suggest(name, s.Properties))
			continue
		}
		v.check(s.AdditionalProperties, value[name], join(path, name), depth+1)
	}
}

func suggest(name string, props []Property) string {
	if len(props) == 0 {
		return ""
	}
	names := make([]string, len(props))
	for i, p := range props {
		names[i] = p.Name
	}
	if len(names) > 20 {
		names = append(names[:20], "...")
	}
	return " (known: " + strings.Join(names, ", ") + ")"
}

func (v *validator) checkArray(s *Schema, value []any, path string, depth int) {
	if s.MinItems != nil && len(value) < *s.MinItems {
		v.fail(path, "must have at least %d items, not %d", *s.MinItems, len(value))
	}
	if s.MaxItems != nil && len(value) > *s.MaxItems {
		v.fail(path, "must have at most %d items, not %d", *s.MaxItems, len(value))
	}
	if s.UniqueItems {
		for i := range value {
			for j := range i {
				if equal(value[i], value[j]) {
					v.fail(path, "must not repeat items: %s and %s are equal", at("", j), at("", i))
					break
				}
			}
		}
	}
	for i, item := range value {
		if i < len(s.PrefixItems) {
			v.check(s.PrefixItems[i], item, at(path, i), depth+1)
		} else {
			v.check(s.Items, item, at(path, i), depth+1)
		}
	}
}

func join(path, name string) string {
	if path == "" {
		return name
	}
	return path + "." + name
}

func at(path string, i int) string { return path + "[" + strconv.Itoa(i) + "]" }

func num(f float64) string { return strconv.FormatFloat(f, 'g', -1, 64) }

func number(v any) (float64, bool) {
	switch v := v.(type) {
	case float64:
		return v, true
	case nil, bool, string:
		return 0, false
	}
	switch r := reflect.ValueOf(v); {
	case r.CanInt():
		return float64(r.Int()), true
	case r.CanUint():
		return float64(r.Uint()), true
	case r.CanFloat():
		return r.Float(), true
	}
	return 0, false
}

func typeOf(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case string:
		return "string"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	}
	if _, ok := number(v); ok {
		return "number"
	}
	return ""
}

func hasType(v any, t string) bool {
	if t == "integer" {
		n, ok := number(v)
		return ok && n == math.Trunc(n)
	}
	return typeOf(v) == t
}

func equal(a, b any) bool {
	if x, ok := number(a); ok {
		y, ok := number(b)
		return ok && x == y
	}
	return reflect.DeepEqual(a, b)
}

func article(t string) string {
	switch t {
	case "null":
		return "null"
	case "array", "object", "integer":
		return "an " + t
	}
	return "a " + t
}

func describeTypes(types []string) string {
	var out []string
	for _, t := range types {
		if a := article(t); !slices.Contains(out, a) {
			out = append(out, a)
		}
	}
	if len(out) == 1 {
		return out[0]
	}
	return strings.Join(out[:len(out)-1], ", ") + " or " + out[len(out)-1]
}

func brief(v any) string {
	text := string(jsonx.MustMarshal(v))
	if utf8.RuneCountInString(text) > 80 {
		text = string([]rune(text)[:80]) + "..."
	}
	return text
}

func list(values []any) string {
	out := make([]string, 0, len(values))
	for i, v := range values {
		if i == 50 {
			out = append(out, fmt.Sprintf("... (%d more)", len(values)-i))
			break
		}
		out = append(out, brief(v))
	}
	return strings.Join(out, ", ")
}
