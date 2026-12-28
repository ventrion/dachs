package evals

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
)

// Evaluator judges a trial. It can return any number of scores, also none if
// it does not apply. Evaluators are called concurrently.
//
// The evaluators of this package are structs that can be part of a dataset in
// a file; see [Registry]. For a function, use [Func].
type Evaluator interface {
	Evaluate(ctx context.Context, t *Trial) ([]Score, error)
}

// Value is what a function for [Func] can return: whether something is right,
// a number, a label, or scores with names and reasons.
type Value interface {
	~bool | ~int | ~float64 | ~string | Score | []Score
}

// Func makes an evaluator from a function that looks at the input and the
// output. If it needs more, take the [Trial] with [FuncOf].
//
//	evals.Func("short", func(ctx context.Context, question, answer string) (bool, error) {
//		return len(answer) < 100, nil
//	})
func Func[In, Out any, V Value](name string, fn func(ctx context.Context, in In, out Out) (V, error)) Evaluator {
	return FuncOf(name, func(ctx context.Context, t *Trial) (V, error) {
		var none V
		in, err := as[In](t.Input)
		if err != nil {
			return none, fmt.Errorf("the input: %w", err)
		}
		out, err := as[Out](t.Output)
		if err != nil {
			return none, fmt.Errorf("the output: %w", err)
		}
		return fn(ctx, in, out)
	})
}

// FuncOf makes an evaluator from a function that looks at the whole trial.
func FuncOf[V Value](name string, fn func(ctx context.Context, t *Trial) (V, error)) Evaluator {
	return &function{name, func(ctx context.Context, t *Trial) ([]Score, error) {
		v, err := fn(ctx, t)
		if err != nil {
			return nil, err
		}
		switch v := any(v).(type) {
		case Score:
			return []Score{v}, nil
		case []Score:
			return v, nil
		}
		return []Score{{Value: v}}, nil
	}}
}

type function struct {
	name string
	fn   func(ctx context.Context, t *Trial) ([]Score, error)
}

func (f *function) Evaluate(ctx context.Context, t *Trial) ([]Score, error) { return f.fn(ctx, t) }

// Named gives the findings of an evaluator another name. If it returns several
// with names of their own, the name goes in front of theirs.
func Named(name string, e Evaluator) Evaluator { return &named{name, e} }

type named struct {
	name string
	Evaluator
}

func (n *named) Evaluate(ctx context.Context, t *Trial) ([]Score, error) {
	scores, err := n.Evaluator.Evaluate(ctx, t)
	scores = slices.Clone(scores)
	for i := range scores {
		if len(scores) == 1 || scores[i].Name == "" {
			scores[i].Name = n.name
		} else {
			scores[i].Name = n.name + " " + scores[i].Name
		}
	}
	return scores, err
}

// nameOf returns the name for findings that have none: MaxDuration becomes "max duration".
func nameOf(e Evaluator) string {
	switch e := e.(type) {
	case *function:
		return e.name
	case *named:
		return e.name
	}
	t := reflect.TypeOf(e)
	if t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	var b strings.Builder
	for i, r := range t.Name() {
		if i > 0 && unicode.IsUpper(r) {
			b.WriteByte(' ')
		}
		b.WriteRune(unicode.ToLower(r))
	}
	return b.String()
}

// as returns v as a T, also if v was read from a file and is a map or a slice.
func as[T any](v any) (T, error) {
	t, ok := v.(T)
	if ok || v == nil {
		return t, nil
	}
	if err := jsonx.Convert(v, &t); err != nil {
		return t, fmt.Errorf("a %T is not a %T", v, t)
	}
	return t, nil
}

// normal makes a bool, float64 or string of the value of a score.
func normal(v any) (any, error) {
	r := reflect.ValueOf(v)
	switch r.Kind() {
	case reflect.Bool:
		return r.Bool(), nil
	case reflect.String:
		return r.String(), nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return float64(r.Int()), nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return float64(r.Uint()), nil
	case reflect.Float32, reflect.Float64:
		return r.Float(), nil
	}
	return nil, fmt.Errorf("a score cannot be a %T", v)
}

// equal compares values by what they are in JSON, so that a struct equals the
// map it is written as. A bool never equals a number.
func equal(a, b any) bool {
	if reflect.DeepEqual(a, b) {
		return true
	}
	x, err1 := plain(a)
	y, err2 := plain(b)
	return err1 == nil && err2 == nil && reflect.DeepEqual(x, y)
}

func plain(v any) (any, error) {
	data, err := jsonx.Marshal(v)
	if err != nil {
		return nil, err
	}
	var p any
	return p, jsonx.Unmarshal(data, &p)
}

// text returns a string as it is and everything else as JSON.
func text(v any) string {
	switch v := v.(type) {
	case nil:
		return ""
	case string:
		return v
	case fmt.Stringer:
		if reflect.TypeOf(v).Kind() == reflect.String {
			return reflect.ValueOf(v).String()
		}
	}
	if r := reflect.ValueOf(v); r.Kind() == reflect.String {
		return r.String()
	}
	data, err := jsonx.Marshal(v)
	if err != nil {
		return fmt.Sprint(v)
	}
	return string(data)
}

func short(v any) string {
	s := []rune(text(v))
	if len(s) > 100 {
		return string(s[:99]) + "…"
	}
	return string(s)
}

// Equal checks that the output is what was wanted. Cases that do not say what
// they want are skipped.
type Equal struct {
	// To is compared with instead, if it is set.
	To any `json:"to,omitzero" description:"The expected output, if it is the same for all cases"`
}

// Evaluate implements [Evaluator].
func (e Equal) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	want := e.To
	if want == nil {
		if want = t.Want; want == nil {
			return nil, nil
		}
	}
	if equal(want, t.Output) {
		return []Score{{Value: true}}, nil
	}
	return []Score{Pass(false, "got %s, want %s", short(t.Output), short(want))}, nil
}

// Contains checks that a text has a part, a list an element, or an object
// members with the given values.
type Contains struct {
	Value any  `json:"value,omitzero" description:"What the output must contain"`
	Want  bool `json:"want,omitzero" description:"Look for the expected output of the case"`
	Fold  bool `json:"fold,omitzero" description:"Ignore upper and lower case"`
	Text  bool `json:"text,omitzero" description:"Compare as text, also if it is an object or list"`
	Not   bool `json:"not,omitzero" description:"The output must not contain it"`
}

// Evaluate implements [Evaluator].
func (c Contains) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	want := c.Value
	if c.Want {
		if want = t.Want; want == nil {
			return nil, nil
		}
	}
	if want == nil {
		return nil, errors.New("Contains needs a value")
	}
	found, err := c.in(t.Output, want)
	if err != nil {
		return nil, err
	}
	if found == c.Not {
		verb := "does not contain"
		if c.Not {
			verb = "contains"
		}
		return []Score{Pass(false, "%s %s %s", short(t.Output), verb, short(want))}, nil
	}
	return []Score{{Value: true}}, nil
}

func (c Contains) in(have, want any) (bool, error) {
	have, err := plain(have)
	if err != nil {
		return false, err
	}
	if s, ok := have.(string); ok || c.Text {
		if !ok {
			s = text(have)
		}
		w := text(want)
		if c.Fold {
			s, w = strings.ToLower(s), strings.ToLower(w)
		}
		return strings.Contains(s, w), nil
	}
	same := func(a, b any) bool {
		x, ok1 := a.(string)
		y, ok2 := b.(string)
		return equal(a, b) || c.Fold && ok1 && ok2 && strings.EqualFold(x, y)
	}
	switch have := have.(type) {
	case []any:
		return slices.ContainsFunc(have, func(v any) bool { return same(v, want) }), nil
	case map[string]any:
		w, err := plain(want)
		if err != nil {
			return false, err
		}
		if key, ok := w.(string); ok {
			_, found := have[key]
			return found, nil
		}
		members, ok := w.(map[string]any)
		if !ok {
			return false, nil
		}
		for k, v := range members {
			if got, found := have[k]; !found || !same(got, v) {
				return false, nil
			}
		}
		return true, nil
	}
	return false, fmt.Errorf("a %T cannot contain something", have)
}

// Matches checks the output, as text, against a regular expression.
type Matches struct {
	Pattern string `json:"pattern"`
	Not     bool   `json:"not,omitzero" description:"The output must not match"`
}

// Evaluate implements [Evaluator].
func (m Matches) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	re, err := regexp.Compile(m.Pattern)
	if err != nil {
		return nil, err
	}
	if s := text(t.Output); re.MatchString(s) == m.Not {
		return []Score{Pass(false, "%s, pattern %s", short(s), m.Pattern)}, nil
	}
	return []Score{{Value: true}}, nil
}

// Conforms checks the output against a JSON Schema. An output that is a string
// is read as JSON.
type Conforms struct {
	Schema *jsonschema.Schema `json:"schema"`
}

// Evaluate implements [Evaluator].
func (c Conforms) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	if c.Schema == nil {
		return nil, errors.New("Conforms needs a schema")
	}
	var data jsontext.Value
	if s, ok := t.Output.(string); ok {
		data = jsontext.Value(s)
	} else {
		var err error
		if data, err = jsonx.Marshal(t.Output); err != nil {
			return nil, err
		}
	}
	if _, err := c.Schema.ValidateJSON(data); err != nil {
		return []Score{Pass(false, "%v", err)}, nil
	}
	return []Score{{Value: true}}, nil
}

// MaxDuration checks how long the function took.
type MaxDuration struct {
	Limit time.Duration `json:"limit"`
}

// Evaluate implements [Evaluator].
func (m MaxDuration) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	return []Score{Pass(t.Duration <= m.Limit, "took %v of %v", t.Duration.Round(time.Millisecond), m.Limit)}, nil
}

// MaxMetric checks that a metric is not above a limit, for example that an
// agent made no more than 3 "requests".
type MaxMetric struct {
	Metric string  `json:"metric"`
	Limit  float64 `json:"limit"`
}

// Evaluate implements [Evaluator].
func (m MaxMetric) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	v, ok := t.Metrics[m.Metric]
	if !ok {
		return []Score{{Name: "max " + m.Metric, Value: false, Reason: "there is no such metric"}}, nil
	}
	s := Pass(v <= m.Limit, "%v of %v", v, m.Limit)
	s.Name = "max " + m.Metric
	return []Score{s}, nil
}

// HasSpan checks that something has happened, or that it has not.
type HasSpan struct {
	Query Query `json:"query"`
	Not   bool  `json:"not,omitzero" description:"It must not have happened"`
}

// Evaluate implements [Evaluator].
func (h HasSpan) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	n := len(t.Trace.Find(h.Query))
	return []Score{Pass(n > 0 != h.Not, "%d found", n)}, nil
}

// noAgent is a finding for evaluators that look at tool calls. Without an
// agent there is nothing to look at, which is most likely a mistake.
func noAgent(t *Trial) []Score {
	if len(t.Trace.Find(Query{Kind: SpanAgent})) == 0 {
		return []Score{Pass(false, "no agent ran in the function")}
	}
	return nil
}

func toolNames(t *Trial, failed bool) []string {
	var names []string
	for _, c := range t.Trace.Calls(failed) {
		names = append(names, c.Name)
	}
	return names
}

// CalledTools checks which tools were called, in any order. A tool that is
// listed twice has to be called twice.
type CalledTools struct {
	Tools  []string `json:"tools"`
	Extra  bool     `json:"extra,omitzero" description:"Other calls are fine as well"`
	Failed bool     `json:"failed,omitzero" description:"Also count calls that failed"`
}

// Evaluate implements [Evaluator].
func (c CalledTools) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	if s := noAgent(t); s != nil {
		return s, nil
	}
	missing, extra := difference(c.Tools, toolNames(t, c.Failed))
	var problems []string
	if len(missing) > 0 {
		problems = append(problems, "not called: "+strings.Join(missing, ", "))
	}
	if len(extra) > 0 && !c.Extra {
		problems = append(problems, "unexpected: "+strings.Join(extra, ", "))
	}
	return []Score{{Value: len(problems) == 0, Reason: strings.Join(problems, "; ")}}, nil
}

// difference returns what is only in a and what is only in b, counting duplicates.
func difference(a, b []string) (onlyA, onlyB []string) {
	onlyB = slices.Clone(b)
	for _, s := range a {
		if i := slices.Index(onlyB, s); i >= 0 {
			onlyB = slices.Delete(onlyB, i, i+1)
		} else {
			onlyA = append(onlyA, s)
		}
	}
	return onlyA, onlyB
}

// The ways in which [Trajectory] compares.
const (
	InOrder  = "in_order"  // other calls in between lower the score
	AnyOrder = "any_order" // the order does not matter
	Exact    = "exact"     // 1 if the calls are the same, otherwise 0
)

// Trajectory compares the tools that were called with a list. The score is the
// F1 measure, from 0 for nothing in common to 1.
type Trajectory struct {
	Tools  []string `json:"tools"`
	Order  string   `json:"order,omitzero" enum:"in_order,any_order,exact" default:"in_order"`
	Failed bool     `json:"failed,omitzero" description:"Also count calls that failed"`
}

// Evaluate implements [Evaluator].
func (c Trajectory) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	if s := noAgent(t); s != nil {
		s[0].Value = 0.0
		return s, nil
	}
	got := toolNames(t, c.Failed)
	common := 0
	switch c.Order {
	case Exact:
		return []Score{{Value: map[bool]float64{true: 1}[slices.Equal(c.Tools, got)], Reason: "called " + strings.Join(got, ", ")}}, nil
	case AnyOrder:
		missing, _ := difference(c.Tools, got)
		common = len(c.Tools) - len(missing)
	case InOrder, "":
		common = commonSubsequence(c.Tools, got)
	default:
		return nil, fmt.Errorf("the order %q is not one of in_order, any_order and exact", c.Order)
	}
	if len(c.Tools) == 0 && len(got) == 0 {
		return []Score{{Value: 1.0}}, nil
	}
	f1 := 2 * float64(common) / float64(len(c.Tools)+len(got))
	return []Score{{Value: f1, Reason: fmt.Sprintf("%d of %d calls as expected, out of %d: %s", common, len(c.Tools), len(got), strings.Join(got, ", "))}}, nil
}

func commonSubsequence(a, b []string) int {
	row := make([]int, len(b)+1)
	for _, x := range a {
		diagonal := 0
		for j, y := range b {
			above := row[j+1]
			if x == y {
				row[j+1] = diagonal + 1
			} else {
				row[j+1] = max(above, row[j])
			}
			diagonal = above
		}
	}
	return row[len(b)]
}

// CalledWith checks the arguments of a tool call.
type CalledWith struct {
	Tool string         `json:"tool"`
	Args map[string]any `json:"args"`
	// Exact refuses arguments that are not in Args.
	Exact bool `json:"exact,omitzero" description:"There must be no other arguments"`
	// Call says which of several calls: 1 is the first, -1 the last, and by
	// default one of them has to fit.
	Call   int  `json:"call,omitzero" description:"Which call to look at: 1 is the first, -1 the last, 0 any"`
	Failed bool `json:"failed,omitzero" description:"Also look at calls that failed"`
}

// Evaluate implements [Evaluator].
func (c CalledWith) Evaluate(_ context.Context, t *Trial) ([]Score, error) {
	calls := slices.DeleteFunc(t.Trace.Calls(c.Failed), func(s *Span) bool { return s.Name != c.Tool })
	i := c.Call - 1
	if c.Call < 0 {
		i = len(calls) + c.Call
	}
	switch {
	case len(calls) == 0:
		return []Score{Pass(false, "%s was not called", c.Tool)}, nil
	case c.Call != 0 && (i < 0 || i >= len(calls)):
		return []Score{Pass(false, "%s was called %d times", c.Tool, len(calls))}, nil
	case c.Call != 0:
		calls = calls[i : i+1]
	}
	var seen []string
	for _, call := range calls {
		seen = append(seen, cmp.Or(string(call.Args), "{}"))
		if len(c.Args) == 0 && !c.Exact || subset(c.Args, call.Args) && (!c.Exact || equal(c.Args, call.Args)) {
			return []Score{{Value: true}}, nil
		}
	}
	return []Score{Pass(false, "called with %s", strings.Join(seen, " and "))}, nil
}
