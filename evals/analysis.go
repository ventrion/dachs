package evals

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

// Analyzer looks at a report as a whole, for example to see how well a score
// predicts what is right.
type Analyzer interface {
	Analyze(ctx context.Context, r *Report) ([]Analysis, error)
}

// AnalyzerFunc makes an [Analyzer] of a function.
type AnalyzerFunc func(ctx context.Context, r *Report) ([]Analysis, error)

// Analyze implements [Analyzer].
func (f AnalyzerFunc) Analyze(ctx context.Context, r *Report) ([]Analysis, error) { return f(ctx, r) }

func analyzerName(a Analyzer) string {
	if _, ok := a.(AnalyzerFunc); ok {
		return "function"
	}
	return strings.TrimPrefix(fmt.Sprintf("%T", a), "evals.")
}

// Analysis is a result that belongs to a report as a whole. Besides the title
// one of the fields is set.
type Analysis struct {
	Title string `json:"title"`
	// Value is a single number.
	Value *float64 `json:"value,omitempty"`
	Table *Table   `json:"table,omitempty"`
	// Matrix counts how often a wanted label was given which label.
	Matrix *Matrix `json:"matrix,omitempty"`
	Plot   *Plot   `json:"plot,omitempty"`
}

// Table has rows of values.
type Table struct {
	Columns []string `json:"columns"`
	Rows    [][]any  `json:"rows"`
}

// Matrix is a confusion matrix. Counts[i][j] is how often Labels[i] was wanted
// and Labels[j] given.
type Matrix struct {
	Labels []string `json:"labels"`
	Counts [][]int  `json:"counts"`
}

// Plot has curves to be drawn.
type Plot struct {
	X      string  `json:"x"` // what the axes are
	Y      string  `json:"y"`
	Curves []Curve `json:"curves"`
}

// Curve is a line in a [Plot].
type Curve struct {
	Name   string  `json:"name"`
	Points []Point `json:"points"`
	// Steps is set if the value stays the same until the next point.
	Steps bool `json:"steps,omitzero"`
	// Reference is set for a line that others are compared with.
	Reference bool `json:"reference,omitzero"`
}

// Point is a point of a [Curve].
type Point struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	// Threshold is the score that separates right from wrong at this point.
	Threshold *float64 `json:"threshold,omitempty"`
}

func (a Analysis) write(b *strings.Builder, width int) {
	switch {
	case a.Value != nil:
		fmt.Fprintf(b, "%s: %s\n", a.Title, number(*a.Value))
	case a.Table != nil:
		t := &table{width: width, rows: [][]string{a.Table.Columns}}
		for _, row := range a.Table.Rows {
			var cells []string
			for i := range a.Table.Columns {
				s := ""
				if i < len(row) {
					if f, ok := row[i].(float64); ok {
						s = number(f)
					} else {
						s = text(row[i])
					}
				}
				cells = append(cells, s)
			}
			t.rows = append(t.rows, cells)
		}
		b.WriteString(a.Title + "\n")
		t.write(b)
	case a.Matrix != nil:
		t := &table{width: width, rows: [][]string{append([]string{"wanted \\ got"}, a.Matrix.Labels...)}}
		for i, l := range a.Matrix.Labels {
			row := []string{l}
			for _, n := range a.Matrix.Counts[i] {
				row = append(row, fmt.Sprint(n))
			}
			t.rows = append(t.rows, row)
		}
		b.WriteString(a.Title + "\n")
		t.write(b)
	case a.Plot != nil:
		var names []string
		for _, c := range a.Plot.Curves {
			names = append(names, c.Name)
		}
		fmt.Fprintf(b, "%s: a plot of %s over %s (%s)\n", a.Title, a.Plot.Y, a.Plot.X, strings.Join(names, ", "))
	}
}

// Field takes a value out of a trial, or nil if the trial has none.
type Field func(t *Trial) any

// Output, Want, ScoreOf, MetricOf and MetaOf are fields for analyzers.
var (
	Output Field = func(t *Trial) any { return t.Output }
	Want   Field = func(t *Trial) any { return t.Want }
)

// ScoreOf is the value of a score, check or label.
func ScoreOf(name string) Field {
	return func(t *Trial) any {
		if s, ok := t.Score(name); ok {
			return s.Value
		}
		return nil
	}
}

// MetricOf is the value of a metric.
func MetricOf(name string) Field {
	return func(t *Trial) any {
		if v, ok := t.Metrics[name]; ok {
			return v
		}
		return nil
	}
}

// MetaOf is a value of the case's metadata.
func MetaOf(key string) Field { return func(t *Trial) any { return t.Meta[key] } }

// Confusion counts which labels were given instead of which others. By default
// it compares outputs with what was wanted.
type Confusion struct {
	Title     string
	Got, Want Field
}

// Analyze implements [Analyzer].
func (c Confusion) Analyze(_ context.Context, r *Report) ([]Analysis, error) {
	got, want := c.Got, c.Want
	if got == nil {
		got = Output
	}
	if want == nil {
		want = Want
	}
	var pairs [][2]string
	var labels []string
	for _, t := range r.Trials {
		if t.Error != "" {
			continue
		}
		g, w := got(t), want(t)
		if g == nil || w == nil {
			continue
		}
		p := [2]string{text(w), text(g)}
		pairs, labels = append(pairs, p), append(labels, p[0], p[1])
	}
	slices.Sort(labels)
	labels = slices.Compact(labels)
	m := &Matrix{Labels: labels, Counts: make([][]int, len(labels))}
	for i := range m.Counts {
		m.Counts[i] = make([]int, len(labels))
	}
	for _, p := range pairs {
		i, _ := slices.BinarySearch(labels, p[0])
		j, _ := slices.BinarySearch(labels, p[1])
		m.Counts[i][j]++
	}
	return []Analysis{{Title: cmp.Or(c.Title, "Confusion matrix"), Matrix: m}}, nil
}

// Curves shows how well a number separates cases that are right from those
// that are not. It calculates the ROC curve and the precision-recall curve
// with the areas under them, and the distributions of both kinds with the
// Kolmogorov-Smirnov statistic.
type Curves struct {
	// Name is what the number is, for the titles.
	Name string
	// Number is higher for cases that are supposed to be right.
	Number Field
	// Right says whether a case really is. The default is Want. Anything but
	// false, zero and an empty text counts as right.
	Right Field
	// Points is how many points a curve has at most. The default is 100. The
	// areas are calculated with all of them.
	Points int
}

// Analyze implements [Analyzer].
func (c Curves) Analyze(_ context.Context, r *Report) ([]Analysis, error) {
	if c.Number == nil {
		return nil, errors.New("Curves needs a number")
	}
	right := c.Right
	if right == nil {
		right = Want
	}
	type sample struct {
		score float64
		right bool
	}
	var samples []sample
	positives := 0
	for _, t := range r.Trials {
		if t.Error != "" {
			continue
		}
		v, ok := right(t), true
		if v == nil || c.Number(t) == nil {
			continue
		}
		if v, _ = normal(v); v == false || v == 0.0 || v == "" {
			ok = false
		}
		n, _ := normal(c.Number(t))
		score, isNumber := n.(float64)
		if b, isBool := n.(bool); isBool {
			isNumber = true
			if b {
				score = 1
			}
		}
		if !isNumber || math.IsNaN(score) {
			return nil, fmt.Errorf("%s is not a number in %s", cmp.Or(c.Name, "the value"), t.name())
		}
		samples = append(samples, sample{score, ok})
		if ok {
			positives++
		}
	}
	negatives := len(samples) - positives
	if positives == 0 || negatives == 0 {
		return nil, fmt.Errorf("there must be cases that are right and cases that are not, but there are %d and %d", positives, negatives)
	}
	slices.SortStableFunc(samples, func(a, b sample) int { return cmp.Compare(b.score, a.score) })

	highest := math.Nextafter(samples[0].score, math.Inf(1))
	roc := []Point{{0, 0, &highest}}
	pr := []Point{{0, 1, &highest}} // nothing is chosen yet
	var ks float64
	var cdfRight, cdfWrong []Point
	tp, fp := 0, 0
	for i := 0; i < len(samples); {
		score := samples[i].score
		// Seen from below, these are the shares that are not above the score.
		notAboveRight, notAboveWrong := 1-share(tp, positives), 1-share(fp, negatives)
		cdfRight, cdfWrong = append(cdfRight, Point{X: score, Y: notAboveRight}), append(cdfWrong, Point{X: score, Y: notAboveWrong})
		for ; i < len(samples) && samples[i].score == score; i++ {
			if samples[i].right {
				tp++
			} else {
				fp++
			}
		}
		ks = max(ks, math.Abs(share(tp, positives)-share(fp, negatives)))
		roc = append(roc, Point{share(fp, negatives), share(tp, positives), &score})
		pr = append(pr, Point{share(tp, positives), share(tp, tp+fp), &score})
	}
	lowest := samples[len(samples)-1].score
	cdfRight, cdfWrong = append(cdfRight, Point{X: lowest}), append(cdfWrong, Point{X: lowest})
	slices.Reverse(cdfRight)
	slices.Reverse(cdfWrong)

	name := ""
	if c.Name != "" {
		name = " of " + c.Name
	}
	n := cmp.Or(c.Points, 100)
	rocArea, prArea := area(roc), area(pr)
	return []Analysis{
		{Title: "ROC curve" + name, Plot: &Plot{X: "false positive rate", Y: "true positive rate", Curves: []Curve{
			{Name: r.Name, Points: thin(roc, n)},
			{Name: "random", Points: []Point{{}, {X: 1, Y: 1}}, Reference: true},
		}}},
		{Title: "Area under the ROC curve" + name, Value: &rocArea},
		{Title: "Precision and recall" + name, Plot: &Plot{X: "recall", Y: "precision", Curves: []Curve{{Name: r.Name, Points: thin(pr, n)}}}},
		{Title: "Area under the precision-recall curve" + name, Value: &prArea},
		{Title: "Distribution" + name, Plot: &Plot{X: cmp.Or(c.Name, "value"), Y: "share of cases up to it", Curves: []Curve{
			{Name: "right", Points: thin(cdfRight, n), Steps: true},
			{Name: "not right", Points: thin(cdfWrong, n), Steps: true},
		}}},
		{Title: "Kolmogorov-Smirnov statistic" + name, Value: &ks},
	}, nil
}

func share(n, of int) float64 { return float64(n) / float64(of) }

func area(p []Point) float64 {
	sum := 0.0
	for i := 1; i < len(p); i++ {
		sum += (p[i].X - p[i-1].X) * (p[i].Y + p[i-1].Y) / 2
	}
	return sum
}

// thin keeps at most n points, evenly spread and including both ends.
func thin(p []Point, n int) []Point {
	if len(p) <= n || n < 2 {
		return p
	}
	out := make([]Point, n)
	for i := range n {
		out[i] = p[i*(len(p)-1)/(n-1)]
	}
	return out
}
