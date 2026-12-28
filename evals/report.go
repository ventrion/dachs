package evals

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Report has the results of running a dataset. It can be saved as JSON with
// [Report.Save], for example to compare a later one with it.
type Report struct {
	Name     string         `json:"name"`
	Dataset  string         `json:"dataset,omitzero"`
	Meta     map[string]any `json:"meta,omitempty"`
	Start    time.Time      `json:"start"`
	Duration time.Duration  `json:"duration"`
	// Trials are in the order of the cases.
	Trials   []*Trial   `json:"trials"`
	Analyses []Analysis `json:"analyses,omitempty"`
	// Failures are errors of analyzers.
	Failures []Failure `json:"failures,omitempty"`
}

// Save writes the report as JSON.
func (r *Report) Save(w io.Writer) error {
	data, err := jsonx.Marshal(r)
	if err != nil {
		return fmt.Errorf("evals: saving the report: %w", err)
	}
	_, err = w.Write(append(data, '\n'))
	return err
}

// Load reads a report that was saved. Inputs and outputs in it are what JSON
// decodes to, but [Func] converts them to the types it needs.
func Load(r io.Reader) (*Report, error) {
	var report Report
	if err := jsonx.Read(r, &report); err != nil {
		return nil, fmt.Errorf("evals: loading a report: %w", err)
	}
	return &report, nil
}

// Summary has averages.
type Summary struct {
	Trials int `json:"trials"`
	Errors int `json:"errors,omitzero"` // trials whose function failed
	// Checks is how often something was right, from 0 to 1.
	Checks map[string]float64 `json:"checks,omitempty"`
	// Pass is the same for all of them together. It is 0 if there are none.
	Pass    float64            `json:"pass"`
	Scores  map[string]float64 `json:"scores,omitempty"`
	Metrics map[string]float64 `json:"metrics,omitempty"`
	// Labels is how often each label was given, from 0 to 1.
	Labels   map[string]map[string]float64 `json:"labels,omitempty"`
	Duration time.Duration                 `json:"duration"`
}

// Group has the trials of one case.
type Group struct {
	Case    string
	Trials  []*Trial
	Summary Summary
}

// Groups returns the trials by case, in the order of the cases.
func (r *Report) Groups() []Group {
	var groups []Group
	index := map[string]int{}
	for _, t := range r.Trials {
		i, ok := index[t.Case]
		if !ok {
			i = len(groups)
			index[t.Case] = i
			groups = append(groups, Group{Case: t.Case})
		}
		groups[i].Trials = append(groups[i].Trials, t)
	}
	for i := range groups {
		groups[i].Summary = summarize(groups[i].Trials)
	}
	return groups
}

// Summary returns the averages of all cases. Every case counts the same, also
// if some of its trials failed.
func (r *Report) Summary() Summary {
	groups := r.Groups()
	total := Summary{Trials: len(r.Trials)}
	var pass, duration mean
	checks, scores, metrics := means{}, means{}, means{}
	labels := map[string]means{}
	counts := map[string]*mean{}
	for _, g := range groups {
		s := g.Summary
		total.Errors += s.Errors
		if len(s.Checks) > 0 {
			pass.add(s.Pass)
		}
		if s.Errors < s.Trials {
			duration.add(float64(s.Duration))
		}
		checks.add(s.Checks)
		scores.add(s.Scores)
		metrics.add(s.Metrics)
		for name, l := range s.Labels {
			if labels[name] == nil {
				labels[name], counts[name] = means{}, &mean{}
			}
			counts[name].n++
			labels[name].add(l)
		}
	}
	total.Pass, total.Duration = pass.value(), time.Duration(duration.value())
	total.Checks, total.Scores, total.Metrics = checks.values(), scores.values(), metrics.values()
	for name, l := range labels {
		for _, m := range l {
			m.n = counts[name].n // a label that a case does not have counts as 0
		}
		if total.Labels == nil {
			total.Labels = map[string]map[string]float64{}
		}
		total.Labels[name] = l.values()
	}
	return total
}

type mean struct {
	sum float64
	n   int
}

func (m *mean) add(v float64) { m.sum += v; m.n++ }

func (m *mean) value() float64 {
	if m.n == 0 {
		return 0
	}
	return m.sum / float64(m.n)
}

type means map[string]*mean

func (m means) add(values map[string]float64) {
	for name, v := range values {
		if m[name] == nil {
			m[name] = &mean{}
		}
		m[name].add(v)
	}
}

func (m means) values() map[string]float64 {
	if len(m) == 0 {
		return nil
	}
	v := make(map[string]float64, len(m))
	for name, x := range m {
		v[name] = x.value()
	}
	return v
}

func summarize(trials []*Trial) Summary {
	s := Summary{Trials: len(trials)}
	var pass, duration mean
	checks, scores, metrics := means{}, means{}, means{}
	labels, counts := map[string]map[string]float64{}, map[string]float64{}
	for _, t := range trials {
		if t.Error != "" {
			s.Errors++
			continue
		}
		duration.add(float64(t.Duration))
		metrics.add(t.Metrics)
		for _, x := range t.Scores {
			switch v := x.Value.(type) {
			case bool:
				n := 0.0
				if v {
					n = 1
				}
				pass.add(n)
				checks.add(map[string]float64{x.Name: n})
			case float64:
				scores.add(map[string]float64{x.Name: v})
			case string:
				if labels[x.Name] == nil {
					labels[x.Name] = map[string]float64{}
				}
				labels[x.Name][v]++
				counts[x.Name]++
			}
		}
	}
	for name, l := range labels {
		for k := range l {
			l[k] /= counts[name]
		}
		s.Labels = labels
	}
	s.Pass, s.Duration = pass.value(), time.Duration(duration.value())
	s.Checks, s.Scores, s.Metrics = checks.values(), scores.values(), metrics.values()
	return s
}

// Criteria say when a report is good enough. The zero value wants every check
// to be right and nothing to fail.
type Criteria struct {
	// MinPass is the part of the checks in all trials that has to be right. The default is 1.
	MinPass float64
	// MinScores are lower limits for the averages of scores and of single checks.
	MinScores map[string]float64
	// MaxMetrics are upper limits for the averages of metrics.
	MaxMetrics map[string]float64
	// AllowErrors accepts trials whose function failed, and AllowFailures
	// evaluators and analyzers that did not work.
	AllowErrors   bool
	AllowFailures bool
	// AllowNoChecks accepts a report without checks. Otherwise that is an
	// error, since most likely an evaluator is missing.
	AllowNoChecks bool
}

// Check returns an error that lists what is wrong, or nil.
func (r *Report) Check(c Criteria) error {
	var errs []error
	fail := func(format string, args ...any) { errs = append(errs, fmt.Errorf(format, args...)) }
	right, all := 0, 0
	var wrong []string
	for _, t := range r.Trials {
		name := t.name()
		if t.Error != "" && !c.AllowErrors {
			fail("%s: %s", name, t.Error)
		}
		for _, s := range t.Scores {
			if ok, isCheck := s.Value.(bool); isCheck {
				all++
				if ok {
					right++
				} else {
					wrong = append(wrong, strings.TrimSuffix(fmt.Sprintf("%s: %s is not right: %s", name, s.Name, s.Reason), ": "))
				}
			}
		}
		for _, f := range t.Failures {
			if !c.AllowFailures {
				fail("%s: evaluator %s: %s", name, f.Name, f.Error)
			}
		}
	}
	for _, f := range r.Failures {
		if !c.AllowFailures {
			fail("analyzer %s: %s", f.Name, f.Error)
		}
	}
	want := cmp.Or(c.MinPass, 1)
	switch {
	case all == 0 && !c.AllowNoChecks && len(c.MinScores) == 0:
		fail("nothing was checked")
	case all > 0 && float64(right)/float64(all) < want:
		if want < 1 {
			fail("%d of %d checks are right, which is less than %v%%", right, all, 100*want)
		}
		for _, w := range wrong {
			fail("%s", w)
		}
	}
	s := r.Summary()
	for _, name := range order(c.MinScores) {
		v, ok := s.Scores[name]
		if !ok {
			v, ok = s.Checks[name]
		}
		if !ok {
			fail("there is no score %s", name)
		} else if v < c.MinScores[name] {
			fail("%s is %s on average, less than %v", name, number(v), c.MinScores[name])
		}
	}
	for _, name := range order(c.MaxMetrics) {
		if v := s.Metrics[name]; v > c.MaxMetrics[name] {
			fail("%s is %s on average, more than %v", name, number(v), c.MaxMetrics[name])
		}
	}
	return errors.Join(errs...)
}

func (t *Trial) name() string {
	if t.Repeat > 0 {
		return fmt.Sprintf("%s (%d)", t.Case, t.Repeat)
	}
	return t.Case
}

// TableOptions say what [Report.Table] shows besides scores and durations.
type TableOptions struct {
	Input, Output, Want bool
	Meta, Attributes    bool
	Metrics             bool
	// Reasons shows why something is not right or how a score came about.
	Reasons bool
	// Trials shows each trial if cases ran repeatedly, not only their averages.
	Trials bool
	// Baseline is an earlier report to compare with.
	Baseline *Report
	// Width is the greatest width of a column. The default is 40.
	Width int
}

// String returns a table with the outputs and scores.
func (r *Report) String() string {
	var b strings.Builder
	r.Table(&b, TableOptions{Output: true, Reasons: true, Metrics: true})
	return b.String()
}

// Table writes the report as a table.
func (r *Report) Table(w io.Writer, o TableOptions) error {
	tab := &table{width: cmp.Or(o.Width, 40)}
	head := []string{"Case"}
	column := func(on bool, name string) {
		if on {
			head = append(head, name)
		}
	}
	column(o.Input, "Input")
	column(o.Want, "Want")
	column(o.Output, "Output")
	column(o.Meta, "Meta")
	column(o.Attributes, "Attributes")
	column(true, "Scores")
	column(o.Metrics, "Metrics")
	column(true, "Duration")
	tab.rows = append(tab.rows, head)

	var before map[string]Group
	var total *Summary
	if o.Baseline != nil {
		before = map[string]Group{}
		for _, g := range o.Baseline.Groups() {
			before[g.Case] = g
		}
		total = new(o.Baseline.Summary())
	}
	row := func(name string, t *Trial, s Summary, old *Summary, reasons []*Trial) {
		cells := []string{name}
		if o.Input {
			cells = append(cells, cell(t, func(t *Trial) any { return t.Input }))
		}
		if o.Want {
			cells = append(cells, cell(t, func(t *Trial) any { return t.Want }))
		}
		if o.Output {
			out := cell(t, func(t *Trial) any { return t.Output })
			if t != nil && t.Error != "" {
				out = "failed: " + t.Error
			}
			cells = append(cells, out)
		}
		if o.Meta {
			cells = append(cells, cell(t, func(t *Trial) any { return pairs(t.Meta) }))
		}
		if o.Attributes {
			cells = append(cells, cell(t, func(t *Trial) any { return pairs(t.Attributes) }))
		}
		cells = append(cells, scoreCell(s, old, reasons))
		if o.Metrics {
			var lines []string
			for _, name := range order(s.Metrics) {
				lines = append(lines, name+": "+change(s.Metrics[name], old, func(s *Summary) (float64, bool) { v, ok := s.Metrics[name]; return v, ok }, number))
			}
			cells = append(cells, strings.Join(lines, "\n"))
		}
		cells = append(cells, change(float64(s.Duration), old, func(s *Summary) (float64, bool) { return float64(s.Duration), s.Duration > 0 }, duration))
		tab.rows = append(tab.rows, cells)
	}

	groups := r.Groups()
	for _, g := range groups {
		var old *Summary
		if b, ok := before[g.Case]; ok {
			old = &b.Summary
		}
		first := g.Trials[0]
		if len(g.Trials) > 1 {
			row(fmt.Sprintf("%s (×%d)", g.Case, len(g.Trials)), nil, g.Summary, old, nil)
			if !o.Trials {
				continue
			}
			for _, t := range g.Trials {
				row("  "+t.name(), t, summarize([]*Trial{t}), nil, reasonsOf(o, t))
			}
			continue
		}
		row(first.name(), first, g.Summary, old, reasonsOf(o, first))
	}
	if len(groups) > 1 {
		row("Average", nil, r.Summary(), total, nil)
		tab.footer = true
	}

	var b strings.Builder
	title := "Evaluation " + r.Name
	if o.Baseline != nil {
		title += " compared with " + o.Baseline.Name
	}
	fmt.Fprintln(&b, title)
	tab.write(&b)
	for _, a := range r.Analyses {
		b.WriteByte('\n')
		a.write(&b, tab.width)
	}
	for _, t := range r.Trials {
		for _, f := range t.Failures {
			fmt.Fprintf(&b, "%s: evaluator %s failed: %s\n", t.name(), f.Name, f.Error)
		}
	}
	for _, f := range r.Failures {
		fmt.Fprintf(&b, "Analyzer %s failed: %s\n", f.Name, f.Error)
	}
	if o.Baseline != nil {
		for _, g := range o.Baseline.Groups() {
			if !slices.ContainsFunc(groups, func(n Group) bool { return n.Case == g.Case }) {
				fmt.Fprintf(&b, "%s is only in %s.\n", g.Case, o.Baseline.Name)
			}
		}
	}
	_, err := io.WriteString(w, b.String())
	return err
}

func reasonsOf(o TableOptions, t *Trial) []*Trial {
	if o.Reasons {
		return []*Trial{t}
	}
	return nil
}

func cell(t *Trial, value func(*Trial) any) string {
	if t == nil {
		return ""
	}
	return text(value(t))
}

func pairs(m map[string]any) string {
	var lines []string
	for _, k := range order(m) {
		lines = append(lines, k+": "+text(m[k]))
	}
	return strings.Join(lines, "\n")
}

func scoreCell(s Summary, old *Summary, reasons []*Trial) string {
	why := func(name string) string {
		for _, t := range reasons {
			if x, ok := t.Score(name); ok && x.Reason != "" && x.Value != true {
				return " (" + x.Reason + ")"
			}
		}
		return ""
	}
	var lines []string
	for _, name := range order(s.Checks) {
		get := func(s *Summary) (float64, bool) { v, ok := s.Checks[name]; return v, ok }
		format := percent
		if s.Trials == 1 {
			format = func(v float64) string {
				switch v {
				case 0:
					return "✗"
				case 1:
					return "✓"
				}
				return percent(v)
			}
		}
		lines = append(lines, name+": "+change(s.Checks[name], old, get, format)+why(name))
	}
	for _, name := range order(s.Scores) {
		lines = append(lines, name+": "+change(s.Scores[name], old, func(s *Summary) (float64, bool) { v, ok := s.Scores[name]; return v, ok }, number)+why(name))
	}
	for _, name := range order(s.Labels) {
		label := labelText(s.Labels[name])
		if old != nil && old.Labels[name] != nil && !maps.Equal(old.Labels[name], s.Labels[name]) {
			label = labelText(old.Labels[name]) + " → " + label
		}
		lines = append(lines, name+": "+label+why(name))
	}
	return strings.Join(lines, "\n")
}

func labelText(l map[string]float64) string {
	names := slices.SortedFunc(maps.Keys(l), func(a, b string) int { return cmp.Or(cmp.Compare(l[b], l[a]), cmp.Compare(a, b)) })
	for i, n := range names {
		if l[n] < 1 {
			names[i] = n + " " + percent(l[n])
		}
	}
	return strings.Join(names, ", ")
}

// change formats a value and, if there is one, the value it had before.
func change(v float64, old *Summary, get func(*Summary) (float64, bool), format func(float64) string) string {
	now := format(v)
	if old == nil {
		return now
	}
	was, ok := get(old)
	if !ok {
		return now + " (new)"
	}
	if format(was) == now {
		return now
	}
	diff := ""
	if was != 0 {
		diff = fmt.Sprintf(" (%+.1f%%)", 100*(v-was)/math.Abs(was))
	}
	return format(was) + " → " + now + diff
}

func percent(v float64) string { return strconv.FormatFloat(math.Round(1000*v)/10, 'f', -1, 64) + "%" }

func duration(v float64) string {
	d := time.Duration(v)
	switch {
	case d >= time.Minute:
		return d.Round(time.Second).String()
	case d >= time.Second:
		return d.Round(10 * time.Millisecond).String()
	case d >= time.Millisecond:
		return d.Round(100 * time.Microsecond).String()
	}
	return d.Round(100 * time.Nanosecond).String()
}

// number formats with at least three significant digits.
func number(v float64) string {
	if v == math.Trunc(v) && math.Abs(v) < 1e15 {
		return strconv.FormatFloat(v, 'f', -1, 64)
	}
	digits := 3 - int(math.Ceil(math.Log10(math.Abs(v))))
	return strconv.FormatFloat(v, 'f', max(digits, 1), 64)
}

// table draws rows of cells that can have several lines.
type table struct {
	rows   [][]string // the first is the header
	footer bool
	width  int
}

func (t *table) write(b *strings.Builder) {
	lines := make([][][]string, len(t.rows)) // row, column, line
	widths := make([]int, len(t.rows[0]))
	for i, row := range t.rows {
		for c, s := range row {
			wrapped := wrap(s, t.width)
			lines[i] = append(lines[i], wrapped)
			for _, l := range wrapped {
				widths[c] = max(widths[c], utf8.RuneCountInString(l))
			}
		}
	}
	rule := func(left, mid, right string) {
		for c, w := range widths {
			b.WriteString(map[bool]string{true: left, false: mid}[c == 0])
			b.WriteString(strings.Repeat("─", w+2))
		}
		b.WriteString(right + "\n")
	}
	rule("┌", "┬", "┐")
	for i, row := range lines {
		if i > 0 {
			rule("├", "┼", "┤")
		}
		height := 1
		for _, c := range row {
			height = max(height, len(c))
		}
		for l := range height {
			for c, w := range widths {
				s := ""
				if l < len(row[c]) {
					s = row[c][l]
				}
				b.WriteString("│ " + s + strings.Repeat(" ", w-utf8.RuneCountInString(s)) + " ")
			}
			b.WriteString("│\n")
		}
	}
	rule("└", "┴", "┘")
}

// wrap breaks a text into lines of at most width characters, between words if possible.
func wrap(s string, width int) []string {
	var lines []string
	for line := range strings.SplitSeq(strings.ReplaceAll(s, "\t", "    "), "\n") {
		r := []rune(strings.TrimRight(line, "\r "))
		for len(r) > width {
			cut := width
			for i := width; i > width/2; i-- {
				if r[i] == ' ' {
					cut = i
					break
				}
			}
			lines = append(lines, strings.TrimRight(string(r[:cut]), " "))
			r = []rune(strings.TrimLeft(string(r[cut:]), " "))
		}
		lines = append(lines, string(r))
	}
	const most = 20
	if len(lines) > most {
		lines = append(lines[:most-1], fmt.Sprintf("… %d more lines", len(lines)-most+1))
	}
	return lines
}

// Analyze runs analyzers and adds what they find to the report.
func (r *Report) Analyze(ctx context.Context, analyzers ...Analyzer) {
	for _, a := range analyzers {
		found, err := a.Analyze(ctx, r)
		if err != nil {
			r.Failures = append(r.Failures, Failure{analyzerName(a), err.Error()})
		}
		r.Analyses = append(r.Analyses, found...)
	}
}
