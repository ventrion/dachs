package convert

import (
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
)

// workbook writes a spreadsheet (XLSX), a table for each sheet.
func (j *job) workbook(data []byte) error {
	a, err := j.archive(data)
	if err != nil {
		return err
	}
	const main = "xl/workbook.xml"
	book, err := a.xml(main)
	if err != nil || book == nil {
		return orMissing(err, main)
	}
	links, err := a.relations(main)
	if err != nil {
		return err
	}
	s := &sheetReader{job: j}
	for _, l := range links {
		if l.kind == "sharedStrings" {
			if err := s.readShared(a, l.target); err != nil {
				return err
			}
		}
	}
	styles, err := a.xml("xl/styles.xml")
	if err != nil {
		return err
	}
	s.styles = cellStyles(styles)
	s.epoch = time.Date(1899, 12, 30, 0, 0, 0, 0, time.UTC)
	if v := book.child("workbookPr").attr("date1904"); v == "1" || v == "true" {
		s.epoch = time.Date(1904, 1, 1, 0, 0, 0, 0, time.UTC)
	}
	sheets := 0
	for sheet := range book.child("sheets").children("sheet") {
		if sheets++; j.done() || sheets > maxParts {
			break
		}
		name := sheet.attr("name")
		if sheet.attr("state") != "" && sheet.attr("state") != "visible" {
			name += " (hidden)"
		}
		r, err := a.open(links[sheet.attr("r:id")].target)
		if err != nil {
			return err
		}
		if r == nil { // such as a chart on a sheet of its own
			continue
		}
		rows, err := s.rows(r)
		r.Close()
		if err != nil {
			return err
		}
		j.heading(2, name)
		if len(rows) == 0 {
			j.block("(empty)")
		}
		j.table(rows)
	}
	return nil
}

type sheetReader struct {
	*job
	shared []string
	styles []cellStyle
	epoch  time.Time
}

func (s *sheetReader) readShared(a *archive, name string) error {
	r, err := a.open(name)
	if r == nil || err != nil {
		return err
	}
	defer r.Close()
	return s.each(r, "si", func(n *node) bool {
		s.shared = append(s.shared, strings.TrimSpace(richText(n))) // here, because many cells can have the same long text
		return s.ctx.Err() == nil
	})
}

// richText returns a text that may consist of pieces with different fonts.
func richText(n *node) string {
	var b strings.Builder
	for k := range n.children("t", "r") {
		if k.name == "r" {
			k = k.child("t")
		}
		b.WriteString(k.content())
	}
	return b.String()
}

// rows reads the cells of a sheet, as far as there is room for them. Columns
// that no cell uses are left out here already, because a file can have a cell in
// column 16,384 and nothing before it.
func (s *sheetReader) rows(r io.Reader) ([][]string, error) {
	type cell struct {
		column int
		text   string
	}
	var rows [][]cell
	var columns []int
	seen := map[int]bool{}
	size := 0
	err := s.each(r, "row", func(row *node) bool {
		var cells []cell
		column := 0
		for c := range row.children("c") {
			column++
			if n := columnOf(c.attr("r")); n > 0 {
				column = n
			}
			text := s.value(c)
			if strings.TrimSpace(text) == "" {
				continue
			}
			if !seen[column] {
				seen[column] = true
				columns = append(columns, column)
			}
			cells = append(cells, cell{column, text})
			size += min(len(text), maxCell) + 3
		}
		if len(cells) > 0 {
			rows = append(rows, cells)
		}
		s.cut = s.cut || size > s.room()
		return size <= s.room() && s.ctx.Err() == nil
	})
	if err != nil {
		return nil, err
	}
	slices.Sort(columns)
	place := map[int]int{}
	for i, c := range columns {
		place[c] = i
	}
	table := make([][]string, 0, len(rows))
	for _, cells := range rows {
		if len(table)*len(columns) > s.max { // many columns with few cells
			s.cut = true
			break
		}
		row := make([]string, len(columns))
		for _, c := range cells {
			row[place[c.column]] = c.text
		}
		table = append(table, row)
	}
	return table, nil
}

// columnOf returns the number of the column in a reference such as AB12.
func columnOf(ref string) int {
	n := 0
	for _, c := range ref {
		if c < 'A' || c > 'Z' || n > 1<<14 {
			break
		}
		n = n*26 + int(c-'A') + 1
	}
	return n
}

func (s *sheetReader) value(c *node) string {
	v := c.child("v").content()
	switch c.attr("t") {
	case "s":
		if i, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && i >= 0 && i < len(s.shared) {
			return s.shared[i]
		}
		return ""
	case "inlineStr":
		return richText(c.child("is"))
	case "b":
		if v == "1" {
			return "TRUE"
		}
		return "FALSE"
	case "", "n":
		if v == "" {
			if f := c.child("f").content(); f != "" { // never calculated
				return "=" + f
			}
			return ""
		}
		style := plainNumber
		if i := c.number("s", 0, 1<<20); i < len(s.styles) {
			style = s.styles[i]
		}
		return s.number(v, style)
	}
	return v
}

type cellStyle int

const (
	plainNumber cellStyle = iota
	percentage
	date
	elapsed // hours that can be more than 24
)

// number writes a number the way the cell shows it, as far as that changes what
// it means.
func (s *sheetReader) number(text string, style cellStyle) string {
	f, err := strconv.ParseFloat(strings.TrimSpace(text), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return text
	}
	switch {
	case style == percentage:
		return decimal(f*100) + "%"
	case style == elapsed && math.Abs(f) < 1e6:
		seconds := int64(math.Round(math.Abs(f) * 86400))
		sign := ""
		if f < 0 {
			sign = "-"
		}
		return sign + strconv.FormatInt(seconds/3600, 10) + time.Unix(seconds, 0).UTC().Format(":04:05")
	case style == date && f >= 0 && f < 2958466: // the year 10000
		days, part := math.Modf(f)
		t := s.epoch.AddDate(0, 0, int(days)).Add(time.Duration(math.Round(part*86400)) * time.Second)
		clock := strings.TrimSuffix(t.Format("15:04:05"), ":00")
		switch {
		case part == 0:
			return t.Format(time.DateOnly)
		case days == 0:
			return clock
		}
		return t.Format(time.DateOnly) + " " + clock
	}
	return decimal(f)
}

// decimal writes a number with the 15 digits that spreadsheets show, so that
// 0.1+0.2 is 0.3.
func decimal(f float64) string {
	short, _ := strconv.ParseFloat(strconv.FormatFloat(f, 'g', 15, 64), 64)
	if a := math.Abs(short); a != 0 && (a < 1e-6 || a >= 1e21) {
		return strconv.FormatFloat(short, 'g', -1, 64)
	}
	return strconv.FormatFloat(short, 'f', -1, 64)
}

// cellStyles returns what kind of numbers the styles of a workbook are for.
func cellStyles(tree *node) []cellStyle {
	formats := map[int]cellStyle{9: percentage, 10: percentage, 46: elapsed}
	for _, r := range [][2]int{{14, 22}, {27, 36}, {45, 45}, {47, 47}, {50, 58}} {
		for id := r[0]; id <= r[1]; id++ {
			formats[id] = date
		}
	}
	for n := range tree.child("numFmts").children("numFmt") {
		formats[n.number("numFmtId", 0, 1<<20)] = styleOf(n.attr("formatCode"))
	}
	var styles []cellStyle
	for n := range tree.child("cellXfs").children("xf") {
		styles = append(styles, formats[n.number("numFmtId", 0, 1<<20)])
	}
	return styles
}

// styleOf reads a format such as dd/mm/yyyy.
func styleOf(code string) cellStyle {
	code, _, _ = strings.Cut(strings.ToLower(code), ";")
	style := plainNumber
	for i := 0; i < len(code); i++ {
		switch code[i] {
		case '"':
			end := strings.IndexByte(code[i+1:], '"')
			if end < 0 {
				return style
			}
			i += end + 1
		case '\\', '_', '*':
			i++
		case '[':
			end := strings.IndexByte(code[i:], ']')
			if end < 0 {
				return style
			}
			if inside := code[i+1 : i+end]; inside != "" && strings.Trim(inside, "hms") == "" {
				return elapsed
			}
			i += end
		case 'd', 'm', 'y', 'h', 's':
			return date
		case '%':
			style = percentage
		}
	}
	return style
}
