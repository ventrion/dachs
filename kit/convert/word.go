package convert

import (
	"fmt"
	"iter"
	"strconv"
	"strings"
)

// word writes a document of a word processor (DOCX).
func (j *job) word(data []byte) error {
	a, err := j.archive(data)
	if err != nil {
		return err
	}
	const main = "word/document.xml"
	doc, err := a.xml(main)
	if err != nil || doc == nil {
		return orMissing(err, main)
	}
	w := &wordWriter{job: j}
	if w.links, err = a.relations(main); err != nil {
		return err
	}
	styles, err := a.xml("word/styles.xml")
	if err != nil {
		return err
	}
	numbering, err := a.xml("word/numbering.xml")
	if err != nil {
		return err
	}
	w.styles, w.lists = readStyles(styles), readLists(numbering)
	w.body(doc.child("body"))
	for _, notes := range []struct{ part, element, mark string }{
		{"word/footnotes.xml", "footnote", ""}, {"word/endnotes.xml", "endnote", "e"}, {"word/comments.xml", "comment", "c"},
	} {
		tree, err := a.xml(notes.part)
		if err != nil {
			return err
		}
		for n := range tree.children(notes.element) {
			if j.done() {
				return nil
			}
			if t := n.attr("type"); t != "" && t != "normal" { // lines between text and notes
				continue
			}
			text := oneLine(w.capture('c', func() { w.body(n) }))
			if author := n.attr("author"); author != "" {
				text = "(comment by " + oneLine(author) + ") " + text
			}
			if strings.TrimSpace(text) != "" {
				j.block("[^" + notes.mark + n.attr("id") + "]: " + text)
			}
		}
	}
	return nil
}

func orMissing(err error, part string) error {
	if err != nil {
		return err
	}
	return fmt.Errorf("damaged file: it has no %s", part)
}

type wordWriter struct {
	*job
	links  map[string]relation
	styles map[string]wordStyle
	lists  *wordLists
	boxes  []*node // found in the current paragraph
}

// wordStyle is what a style says about the structure of a document.
type wordStyle struct {
	base  string
	level int // of a heading, from 1
	list  string
	depth int
}

func readStyles(tree *node) map[string]wordStyle {
	styles := map[string]wordStyle{}
	for n := range tree.children("style") {
		s := wordStyle{base: n.child("basedOn").attr("val")}
		// The names of built-in styles are English in all languages.
		name := strings.ToLower(n.child("name").attr("val"))
		if level, ok := strings.CutPrefix(name, "heading "); ok {
			s.level, _ = strconv.Atoi(level)
		} else if name == "title" {
			s.level = 1
		} else if l := n.child("pPr", "outlineLvl"); l != nil {
			s.level = l.number("val", 0, 9) + 1
		}
		num := n.child("pPr", "numPr")
		s.list, s.depth = num.child("numId").attr("val"), num.child("ilvl").number("val", 0, 8)
		styles[n.attr("styleId")] = s
	}
	return styles
}

// structure returns the level of the heading and the list a paragraph has
// because of its own properties or its style.
func (w *wordWriter) structure(props *node) (level int, list string, depth int) {
	if l := props.child("outlineLvl"); l != nil {
		level = l.number("val", 0, 9) + 1
	}
	if num := props.child("numPr"); num != nil {
		list, depth = num.child("numId").attr("val"), num.child("ilvl").number("val", 0, 8)
	}
	id := props.child("pStyle").attr("val")
	for range 10 { // styles that are based on each other
		s, ok := w.styles[id]
		if !ok {
			break
		}
		if level == 0 {
			level = s.level
		}
		if list == "" {
			list, depth = s.list, s.depth
		}
		id = s.base
	}
	if level > 9 { // the level of ordinary text
		level = 0
	}
	return level, list, depth
}

// body writes paragraphs and tables, wherever they are in n.
func (w *wordWriter) body(n *node) {
	for k := range n.children() {
		if w.done() {
			return
		}
		switch k.name {
		case "p":
			w.paragraph(k)
		case "tbl":
			w.wordTable(k)
		case "del", "moveFrom", "sdtPr", "sectPr", "tcPr", "Fallback":
		default: // such as a content control
			w.body(k)
		}
	}
}

func (w *wordWriter) paragraph(p *node) {
	var b strings.Builder
	w.inline(&b, p)
	text := strings.TrimSpace(b.String())
	boxes := w.boxes
	w.boxes = nil
	level, list, depth := w.structure(p.child("pPr"))
	label := ""
	if text != "" {
		label = w.lists.next(list, depth)
	}
	switch {
	case level > 0:
		w.heading(level, strings.TrimPrefix(label+" ", "- ")+text)
	case label != "":
		w.listItem(depth, label, text)
	default:
		w.block(text)
	}
	for _, box := range boxes {
		w.body(box)
	}
}

// inline writes the text of a paragraph.
func (w *wordWriter) inline(b *strings.Builder, n *node) {
	for k := range n.children() {
		switch k.name {
		case "t":
			b.WriteString(k.content())
		case "tab", "ptab":
			b.WriteString("\t")
		case "br", "cr":
			b.WriteString("\n")
		case "noBreakHyphen":
			b.WriteString("-")
		case "footnoteReference":
			b.WriteString("[^" + k.attr("id") + "]")
		case "endnoteReference":
			b.WriteString("[^e" + k.attr("id") + "]")
		case "commentReference":
			b.WriteString("[^c" + k.attr("id") + "]")
		case "docPr":
			if text := oneLine(k.attr("descr")); text != "" {
				b.WriteString("[Image: " + text + "]")
			}
		case "txbxContent":
			w.boxes = append(w.boxes, k)
		case "hyperlink":
			var text strings.Builder
			w.inline(&text, k)
			b.WriteString(link(text.String(), w.links[k.attr("r:id")].target))
		case "r":
			var text strings.Builder
			w.inline(&text, k)
			if props := k.child("rPr"); struck(props.child("strike")) || struck(props.child("dstrike")) {
				b.WriteString(strike(text.String()))
			} else {
				b.WriteString(text.String())
			}
		case "del", "moveFrom", "instrText", "delText", "pPr", "rPr", "sdtPr", "Fallback":
		default:
			w.inline(b, k)
		}
	}
}

func struck(n *node) bool {
	return n != nil && n.attr("val") != "0" && n.attr("val") != "false"
}

func strike(text string) string {
	if strings.TrimSpace(text) == "" {
		return text
	}
	return "~~" + text + "~~"
}

// link returns a link to an address, or only its text if it leads to another
// place in the same document.
func link(text, target string) string {
	if t := strings.TrimSpace(text); t == "" || t == target || !isAddress(target) {
		return text
	}
	return "[" + text + "](" + target + ")"
}

func isAddress(target string) bool {
	scheme, _, ok := strings.Cut(target, ":")
	switch strings.ToLower(scheme) {
	case "http", "https", "mailto":
		return ok && len(target) <= 2000 && !strings.ContainsAny(target, " \n\t()<>")
	}
	return false
}

func (w *wordWriter) wordTable(t *node) {
	// Frames can be nested, so their text is written only once.
	var only *node
	cells := 0
	for tr := range w.parts(t, "tr") {
		for only = range w.parts(tr, "tc") {
			cells++
		}
	}
	if cells == 1 { // a frame around a text
		w.body(only)
		return
	}
	var rows [][]string
	for tr := range w.parts(t, "tr") {
		if w.done() {
			return
		}
		var row []string
		for tc := range w.parts(tr, "tc") {
			props := tc.child("tcPr")
			text := ""
			if merge := props.child("vMerge"); merge == nil || merge.attr("val") == "restart" {
				text = w.capture('c', func() { w.body(tc) })
			}
			row = append(row, text)
			row = append(row, make([]string, props.child("gridSpan").number("val", 1, 64)-1)...)
		}
		rows = append(rows, row)
	}
	w.table(rows)
}

// parts returns the rows of a table or the cells of a row, also those within a
// content control or an insertion.
func (w *wordWriter) parts(n *node, name string) iter.Seq[*node] {
	return func(yield func(*node) bool) {
		var visit func(*node) bool
		visit = func(n *node) bool {
			for k := range n.children(name, "sdt", "sdtContent", "ins", "customXml") {
				if k.name == name {
					if !yield(k) {
						return false
					}
				} else if !visit(k) {
					return false
				}
			}
			return true
		}
		visit(n)
	}
}

// wordLists knows the numbers of lists. They matter because a text can refer to
// them, as in "see 4.2 (b)".
type wordLists struct {
	numbers  map[string]string // the kind of each list
	kinds    map[string][9]wordLevel
	counters map[string]*[9]int
	restarts map[string]bool // lists that do not continue others of their kind
}

type wordLevel struct {
	format, label string
	start         int
}

func readLists(tree *node) *wordLists {
	l := &wordLists{map[string]string{}, map[string][9]wordLevel{}, map[string]*[9]int{}, map[string]bool{}}
	for n := range tree.children("abstractNum") {
		var levels [9]wordLevel
		for lvl := range n.children("lvl") {
			levels[lvl.number("ilvl", 0, 8)] = wordLevel{
				lvl.child("numFmt").attr("val"), lvl.child("lvlText").attr("val"), lvl.child("start").number("val", 0, 1<<20),
			}
		}
		l.kinds[n.attr("abstractNumId")] = levels
	}
	for n := range tree.children("num") {
		id := n.attr("numId")
		l.numbers[id] = n.child("abstractNumId").attr("val")
		l.restarts[id] = n.find("startOverride") != nil
	}
	return l
}

// next returns the label of the next item of a list, or "" if there is no such
// list.
func (l *wordLists) next(list string, depth int) string {
	kind, ok := l.numbers[list]
	levels, known := l.kinds[kind]
	if !ok || !known {
		return ""
	}
	if levels[depth].format == "bullet" {
		return "-"
	}
	key := "kind " + kind
	if l.restarts[list] {
		key = "list " + list
	}
	count := l.counters[key]
	if count == nil {
		count = &[9]int{}
		l.counters[key] = count
	}
	count[depth]++
	for i := depth + 1; i < len(count); i++ {
		count[i] = 0
	}
	if levels[depth].format == "none" {
		return ""
	}
	label := levels[depth].label
	for i := range depth + 1 {
		n := max(count[i], 1) + levels[i].start - 1
		label = strings.ReplaceAll(label, "%"+strconv.Itoa(i+1), number(n, levels[i].format))
	}
	return strings.TrimSpace(label)
}

// number writes a number the way a list does.
func number(n int, format string) string {
	switch format {
	case "lowerLetter", "upperLetter":
		if n < 1 || n > 26*20 {
			break
		}
		s := strings.Repeat(string(rune('a'+(n-1)%26)), (n-1)/26+1)
		if format == "upperLetter" {
			s = strings.ToUpper(s)
		}
		return s
	case "lowerRoman", "upperRoman":
		if n < 1 || n > 3999 {
			break
		}
		var b strings.Builder
		for _, r := range []struct {
			value int
			text  string
		}{{1000, "m"}, {900, "cm"}, {500, "d"}, {400, "cd"}, {100, "c"}, {90, "xc"}, {50, "l"}, {40, "xl"}, {10, "x"}, {9, "ix"}, {5, "v"}, {4, "iv"}, {1, "i"}} {
			for ; n >= r.value; n -= r.value {
				b.WriteString(r.text)
			}
		}
		if format == "upperRoman" {
			return strings.ToUpper(b.String())
		}
		return b.String()
	}
	return strconv.Itoa(n)
}
