package convert

import (
	"fmt"
	"strings"

	"github.com/ventrion/dachs/llm"
)

// openDocument writes the text of the formats of LibreOffice (ODT, ODS, ODP).
func (j *job) openDocument(data []byte) error {
	a, err := j.archive(data)
	if err != nil {
		return err
	}
	manifest, err := a.xml("META-INF/manifest.xml")
	if err != nil {
		return err
	}
	if manifest.find("encryption-data") != nil {
		return llm.Unsupportedf("reading encrypted documents")
	}
	const main = "content.xml"
	doc, err := a.xml(main)
	if err != nil || doc == nil {
		return orMissing(err, main)
	}
	o := &openWriter{job: j, numbered: map[string]bool{}, titles: map[string]bool{"Title": true}}
	for style := range doc.child("automatic-styles").children("style") {
		o.titles[style.attr("name")] = style.attr("parent-style-name") == "Title"
	}
	for list := range doc.child("automatic-styles").children("list-style") {
		for level := range list.children("list-level-style-number") {
			o.numbered[fmt.Sprint(list.attr("name"), level.number("level", 1, 10))] = level.attr("num-format") != ""
		}
	}
	for kind := range doc.child("body").children("text", "spreadsheet", "presentation", "drawing") {
		o.body(kind)
	}
	for i, note := range o.notes {
		j.block(fmt.Sprintf("[^%d]: %s", i+1, note))
	}
	return nil
}

type openWriter struct {
	*job
	titles   map[string]bool // styles of paragraphs
	numbered map[string]bool // styles of lists, with their level
	notes    []string
	frames   []*node // found in the current paragraph
	pages    int
}

func (o *openWriter) body(n *node) {
	for k := range n.children() {
		if o.done() {
			return
		}
		switch k.name {
		case "h":
			o.heading(k.number("outline-level", 1, 10), o.paragraph(k))
		case "p":
			if text := o.paragraph(k); o.titles[k.attr("style-name")] {
				o.heading(1, text)
			} else {
				o.block(text)
			}
		case "list":
			o.list(k, k.attr("style-name"), 1)
		case "table":
			if n.name == "spreadsheet" {
				o.heading(2, k.attr("name"))
			}
			o.openTable(k)
		case "page":
			o.pages++
			title, rest := o.page(k)
			o.heading(2, strings.TrimSuffix(fmt.Sprintf("Slide %d: %s", o.pages, title), ": "))
			o.body(rest)
		case "notes":
			_, rest := o.page(k)
			if text := o.capture(0, func() { o.body(rest) }); text != "" {
				o.block("Notes: " + text)
			}
		case "frame":
			o.frame(k)
		case "tracked-changes", "page-thumbnail", "forms", "annotation", "sequence-decls", "variable-decls", "database-ranges", "named-expressions":
		default: // sections, text boxes, shapes
			o.body(k)
		}
		for len(o.frames) > 0 {
			frame := o.frames[0]
			o.frames = o.frames[1:]
			o.frame(frame)
		}
	}
}

// page splits a slide, or its notes, into the title and the rest. What is the
// same on all slides is left out.
func (o *openWriter) page(n *node) (title string, rest *node) {
	rest = &node{}
	for k := range n.children() {
		switch class := k.attr("class"); {
		case class == "title" && title == "":
			title = oneLine(o.capture('c', func() { o.frame(k) }))
		case class == "page-number", class == "date-time", class == "header", class == "footer":
		default:
			rest.kids = append(rest.kids, k)
		}
	}
	return title, rest
}

// frame writes a text box or table, or the description of a picture.
func (o *openWriter) frame(n *node) {
	text := oneLine(n.child("desc").content())
	if text == "" {
		text = oneLine(n.child("title").content())
	}
	if text != "" && n.child("image") != nil {
		o.block("[Image: " + text + "]")
	}
	for k := range n.children("text-box") {
		o.body(k)
	}
	for k := range n.children("table") {
		o.openTable(k)
	}
}

func (o *openWriter) paragraph(n *node) string {
	var b strings.Builder
	o.inline(&b, n)
	return strings.TrimSpace(b.String())
}

func (o *openWriter) inline(b *strings.Builder, n *node) {
	for k := range n.children() {
		switch k.name {
		case "":
			// Line breaks and indentation of the file mean a single space.
			text := strings.Join(strings.Fields(k.text), " ")
			if text == "" || strings.ContainsAny(k.text[:1], " \n\t\r") {
				text = " " + text
			}
			if len(text) > 1 && strings.ContainsAny(k.text[len(k.text)-1:], " \n\t\r") {
				text += " "
			}
			b.WriteString(text)
		case "s":
			b.WriteString(strings.Repeat(" ", k.number("c", 1, 100)))
		case "tab":
			b.WriteString("\t")
		case "line-break":
			b.WriteString("\n")
		case "a":
			var text strings.Builder
			o.inline(&text, k)
			b.WriteString(link(text.String(), k.attr("href")))
		case "note":
			text := oneLine(o.capture('c', func() { o.body(k.child("note-body")) }))
			o.notes = append(o.notes, text)
			fmt.Fprintf(b, "[^%d]", len(o.notes))
		case "annotation":
			text := oneLine(o.capture('c', func() {
				for p := range k.children("p", "list") {
					o.body(&node{kids: []*node{p}})
				}
			}))
			if text != "" {
				fmt.Fprintf(b, " [Comment by %s: %s]", oneLine(k.child("creator").content()), text)
			}
		case "frame", "custom-shape":
			o.frames = append(o.frames, k)
		case "ruby-text", "tracked-changes":
		default:
			o.inline(b, k)
		}
	}
}

func (o *openWriter) list(n *node, style string, level int) {
	number := 0
	for item := range n.children("list-item", "list-header") {
		marker := "-"
		if number++; o.numbered[fmt.Sprint(style, level)] {
			marker = fmt.Sprintf("%d.", number)
		}
		var text strings.Builder
		flush := func() {
			o.listItem(level-1, marker, text.String())
			text.Reset()
		}
		for k := range item.children() {
			if k.name == "list" {
				flush()
				o.list(k, style, level+1)
				continue
			}
			text.WriteString(o.capture(0, func() { o.body(&node{kids: []*node{k}}) }) + "\n")
		}
		flush()
	}
}

func (o *openWriter) openTable(t *node) {
	var rows [][]string
	size := 0
	var visit func(*node)
	visit = func(n *node) {
		for k := range n.children() {
			if size > o.room() || o.ctx.Err() != nil {
				o.cut = true
				return
			}
			switch k.name {
			case "table-row":
				row := o.row(k)
				// A sheet is filled up with a million empty rows, but a value can
				// be repeated, too.
				times := 1
				if len(row) > 0 {
					times = k.number("number-rows-repeated", 1, 1000)
				}
				for _, cell := range row {
					size += times * (len(cell) + 3)
				}
				for range times {
					rows = append(rows, row)
				}
			case "table-header-rows", "table-rows", "table-row-group":
				visit(k)
			}
		}
	}
	visit(t)
	o.table(rows)
}

func (o *openWriter) row(n *node) []string {
	var row []string
	empty := 0 // cells whose text has not come yet
	for c := range n.children("table-cell", "covered-table-cell") {
		text := o.capture('c', func() { o.body(c) })
		times := c.number("number-columns-repeated", 1, 1<<14)
		if empty += times; text == "" {
			continue
		}
		if len(row)+empty > 1<<14 {
			o.cut = true
			break
		}
		row = append(row, make([]string, empty-times)...)
		empty = 0
		for range min(times, 100) {
			row = append(row, text)
		}
	}
	return row
}
