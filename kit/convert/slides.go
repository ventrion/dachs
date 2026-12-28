package convert

import (
	"fmt"
	"strings"
)

// slides writes a presentation (PPTX), slide by slide with its notes.
func (j *job) slides(data []byte) error {
	a, err := j.archive(data)
	if err != nil {
		return err
	}
	const main = "ppt/presentation.xml"
	show, err := a.xml(main)
	if err != nil || show == nil {
		return orMissing(err, main)
	}
	links, err := a.relations(main)
	if err != nil {
		return err
	}
	number := 0
	for id := range show.child("sldIdLst").children("sldId") {
		if number++; j.done() || number > maxParts {
			break
		}
		if err := j.slide(a, links[id.attr("r:id")].target, number); err != nil {
			return err
		}
	}
	return nil
}

func (j *job) slide(a *archive, name string, number int) error {
	slide, err := a.xml(name)
	if err != nil || slide == nil {
		return orMissing(err, fmt.Sprint("slide ", number))
	}
	links, err := a.relations(name)
	if err != nil {
		return err
	}
	s := &slideWriter{job: j, links: links}
	body := s.capture(0, func() { s.shapes(slide.child("cSld", "spTree")) })
	title := fmt.Sprint("Slide ", number)
	if slide.attr("show") == "0" || slide.attr("show") == "false" {
		title += " (hidden)"
	}
	if s.title != "" {
		title += ": " + s.title
	}
	j.heading(2, title)
	j.block(body)
	for _, id := range sortedKeys(links) {
		switch l := links[id]; l.kind {
		case "diagramData":
			diagram, err := a.xml(l.target)
			if err != nil {
				return err
			}
			for point := range diagram.child("ptLst").children("pt") {
				j.listItem(0, "-", oneLine(point.child("t").content()))
			}
		case "notesSlide":
			notes, err := a.xml(l.target)
			if err != nil {
				return err
			}
			w := &slideWriter{job: j, notes: true}
			if text := w.capture(0, func() { w.shapes(notes.child("cSld", "spTree")) }); text != "" {
				j.block("Notes: " + text)
			}
		}
	}
	return nil
}

type slideWriter struct {
	*job
	links map[string]relation
	title string
	notes bool // only the text of the notes, not the picture of the slide
}

func (s *slideWriter) shapes(tree *node) {
	for n := range tree.children() {
		if s.done() {
			return
		}
		switch n.name {
		case "sp":
			kind, placeholder := "", n.child("nvSpPr", "nvPr", "ph")
			if placeholder != nil {
				kind = placeholder.attr("type")
			}
			switch {
			case kind == "sldNum" || kind == "dt" || kind == "ftr" || kind == "hdr" || s.notes && kind != "body":
			case (kind == "title" || kind == "ctrTitle") && s.title == "":
				s.title = oneLine(s.capture('c', func() { s.paragraphs(n.child("txBody"), false) }))
			default:
				s.paragraphs(n.child("txBody"), placeholder != nil && !s.notes && kind != "subTitle")
			}
		case "graphicFrame":
			if t := n.find("tbl"); t != nil {
				s.slideTable(t)
			}
		case "pic":
			if text := oneLine(n.child("nvPicPr", "cNvPr").attr("descr")); text != "" {
				s.block("[Image: " + text + "]")
			}
		case "grpSp", "AlternateContent", "Choice":
			s.shapes(n)
		}
	}
}

// paragraphs writes the text of a shape. In the main text of a slide each
// paragraph has a bullet unless it says otherwise.
func (s *slideWriter) paragraphs(body *node, list bool) {
	var numbers [9]int
	for p := range body.children("p") {
		var b strings.Builder
		for k := range p.children() {
			switch k.name {
			case "r":
				text := k.child("t").content()
				b.WriteString(link(text, s.links[k.child("rPr", "hlinkClick").attr("r:id")].target))
			case "fld":
				b.WriteString(k.child("t").content())
			case "br":
				b.WriteString("\n")
			}
		}
		props := p.child("pPr")
		level := props.number("lvl", 0, 8)
		bullet := (list || level > 0 || props.child("buChar") != nil) && props.child("buNone") == nil
		text := strings.TrimSpace(b.String())
		if text == "" {
			continue
		}
		clear(numbers[level+1:])
		if props.child("buAutoNum") != nil {
			numbers[level]++
			s.listItem(level, fmt.Sprintf("%d.", numbers[level]), text)
			continue
		}
		numbers[level] = 0
		if bullet {
			s.listItem(level, "-", text)
		} else {
			s.block(text)
		}
	}
}

func (s *slideWriter) slideTable(t *node) {
	var rows [][]string
	for tr := range t.children("tr") {
		var row []string
		for tc := range tr.children("tc") {
			row = append(row, s.capture('c', func() { s.paragraphs(tc.child("txBody"), false) }))
		}
		rows = append(rows, row)
	}
	s.table(rows)
}
