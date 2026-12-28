package convert

import (
	"bytes"
	"fmt"
	"html"
	"net/url"
	"path"
	"regexp"
	"slices"
	"strings"

	"github.com/ventrion/dachs/llm"
)

// page writes a web page.
func (j *job) page(data []byte) error {
	text, err := decodePage(data, "")
	if err != nil {
		return err
	}
	j.html(text)
	return nil
}

var charset = regexp.MustCompile(`(?i)<(?:meta|\?xml)[^>]+(?:charset|encoding)\s*=\s*["']?([\w-]+)`)

// decodePage decodes a page whose encoding is given by name, or by itself.
func decodePage(data []byte, name string) (string, error) {
	if m := charset.FindSubmatch(data[:min(len(data), 2<<10)]); name == "" && m != nil && wide(data) == 0 {
		name = string(m[1])
	}
	return decodeCharset(name, data)
}

func (j *job) html(text string) {
	h := &pageWriter{j}
	tree := j.parse(text)
	if title := tree.find("title"); title != nil && tree.find("h1") == nil {
		h.heading(1, title.content())
	}
	h.blocks(tree)
}

// parse reads HTML the way browsers do in the cases that matter: missing end
// tags, tags that overlap, and attributes without quotes.
func (j *job) parse(text string) *node {
	root := &node{name: "document"}
	open := []*node{root}
	for i := 0; text != ""; i++ {
		if j.nodes--; j.nodes <= 0 || i%1000 == 0 && j.ctx.Err() != nil {
			j.cut = true
			break
		}
		last := open[len(open)-1]
		if text[0] != '<' || len(text) < 2 || !strings.ContainsRune("!?/", rune(text[1])) && !isLetter(text[1]) {
			end := strings.IndexByte(text[1:], '<') + 1
			if end == 0 {
				end = len(text)
			}
			last.kids = append(last.kids, &node{text: html.UnescapeString(text[:end])})
			text = text[end:]
			continue
		}
		if strings.HasPrefix(text, "<!--") {
			_, text, _ = strings.Cut(text[4:], "-->")
			continue
		}
		if text[1] == '!' || text[1] == '?' {
			_, text, _ = strings.Cut(text, ">")
			continue
		}
		var tag *node
		var closed bool
		if text[1] == '/' {
			tag, _, text = readTag(text[2:])
			// An end tag without a start tag means nothing.
			for n := len(open) - 1; n > 0 && open[n].name != "table"; n-- {
				if open[n].name == tag.name {
					open = open[:n]
					break
				}
			}
			if tag.name == "table" {
				for n := len(open) - 1; n > 0; n-- {
					if open[n].name == "table" {
						open = open[:n]
						break
					}
				}
			}
			continue
		}
		tag, closed, text = readTag(text[1:])
		if ends := endedBy[tag.name]; ends != nil {
			for n := len(open) - 1; n > 0 && !slices.Contains(ends.within, open[n].name); n-- {
				if slices.Contains(ends.tags, open[n].name) {
					open = open[:n]
					break
				}
			}
			last = open[len(open)-1]
		}
		last.kids = append(last.kids, tag)
		switch tag.name {
		case "script", "style", "noscript", "template", "textarea", "title", "svg", "iframe": // no tags inside, or none that matter
			inside, rest := untilTag(text, tag.name)
			if tag.name == "title" || tag.name == "textarea" {
				tag.kids = []*node{{text: html.UnescapeString(inside)}}
			}
			text = rest
		case "br", "img", "hr", "input", "meta", "link", "area", "base", "col", "embed", "param", "source", "track", "wbr":
		default:
			if !closed && len(open) < maxDepth {
				open = append(open, tag)
			}
		}
	}
	root.markBlocks()
	return root
}

func isLetter(c byte) bool { return 'a' <= c|0x20 && c|0x20 <= 'z' }

// endedBy says which open elements a start tag closes, up to the next element
// of within.
var endedBy = func() map[string]*struct{ tags, within []string } {
	type rule = struct{ tags, within []string }
	cell := &rule{[]string{"td", "th"}, []string{"table"}}
	rules := map[string]*rule{
		"li": {[]string{"li"}, []string{"ul", "ol", "table"}}, "td": cell, "th": cell,
		"tr": {[]string{"tr"}, []string{"table"}}, "option": {[]string{"option"}, []string{"select"}},
		"dt": {[]string{"dt", "dd"}, []string{"dl"}}, "dd": {[]string{"dt", "dd"}, []string{"dl"}},
	}
	for _, name := range []string{"p", "div", "ul", "ol", "dl", "table", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "hr", "section", "article"} {
		rules[name] = &rule{[]string{"p"}, []string{"table", "td", "th", "li", "div", "blockquote", "section", "article"}}
	}
	return rules
}()

// readTag reads a tag after its < and returns the text that follows.
func readTag(text string) (tag *node, closed bool, rest string) {
	end := strings.IndexAny(text, " \t\r\n\f/>")
	if end < 0 {
		return &node{name: strings.ToLower(text)}, false, ""
	}
	tag = &node{name: strings.ToLower(text[:end])}
	for text = text[end:]; ; {
		text = strings.TrimLeft(text, " \t\r\n\f")
		if text == "" {
			return tag, closed, ""
		}
		if text[0] == '>' {
			return tag, closed, text[1:]
		}
		if text[0] == '/' {
			closed, text = true, text[1:]
			continue
		}
		closed = false
		end := strings.IndexAny(text[1:], " \t\r\n\f/>=") + 1
		if end == 0 {
			return tag, false, ""
		}
		a := attribute{name: strings.ToLower(text[:end])}
		text = strings.TrimLeft(text[end:], " \t\r\n\f")
		if value, ok := strings.CutPrefix(text, "="); ok {
			value = strings.TrimLeft(value, " \t\r\n\f")
			if value != "" && (value[0] == '"' || value[0] == '\'') {
				a.value, text, _ = strings.Cut(value[1:], value[:1])
			} else {
				end := strings.IndexAny(value, " \t\r\n\f>")
				if end < 0 {
					end = len(value)
				}
				a.value, text = value[:end], value[end:]
			}
			a.value = html.UnescapeString(a.value)
		}
		if len(tag.attrs) < 100 {
			tag.attrs = append(tag.attrs, a)
		}
	}
}

// untilTag cuts text at the end tag of an element that contains only text.
func untilTag(text, name string) (inside, rest string) {
	for from := 0; ; {
		i := strings.Index(text[from:], "</")
		if i < 0 {
			return text, ""
		}
		i += from
		if tag := text[i+2:]; len(tag) >= len(name) && strings.EqualFold(tag[:len(name)], name) {
			_, rest, _ = strings.Cut(tag, ">")
			return text[:i], rest
		}
		from = i + 2
	}
}

var blockTags = map[string]bool{}

func init() {
	for name := range strings.FieldsSeq(`address article aside blockquote body center dd details dialog div dl dt fieldset figcaption figure footer form
		h1 h2 h3 h4 h5 h6 header hr html legend li main nav ol p pre section summary table tbody td tfoot th thead tr ul`) {
		blockTags[name] = true
	}
}

// markBlocks finds the elements that are blocks or contain some.
func (n *node) markBlocks() bool {
	n.block = blockTags[n.name]
	for _, k := range n.kids {
		n.block = k.markBlocks() || n.block
	}
	return n.block
}

type pageWriter struct{ *job }

// blocks writes the contents of n. Texts and links between blocks become
// paragraphs of their own.
func (h *pageWriter) blocks(n *node) {
	var b strings.Builder
	flush := func() {
		h.block(tidy(b.String()))
		b.Reset()
	}
	for k := range n.children() {
		if h.done() {
			return
		}
		if k.block {
			flush()
			h.element(k)
		} else {
			h.inline(&b, k)
		}
	}
	flush()
}

func (h *pageWriter) element(n *node) {
	if hidden(n) {
		return
	}
	switch n.name {
	case "h1", "h2", "h3", "h4", "h5", "h6":
		h.heading(int(n.name[1]-'0'), h.text(n))
	case "ul", "ol":
		i := n.number("start", 1, 1<<30)
		for k := range n.children() {
			if h.done() {
				return
			}
			if k.name != "li" {
				h.blocks(&node{kids: []*node{k}})
				continue
			}
			marker := "-"
			if n.name == "ol" {
				marker = fmt.Sprintf("%d.", i)
				i++
			}
			h.listItem(0, marker, h.capture('l', func() { h.blocks(k) }))
		}
	case "pre":
		language := ""
		if code := n.child("code"); code != nil {
			_, language, _ = strings.Cut(code.attr("class"), "language-")
			language, _, _ = strings.Cut(language, " ")
		}
		h.fenced(oneLine(language), h.verbatim(n))
	case "blockquote":
		h.out.quoted++
		h.blocks(n)
		h.out.quoted--
	case "table":
		h.pageTable(n)
	case "hr":
		h.block("---")
	default:
		h.blocks(n)
	}
}

// verbatim returns the text of n with its line breaks.
func (h *pageWriter) verbatim(n *node) string {
	var b strings.Builder
	var visit func(*node)
	visit = func(n *node) {
		if n.name == "br" {
			b.WriteString("\n")
		}
		b.WriteString(n.text)
		for k := range n.children() {
			visit(k)
		}
	}
	visit(n)
	return b.String()
}

// text returns the text of n as a single paragraph.
func (h *pageWriter) text(n *node) string {
	var b strings.Builder
	for k := range n.children() {
		h.inline(&b, k)
	}
	return tidy(b.String())
}

// inline writes text whose spaces and line breaks are not yet reduced, except
// that \v stands for a line break that is to stay.
func (h *pageWriter) inline(b *strings.Builder, n *node) {
	if hidden(n) {
		return
	}
	text := func() string {
		var inside strings.Builder
		for k := range n.children() {
			h.inline(&inside, k)
		}
		return inside.String()
	}
	around := func(mark string) {
		s := text()
		if t := strings.TrimSpace(s); t != "" && !strings.Contains(t, "\v") {
			before, after, _ := strings.Cut(s, t)
			s = before + mark + t + mark + after
		}
		b.WriteString(s)
	}
	switch n.name {
	case "":
		b.WriteString(strings.ReplaceAll(n.text, "\v", " "))
	case "br":
		b.WriteString("\v")
	case "img":
		if alt := oneLine(n.attr("alt")); alt != "" {
			b.WriteString("[Image: " + alt + "]")
		}
	case "a":
		s := text()
		if t := tidy(s); t != "" {
			s = link(t, strings.TrimSpace(n.attr("href")))
		}
		b.WriteString(s)
	case "b", "strong":
		around("**")
	case "i", "em":
		around("*")
	case "del", "s", "strike":
		around("~~")
	case "code", "kbd", "samp":
		around("`")
	case "input", "script", "style", "noscript", "template", "title", "svg", "iframe", "head", "select", "button":
	default:
		if b.WriteString(text()); n.block {
			b.WriteString(" ")
		}
	}
}

// hidden reports whether a browser does not show n. What people cannot see is
// often meant to mislead programs.
func hidden(n *node) bool {
	if n.name == "" || len(n.attrs) == 0 {
		return false
	}
	style := strings.ToLower(strings.Join(strings.Fields(n.attr("style")), ""))
	return strings.Contains(style, "display:none") || strings.Contains(style, "visibility:hidden") ||
		slices.ContainsFunc(n.attrs, func(a attribute) bool { return a.name == "hidden" })
}

// tidy reduces spaces.
func tidy(s string) string {
	lines := strings.Split(s, "\v")
	for i, line := range lines {
		lines[i] = oneLine(line)
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

func (h *pageWriter) pageTable(t *node) {
	var rows []*node
	var visit func(*node)
	visit = func(n *node) {
		for k := range n.children() {
			switch k.name {
			case "tr":
				if !hidden(k) {
					rows = append(rows, k)
				}
			case "thead", "tbody", "tfoot":
				visit(k)
			case "caption":
				h.block(h.text(k))
			}
		}
	}
	visit(t)
	widest := 0
	for _, row := range rows {
		n := 0
		for range row.children("td", "th") {
			n++
		}
		widest = max(widest, n)
	}
	if widest < 2 || t.attr("role") == "presentation" || t.find("table") != nil {
		for _, row := range rows { // it only arranges things on the page
			for cell := range row.children("td", "th") {
				h.blocks(cell)
			}
		}
		return
	}
	var cells [][]string
	size := 0
	for _, row := range rows {
		if size > h.room() || h.ctx.Err() != nil {
			h.cut = true
			break
		}
		var texts []string
		for cell := range row.children("td", "th") {
			text := h.capture('c', func() { h.blocks(cell) })
			texts = append(texts, text)
			texts = append(texts, make([]string, cell.number("colspan", 1, 50)-1)...)
			size += min(len(text), maxCell) + 3
		}
		cells = append(cells, texts)
	}
	h.table(cells)
}

// book writes an e-book (EPUB), chapter by chapter.
func (j *job) book(data []byte) error {
	a, err := j.archive(data)
	if err != nil {
		return err
	}
	const main = "META-INF/container.xml"
	container, err := a.xml(main)
	if err != nil || container == nil {
		return orMissing(err, main)
	}
	name := container.find("rootfile").attr("full-path")
	contents, err := a.xml(name)
	if err != nil || contents == nil {
		return orMissing(err, "list of contents")
	}
	protection, err := a.xml("META-INF/encryption.xml")
	if err != nil {
		return err
	}
	protected := map[string]bool{} // fonts often are, which does not matter
	for ref := range protection.all("CipherReference") {
		protected[partName(ref.attr("URI"))] = true
	}
	j.heading(1, contents.child("metadata", "title").content())
	chapters := map[string]string{}
	for item := range contents.child("manifest").children("item") {
		if href, err := url.PathUnescape(item.attr("href")); err == nil {
			chapters[item.attr("id")] = path.Join(path.Dir(name), href)
		}
	}
	number := 0
	for item := range contents.child("spine").children("itemref") {
		if number++; j.done() || number > maxParts {
			break
		}
		chapter := chapters[item.attr("idref")]
		if protected[partName(chapter)] {
			return llm.Unsupportedf("reading e-books with copy protection")
		}
		text, err := a.text(chapter)
		if err != nil {
			return err
		}
		nodes := j.nodes
		h := &pageWriter{j}
		h.blocks(j.parse(text))
		j.nodes = nodes // the chapter is gone
	}
	return nil
}

func (a *archive) text(name string) (string, error) {
	r, err := a.open(name)
	if r == nil || err != nil {
		return "", err
	}
	defer r.Close()
	var b bytes.Buffer
	if _, err := b.ReadFrom(r); err != nil {
		return "", damaged(err)
	}
	return decodePage(b.Bytes(), "")
}
