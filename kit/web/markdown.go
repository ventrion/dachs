package web

import (
	"bytes"
	"fmt"
	"html"
	"net/url"
	"slices"
	"strings"
)

// An HTML page is turned into Markdown in one pass over its source, without
// building a tree. So the time is proportional to its length, however it is
// written, and what is not closed or closed twice does no harm. A page that is
// made to be huge as Markdown is cut at maxText.
const (
	maxText  = 4 << 20
	maxMarks = 8  // inline elements inside of each other
	maxDepth = 10 // of lists and quotes
	maxLink  = 1000
)

// An element whose content is not markup.
var rawElements = []string{"script", "style", "textarea", "title", "xmp", "iframe", "noembed", "noframes", "noscript"}

// Elements that are not part of what a page has to say.
var skippedElements = []string{"nav", "footer", "svg", "template", "button", "select", "object", "canvas", "audio", "video"}

var voidElements = []string{"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}

// Elements that begin on a new line, and end one.
var lineElements = []string{"address", "center", "dd", "details", "dialog", "dir", "div", "dt", "figcaption", "form", "header", "legend", "menu", "optgroup", "summary", "caption", "body"}

// Elements that are set apart by an empty line.
var blockElements = []string{"p", "article", "aside", "dl", "fieldset", "figure", "main", "section"}

// token is a tag, or text if it has no name.
type token struct {
	name  string // in lower case
	end   bool
	attrs [][2]string
	text  string // as in the source
	raw   string // the element, if the text is the content of one of rawElements
}

func (t *token) attr(name string) string {
	for _, a := range t.attrs {
		if strings.EqualFold(a[0], name) {
			return html.UnescapeString(a[1])
		}
	}
	return ""
}

func (t *token) has(name string) bool {
	return slices.ContainsFunc(t.attrs, func(a [2]string) bool { return strings.EqualFold(a[0], name) })
}

func (t *token) hidden() bool {
	if t.has("hidden") {
		return true
	}
	style := strings.ToLower(strings.Join(strings.Fields(t.attr("style")), ""))
	return strings.Contains(style, "display:none") || strings.Contains(style, "visibility:hidden")
}

// scanner splits HTML into tokens, as tolerant as a browser.
type scanner struct {
	rest string
	raw  string // the element of rawElements that has just been opened
}

func (s *scanner) next() (t token, ok bool) {
	if t.raw, s.raw = s.raw, ""; t.raw != "" {
		n := endOf(s.rest, t.raw)
		t.text, s.rest = s.rest[:n], s.rest[n:]
		return t, true
	}
	for s.rest != "" {
		if startsMarkup(s.rest) {
			if t, ok := s.markup(); ok {
				return t, true
			}
			continue // it was a comment, or the page ends within a tag
		}
		n := strings.IndexByte(s.rest[1:], '<') + 1
		if n == 0 {
			n = len(s.rest)
		}
		t.text, s.rest = s.rest[:n], s.rest[n:]
		return t, true
	}
	return token{}, false
}

func startsMarkup(s string) bool {
	return len(s) > 1 && s[0] == '<' && (letter(s[1]) || s[1] == '!' || s[1] == '?' || s[1] == '/')
}

func letter(c byte) bool { return 'a' <= c|0x20 && c|0x20 <= 'z' }

func space(c byte) bool { return c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' }

// markup reads a tag, or skips a comment.
func (s *scanner) markup() (t token, ok bool) {
	after := func(mark string) string { _, rest, _ := strings.Cut(s.rest, mark); return rest }
	i := 1
	if s.rest[1] == '/' {
		t.end, i = true, 2
	}
	if i >= len(s.rest) || !letter(s.rest[i]) {
		if strings.HasPrefix(s.rest, "<!--") {
			s.rest = after("-->")
		} else {
			s.rest = after(">")
		}
		return t, false
	}
	n := strings.IndexFunc(s.rest[i:], func(r rune) bool { return r < 0x80 && space(byte(r)) || r == '/' || r == '>' })
	if n < 0 {
		s.rest = "" // a page ends within a tag
		return t, false
	}
	t.name = strings.ToLower(s.rest[i : i+n])
	s.rest = s.rest[i+n:]
	for {
		s.rest = strings.TrimLeft(s.rest, " \t\r\n\f/")
		if s.rest == "" {
			return t, false
		}
		if s.rest[0] == '>' {
			s.rest = s.rest[1:]
			break
		}
		var a [2]string
		n := 1 + strings.IndexFunc(s.rest[1:], func(r rune) bool { return r < 0x80 && space(byte(r)) || r == '/' || r == '>' || r == '=' })
		if n == 0 {
			s.rest = ""
			return t, false
		}
		a[0], s.rest = s.rest[:n], strings.TrimLeft(s.rest[n:], " \t\r\n\f")
		if value, ok := strings.CutPrefix(s.rest, "="); ok {
			value = strings.TrimLeft(value, " \t\r\n\f")
			if value != "" && (value[0] == '"' || value[0] == '\'') {
				a[1], s.rest, _ = strings.Cut(value[1:], value[:1])
			} else {
				n := strings.IndexFunc(value, func(r rune) bool { return r < 0x80 && space(byte(r)) || r == '>' })
				if n < 0 {
					n = len(value)
				}
				a[1], s.rest = value[:n], value[n:]
			}
		}
		if len(t.attrs) < 50 {
			t.attrs = append(t.attrs, a)
		}
	}
	if !t.end && slices.Contains(rawElements, t.name) {
		s.raw = t.name
	}
	return t, true
}

// endOf returns where the element with the given name ends in s.
func endOf(s, name string) int {
	for i := 0; ; {
		n := strings.Index(s[i:], "</")
		if n < 0 {
			return len(s)
		}
		i += n
		if rest := s[i+2:]; len(rest) >= len(name) && strings.EqualFold(rest[:len(name)], name) &&
			(len(rest) == len(name) || !letter(rest[len(name)])) {
			return i
		}
		i += 2
	}
}

// mark is an inline element that has not been closed yet.
type mark struct {
	tag   string
	start int // of its text, or -1 as long as there is none
	url   string
}

// writer writes Markdown.
type writer struct {
	base  *url.URL
	title string
	out   []byte

	gap    int    // line breaks that are due before the next text
	space  bool   // a space is due
	marker string // of a list item that starts with the next text
	level  int    // of the heading that starts with it
	lists  []int  // the open lists: the number of the last item, or -1 without numbers
	quotes int
	marks  []mark

	pre   bool
	fence string // starts a block of code, as soon as there is text

	table bool // it has data, and not the layout of the page
	rows  int
	cells int // in the current row
	cell  bool

	skip  string // the element that is being left out
	depth int    // how often it has been opened

	mainStart, mainEnd int
}

// markdown turns a page into Markdown. Links are resolved with base. If the
// page says what its main content is, the rest is left out, and so are menus,
// scripts, and what is hidden from people who look at the page.
func markdown(page string, base *url.URL) (title, text string) {
	w := &writer{base: base, gap: 1, mainStart: -1}
	s := &scanner{rest: page}
	for len(w.out) < maxText {
		t, ok := s.next()
		if !ok {
			break
		}
		switch {
		case t.raw == "title" && w.title == "" && w.skip == "":
			w.title = clip(html.UnescapeString(t.text), 300)
		case t.raw != "":
		case t.name == "":
			if w.skip == "" {
				w.text(html.UnescapeString(t.text))
			}
		case w.skip != "":
			w.skipped(&t)
		case t.end:
			w.close(t.name)
		default:
			w.open(&t, s.rest)
		}
	}
	w.endRow()
	out := w.out
	if w.mainStart >= 0 {
		end := w.mainEnd
		if end < w.mainStart {
			end = len(out)
		}
		if part := bytes.TrimSpace(out[w.mainStart:end]); len(part) >= 200 || len(part) >= len(out)/4 && len(part) > 0 {
			out = part
		}
	}
	if w.pre && w.fence == "" {
		out = append(bytes.TrimRight(out, "\n"), "\n```"...)
	}
	return w.title, strings.ToValidUTF8(strings.TrimSpace(string(out[:min(len(out), maxText)])), "")
}

// skipped looks for the end of the element that is left out.
func (w *writer) skipped(t *token) {
	if t.name != w.skip {
		return
	}
	switch {
	case t.end:
		w.depth--
	case slices.Contains([]string{"p", "li", "dt", "dd", "tr", "td", "th", "option"}, t.name):
		// These need no end tag. The next one of its kind may be visible.
		w.depth = 0
		if t.hidden() {
			w.depth = 1
		}
	default:
		w.depth++
	}
	if w.depth <= 0 {
		w.skip = ""
		if !t.end {
			w.open(t, "")
		} else {
			w.edge(t.name)
		}
	}
}

func (w *writer) open(t *token, rest string) {
	name := t.name
	if !slices.Contains(voidElements, name) && name != "html" && name != "body" && !slices.Contains(rawElements, name) {
		if slices.Contains(skippedElements, name) || name == "dialog" && !t.has("open") || t.hidden() {
			w.skip, w.depth = name, 1
			w.edge(name)
			return
		}
	}
	switch name {
	case "base":
		if u, err := w.base.Parse(t.attr("href")); err == nil {
			w.base = u
		}
	case "main":
		w.block(2)
		if w.marks = nil; w.mainStart < 0 {
			w.mainStart = len(w.out)
		}
	case "br":
		w.block(min(w.gap+1, 2))
	case "hr":
		w.block(2)
		w.text("---")
		w.block(2)
	case "h1", "h2", "h3", "h4", "h5", "h6":
		w.block(2)
		w.level = int(name[1] - '0')
	case "ul", "ol":
		w.block(btoi(len(w.lists) == 0) + 1)
		n := -1
		if name == "ol" {
			n = 0
			fmt.Sscanf(t.attr("start"), "%d", &n)
			n = max(n-1, 0)
		}
		if len(w.lists) == maxDepth {
			w.lists = w.lists[:maxDepth-1]
		}
		w.lists = append(w.lists, n)
	case "li":
		w.block(1)
		w.marker = "- "
		if n := len(w.lists) - 1; n >= 0 && w.lists[n] >= 0 {
			w.lists[n]++
			w.marker = fmt.Sprintf("%d. ", w.lists[n])
		}
	case "blockquote":
		w.block(2)
		w.quotes = min(w.quotes+1, maxDepth)
	case "pre":
		if w.cell { // a table cannot contain it
			w.cell, w.table, w.cells = false, false, 0
			w.out = bytes.TrimRight(w.out, " ")
		}
		w.block(2)
		w.pre, w.fence = true, "```"
	case "table":
		w.endRow()
		w.block(2)
		// A table that contains others is there for the layout.
		w.table, w.rows = strings.HasPrefix(rest[tableTag(rest):], "</") && !strings.EqualFold(t.attr("role"), "presentation"), 0
	case "tr":
		w.endRow()
		w.block(1)
	case "td", "th":
		if !w.table {
			w.space = true
			break
		}
		w.marks, w.space = nil, false
		if w.cells++; w.cells == 1 {
			w.begin()
			w.out = append(w.out, "| "...)
		} else {
			w.out = append(w.out, " | "...)
		}
		w.cell = true
	case "a":
		w.close("a")
		if u := w.resolve(t.attr("href")); u != "" {
			w.mark(name, u)
		}
	case "strong", "b", "em", "i", "code":
		if w.pre {
			if lang := language(t.attr("class")); name == "code" && w.fence != "" {
				w.fence = "```" + lang
			}
			break
		}
		w.mark(name, "")
	case "img":
		if alt := clip(t.attr("alt"), 300); alt != "" && !w.pre {
			w.begin()
			w.out = append(w.out, "!["+alt+"]"...)
			if src := w.resolve(t.attr("src")); src != "" {
				w.out = append(w.out, "("+src+")"...)
			}
		}
	default:
		w.edge(name)
	}
}

func (w *writer) close(name string) {
	switch name {
	case "main":
		w.block(2)
		w.marks, w.mainEnd = nil, len(w.out)
	case "h1", "h2", "h3", "h4", "h5", "h6":
		w.level = 0
		w.block(2)
	case "ul", "ol":
		if n := len(w.lists); n > 0 {
			w.lists = w.lists[:n-1]
		}
		w.marker = ""
		w.block(btoi(len(w.lists) == 0) + 1)
	case "li":
		w.marker = ""
		w.block(1)
	case "blockquote":
		w.quotes = max(w.quotes-1, 0)
		w.block(2)
	case "pre":
		if w.pre && w.fence == "" {
			w.out = append(bytes.TrimRight(w.out, "\n"), "\n```"...)
		}
		w.pre, w.fence = false, ""
		w.block(2)
	case "tr", "table":
		w.endRow()
		w.block(1 + btoi(name == "table"))
		w.table = w.table && name == "tr"
	case "td", "th":
		w.space = !w.table
	case "a", "strong", "b", "em", "i", "code":
		w.finish(name)
	case "p", "br":
		w.block(2)
	default:
		w.edge(name)
	}
}

func (w *writer) edge(name string) {
	switch {
	case slices.Contains(blockElements, name):
		w.block(2)
	case slices.Contains(lineElements, name):
		w.block(1)
	}
}

// block makes the next text start on a new line, after an empty one if n is 2.
func (w *writer) block(n int) {
	if w.cell {
		w.space = true
		return
	}
	w.gap, w.space = max(w.gap, n), false
}

// begin writes what is due before a text.
func (w *writer) begin() {
	switch {
	case w.gap > 0:
		if len(w.out) > 0 {
			w.out = append(w.out, "\n\n"[:min(w.gap, 2)]...)
		}
		w.out = append(w.out, strings.Repeat("> ", w.quotes)...)
		indent := len(w.lists)
		if w.marker != "" {
			indent--
		}
		w.out = append(w.out, strings.Repeat("  ", max(indent, 0))+w.marker...)
		if w.level > 0 {
			w.out = append(w.out, "######"[:w.level]+" "...)
		}
	case w.space && len(w.out) > 0 && w.out[len(w.out)-1] != ' ':
		w.out = append(w.out, ' ')
	}
	w.gap, w.space, w.marker, w.level = 0, false, "", 0
	for i := range w.marks {
		if w.marks[i].start < 0 {
			w.marks[i].start = len(w.out)
		}
	}
}

func (w *writer) text(s string) {
	s = visible(s)
	if w.pre {
		if w.fence != "" {
			if s = strings.TrimPrefix(strings.TrimPrefix(s, "\r"), "\n"); s == "" {
				return
			}
			w.begin()
			w.out = append(w.out, w.fence+"\n"...)
			w.fence = ""
		}
		w.out = append(w.out, s...)
		return
	}
	words := strings.Fields(s)
	if len(words) == 0 {
		w.space = w.space || s != "" && w.gap == 0
		return
	}
	w.space = w.space || space(s[0])
	w.begin()
	joined := strings.Join(words, " ")
	if w.cell {
		joined = strings.ReplaceAll(joined, "|", `\|`)
	}
	w.out = append(w.out, joined...)
	w.space = space(s[len(s)-1])
}

// endRow ends a row of a table with data.
func (w *writer) endRow() {
	if w.cells > 0 {
		w.out = append(w.out, " |"...)
		if w.rows++; w.rows == 1 {
			w.out = append(w.out, "\n|"+strings.Repeat(" --- |", w.cells)...)
		}
		w.gap = 1
	}
	w.cells, w.cell, w.space = 0, false, false
}

func (w *writer) mark(tag, url string) {
	if len(w.marks) == maxMarks {
		w.marks = slices.Delete(w.marks, 0, 1)
	}
	w.marks = append(w.marks, mark{tag: tag, start: -1, url: url})
}

// finish puts the characters around the text of an inline element.
func (w *writer) finish(tag string) {
	i := len(w.marks) - 1
	for i >= 0 && w.marks[i].tag != tag {
		i--
	}
	if i < 0 {
		return
	}
	m := w.marks[i]
	w.marks = w.marks[:i]
	if m.start < 0 {
		return
	}
	inner := w.out[m.start:]
	before, after := "", ""
	switch {
	case tag == "a" && string(inner) == m.url:
	case tag == "a" && bytes.IndexByte(inner, '\n') >= 0:
		after = " (" + m.url + ")" // the text of a link cannot have paragraphs
	case tag == "a":
		before, after = "[", "]("+m.url+")"
	case bytes.IndexByte(inner, '\n') >= 0:
	case tag == "code":
		before, after = "`", "`"
	case tag == "strong" || tag == "b":
		before, after = "**", "**"
	default:
		before, after = "*", "*"
	}
	w.out = append(slices.Insert(w.out, m.start, []byte(before)...), after...)
}

// resolve returns the complete address of a link that leads to another page,
// and nothing for others.
func (w *writer) resolve(href string) string {
	href = strings.TrimSpace(href)
	if href == "" || href[0] == '#' || len(href) > maxLink {
		return ""
	}
	u, err := w.base.Parse(href)
	if err != nil || u.Scheme != "http" && u.Scheme != "https" || u.Host == "" {
		return ""
	}
	s := strings.NewReplacer("(", "%28", ")", "%29").Replace(u.String())
	if len(s) > maxLink {
		return ""
	}
	return s
}

// language returns the programming language that the class of a code element names.
func language(class string) string {
	for c := range strings.FieldsSeq(class) {
		if l, ok := strings.CutPrefix(c, "language-"); ok && len(l) < 20 && !strings.ContainsAny(l, "`") {
			return l
		}
	}
	return ""
}

// tableTag returns where the next tag of a table is in s.
func tableTag(s string) int {
	for i := 0; ; i++ {
		n := strings.IndexByte(s[i:], '<')
		if n < 0 {
			return len(s)
		}
		i += n
		if tag := strings.TrimPrefix(s[i+1:min(len(s), i+7)], "/"); len(tag) >= 5 && strings.EqualFold(tag[:5], "table") {
			return i
		}
	}
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// visible removes characters that a person would not see. They are a way to
// tell a model something behind the back of its user.
func visible(s string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r == '\n', r == '\t':
			return r
		case r < 0x20, r >= 0x7f && r < 0xa0, r == 0xad, r == 0x200b, r == 0x200e, r == 0x200f, r >= 0x2028 && r <= 0x202e,
			r >= 0x2060 && r <= 0x206f, r == 0xfeff, r >= 0xe0000 && r <= 0xe0fff:
			return -1
		}
		return r
	}, s)
}
