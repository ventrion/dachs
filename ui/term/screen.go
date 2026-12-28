package term

import (
	"io"
	"strings"
	"unicode"
)

const (
	bold   = "\x1b[1m"
	faint  = "\x1b[2m"
	red    = "\x1b[31m"
	yellow = "\x1b[33m"
	normal = "\x1b[0m"
)

// screen writes texts, most of which are from strangers: a model, or what it
// has read. So nothing that controls a terminal gets through.
type screen struct {
	out    io.Writer
	styled bool

	written bool // anything at all
	breaks  int  // line feeds at the end
	md      markdown
}

func (s *screen) raw(text string) { io.WriteString(s.out, text) }

func (s *screen) write(text string) {
	text = Printable(text)
	if text == "" {
		return
	}
	s.raw(text)
	s.written = true
	n := len(text) - len(strings.TrimRight(text, "\n"))
	if n < len(text) {
		s.breaks = 0
	}
	s.breaks += n
}

// Printable removes what is not to be seen, such as the escape sequences that
// change what a terminal shows or does, and marks that reverse the order of
// characters. [Run] does that with everything it shows.
func Printable(text string) string {
	return strings.Map(func(r rune) rune {
		if r == '\n' || r == '\t' || !unicode.IsControl(r) && !unicode.Is(unicode.Bidi_Control, r) {
			return r
		}
		return -1
	}, text)
}

func (s *screen) style(code, text string) {
	if text = Printable(text); text == "" {
		return
	}
	if !s.styled {
		s.write(text)
		return
	}
	s.raw(code)
	s.write(text)
	s.raw(normal)
}

func (s *screen) strong(text string) { s.style(bold, text) }
func (s *screen) dim(text string)    { s.style(faint, text) }

// note writes a line about what is going on.
func (s *screen) note(text string) {
	s.fresh()
	s.style(faint, text)
	s.write("\n")
}

func (s *screen) problem(text string) {
	s.fresh()
	s.style(red, text)
	s.write("\n")
}

// fresh goes to the beginning of a line.
func (s *screen) fresh() {
	s.markdownEnd()
	if s.written && s.breaks == 0 {
		s.write("\n")
	}
}

// paragraph leaves an empty line.
func (s *screen) paragraph() {
	s.fresh()
	if s.written && s.breaks == 1 {
		s.write("\n")
	}
}

// longestMark limits how much is held back at the beginning of a line.
const longestMark = 200

// markdown is where a text in Markdown is that arrives in pieces.
type markdown struct {
	held   string // characters whose meaning depends on what follows
	inLine bool   // something of the line was written
	block  bool   // within ```
	code   bool   // within `
	strong bool   // within **
	head   bool   // the line is a heading
}

// markdown writes a piece of text. It emphasizes headings, code and strong
// words as soon as they arrive and leaves everything else as it is.
func (s *screen) markdown(text string) {
	if !s.styled {
		s.write(text)
		return
	}
	m := &s.md
	text = m.held + Printable(text)
	m.held = ""
	for text != "" {
		if !m.inLine {
			// A line begins. Its first characters say what it is.
			mark := strings.TrimLeft(text, " ")
			if len(text) < longestMark && (mark == "" || len(mark) < 3 && strings.Trim(mark, "`") == "" || strings.Trim(mark, "#") == "") {
				m.held = text
				return
			}
			switch {
			case strings.HasPrefix(mark, "```"):
				line, rest, whole := strings.Cut(text, "\n")
				if !whole && len(text) < longestMark {
					m.held = text
					return
				}
				m.block = !m.block
				if s.style(faint, line); whole {
					s.write("\n")
				}
				text = rest
				continue
			case !m.block && mark != "" && mark[0] == '#' && strings.HasPrefix(strings.TrimLeft(mark, "#"), " "):
				m.head = true
			}
			m.inLine = true
		}
		n := strings.IndexAny(text, "\n`*")
		if m.block {
			n = strings.IndexByte(text, '\n')
		}
		if n < 0 {
			s.styledText(text)
			return
		}
		if n > 0 {
			s.styledText(text[:n])
			text = text[n:]
		}
		switch c := text[0]; {
		case c == '\n':
			s.write("\n")
			m.inLine, m.head, m.code, m.strong = false, false, false, false
			text = text[1:]
		case c == '`':
			m.code = !m.code
			text = text[1:]
		case text == "*" && !m.code:
			m.held = text
			return
		case strings.HasPrefix(text, "**") && !m.code:
			m.strong = !m.strong
			text = text[2:]
		default:
			s.styledText("*")
			text = text[1:]
		}
	}
}

func (s *screen) styledText(text string) {
	switch {
	case s.md.block || s.md.code:
		s.style(yellow, text)
	case s.md.head || s.md.strong:
		s.style(bold, text)
	default:
		s.write(text)
	}
}

// markdownEnd writes what was held back.
func (s *screen) markdownEnd() {
	held := s.md.held
	s.md = markdown{}
	s.write(held)
}
