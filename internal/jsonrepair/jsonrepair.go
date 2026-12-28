// Package jsonrepair makes sense of JSON as language models sometimes write it.
package jsonrepair

import (
	"encoding/json/jsontext"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Repair returns text as valid JSON, if there is an obvious way to read it. It
// deals with
//
//   - a Markdown fence or words around it,
//   - commas too many or missing, brackets that were not closed,
//   - single quotes, names without quotes, quotes and line breaks in strings,
//   - comments, and the words True, False, None and undefined.
//
// It does not complete a string that was cut off, since nobody knows what is
// missing.
func Repair(text string) (string, bool) {
	text = strings.TrimSpace(strings.TrimPrefix(text, "\ufeff"))
	if jsontext.Value(text).IsValid() {
		return text, true
	}
	if _, rest, ok := strings.Cut(text, "```"); ok && !strings.HasPrefix(text, "{") && !strings.HasPrefix(text, "[") {
		if line, body, ok := strings.Cut(rest, "\n"); ok && !strings.ContainsAny(line, "{[") {
			rest = body
		}
		text = strings.TrimPrefix(rest, "json")
	}
	start := strings.IndexAny(text, "{[")
	if start < 0 {
		return "", false
	}
	p := &parser{s: text[start:]}
	if !p.value(0) {
		return "", false
	}
	out := p.out.String()
	return out, jsontext.Value(out).IsValid()
}

const maxDepth = 500

type parser struct {
	s   string
	i   int
	out strings.Builder
}

func (p *parser) peek() byte {
	if p.i < len(p.s) {
		return p.s[p.i]
	}
	return 0
}

// skip moves over space and comments.
func (p *parser) skip() {
	for p.i < len(p.s) {
		rest := p.s[p.i:]
		switch {
		case strings.HasPrefix(rest, "//"), strings.HasPrefix(rest, "#"):
			if n := strings.IndexByte(rest, '\n'); n >= 0 {
				p.i += n
			} else {
				p.i = len(p.s)
			}
		case strings.HasPrefix(rest, "/*"):
			if n := strings.Index(rest, "*/"); n >= 0 {
				p.i += n + 2
			} else {
				p.i = len(p.s)
			}
		default:
			r, n := utf8.DecodeRuneInString(rest)
			if !unicode.IsSpace(r) {
				return
			}
			p.i += n
		}
	}
}

func (p *parser) value(depth int) bool {
	if depth > maxDepth {
		return false
	}
	p.skip()
	switch c := p.peek(); c {
	case 0:
		return false
	case '{':
		return p.list(depth, '}', func() bool {
			if !p.name() {
				return false
			}
			p.skip()
			if p.peek() != ':' {
				return false
			}
			p.i++
			p.out.WriteByte(':')
			return p.value(depth + 1)
		})
	case '[':
		return p.list(depth, ']', func() bool { return p.value(depth + 1) })
	case '"', '\'', '`':
		return p.quoted(c)
	default:
		return p.bare()
	}
}

// list reads the members of an object or an array.
func (p *parser) list(depth int, end byte, member func() bool) bool {
	p.out.WriteByte(p.s[p.i])
	p.i++
	for n := 0; ; {
		p.skip()
		switch c := p.peek(); c {
		case ',':
			p.i++
			continue
		case end:
			p.i++
			p.out.WriteByte(end)
			return true
		case 0, '}', ']': // it was not closed, but perhaps what is around it
			if c != 0 && depth == 0 {
				return false
			}
			p.out.WriteByte(end)
			return true
		}
		if n++; n > 1 {
			p.out.WriteByte(',')
		}
		if !member() {
			return false
		}
	}
}

// name reads the name of a member.
func (p *parser) name() bool {
	if c := p.peek(); c == '"' || c == '\'' || c == '`' {
		return p.quoted(c)
	}
	start := p.i
	for p.i < len(p.s) {
		r, n := utf8.DecodeRuneInString(p.s[p.i:])
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) && !strings.ContainsRune("_-$.", r) {
			break
		}
		p.i += n
	}
	p.write(p.s[start:p.i])
	return p.i > start
}

// quoted reads a string.
func (p *parser) quoted(quote byte) bool {
	p.i++
	var b strings.Builder
	for p.i < len(p.s) {
		c := p.s[p.i]
		p.i++
		switch {
		case c == '\\' && p.i < len(p.s):
			next := p.s[p.i]
			switch {
			case next == 'u' && p.i+5 <= len(p.s) && isHex(p.s[p.i+1:p.i+5]), strings.IndexByte(`"\/bfnrt`, next) >= 0:
				var s string
				n := 2
				if next == 'u' {
					n = 6
					if rest := p.s[p.i+5:]; len(rest) >= 6 && rest[:2] == `\u` && isHex(rest[2:6]) {
						n = 12 // perhaps a surrogate pair
					}
				}
				raw := p.s[p.i-1 : p.i-1+n]
				s, err := unquote(raw)
				if err != nil && n == 12 {
					n = 6
					s, err = unquote(raw[:6])
				}
				if err != nil {
					s = "\uFFFD"
				}
				b.WriteString(s)
				p.i += n - 1
			case next == '\'' || next == '`' || next == '\n':
				if next != '\n' {
					b.WriteByte(next)
				}
				p.i++
			default: // such as in C:\dir or \d+
				b.WriteByte('\\')
			}
		case c == quote && p.closes():
			p.write(b.String())
			return true
		default:
			b.WriteByte(c)
		}
	}
	return false
}

func unquote(escaped string) (string, error) {
	data, err := jsontext.AppendUnquote(nil, `"`+escaped+`"`)
	return string(data), err
}

func isHex(s string) bool {
	return strings.Trim(s, "0123456789abcdefABCDEF") == ""
}

// closes reports whether a quote that was just read ends its string. It does
// not if what follows could not come after a string.
func (p *parser) closes() bool {
	ahead := parser{s: p.s, i: p.i}
	ahead.skip()
	switch ahead.peek() {
	case 0, ':', '}', ']':
		return true
	case ',':
		// In "a", "b" it does; in "yes", they said it does not.
		ahead.i++
		ahead.skip()
		c := ahead.peek()
		return c == 0 || strings.IndexByte("\"'`{}[]-0123456789", c) >= 0 || ahead.keyword() || ahead.named()
	case '"', '\'', '`':
		// A comma may be missing in front of the next member.
		return ahead.i > p.i && ahead.named()
	}
	return false
}

// named reports whether a name with a colon follows.
func (p *parser) named() bool {
	rest := p.s[p.i:]
	if len(rest) > 100 {
		rest = rest[:100]
	}
	name, _, ok := strings.Cut(rest, ":")
	return ok && name != "" && !strings.ContainsAny(strings.TrimSpace(name), " \n,{}[]")
}

func (p *parser) keyword() bool {
	rest := p.s[p.i:]
	n := strings.IndexFunc(rest, func(r rune) bool { return !unicode.IsLetter(r) })
	if n < 0 {
		n = len(rest)
	}
	return literals[rest[:n]] != ""
}

var literals = map[string]string{
	"true": "true", "True": "true", "TRUE": "true",
	"false": "false", "False": "false", "FALSE": "false",
	"null": "null", "None": "null", "NULL": "null", "nil": "null", "undefined": "null", "NaN": "null",
}

// bare reads a number, a word such as true, or a string without quotes.
func (p *parser) bare() bool {
	n := strings.IndexAny(p.s[p.i:], ",}]\n")
	if n < 0 {
		n = len(p.s) - p.i
	}
	for _, comment := range []string{"//", "/*", " #"} {
		if at := strings.Index(p.s[p.i:p.i+n], comment); at >= 0 {
			n = at
		}
	}
	text := strings.TrimSpace(p.s[p.i : p.i+n])
	p.i += n
	if v, ok := literals[text]; ok {
		p.out.WriteString(v)
		return true
	}
	number := strings.TrimPrefix(text, "+")
	if strings.HasPrefix(number, ".") {
		number = "0" + number
	}
	number = strings.TrimSuffix(number, ".")
	if v := jsontext.Value(number); v.IsValid() && v.Kind() == '0' {
		p.out.WriteString(number)
		return true
	}
	if text == "" || strings.ContainsAny(text, "{[\"'`:") {
		return false
	}
	p.write(text)
	return true
}

func (p *parser) write(s string) {
	data, err := jsontext.AppendQuote(nil, strings.ToValidUTF8(s, "\uFFFD"))
	if err != nil {
		data = []byte(`""`)
	}
	p.out.Write(data)
}
