// Package gitignore matches paths with the patterns of .gitignore files.
//
//	rules := gitignore.Parse("*.log\n!keep.log\n/build/")
//	ignored, _ := rules.Match("sub/x.log", false) // true
package gitignore

import (
	"errors"
	"regexp"
	"strings"
)

// Rules are the lines of a .gitignore file. A later rule overrides those before.
type Rules []rule

type rule struct {
	match   *regexp.Regexp
	negated bool
	dirOnly bool
}

// What a file can have. No path is longer, and without a limit whoever has
// written the file could keep a program that searches busy for as long as they
// like.
const (
	maxLine  = 4096
	maxRules = 5000
)

// Parse reads the lines of a .gitignore file. Lines that make no sense are
// skipped, as git does, and so is what follows the first 5000 rules.
func Parse(text string) Rules { return parse(text, false) }

// Fold is like Parse with patterns that match without regard to case.
func Fold(patterns ...string) Rules { return parse(strings.Join(patterns, "\n"), true) }

func parse(text string, fold bool) Rules {
	var rules Rules
	for line := range strings.Lines(text) {
		line = strings.TrimRight(line, "\r\n")
		// Spaces at the end only count after a backslash.
		for strings.HasSuffix(line, " ") && !strings.HasSuffix(line, `\ `) {
			line = line[:len(line)-1]
		}
		if line == "" || line[0] == '#' || len(line) > maxLine {
			continue
		}
		if len(rules) == maxRules {
			break
		}
		var r rule
		if line, r.negated = strings.CutPrefix(line, "!"); line == "" {
			continue
		}
		line, r.dirOnly = strings.CutSuffix(line, "/")
		var err error
		if r.match, err = Glob(line, fold); err == nil && line != "" {
			rules = append(rules, r)
		}
	}
	return rules
}

// Match reports whether a path is ignored, and whether any rule says something
// about it. It does not look at the directories the path is in: what is below an
// ignored directory is ignored too, whatever the rules say.
func (r Rules) Match(path string, dir bool) (ignored, matched bool) {
	for i := len(r) - 1; i >= 0; i-- {
		if (dir || !r[i].dirOnly) && r[i].match.MatchString(path) {
			return !r[i].negated, true
		}
	}
	return false, false
}

// MatchTree is like Match, but also asks for the directories the path is in.
func (r Rules) MatchTree(path string) bool {
	for i, c := range path {
		if c == '/' && i > 0 {
			if ignored, _ := r.Match(path[:i], true); ignored {
				return true
			}
		}
	}
	ignored, _ := r.Match(path, false)
	if !ignored {
		ignored, _ = r.Match(path, true)
	}
	return ignored
}

var errPattern = errors.New("the pattern has a [ or { without its counterpart")

// Glob translates a pattern into a regular expression for whole paths. A
// pattern without a slash, except at its end, matches at any depth. * and ?
// match everything but a slash and ** any number of directories. Unlike in a
// .gitignore file, {a,b} stands for alternatives.
func Glob(pattern string, fold bool) (*regexp.Regexp, error) {
	var b strings.Builder
	if fold {
		b.WriteString("(?i)")
	}
	b.WriteString(`(?s)^`)
	p, rooted := strings.CutPrefix(pattern, "/")
	if !rooted && !strings.Contains(strings.TrimSuffix(p, "/"), "/") {
		b.WriteString(`(?:.*/)?`)
	}
	braces := 0
	for i := 0; i < len(p); i++ {
		switch c := p[i]; c {
		case '*':
			n := len(p[i:]) - len(strings.TrimLeft(p[i:], "*"))
			before, after := i == 0 || p[i-1] == '/', i+n == len(p) || p[i+n] == '/'
			i += n - 1
			switch {
			case n < 2 || !before || !after:
				b.WriteString(`[^/]*`)
			case i+1 == len(p):
				b.WriteString(`.*`)
			default: // zero or more directories
				b.WriteString(`(?:.*/)?`)
				i++
			}
		case '?':
			b.WriteString(`[^/]`)
		case '[':
			class, n := charClass(p[i:])
			if n == 0 {
				return nil, errPattern
			}
			b.WriteString(class)
			i += n - 1
		case '{':
			braces++
			b.WriteString(`(?:`)
		case '}':
			if braces == 0 {
				b.WriteString(`\}`)
				break
			}
			braces--
			b.WriteString(`)`)
		case ',':
			if braces > 0 {
				b.WriteString(`|`)
			} else {
				b.WriteString(`,`)
			}
		case '\\':
			if i+1 < len(p) {
				i++
			}
			b.WriteString(literal(p, &i))
		default:
			b.WriteString(literal(p, &i))
		}
	}
	if braces > 0 {
		return nil, errPattern
	}
	b.WriteString(`$`)
	return regexp.Compile(b.String())
}

// literal quotes the character at i, which it moves to the last byte of it.
func literal(p string, i *int) string {
	start := *i
	for *i+1 < len(p) && p[*i+1]&0xc0 == 0x80 {
		*i++
	}
	return regexp.QuoteMeta(p[start : *i+1])
}

// charClass translates [abc], [a-z] and [!a-z], and returns how long it is.
func charClass(p string) (string, int) {
	end := strings.IndexByte(p[min(2, len(p)):], ']')
	if len(p) > 2 && p[1] == '!' || len(p) > 2 && p[1] == '^' {
		end = strings.IndexByte(p[min(3, len(p)):], ']') + 1
		if end == 0 {
			return "", 0
		}
	}
	if end < 0 {
		return "", 0
	}
	end += 2
	body := p[1:end]
	negated := body[0] == '!' || body[0] == '^'
	if negated {
		body = body[1:]
	}
	var b strings.Builder
	b.WriteString("[")
	if negated {
		b.WriteString("^/")
	}
	for i := 0; i < len(body); i++ {
		switch c := body[i]; c {
		case '\\':
			if i+1 < len(body) {
				i++
			}
			if c = body[i]; c < 0x80 && !('0' <= c && c <= '9' || 'a' <= c|0x20 && c|0x20 <= 'z') {
				b.WriteByte('\\')
			}
			b.WriteByte(c)
		case '[', ']', '^', '&', '~':
			b.WriteString(`\` + string(c))
		default:
			b.WriteByte(c)
		}
	}
	b.WriteString("]")
	return b.String(), end + 1
}
