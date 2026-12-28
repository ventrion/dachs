package permit

import (
	"strings"
	"unicode"
)

// glob is a pattern as well as what is known of a word: some characters, and
// places where others can be.
type glob []token

type token struct {
	kind tokenKind
	r    rune
}

type tokenKind uint8

const (
	char tokenKind = iota // r
	one                   // any character but a slash
	some                  // any characters but slashes
	all                   // any characters
	dirs                  // any directories with the slash behind them, or none

	// In shells wildcards at the start of a name do not match a dot.
	oneInName  // as one
	headOfSome // before some: the first character, or together with some nothing
)

// parseGlob reads a pattern: ? stands for a character and * for any number of
// them, but not for slashes; ** stands for them as well. A backslash takes the
// meaning away from the next character.
func parseGlob(s string) glob {
	var g glob
	rs := []rune(s)
	for i := 0; i < len(rs); i++ {
		start := i == 0 || rs[i-1] == '/'
		switch r := rs[i]; {
		case r == '\\' && i+1 < len(rs):
			i++
			g = append(g, token{r: rs[i]})
		case r == '?':
			g = append(g, token{kind: one})
		case r == '*' && i+1 < len(rs) && rs[i+1] == '*':
			for i+1 < len(rs) && rs[i+1] == '*' {
				i++
			}
			if start && i+1 < len(rs) && rs[i+1] == '/' {
				i++
				g = append(g, token{kind: dirs})
			} else {
				g = append(g, token{kind: all})
			}
		case r == '*':
			g = append(g, token{kind: some})
		default:
			g = append(g, token{r: r})
		}
	}
	return g
}

// quoteGlob returns a pattern that matches only s.
func quoteGlob(s string) string {
	return strings.NewReplacer(`\`, `\\`, `*`, `\*`, `?`, `\?`).Replace(s)
}

func literal(s string) glob {
	rs := []rune(s)
	g := make(glob, len(rs))
	for i, r := range rs {
		g[i].r = r
	}
	return g
}

func (g glob) lower() glob {
	out := make(glob, len(g))
	for i, t := range g {
		out[i] = token{t.kind, unicode.ToLower(t.r)}
	}
	return out
}

// wild reports whether there is more than one text for g.
func (g glob) wild() bool {
	for _, t := range g {
		if t.kind != char {
			return true
		}
	}
	return false
}

// String returns the characters that are known. In other places it has a
// character that nobody writes.
func (g glob) String() string {
	var b strings.Builder
	for _, t := range g {
		switch t.kind {
		case char:
			b.WriteRune(t.r)
		case headOfSome:
		default:
			b.WriteRune(unicode.ReplacementChar)
		}
	}
	return b.String()
}

func (g glob) match(s string) bool { return g.meets(literal(s)) }

// meets reports whether there is a text that both patterns match. The time is
// proportional to the product of the lengths.
func (g glob) meets(h glob) bool {
	// here[j] says whether g[:i] and h[:j] can match the same.
	here, next := make([]bool, len(h)+3), make([]bool, len(h)+3)
	here[0] = true
	for i := 0; i <= len(g); i++ {
		for j := 0; j <= len(h); j++ {
			if !here[j] {
				continue
			}
			if i < len(g) {
				switch g[i].kind {
				case some, all:
					next[j] = true
				case dirs:
					if j == 0 || h[j-1].kind == all || h[j-1] == (token{r: '/'}) {
						next[j] = true
					}
				}
			}
			if j < len(h) {
				switch h[j].kind {
				case some, all:
					here[j+1] = true
				case headOfSome:
					if j+2 >= len(h) || h[j+2].kind != char || h[j+2].r != '.' {
						here[j+2] = true
					}
				}
			}
			if i == len(g) || j == len(h) {
				continue
			}
			many, other := g[i].many(), h[j].many()
			if many && g[i].takes(h[j]) {
				here[j+1] = true
			}
			if other && h[j].takes(g[i]) {
				next[j] = true
			}
			if !many && !other && g[i].takes(h[j]) && h[j].takes(g[i]) {
				next[j+1] = true
			}
		}
		if i == len(g) {
			break
		}
		here, next = next, here
		clear(next)
	}
	return here[len(h)]
}

func (t token) many() bool { return t.kind == some || t.kind == all || t.kind == dirs }

// takes reports whether t can stand for something that o stands for.
func (t token) takes(o token) bool {
	if o.kind != char {
		return t.kind != char || o.takes(t)
	}
	switch t.kind {
	case char:
		return t.r == o.r
	case one, some:
		return o.r != '/'
	case oneInName, headOfSome:
		return o.r != '/' && o.r != '.'
	}
	return true
}
