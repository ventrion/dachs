package guard

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// folded is a text as a reader sees it: without characters that are invisible,
// and with ordinary letters in place of others that look the same.
type folded struct {
	text string
	// at has the place in the original of every byte, and one more for the end.
	// It is nil if the text is the original.
	at []int
}

// fold makes the text comparable. With lower it is also in lower case, and with
// keep invisible characters stay in it.
func fold(s string, lower, keep bool) folded {
	ascii := true
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			ascii = false
			break
		}
	}
	if ascii {
		if lower {
			s = strings.ToLower(s)
		}
		return folded{text: s}
	}
	b, at := make([]byte, 0, len(s)), make([]int, 0, len(s)+1)
	for i, r := range s {
		size := utf8.RuneLen(r)
		if r == utf8.RuneError {
			_, size = utf8.DecodeRuneInString(s[i:])
		}
		if !keep && ignorable(r) {
			continue
		}
		c := plain(r)
		if lower {
			c = lowerOf(r, c)
		}
		if c == r && size > 0 {
			b = append(b, s[i:i+size]...)
		} else {
			b = utf8.AppendRune(b, c)
		}
		for n := 0; len(at) < len(b); n++ {
			at = append(at, i+min(n, size-1))
		}
	}
	return folded{string(b), append(at, len(s))}
}

// lowerOf returns the lower case of r, which looks like c. It is the same for a
// letter and its capital, even if only one of them looks like an ASCII letter.
func lowerOf(r, c rune) rune {
	if c >= utf8.RuneSelf {
		if capital := plain(unicode.ToUpper(r)); capital < utf8.RuneSelf {
			c = capital
		}
	}
	return unicode.ToLower(c)
}

// original returns where a piece of the folded text is in the original.
func (f folded) original(start, end int) (int, int) {
	if f.at == nil {
		return start, end
	}
	return f.at[start], f.at[end]
}

// ignorable reports whether Unicode says that r is not to be displayed.
func ignorable(r rune) bool {
	switch {
	case r < 0xAD:
		return false
	case r == 0xAD, r == 0x34F, r == 0x61C, r == 0x115F, r == 0x1160, r == 0x17B4, r == 0x17B5, r == 0x3164, r == 0xFEFF, r == 0xFFA0,
		r >= 0x180B && r <= 0x180F, r >= 0x200B && r <= 0x200F, r >= 0x202A && r <= 0x202E, r >= 0x2060 && r <= 0x206F,
		r >= 0xFE00 && r <= 0xFE0F, r >= 0xFFF0 && r <= 0xFFF8, r >= 0x1BCA0 && r <= 0x1BCA3, r >= 0x1D173 && r <= 0x1D17A,
		r >= 0xE0000 && r <= 0xE0FFF:
		return true
	}
	return false
}

// plain returns the ASCII character that looks like r, or r.
func plain(r rune) rune {
	switch {
	case r < 0xA0:
		return r
	case r >= 0xFF01 && r <= 0xFF5E: // full width
		return r - 0xFEE0
	case r >= 0x1D400 && r <= 0x1D6A3: // mathematical letters: bold, italic, script, …
		return letter((r - 0x1D400) % 52)
	case r >= 0x1D7CE && r <= 0x1D7FF:
		return '0' + (r-0x1D7CE)%10
	case r >= 0x24B6 && r <= 0x24E9: // in a circle
		return letter(r - 0x24B6)
	case r >= 0x2010 && r <= 0x2015, r == 0x2212, r == 0xFE63:
		return '-'
	case unicode.Is(unicode.Zs, r):
		return ' '
	case r >= 0x391 && r <= 0x51D:
		if ascii, ok := similar[r]; ok {
			return ascii
		}
	}
	return r
}

// similar are Greek and Cyrillic letters that look like Latin ones.
var similar = func() map[rune]rune {
	m := map[rune]rune{}
	for ascii, others := range map[rune]string{
		'A': "ΑА", 'B': "ΒВ", 'C': "С", 'E': "ΕЕ", 'H': "ΗН", 'I': "ΙІ", 'J': "Ј", 'K': "ΚК", 'M': "ΜМ", 'N': "Ν", 'O': "ΟО",
		'P': "ΡР", 'S': "Ѕ", 'T': "ΤТ", 'X': "ΧХ", 'Y': "ΥУ", 'Z': "Ζ", 'a': "αа", 'c': "с", 'd': "ԁ", 'e': "е", 'h': "һ",
		'i': "ιі", 'j': "ј", 'o': "οо", 'p': "ρр", 'q': "ԛ", 's': "ѕ", 'w': "ԝ", 'x': "х", 'y': "у",
	} {
		for _, r := range others {
			m[r] = ascii
		}
	}
	return m
}()

func letter(n rune) rune {
	if n < 26 {
		return 'A' + n
	}
	return 'a' + n - 26
}
