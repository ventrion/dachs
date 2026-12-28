package jsonx

import "strings"

// Complete closes a JSON text that was cut off, so that what has arrived of a
// streamed value can be decoded. Unfinished literals, numbers that may
// continue, and names without a value are dropped; an unfinished string keeps
// what it has. It returns "" if there is nothing to decode yet.
func Complete(s string) string {
	type frame struct {
		close byte // '}' or ']'
		// good is the length of the longest prefix after which this
		// container can be closed.
		good int
		name bool // a name or its colon was read, but no value yet
	}
	var (
		stack []frame
		i     int
	)
	s = strings.TrimSpace(s)
	valueDone := func(end int) {
		if len(stack) > 0 {
			f := &stack[len(stack)-1]
			f.good, f.name = end, false
		}
	}
	closeAll := func(head string) string {
		var b strings.Builder
		b.WriteString(head)
		for n := len(stack) - 1; n >= 0; n-- {
			b.WriteByte(stack[n].close)
		}
		return b.String()
	}
	// cut drops everything after the last complete element of the innermost container.
	cut := func() string {
		if len(stack) == 0 {
			return ""
		}
		return closeAll(s[:stack[len(stack)-1].good])
	}
	for i < len(s) {
		switch c := s[i]; c {
		case ' ', '\t', '\n', '\r', ',':
			i++
		case ':':
			i++
		case '{', '[':
			end := byte('}')
			if c == '[' {
				end = ']'
			}
			i++
			stack = append(stack, frame{close: end, good: i})
		case '}', ']':
			if len(stack) == 0 {
				return s
			}
			stack = stack[:len(stack)-1]
			i++
			valueDone(i)
			if len(stack) == 0 {
				return s[:i]
			}
		case '"':
			start := i
			i++
			safe := i // end of the last complete character
			closed := false
			for i < len(s) {
				if s[i] == '"' {
					i++
					closed = true
					break
				}
				if s[i] == '\\' {
					n := 2
					if i+1 < len(s) && s[i+1] == 'u' {
						n = 6
						// keep surrogate pairs together
						if i+4 <= len(s) && strings.EqualFold(s[i+2:i+3], "d") && strings.ContainsAny(s[i+3:i+4], "89abAB") {
							n = 12
						}
					}
					if i+n > len(s) {
						i = len(s)
						break
					}
					i += n
				} else {
					i++
				}
				safe = i
			}
			isName := len(stack) > 0 && stack[len(stack)-1].close == '}' && !stack[len(stack)-1].name
			if !closed {
				if isName {
					return cut()
				}
				return closeAll(strings.ToValidUTF8(s[:start]+s[start:safe], "") + `"`)
			}
			if isName {
				stack[len(stack)-1].name = true
			} else {
				valueDone(i)
				if len(stack) == 0 {
					return s[:i]
				}
			}
		default: // number or literal
			start := i
			for i < len(s) && !strings.ContainsRune(",]} \t\r\n:", rune(s[i])) {
				i++
			}
			word := s[start:i]
			if i == len(s) && word != "true" && word != "false" && word != "null" {
				return cut() // may continue
			}
			valueDone(i)
			if len(stack) == 0 {
				return s[:i]
			}
		}
	}
	return cut()
}
