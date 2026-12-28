package skills

import (
	"bytes"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// This file reads the part of YAML that skills use: a list of keys with texts,
// lists of texts, and one level of texts below a key. Everything else is an
// error that says what to write instead, rather than a surprise.

// field is a value of the front matter: a string, a []string or a
// map[string]string.
type field struct {
	line  int
	value any
}

func at(line int, format string, args ...any) error {
	return fmt.Errorf("line %d: "+format, append([]any{line}, args...)...)
}

var (
	topKey    = regexp.MustCompile(`^([A-Za-z_][A-Za-z0-9_-]*):(?:[ \t]+(.*))?$`)
	nestedKey = regexp.MustCompile(`^([^\s:#"'\[\]{}&*!|>%@-][^:]*):(?:[ \t]+(.*))?$`)
	blockHead = regexp.MustCompile(`^[|>][+-]?(?:[ \t]+#.*)?$`)
)

// frontMatter splits a file into the fields at its top and the text below.
// Keys that are not in known are passed over, whatever their values look like.
// Hyphens and underscores in keys mean the same. A field whose value could not
// be read is nil.
func frontMatter(data []byte, known []string) (fields map[string]field, text string, errs []error) {
	lines := strings.Split(strings.ReplaceAll(string(bytes.TrimPrefix(data, []byte("\ufeff"))), "\r\n", "\n"), "\n")
	end := -1
	for i, l := range lines {
		if strings.TrimRight(l, " \t") == "---" {
			if i > 0 {
				end = i
				break
			}
		} else if i == 0 {
			break
		}
	}
	if end < 0 {
		return nil, "", []error{at(1, "the file has to begin with the name and the description between two lines of ---")}
	}
	fields = map[string]field{}
	for i := 1; i < end; {
		line, number := strings.TrimRight(lines[i], " \t"), i+1
		if i++; line == "" || line[0] == '#' {
			continue
		}
		m := topKey.FindStringSubmatch(line)
		// What belongs to the key: indented lines, and items of a list.
		start := i
		for i < end && (strings.TrimSpace(lines[i]) == "" || strings.ContainsRune(" \t", rune(lines[i][0])) || m != nil && m[2] == "" && (lines[i] == "-" || strings.HasPrefix(lines[i], "- "))) {
			i++
		}
		if m == nil {
			errs = append(errs, at(number, "expected a key and a value, like description: Fills in forms"))
			continue
		}
		key := strings.ReplaceAll(strings.ToLower(m[1]), "_", "-")
		if !slices.Contains(known, key) {
			continue
		}
		if f, ok := fields[key]; ok {
			errs = append(errs, at(number, "%s is given twice, first in line %d", key, f.line))
			continue
		}
		v, err := value(m[2], lines[start:i], number)
		if err != nil {
			errs, v = append(errs, err), nil
		}
		fields[key] = field{number, v}
	}
	return fields, strings.TrimSpace(strings.Join(lines[end+1:], "\n")), errs
}

// value reads a value that begins behind its key and goes on in block.
func value(first string, block []string, line int) (any, error) {
	block = slices.Clone(block)
	for i, l := range block {
		if indent := l[:len(l)-len(strings.TrimLeft(l, " \t"))]; strings.Contains(indent, "\t") && strings.TrimSpace(l) != "" {
			return nil, at(line+1+i, "indent with spaces instead of tabs")
		}
	}
	if strings.HasPrefix(first, "#") {
		first = ""
	}
	if first != "" && strings.ContainsRune("|>", rune(first[0])) {
		return blockText(first, block, line)
	}
	if first != "" && strings.ContainsRune(`"'[`, rune(first[0])) {
		text := first + "\n" + strings.Join(block, "\n")
		if first[0] == '[' {
			return flowList(text, line)
		}
		s, rest, err := quoted(text, line)
		if err == nil {
			err = nothing(rest, line)
		}
		return s, err
	}
	begin := 0
	for begin < len(block) && blank(block[begin]) {
		begin++
	}
	if first == "" && begin < len(block) {
		l := strings.TrimSpace(block[begin])
		if l == "-" || strings.HasPrefix(l, "- ") {
			return list(block, line+1)
		}
		if nestedKey.MatchString(l) {
			return mapping(block, line+1)
		}
	}
	// A text can go on in the following lines.
	parts := []string{}
	for i, l := range append([]string{first}, block...) {
		s, err := plain(strings.TrimSpace(l), line+i)
		if err != nil {
			return nil, err
		}
		parts = append(parts, s)
	}
	return fold(parts), nil
}

func blank(l string) bool {
	l = strings.TrimSpace(l)
	return l == "" || l[0] == '#'
}

// fold joins lines. An empty line stands for a line break, and indented lines
// stay as they are.
func fold(lines []string) string {
	var b strings.Builder
	empty, last := 0, ""
	for _, l := range lines {
		if l == "" {
			empty++
			continue
		}
		if b.Len() > 0 {
			switch {
			case l[0] == ' ' || last[0] == ' ':
				b.WriteString(strings.Repeat("\n", empty+1))
			case empty > 0:
				b.WriteString(strings.Repeat("\n", empty))
			default:
				b.WriteByte(' ')
			}
		}
		b.WriteString(l)
		empty, last = 0, l
	}
	return b.String()
}

// blockText reads the text below a | or >.
func blockText(head string, block []string, line int) (string, error) {
	if !blockHead.MatchString(head) {
		return "", at(line, "put quotes around a value that begins with %q", head[:1])
	}
	indent := 0
	for i, l := range block {
		if strings.TrimSpace(l) == "" {
			block[i] = ""
			continue
		}
		n := len(l) - len(strings.TrimLeft(l, " "))
		if indent == 0 {
			indent = n
		}
		if n < indent {
			return "", at(line+1+i, "indent this line like the first one of the text")
		}
		block[i] = strings.TrimRight(l[indent:], " ")
	}
	if head[0] == '|' {
		return strings.TrimSpace(strings.Join(block, "\n")), nil
	}
	return fold(block), nil
}

func list(block []string, line int) ([]string, error) {
	items := []string{}
	indent := -1
	for i, l := range block {
		if blank(l) {
			continue
		}
		text := strings.TrimLeft(l, " ")
		if indent < 0 {
			indent = len(l) - len(text)
		}
		if len(l)-len(text) != indent || text != "-" && !strings.HasPrefix(text, "- ") {
			return nil, at(line+i, "expected another item of the list, like - Read")
		}
		s, err := scalar(strings.TrimSpace(text[1:]), line+i)
		if err != nil {
			return nil, err
		}
		if s != "" {
			items = append(items, s)
		}
	}
	return items, nil
}

func mapping(block []string, line int) (map[string]string, error) {
	out := map[string]string{}
	indent := -1
	for i, l := range block {
		if blank(l) {
			continue
		}
		text := strings.TrimSpace(l)
		if n := len(l) - len(strings.TrimLeft(l, " ")); indent < 0 {
			indent = n
		} else if n != indent {
			return nil, at(line+i, "only texts are possible below a key, without further levels")
		}
		m := nestedKey.FindStringSubmatch(text)
		if m == nil {
			return nil, at(line+i, "expected a key and a value, like author: Ann")
		}
		if _, ok := out[m[1]]; ok {
			return nil, at(line+i, "%s is given twice", m[1])
		}
		s, err := scalar(m[2], line+i)
		if err != nil {
			return nil, err
		}
		out[m[1]] = s
	}
	return out, nil
}

// flowList reads a list in brackets.
func flowList(text string, line int) ([]string, error) {
	items := []string{}
	unclosed := at(line, "the list needs a ] at its end")
	for rest := text[1:]; ; {
		rest = strings.TrimSpace(rest)
		if rest == "" {
			return nil, unclosed
		}
		if rest[0] == ']' {
			return items, nothing(rest[1:], line)
		}
		var item string
		var err error
		if strings.ContainsRune(`"'`, rune(rest[0])) {
			item, rest, err = quoted(rest, line)
		} else {
			i := strings.IndexAny(rest, ",]")
			if i < 0 {
				return nil, unclosed
			}
			item, err = plain(strings.Join(strings.Fields(rest[:i]), " "), line)
			rest = rest[i:]
		}
		if err != nil {
			return nil, err
		}
		if item != "" {
			items = append(items, item)
		}
		if rest = strings.TrimSpace(rest); strings.HasPrefix(rest, ",") {
			rest = rest[1:]
		} else if !strings.HasPrefix(rest, "]") {
			return nil, unclosed
		}
	}
}

// scalar reads a text on a single line.
func scalar(s string, line int) (string, error) {
	if s != "" && strings.ContainsRune(`"'`, rune(s[0])) {
		text, rest, err := quoted(s, line)
		if err == nil {
			err = nothing(rest, line)
		}
		return text, err
	}
	return plain(s, line)
}

// plain reads a text without quotes.
func plain(s string, line int) (string, error) {
	if s == "" || s[0] == '#' {
		return "", nil
	}
	if i := strings.Index(s, " #"); i >= 0 {
		s = strings.TrimSpace(s[:i])
	}
	switch {
	case strings.Contains(s, ": ") || strings.HasSuffix(s, ":"):
		return "", at(line, `put quotes around the value, because it contains a colon: "…"`)
	case strings.ContainsRune("&*!|>%@`{}[],\"'", rune(s[0])) || strings.HasPrefix(s, "- ") || strings.HasPrefix(s, "? "):
		return "", at(line, "put quotes around a value that begins with %q", s[:1])
	}
	return s, nil
}

// quoted reads a text in quotes and returns what follows it.
func quoted(s string, line int) (text, rest string, err error) {
	quote := s[0]
	var b strings.Builder
	for i := 1; i < len(s); i++ {
		switch c := s[i]; {
		case c == quote && quote == '\'' && i+1 < len(s) && s[i+1] == '\'':
			b.WriteByte('\'')
			i++
		case c == quote:
			return b.String(), s[i+1:], nil
		case c == '\n': // a line break counts as a space, and an empty line as a line break
			breaks := 0
			for ; i < len(s) && strings.ContainsRune(" \t\n", rune(s[i])); i++ {
				if s[i] == '\n' {
					breaks++
				}
			}
			i--
			before := strings.TrimRight(b.String(), " \t")
			b.Reset()
			b.WriteString(before)
			if breaks == 1 {
				b.WriteByte(' ')
			} else {
				b.WriteString(strings.Repeat("\n", breaks-1))
			}
		case c == '\\' && quote == '"':
			if strings.HasPrefix(s[i:], `\/`) {
				b.WriteByte('/')
				i++
				continue
			}
			r, _, tail, err := strconv.UnquoteChar(s[i:], '"')
			if err != nil {
				return "", "", at(line, `unknown escape %.2q; write \\ for a backslash`, s[i:])
			}
			b.WriteRune(r)
			i = len(s) - len(tail) - 1
		default:
			b.WriteByte(c)
		}
	}
	return "", "", at(line, "the closing %c is missing", quote)
}

// nothing makes sure that only a comment follows a value.
func nothing(rest string, line int) error {
	for l := range strings.SplitSeq(rest, "\n") {
		if !blank(l) {
			return at(line, "unexpected text after the value: %.20s", strings.TrimSpace(l))
		}
	}
	return nil
}
