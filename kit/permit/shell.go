package permit

import (
	"runtime"
	"slices"
	"strings"
	"unicode"
)

// line is what a line of shell code is made of. It is read for two purposes.
// Rules that allow something need to know exactly what happens, so anything
// unusual makes the line strange, and they do not apply. The other rules look
// for a command wherever it could be.
type line struct {
	commands []command
	strange  bool
	// anything means that commands can be run that are not to be seen here.
	anything bool
}

// command is a program with its arguments.
type command struct {
	words   []glob
	targets []glob // of redirections
	// data means that this was written as text, which only perhaps is run.
	data bool
	// inner means that it was found in the text of another command.
	inner bool
}

const (
	longestLine = 64 << 10
	deepest     = 5 // levels of commands written as text within others
)

// parseLine reads what a POSIX shell would run.
func parseLine(s string) *line {
	l := &line{}
	if len(s) > longestLine {
		l.strange, l.anything = true, true
		return l
	}
	l.read(s, false, 0)
	if strings.Contains(s, `\`) { // In shells of Windows it separates directories.
		l.read(strings.ReplaceAll(s, `\`, "/"), true, 1)
	}
	return l
}

func (l *line) read(s string, data bool, depth int) {
	if depth > deepest {
		l.anything = true
		return
	}
	r := &reader{line: l, src: s, data: data, depth: depth}
	r.commands(0)
}

type reader struct {
	*line
	src   string
	pos   int
	data  bool
	depth int
}

// odd notes that the line does something whose effect cannot be told if a rule
// is to allow it.
func (r *reader) odd(so bool) {
	r.strange = r.strange || so && r.depth == 0
}

// building is a command that is being read.
type building struct {
	command
	word   glob
	begun  bool   // there is a word, though it can be empty
	quoted bool   // a part of it was in quotes
	into   string // operator of a redirection whose target comes next
	docs   []string
}

func (b *building) add(tokens ...token) { b.word, b.begun = append(b.word, tokens...), true }

// commands reads up to a closing character, or to the end if it is 0.
func (r *reader) commands(end byte) {
	b := &building{}
	for r.pos < len(r.src) {
		c := r.src[r.pos]
		r.pos++
		if end != 0 && c == end {
			r.finish(b)
			return
		}
		if c < ' ' && c != '\n' && c != '\t' || c == 0x7F {
			r.odd(true)
		}
		if runtime.GOOS == "windows" && strings.IndexByte("'%^", c) >= 0 {
			r.odd(true) // cmd has other quotes
		}
		switch c {
		case ' ', '\t':
			r.endWord(b)
		case '\n':
			r.finish(b)
			for _, name := range b.docs {
				r.document(name)
			}
			b.docs = nil
		case ';', '|':
			r.finish(b)
		case '(', ')':
			r.odd(true)
			r.finish(b)
			if c == '(' {
				r.commands(')')
			}
		case '&':
			if r.pos < len(r.src) && r.src[r.pos] == '>' {
				r.redirect(b)
			} else {
				r.finish(b)
			}
		case '<', '>':
			r.pos--
			if text := b.word.String(); !b.quoted && !b.word.wild() && isNumber(text) {
				b.word, b.begun = nil, false
			}
			r.redirect(b)
		case '#':
			if b.begun {
				b.add(token{r: '#'})
				continue
			}
			r.odd(true)
			r.endWord(b)
			comment, _, _ := strings.Cut(r.src[r.pos:], "\n")
			r.pos += len(comment)
			r.read(comment, true, r.depth+1)
		case '\'':
			b.begun, b.quoted = true, true
			text, _, closed := strings.Cut(r.src[r.pos:], "'")
			b.add(literal(text)...)
			r.pos = min(r.pos+len(text)+1, len(r.src))
			r.odd(!closed)
		case '"':
			b.begun, b.quoted = true, true
			r.quoted(b)
		case '\\':
			r.odd(true)
			r.escaped(b)
		case '$', '`':
			r.expansion(b, c, false)
		case '{', '}':
			r.odd(true)
			r.brace(b, c)
		case '*', '?', '[':
			r.wildcard(b, c)
		case '!':
			r.odd(!b.begun)
			b.add(token{r: '!'})
		default:
			n := r.pos
			for n < len(r.src) && r.src[n] >= 0x80 && c >= 0x80 {
				n++
			}
			b.add(literal(r.src[r.pos-1 : n])...)
			r.pos = n
		}
	}
	r.odd(end != 0)
	r.finish(b)
}

// quoted reads the rest of a text in double quotes.
func (r *reader) quoted(b *building) {
	for r.pos < len(r.src) {
		n := strings.IndexAny(r.src[r.pos:], "\"\\$`")
		if n < 0 {
			break
		}
		b.add(literal(r.src[r.pos : r.pos+n])...)
		c := r.src[r.pos+n]
		r.pos += n + 1
		switch c {
		case '"':
			return
		case '\\':
			r.odd(true)
			if r.pos < len(r.src) && strings.IndexByte("\"\\$`\n", r.src[r.pos]) >= 0 {
				r.escaped(b)
			} else {
				b.add(token{r: '\\'})
			}
		default:
			r.expansion(b, c, true)
		}
	}
	r.odd(true)
	b.add(literal(r.src[r.pos:])...)
	r.pos = len(r.src)
}

// escaped reads the character after a backslash.
func (r *reader) escaped(b *building) {
	for i, c := range r.src[r.pos:] {
		if i > 0 {
			r.pos += i
			return
		}
		if c != '\n' {
			b.quoted = true
			b.add(token{r: c})
		}
	}
	r.pos = len(r.src)
}

// expansion reads what the shell replaces, after its first character. quoted
// says whether that is in double quotes.
func (r *reader) expansion(b *building, c byte, quoted bool) {
	r.odd(true)
	rest := r.src[r.pos:]
	if c == '`' {
		n := 0
		for n < len(rest) && rest[n] != '`' {
			if rest[n] == '\\' {
				n++
			}
			n++
		}
		n = min(n, len(rest))
		r.pos = min(r.pos+n+1, len(r.src))
		r.read(strings.ReplaceAll(rest[:n], "\\", ""), r.data, r.depth+1)
		b.add(token{kind: all})
		return
	}
	// The shell joins lines before it looks for names.
	for strings.HasPrefix(rest, "\\\n") {
		r.pos, rest = r.pos+2, rest[2:]
	}
	switch {
	case strings.HasPrefix(rest, "("):
		r.pos++
		r.commands(')')
	case strings.HasPrefix(rest, "{"):
		r.pos++
		r.commands('}')
	case strings.HasPrefix(rest, `"`) && !quoted: // a text to translate
		return
	case strings.HasPrefix(rest, "'") && !quoted:
		r.pos++
		for r.pos < len(r.src) && r.src[r.pos] != '\'' {
			if r.src[r.pos] == '\\' {
				r.pos++
			}
			r.pos++
		}
		r.pos = min(r.pos+1, len(r.src))
	default:
		n := 0
		for n < len(rest) {
			if strings.HasPrefix(rest[n:], "\\\n") {
				n += 2
			} else if rest[n] == '_' || rest[n] >= '0' && rest[n] <= '9' || rest[n]|0x20 >= 'a' && rest[n]|0x20 <= 'z' {
				n++
			} else {
				break
			}
		}
		if n == 0 && rest != "" && strings.IndexByte("@*#?$!-", rest[0]) >= 0 {
			n = 1
		}
		if n == 0 {
			b.add(token{r: '$'})
			return
		}
		r.pos += n
	}
	b.add(token{kind: all})
}

// brace reads a group of commands, or alternatives such as {a,b}.
func (r *reader) brace(b *building, c byte) {
	rest := r.src[r.pos:]
	if c == '{' && strings.HasPrefix(rest, "}") {
		r.pos++
		b.add(literal("{}")...)
		return
	}
	if !b.begun && (c == '}' || rest == "" || strings.IndexByte(" \t\n", rest[0]) >= 0) {
		r.finish(b)
		return
	}
	if n := inWord(rest, '}'); c == '{' && n >= 0 {
		r.pos += n + 1
		r.read(strings.ReplaceAll(rest[:n], ",", " "), true, r.depth+1)
		b.add(token{kind: all})
		return
	}
	b.add(token{r: rune(c)})
}

// inWord returns where c is in the word with which s begins, or -1. It looks only
// at the start of very long words, which nobody writes, so that many brackets
// that are never closed do not take long.
func inWord(s string, c byte) int {
	s = s[:min(len(s), 1000)]
	if n := strings.IndexAny(s, " \t\n"); n >= 0 {
		s = s[:n]
	}
	return strings.IndexByte(s, c)
}

func (r *reader) wildcard(b *building, c byte) {
	start := len(b.word) == 0 || b.word[len(b.word)-1] == token{r: '/'}
	switch {
	case c == '*' && start:
		b.add(token{kind: headOfSome}, token{kind: some})
	case c == '*':
		b.add(token{kind: some})
	case c == '[':
		n := inWord(r.src[r.pos:], ']')
		if n < 0 {
			b.add(token{r: '['})
			return
		}
		r.pos += n + 1
		fallthrough
	case start:
		b.add(token{kind: oneInName})
	default:
		b.add(token{kind: one})
	}
}

// redirect reads an operator such as >, 2>> or <<.
func (r *reader) redirect(b *building) {
	r.endWord(b)
	n := 0
	rest := r.src[r.pos:]
	for n < len(rest) && n < 3 && (rest[n] == rest[0] || n == 1 && strings.IndexByte("&|>", rest[n]) >= 0) {
		n++
	}
	if n < len(rest) && rest[n] == '-' && rest[:n] == "<<" {
		n++
	}
	b.into = rest[:n]
	r.pos += n
	if r.pos < len(r.src) && r.src[r.pos] == '(' { // <(command)
		r.odd(true)
		r.pos++
		r.commands(')')
		b.into = ""
		b.add(token{kind: all})
	}
}

// document reads the lines of a here-document up to one that has only its name.
func (r *reader) document(name string) {
	start, end := r.pos, len(r.src)
	for r.pos < len(r.src) {
		text, _, _ := strings.Cut(r.src[r.pos:], "\n")
		at := r.pos
		r.pos = min(r.pos+len(text)+1, len(r.src))
		if strings.TrimLeft(text, "\t") == name {
			end = at
			break
		}
	}
	r.read(r.src[start:end], true, r.depth+1)
}

func (r *reader) endWord(b *building) {
	if !b.begun {
		return
	}
	text := b.word.String()
	switch {
	case b.into != "":
		harmless := text == "/dev/null" && len(b.into) < 3 && b.into != "<<" || strings.HasSuffix(b.into, "&") && (isNumber(text) || text == "-")
		r.odd(!harmless || b.word.wild())
		if strings.HasPrefix(b.into, "<<") && b.into != "<<<" {
			b.docs = append(b.docs, text)
		} else {
			b.targets = append(b.targets, b.word)
			if b.into == "<<<" {
				r.read(text, true, r.depth+1)
			}
		}
		b.into = ""
	default:
		b.words = append(b.words, b.word)
	}
	b.word, b.begun, b.quoted = nil, false, false
}

// finish ends a command.
func (r *reader) finish(b *building) {
	r.endWord(b)
	r.odd(b.into != "")
	b.into = ""
	c := b.command
	b.command = command{}
	if len(c.words) == 0 && len(c.targets) == 0 {
		return
	}
	c.data, c.inner = r.data, r.depth > 0
	if len(c.words) > 0 && isAssignment(c.words[0]) {
		r.odd(true)
	}
	r.line.commands = append(r.line.commands, c)

	program, runner := c.program()
	if !r.data {
		unknown := program < len(c.words) && strings.Trim(c.words[program].String(), string(unicode.ReplacementChar)+"/") == ""
		renames := program < len(c.words)-1 && c.words[program].String() == "alias" // in some shells also in scripts
		r.anything = r.anything || unknown || renames || runner != "" && c.hides(program, runner)
	}
	for _, w := range c.words {
		if text := w.String(); text != r.src && strings.ContainsAny(text, " \t\n;|&()<>`$") {
			r.read(text, r.data || runner == "", r.depth+1)
		}
	}
}

func isNumber(s string) bool {
	return s != "" && !strings.ContainsFunc(s, func(r rune) bool { return r < '0' || r > '9' })
}

// isAssignment reports whether a word sets a variable.
func isAssignment(w glob) bool {
	for i, t := range w {
		if t == (token{r: '='}) {
			return i > 0
		}
		if t.kind != char || t.r != '_' && t.r != '+' && !unicode.IsLetter(t.r) && !unicode.IsDigit(t.r) {
			return false
		}
	}
	return false
}

var (
	// keywords come before a command.
	keywords = []string{"if", "then", "elif", "else", "while", "until", "do", "!", "time", "coproc"}
	// shells run code that they get as text.
	shells = []string{"sh", "bash", "zsh", "dash", "ksh", "ash", "fish", "eval", "source", ".", "pwsh", "powershell", "cmd", "iex", "invoke-expression"}
	// runners run the command in their arguments.
	runners = []string{
		"sudo", "doas", "su", "runuser", "env", "nice", "ionice", "nohup", "timeout", "xargs", "parallel", "exec", "command", "builtin", "stdbuf",
		"setsid", "taskset", "watch", "find", "fd", "busybox", "toybox", "strace", "unshare", "chroot", "nsenter", "flock", "script", "ssh", "caffeinate", "trap",
	}
)

// program returns where the name of the program is, and if it is one that runs
// others, its name.
func (c *command) program() (at int, runner string) {
	for at < len(c.words) && (isAssignment(c.words[at]) || slices.Contains(keywords, c.words[at].String())) {
		at++
	}
	if at < len(c.words) {
		if name := baseName(c.words[at].String()); slices.Contains(shells, name) || slices.Contains(runners, name) {
			return at, name
		}
	}
	return at, ""
}

// hides reports whether it cannot be seen what a program such as sudo or sh
// runs.
func (c *command) hides(program int, runner string) bool {
	args := c.words[program+1:]
	if slices.Contains(shells, runner) {
		script := slices.IndexFunc(args, func(w glob) bool { return !strings.HasPrefix(w.String(), "-") })
		if script < 0 {
			return true // It reads commands from its input.
		}
		code := runner == "eval" || runner == "source" || runner == "." || slices.ContainsFunc(args[:script], func(w glob) bool { return strings.Contains(w.String(), "c") })
		return code && slices.ContainsFunc(args, glob.expanded)
	}
	for i, w := range args {
		if w.expanded() {
			return true
		}
		text := w.String()
		if name := baseName(text); slices.Contains(shells, name) || slices.Contains(runners, name) {
			inner := command{words: args[i:]}
			return inner.hides(0, name)
		}
		if !strings.HasPrefix(text, "-") && !isAssignment(w) && !isNumber(strings.TrimRight(text, "smhd")) && runner != "find" && runner != "fd" {
			return false
		}
	}
	return false
}

// expanded reports whether the shell puts something in the word.
func (g glob) expanded() bool {
	return slices.ContainsFunc(g, func(t token) bool { return t.kind == all })
}

// baseName returns the name of a program without its directory and extension.
func baseName(s string) string {
	s = strings.ToLower(s[strings.LastIndexAny(s, `/\`)+1:])
	for _, ext := range []string{".exe", ".cmd", ".bat", ".com"} {
		s = strings.TrimSuffix(s, ext)
	}
	return s
}
