package shell

import (
	"errors"
	"fmt"
	"path"
	"regexp"
	"slices"
	"strings"
)

// Covered reports whether rules, written like [Options.Allow], describe
// everything that a line of shell code runs. The line can combine commands with
// ;, &, &&, ||, | and line feeds, and send output to /dev/null. With anything
// else that starts commands, writes files or sets variables, the answer is no.
// Variables and wildcards can only be where a rule allows any further words.
func Covered(line string, rules ...string) bool { return covered(line, rules) == nil }

func covered(line string, rules []string) error {
	all, err := commands(line)
	if err != nil {
		return err
	}
	if len(all) == 0 {
		return errors.New("there is no command")
	}
	for _, c := range all {
		if !slices.ContainsFunc(rules, func(rule string) bool { return describes(rule, c) }) {
			var words []string
			for _, w := range c {
				words = append(words, w.text)
			}
			return fmt.Errorf("%q is not allowed", strings.Join(words, " "))
		}
	}
	return nil
}

// describes reports whether a rule fits a whole command.
func describes(rule string, c []word) bool {
	words := strings.Fields(rule)
	last := len(words) - 1
	if last >= 0 && words[last] == "*" {
		words = words[:last]
		c = c[:min(len(c), last)]
	}
	if last < 0 || len(c) != len(words) {
		return false
	}
	for i, w := range words {
		if ok, _ := path.Match(w, c[i].text); !ok || !c[i].literal {
			return false
		}
	}
	return true
}

type word struct {
	text    string
	literal bool // without variables and wildcards, which the shell replaces
}

var (
	variable = regexp.MustCompile(`^\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\}|[0-9?#$!@*-])`)
	harmless = regexp.MustCompile(`^(?:>&[0-9]|(?:&>|>>?)[ \t]*/dev/null|<[ \t]*/dev/null)(?:$|[ \t\n;&|])`)

	errSubstitution = errors.New("substitutions such as $(…) are not allowed, nor expansions other than $name")
	errGroup        = errors.New("parentheses are not allowed")
	errRedirection  = errors.New("files cannot be read or written with < and >, except for /dev/null")
	errQuote        = errors.New("a quotation mark is not closed")
)

// commands splits a line into the commands it runs. What it does not understand
// is an error, so that nothing is taken for something else.
func commands(line string) ([][]word, error) {
	var (
		all              [][]word
		current          []word
		text             strings.Builder
		quote            byte
		begun, quoted    bool // whether there is a word, and quotation marks in it
		literal          = true
		add              = func(s string) { text.WriteString(s); begun = true }
		endWord, endLine func()
	)
	endWord = func() {
		if begun {
			current = append(current, word{text.String(), literal})
		}
		text.Reset()
		begun, quoted, literal = false, false, true
	}
	endLine = func() {
		if endWord(); len(current) > 0 {
			all = append(all, current)
		}
		current = nil
	}
	for i := 0; i < len(line); i++ {
		c, next := line[i], byte(0)
		if i+1 < len(line) {
			next = line[i+1]
		}
		switch {
		case c == 0:
			return nil, errors.New("there is a NUL byte in it")
		case quote == '\'':
			if c == '\'' {
				quote = 0
			} else {
				add(line[i : i+1])
			}
		case c == '`':
			return nil, errSubstitution
		case c == '\\':
			switch i++; {
			case next == 0:
				return nil, errors.New("there is nothing behind the last \\")
			case next == '\n':
			case quote == '"' && !strings.ContainsRune("$`\"\\", rune(next)):
				add(line[i-1 : i+1])
			default:
				quoted = true
				add(line[i : i+1])
			}
		case c == '$':
			switch v := variable.FindString(line[i:]); {
			case v != "":
				add(v)
				literal = false
				i += len(v) - 1
			case strings.ContainsRune("({[", rune(next)) || quote == 0 && (next == '\'' || next == '"'):
				return nil, errSubstitution
			default:
				add("$")
			}
		case quote == '"':
			if c == '"' {
				quote = 0
			} else {
				add(line[i : i+1])
			}
		case c == '\'' || c == '"':
			quote, quoted, begun = c, true, true
		case c == '<' || c == '>' || c == '&' && next == '>':
			if m := harmless.FindString(line[i:]); m == "" {
				return nil, errRedirection
			} else {
				i += len(strings.TrimRight(m, " \t\n;&|")) - 1
			}
			if c != '&' && !quoted && strings.Trim(text.String(), "0123456789") == "" {
				text.Reset() // the number of a stream, as in 2>&1
				begun = false
			}
			endWord()
		case c == '(' || c == ')':
			return nil, errGroup
		case c == ' ' || c == '\t':
			endWord()
		case c == '\n' || c == ';' || c == '&' || c == '|':
			endLine()
		case c == '#' && !begun:
			for i+1 < len(line) && line[i+1] != '\n' {
				i++
			}
		default:
			add(line[i : i+1])
			if strings.ContainsRune("*?[{}~", rune(c)) {
				literal = false
			}
		}
	}
	if quote != 0 {
		return nil, errQuote
	}
	endLine()
	// Some commands of bash, such as test and printf, calculate an index in
	// brackets, and that runs what is in a substitution even if it was quoted.
	for _, c := range all {
		for _, w := range c {
			if strings.Contains(w.text, "[") && (strings.Contains(w.text, "$(") || strings.Contains(w.text, "`")) {
				return nil, errSubstitution
			}
		}
	}
	return all, nil
}

// mentions reports whether the words of a rule are in a line, in their order and
// not separated by the end of a command. Programs also count with a path in front
// of them, and options of one letter also together with others, as in -rf.
func mentions(line, rule string) bool {
	words := strings.Fields(strings.ToLower(rule))
	if words[len(words)-1] == "*" {
		words = words[:len(words)-1]
	}
	found := 0
	fits := func(have string) bool {
		want := words[found]
		if len(want) == 2 && want[0] == '-' && want[1] != '-' && len(have) > 1 && have[0] == '-' && have[1] != '-' {
			return strings.Contains(have, want[1:])
		}
		whole, _ := path.Match(want, have)
		base, _ := path.Match(want, path.Base(have))
		return whole || base
	}
	var text strings.Builder
	end := func() {
		if found < len(words) && text.Len() > 0 && fits(text.String()) {
			found++
		}
		text.Reset()
	}
	quote := rune(0)
	escaped := false
	for _, c := range strings.ToLower(line) {
		switch {
		case escaped:
			if escaped = false; c != '\n' {
				text.WriteRune(c)
			}
		case c == '\\': // within '' as well, as that can be another line
			escaped = true
		case c == quote:
			quote = 0
		case quote == 0 && (c == '\'' || c == '"'):
			quote = c
		case strings.ContainsRune("'\"", c):
			// the quotation marks of a line within a line
		case strings.ContainsRune(" \t\r\n;|&()<>`$={},", c):
			if end(); quote == 0 && strings.ContainsRune("\n;|&()", c) && found < len(words) {
				found = 0
			}
		default:
			text.WriteRune(c)
		}
	}
	end()
	return found == len(words)
}
