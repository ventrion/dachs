package permit

import (
	"encoding/json/jsontext"
	json "encoding/json/v2"
	"errors"
	"fmt"
	"iter"
	"path"
	"slices"
	"strings"
	"unicode"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/tool"
)

// Action is what happens to a call.
type Action string

// The actions, from the weakest to the strongest.
const (
	// Allow has the call made without asking.
	Allow Action = "allow"
	// Ask has a person decide.
	Ask Action = "ask"
	// Deny refuses the call, also if somebody has approved it.
	Deny Action = "deny"
)

// Rule says what happens to some calls. Everything that is set has to fit. At
// least one of the fields that choose calls is needed; the rule {Tools: "*"}
// is about all of them.
//
// Patterns have the same form everywhere: * stands for any characters except
// slashes, ** for any characters, and ? for one that is not a slash. A
// backslash in front of a character takes its meaning away.
//
// Rules that allow something are read narrowly, the others broadly: these
// ignore case, and if it is not clear whether one of them fits, a person is
// asked.
type Rule struct {
	Action Action `json:"action" enum:"allow,ask,deny"`
	// Tools are names of tools.
	Tools []string `json:"tools,omitempty" description:"Names of tools, or patterns such as github_*"`
	// Kinds are kinds of tools.
	Kinds []tool.Kind `json:"kinds,omitempty" description:"What tools do" enum:"read,search,fetch,think,edit,execute"`
	// Commands are commands for a shell, such as "git status" or "git log *".
	//
	// To allow something a pattern has to describe the whole command. A * at
	// the end stands for any further words, also options. A line with several
	// commands is allowed only if each of them is. If a line has variables,
	// substitutions, files to read or write, or anything else that makes its
	// effect hard to foresee, it is not allowed by such a rule.
	//
	// To ask about something or to deny it, a pattern names the words that
	// matter, in their order: "git push --force" fits "sudo git -C x push -f" as
	// well. It is also looked for in what the line runs in turn.
	Commands []string `json:"commands,omitempty" description:"Commands for a shell, such as: git log *"`
	// Paths are files and directories, such as "docs/**".
	//
	// To allow something all paths in the arguments have to fit, and none may
	// have dots that lead upwards. A command is not allowed because of its paths.
	//
	// To ask about something or to deny it, one path is enough. A relative pattern
	// also fits below other directories, and a directory stands for everything
	// in it: "secrets" fits "/home/me/secrets/key". The words of commands are
	// looked at as well, and the parts of words like "--file=a" and "HEAD:a".
	// Links are not followed.
	Paths []string `json:"paths,omitempty" description:"Files and directories in the arguments, such as docs/**"`
	// Args are patterns for arguments that are strings, by name.
	Args map[string]string `json:"args,omitempty" description:"Patterns for arguments that are strings, by name"`
	// Exact are the arguments of a single call. For tools that execute commands,
	// "description" and "timeout" do not have to be the same.
	Exact jsontext.Value `json:"exact,omitzero" description:"All arguments of a single call"`
	// Reason is told to the model when a call is denied, and to the person who is
	// asked.
	Reason string `json:"reason,omitzero" description:"Why, for the model or the person who is asked"`
}

// rule is a rule that is ready for use.
type rule struct {
	Rule
	tools    []glob
	commands []*commandPattern
	paths    []glob
	args     map[string]glob
	exact    string
	exactRun string // as exact, for tools that execute commands
}

// fit says how well a rule fits a call.
type fit int

const (
	no fit = iota
	perhaps
	yes
)

func compile(rules []Rule) ([]*rule, error) {
	var out []*rule
	for i, given := range rules {
		r, err := given.compile()
		if err != nil {
			return nil, fmt.Errorf("permit: rule %d: %w", i+1, err)
		}
		out = append(out, r)
	}
	return out, nil
}

func (given Rule) compile() (*rule, error) {
	r := &rule{Rule: given, args: map[string]glob{}}
	switch given.Action {
	case Allow, Ask, Deny:
	default:
		return nil, fmt.Errorf("the action is %q, but has to be allow, ask or deny", given.Action)
	}
	if len(given.Tools)+len(given.Kinds)+len(given.Commands)+len(given.Paths)+len(given.Args)+len(given.Exact) == 0 {
		return nil, errors.New("it does not say which calls it is about")
	}
	for _, s := range given.Tools {
		r.tools = append(r.tools, parseGlob(s))
	}
	for _, s := range given.Commands {
		p, err := parseCommand(s)
		if err != nil {
			return nil, fmt.Errorf("the command %q: %w", s, err)
		}
		r.commands = append(r.commands, p)
	}
	for _, s := range given.Paths {
		p, err := r.path(s)
		if err != nil {
			return nil, fmt.Errorf("the path %q: %w", s, err)
		}
		r.paths = append(r.paths, p...)
	}
	for name, s := range given.Args {
		g := parseGlob(s)
		if name == commandArg && given.Action == Allow && g.wild() {
			return nil, errors.New(`a pattern for the argument "command" would allow "git status; rm x" together with "git *". Use commands`)
		}
		r.args[name] = r.fold(g)
	}
	if len(given.Exact) > 0 {
		var err error
		if r.exact, err = canonical(given.Exact, false); err != nil {
			return nil, fmt.Errorf("the exact arguments: %w", err)
		}
		r.exactRun, _ = canonical(given.Exact, true)
	}
	return r, nil
}

// fold makes a pattern ignore case if the rule does.
func (r *rule) fold(g glob) glob {
	if r.Action == Allow {
		return g
	}
	return g.lower()
}

func (r *rule) path(s string) ([]glob, error) {
	if strings.TrimSpace(s) == "" {
		return nil, errors.New("it is empty")
	}
	if slices.Contains(strings.Split(s, "/"), "..") {
		return nil, errors.New("it must not contain ..")
	}
	if strings.HasSuffix(s, "/") && s != "/" {
		s += "**"
	}
	s = path.Clean(s)
	if r.Action == Allow {
		return []glob{parseGlob(s)}, nil
	}
	s = strings.TrimSuffix(strings.ToLower(s), "/**")
	if !strings.HasPrefix(s, "/") {
		s = "**/" + strings.TrimPrefix(s, "~/")
	}
	return []glob{parseGlob(s), parseGlob(s + "/**")}, nil
}

const commandArg = "command"

// call is a call that rules are applied to.
type call struct {
	name     string
	kind     tool.Kind
	schema   []string // names of all arguments, if they are known
	args     map[string]any
	odd      bool // the arguments could be read in more than one way
	command  string
	line     *line // nil if there is no command
	paths    []string
	compound bool // there are arguments with parts, besides the paths
	exact    string
	dir      string
}

func newCall(t tool.Tool, args jsontext.Value, dir string) *call {
	c := &call{name: t.Name, kind: t.Kind, dir: dir}
	c.odd = json.Unmarshal(args, new(any)) != nil // names that occur twice, for example
	_ = jsonx.Unmarshal(args, &c.args)
	if t.Parameters != nil {
		for _, p := range t.Parameters.Properties {
			c.schema = append(c.schema, p.Name)
		}
	}
	if s, ok := c.args[commandArg].(string); ok {
		c.command, c.line = s, parseLine(s)
	}
	for name, v := range c.args {
		switch v := v.(type) {
		case map[string]any:
			c.compound = c.compound || len(v) > 0
		case []any:
			c.compound = c.compound || len(v) > 0 && !isPath(name)
		}
	}
	c.collect("", c.args)
	c.exact, _ = canonical(args, t.Kind == tool.Executes)
	return c
}

// canonical returns arguments in a form that can be compared.
func canonical(args jsontext.Value, executes bool) (string, error) {
	var m map[string]any
	if err := json.Unmarshal(args, &m, json.WithUnmarshalers(json.UnmarshalFromFunc(exactNumber))); err != nil {
		return "", err
	}
	if executes {
		delete(m, "description")
		delete(m, "timeout")
	}
	b, err := jsonx.Marshal(m)
	return string(b), err
}

// exactNumber keeps numbers as they are written, since a float64 cannot tell
// large ones apart.
func exactNumber(dec *jsontext.Decoder, v *any) error {
	if dec.PeekKind() != '0' {
		return errors.ErrUnsupported
	}
	raw, err := dec.ReadValue()
	*v = raw.Clone()
	return err
}

// collect finds the paths in arguments, also in those within others.
func (c *call) collect(name string, v any) {
	switch v := v.(type) {
	case string:
		if isPath(name) {
			c.paths = append(c.paths, v)
		}
	case []any:
		for _, item := range v {
			c.collect(name, item)
		}
	case map[string]any:
		for name, item := range v {
			c.collect(name, item)
		}
	}
}

var pathNames = []string{
	"path", "paths", "file", "files", "filename", "filenames", "filepath", "dir", "dirs", "directory", "directories", "folder", "folders",
	"cwd", "workdir", "root", "from", "to", "source", "src", "destination", "dest", "dst", "target",
}

// isPath reports whether an argument is for a file or directory, according to
// the last word of its name.
func isPath(name string) bool {
	start := strings.LastIndexFunc(name, func(r rune) bool { return r == '_' || r == '-' || r == '.' }) + 1
	if i := strings.LastIndexFunc(name[start:], unicode.IsUpper); i > 0 {
		start += i
	}
	return slices.Contains(pathNames, strings.ToLower(name[start:]))
}

// chosen reports whether the rule is about the tool.
func (r *rule) chosen(c *call) bool {
	return (len(r.Kinds) == 0 || slices.Contains(r.Kinds, c.kind)) &&
		(len(r.tools) == 0 || slices.ContainsFunc(r.tools, func(g glob) bool { return g.match(c.name) }))
}

// allowed reports whether rules that allow something cover the whole call.
func allowed(rules []*rule, c *call) bool {
	if c.odd {
		return false
	}
	var patterns []*commandPattern
	for _, r := range rules {
		if r.Action != Allow || !r.chosen(c) || !r.allowsArgs(c) {
			continue
		}
		if len(r.commands) == 0 {
			return true
		}
		patterns = append(patterns, r.commands...)
	}
	if len(patterns) == 0 || c.kind != tool.Executes || c.line == nil || c.line.strange || c.compound || len(c.line.commands) == 0 {
		return false
	}
	for i := range c.line.commands {
		if cmd := &c.line.commands[i]; !cmd.inner && !slices.ContainsFunc(patterns, func(p *commandPattern) bool { return p.allows(cmd) }) {
			return false
		}
	}
	return true
}

// same reports whether a call has the exact arguments of the rule.
func (r *rule) same(c *call) bool {
	if c.kind == tool.Executes {
		return c.exact == r.exactRun
	}
	return c.exact == r.exact
}

func (r *rule) allowsArgs(c *call) bool {
	for name, g := range r.args {
		if s, ok := c.args[name].(string); !ok || !g.match(s) {
			return false
		}
	}
	if len(r.Exact) > 0 && !r.same(c) {
		return false
	}
	if len(r.paths) == 0 {
		return true
	}
	if len(c.paths) == 0 || len(r.commands) == 0 && (c.kind == tool.Executes || c.line != nil) {
		return false
	}
	for _, p := range c.paths {
		if p == "" || strings.ContainsFunc(p, func(r rune) bool { return r == '\\' || unicode.IsControl(r) }) || slices.Contains(strings.Split(p, "/"), "..") {
			return false
		}
		p, other := path.Clean(p), c.otherForm(p)
		if !slices.ContainsFunc(r.paths, func(g glob) bool { return g.match(p) || other != "" && g.match(other) }) {
			return false
		}
	}
	return true
}

// otherForm returns a relative path as an absolute one and the reverse, if the
// working directory is known and contains it.
func (c *call) otherForm(p string) string {
	if c.dir == "" || strings.HasPrefix(p, "~") {
		return ""
	}
	if !path.IsAbs(p) {
		return path.Join(c.dir, p)
	}
	rest, ok := strings.CutPrefix(path.Clean(p)+"/", strings.TrimSuffix(path.Clean(c.dir), "/")+"/")
	if !ok {
		return ""
	}
	return path.Clean(rest)
}

// stops says whether a rule that asks or denies is about the call.
func (r *rule) stops(c *call) fit {
	if !r.chosen(c) {
		return no
	}
	best := yes
	for name, g := range r.args {
		v, ok := c.args[name]
		s, isString := v.(string)
		switch {
		case isString:
			if !g.match(strings.ToLower(s)) {
				return no
			}
		case !ok && len(r.tools) > 0 && c.schema != nil && !slices.Contains(c.schema, name):
			best = perhaps // the name is wrong, and the rule would never do anything
		default:
			return no
		}
	}
	if len(r.Exact) > 0 && !r.same(c) {
		return no
	}
	if len(r.commands) > 0 {
		best = min(best, r.stopsCommand(c))
	}
	if len(r.paths) > 0 {
		best = min(best, r.stopsPath(c))
	}
	return best
}

func (r *rule) stopsCommand(c *call) fit {
	if c.line == nil {
		if c.kind == tool.Executes {
			return perhaps // The command is somewhere else.
		}
		return no
	}
	best := no
	if c.line.anything || c.odd {
		best = perhaps
	}
	for _, p := range r.commands {
		for i := range c.line.commands {
			best = max(best, p.stops(&c.line.commands[i]))
		}
	}
	return best
}

func (r *rule) stopsPath(c *call) fit {
	best := no
	for _, p := range c.paths {
		best = max(best, r.stopsWord(c, literal(p)))
	}
	if c.line == nil {
		return best
	}
	for _, cmd := range c.line.commands {
		for _, w := range slices.Concat(cmd.words, cmd.targets) {
			found := r.stopsWord(c, w)
			for part := range w.parts() {
				found = max(found, r.stopsWord(c, part))
			}
			if len(w) > 2 && w[0] == (token{r: '-'}) {
				found = max(found, r.stopsWord(c, w[2:]))
			}
			if cmd.data || !slices.ContainsFunc(w, func(t token) bool { return t.r == '/' || t.r == '.' }) {
				found = min(found, perhaps) // It could be just a word.
			}
			best = max(best, found)
		}
	}
	return best
}

// parts yields what can be a path in a word such as --file=a, @a, HEAD:a,
// host:a or a:/b,c: what is between two of these characters, and what follows
// one of the first of them, since a path can also contain them.
func (g glob) parts() iter.Seq[glob] {
	return func(yield func(glob) bool) {
		start, n := 0, 0
		for i, t := range g {
			if t.kind != char || !strings.ContainsRune("=@:,", t.r) {
				continue
			}
			if !yield(g[start:i]) || n < 4 && !yield(g[i+1:]) {
				return
			}
			start, n = i+1, n+1
		}
		if n > 0 {
			yield(g[start:])
		}
	}
}

// stopsWord says whether a rule is about a path of which perhaps only a part is
// known.
func (r *rule) stopsWord(c *call, w glob) fit {
	if !slices.ContainsFunc(w, func(t token) bool { return t.kind == char && t.r != '/' && t.r != '.' }) {
		return no
	}
	w = slices.Clone(w).lower()
	for i, t := range w {
		if t == (token{r: '\\'}) {
			w[i].r = '/'
		}
	}
	text := w.String()
	forms := []string{text, path.Clean(text)}
	if c.dir != "" {
		lower := call{dir: strings.ToLower(c.dir)}
		if !path.IsAbs(text) {
			forms = append(forms, lower.otherForm(text))
		}
	}
	for _, g := range r.paths {
		if slices.ContainsFunc(forms, g.match) {
			return yes
		}
	}
	if w.wild() && slices.ContainsFunc(r.paths, w.meetsPath) {
		return perhaps
	}
	return no
}

func (g glob) meetsPath(pattern glob) bool { return pattern.meets(g) }

// commandPattern describes a command.
type commandPattern struct {
	words []glob
	rest  bool // any words can follow

	// For rules that ask or deny.
	args  []glob // that are no options
	short string // letters of options
	long  []string
}

func parseCommand(s string) (*commandPattern, error) {
	p := &commandPattern{}
	var word strings.Builder
	begun := false
	var quote rune
	end := func() {
		if begun {
			p.words = append(p.words, parseGlob(word.String()))
		}
		word.Reset()
		begun = false
	}
	escaped := false
	for _, r := range s {
		switch {
		case escaped:
			word.WriteRune('\\')
			word.WriteRune(r)
			escaped = false
		case r == '\\' && quote != '\'':
			escaped, begun = true, true
		case quote != 0 && r == quote:
			quote = 0
		case quote != 0:
			word.WriteString(quoteGlob(string(r)))
		case r == '"' || r == '\'':
			quote, begun = r, true
		case r == ' ' || r == '\t':
			end()
		case strings.ContainsRune(";|&<>()\n$`", r):
			return nil, fmt.Errorf("a rule is about a single command, so %q has to be in quotes", r)
		default:
			begun = true
			word.WriteRune(r)
		}
	}
	if quote != 0 || escaped {
		return nil, errors.New("something is missing at the end")
	}
	end()
	if len(p.words) == 0 {
		return nil, errors.New("it is empty")
	}
	if last := len(p.words) - 1; last > 0 && slices.Equal(p.words[last], glob{{kind: some}}) {
		p.words, p.rest = p.words[:last], true
	}
	p.words = slices.Clip(p.words)
	for _, w := range p.words[1:] {
		switch text := w.String(); {
		case strings.HasPrefix(text, "--") && len(text) > 2 && !w.wild():
			if letter, ok := longOptions[text[2:]]; ok {
				p.short += letter
			} else {
				p.long = append(p.long, text)
			}
		case strings.HasPrefix(text, "-") && len(text) > 1 && len(text) <= 4 && !w.wild():
			p.short += optionLetters(text)
		default:
			p.args = append(p.args, w.lower())
		}
	}
	return p, nil
}

// longOptions are options that most programs know under the same letter.
var longOptions = map[string]string{"recursive": "r", "force": "f", "delete": "d"}

func optionLetters(s string) string { return strings.ReplaceAll(s[1:], "R", "r") }

// allows reports whether the pattern describes the whole command.
func (p *commandPattern) allows(c *command) bool {
	if len(c.words) == 0 || len(p.words) == 1 && !p.rest && slices.Equal(p.words[0], glob{{kind: some}}) {
		return len(c.words) > 0 // everything is allowed
	}
	if len(c.words) < len(p.words) || len(c.words) > len(p.words) && !p.rest {
		return false
	}
	for i, g := range p.words {
		w := c.words[i]
		text := w.String()
		if w.wild() || !g.match(text) {
			return false
		}
		if g.wild() && (slices.Contains(strings.Split(text, "/"), "..") || strings.HasPrefix(text, "-") && g[0].kind != char) {
			return false
		}
	}
	return true
}

// stops says whether the words of the pattern are in the command.
func (p *commandPattern) stops(c *command) fit {
	program, runner := c.program()
	name := p.words[0].lower()
	best, tried := no, no
	for i, w := range c.words {
		found := no
		text := strings.ToLower(w.String())
		switch {
		case !w.wild() && (name.match(text) || name.match(baseName(text))):
			found = yes
			if c.data || i != program && (i < program || runner == "") {
				found = perhaps
			}
		case w.wild() && strings.Trim(text, string(unicode.ReplacementChar)+"/") != "":
			if at := lastSlash(w); name.meets(w.lower()) || name.meets(w[at+1:].lower()) {
				found = perhaps
			}
		}
		if found <= tried {
			continue // The words that follow were among those before.
		}
		tried = found
		best = max(best, min(found, p.follows(c.words[i+1:], runner)))
	}
	return best
}

func lastSlash(w glob) int {
	for i := len(w) - 1; i >= 0; i-- {
		if w[i] == (token{r: '/'}) {
			return i
		}
	}
	return -1
}

// follows says whether the arguments of the pattern are among words.
func (p *commandPattern) follows(words []glob, runner string) fit {
	args, long := p.args, slices.Clone(p.long)
	var letters strings.Builder
	open := runner == "xargs" || runner == "parallel" // which add arguments
	for _, w := range words {
		open = open || w.expanded()
		text := w.String()
		if len(args) > 0 && !w.wild() && args[0].match(strings.ToLower(text)) {
			args = args[1:]
		}
		if option, _, _ := strings.Cut(text, "="); strings.HasPrefix(option, "--") && len(option) > 2 {
			long = slices.DeleteFunc(long, func(s string) bool { return strings.HasPrefix(s, option) })
			for name, letter := range longOptions {
				if strings.HasPrefix(name, option[2:]) {
					letters.WriteString(letter)
				}
			}
		} else if strings.HasPrefix(text, "-") && len(text) > 1 {
			letters.WriteString(optionLetters(text))
		}
	}
	given := letters.String()
	switch {
	case len(args) == 0 && len(long) == 0 && !strings.ContainsFunc(p.short, func(r rune) bool { return !strings.ContainsRune(given, r) }):
		return yes
	case open:
		return perhaps
	}
	return no
}
