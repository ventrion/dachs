package codemode

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"iter"
	"math"
	"regexp"
	"strconv"
	"strings"

	starmath "go.starlark.net/lib/math"
	"go.starlark.net/resolve"
	"go.starlark.net/starlark"
	"go.starlark.net/starlarkstruct"
	"go.starlark.net/syntax"

	"github.com/ventrion/dachs/llm"
)

const (
	maxSource  = 1 << 18 // bytes
	maxClosing = 500     // brackets inside of each other
	maxChain   = 2000    // parts of an expression that depend on each other
	maxTasks   = 1000    // that exist at the same time
	fileName   = "program"
)

// budget is what a program may take.
type budget struct {
	steps, calls, output int
}

// call is a call of a function that a program is waiting for.
type call struct {
	f      *function
	args   string
	result *llm.ToolResultPart
}

// callError is why a call has no result.
type callError struct{ *call }

func (e *callError) Error() string { return e.f.name + ": " + e.result.Text }

// value returns the result as the program sees it.
func (c *call) value(m *machine) (starlark.Value, error) {
	if o := c.result.Outcome; o != llm.Succeeded && o != "" {
		return nil, &callError{c}
	}
	return m.fromResult(c.result.Text, c.f)
}

// machine runs a program. It does not make calls itself: [machine.next] returns
// those that the program wants to have made, and the program goes on when it is
// called again. Everything between two calls happens in the goroutine of the
// caller, in an order that depends on the program alone. So a program that is
// run a second time with the same results makes the same calls.
type machine struct {
	meter
	budget
	functions []function
	source    string
	env       starlark.StringDict

	resume func() ([]*call, bool)
	close  func() // has to be called in the end

	globals starlark.StringDict // when it has ended
	err     error

	made  int // calls
	tasks int // running
	out   strings.Builder
	lost  int // bytes that were printed, but for which there was no room
}

// newMachine prepares a program. vars are variables it finds.
func newMachine(ctx context.Context, code string, functions []function, vars map[string]jsontext.Value, b budget) (*machine, error) {
	m := &machine{meter: meter{ctx: ctx, left: b.steps, max: b.steps}, budget: b, functions: functions, source: code}
	m.close = func() {}
	if err := plausible(code); err != nil {
		return nil, err
	}
	options := &syntax.FileOptions{Set: true, While: true, TopLevelControl: true, GlobalReassign: true, Recursion: true}
	f, err := options.Parse(fileName, code, 0)
	if err != nil {
		return nil, m.syntaxError(err)
	}
	if err := shallow(f); err != nil {
		return nil, err
	}
	rewrite(f)
	m.env = m.guards()
	m.addBuiltins()
	for i := range functions {
		m.env[functions[i].name] = m.builtin(&functions[i])
	}
	var before []syntax.Stmt
	for name, text := range vars {
		v, err := m.decode(string(text))
		if err != nil {
			return nil, fmt.Errorf("codemode: variable %s: %w", name, err)
		}
		// It becomes a variable of the program, which can then assign to it.
		m.env["$"+name] = v
		pos := syntax.MakePosition(new(fileName), 1, 1)
		before = append(before, &syntax.AssignStmt{OpPos: pos, Op: syntax.EQ, LHS: ident(pos, name), RHS: ident(pos, "$"+name)})
	}
	f.Stmts = append(before, f.Stmts...)
	program, err := starlark.FileProgram(f, m.env.Has)
	if err != nil {
		return nil, m.syntaxError(err)
	}
	m.resume, m.close = iter.Pull(func(yield func([]*call) bool) {
		defer func() {
			if p := recover(); p != nil {
				m.err = m.stop("The interpreter cannot run it: %v", p)
			}
		}()
		m.globals, m.err = program.Init(m.thread(yield), m.env)
	})
	return m, nil
}

// plausible refuses what would keep the parser busy, which has no limits.
func plausible(code string) error {
	if len(code) > maxSource {
		return llm.Retryf("The program is too long: %d bytes of at most %d.", len(code), maxSource)
	}
	open, most := 0, 0
	signs := 0
	for _, c := range []byte(code) {
		switch c {
		case '(', '[', '{':
			open++
			most = max(most, open)
		case ')', ']', '}':
			open = max(open-1, 0)
		}
		switch c {
		case '-', '+', '~':
			signs++
			most = max(most, signs)
		case ' ', '\t', '\\', '\n', '\r':
		default:
			signs = 0
		}
	}
	if most > maxClosing {
		return llm.Retryf("The program has more than %d brackets or signs inside of each other.", maxClosing)
	}
	return nil
}

// shallow refuses what would keep the compiler busy: a chain such as
// f()()()… or 1+1+1+…, which the parser reads in a loop, but which is as deep
// as it is long.
func shallow(f *syntax.File) (err error) {
	depth := 0
	syntax.Walk(f, func(n syntax.Node) bool {
		if n == nil {
			depth--
			return true
		}
		depth++
		if depth > maxChain && err == nil {
			err = llm.Retryf("The program has an expression with more than %d parts in a row. Use a list and a loop, or join.", maxChain)
		}
		return err == nil
	})
	return err
}

// next runs the program until it needs calls to be made, and returns them. The
// results have to be there when it is called again. At the end it returns nil.
func (m *machine) next() []*call {
	calls, ok := m.resume()
	if !ok {
		return nil
	}
	return calls
}

// task is one of the things a program does at the same time.
type task struct {
	yield func([]*call) bool
	depth int
}

const taskKey = "task"

func (m *machine) thread(yield func([]*call) bool) *starlark.Thread {
	t := &starlark.Thread{Name: fileName, OnMaxSteps: m.tick}
	t.SetLocal(taskKey, &task{yield: yield})
	m.wind(t)
	return t
}

// wait has calls made on behalf of the task of t.
func (m *machine) wait(t *starlark.Thread, calls []*call) error {
	if !t.Local(taskKey).(*task).yield(calls) {
		return m.stop("The program was given up.")
	}
	if m.dead == nil && m.ctx.Err() != nil {
		m.dead = context.Cause(m.ctx)
	}
	return m.dead
}

// builtin returns what a program calls to use a tool.
func (m *machine) builtin(f *function) *starlark.Builtin {
	return starlark.NewBuiltin(f.name, func(t *starlark.Thread, _ *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
		text, err := f.arguments(&m.meter, args, kwargs)
		if err != nil {
			return nil, err
		}
		if m.made++; m.made > m.calls {
			return nil, m.stop("It makes more than the %d calls a program may make.", m.calls)
		}
		c := &call{f: f, args: text}
		if err := m.wait(t, []*call{c}); err != nil {
			return nil, err
		}
		return c.value(m)
	})
}

// parallel does several things at the same time. All of them run until they
// need a call to be made or are done; then their calls are made together.
func (m *machine) parallel(t *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
	const usage = "parallel(f, items) calls f(item) for each item; parallel([lambda: f(1), lambda: g(2)]) calls each function"
	if len(kwargs) > 0 || len(args) == 0 || len(args) > 2 {
		return nil, errors.New(usage)
	}
	list, ok := args[len(args)-1].(starlark.Iterable)
	if !ok {
		return nil, errors.New(usage)
	}
	type job struct {
		fn     starlark.Value
		args   starlark.Tuple
		value  starlark.Value
		err    error
		resume func() ([]*call, bool)
	}
	var jobs []*job
	it := list.Iterate()
	defer it.Done()
	for x := starlark.Value(nil); it.Next(&x); {
		j := &job{fn: x}
		if len(args) == 2 {
			j.fn, j.args = args[0], starlark.Tuple{x}
		}
		if _, ok := j.fn.(starlark.Callable); !ok {
			return nil, fmt.Errorf("%s; this is a %s and not a function", usage, j.fn.Type())
		}
		if err := m.pay(50); err != nil {
			return nil, err
		}
		jobs = append(jobs, j)
	}
	if m.tasks += len(jobs); m.tasks > maxTasks {
		return nil, m.stop("It does more than %d things at the same time.", maxTasks)
	}
	defer func() { m.tasks -= len(jobs) }()
	for _, j := range jobs {
		resume, stop := iter.Pull(func(yield func([]*call) bool) {
			j.value, j.err = m.call(m.thread(yield), j.fn, j.args, nil)
		})
		defer stop()
		j.resume = resume
	}
	for open := jobs; len(open) > 0; {
		var waiting []*job
		var calls []*call
		for _, j := range open {
			more, ok := j.resume()
			if ok {
				waiting = append(waiting, j)
				calls = append(calls, more...)
			} else if j.err != nil {
				return nil, j.err
			}
		}
		if open = waiting; len(calls) > 0 {
			if err := m.wait(t, calls); err != nil {
				return nil, err
			}
		}
	}
	values := make([]starlark.Value, len(jobs))
	for i, j := range jobs {
		values[i] = j.value
	}
	return starlark.NewList(values), nil
}

// attempt is what programs have instead of try.
func (m *machine) attempt(t *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
	if len(args) == 0 {
		return nil, errors.New("value, error = attempt(f, arguments…) needs a function")
	}
	if _, ok := args[0].(starlark.Callable); !ok {
		return nil, fmt.Errorf("value, error = attempt(f, arguments…) needs a function and not its result, which is a %s", args[0].Type())
	}
	v, err := m.call(t, args[0], args[1:], kwargs)
	if err != nil {
		// The text can contain a value of the program, however large that is.
		text := err.Error()
		if err := m.pay(len(text) / 8); err != nil { // also if the program is over
			return nil, err
		}
		return starlark.Tuple{starlark.None, starlark.String(cut(text, 10_000))}, nil
	}
	return starlark.Tuple{v, starlark.None}, nil
}

type builtinFunc func(t *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error)

func builtin(name string, fn builtinFunc) *starlark.Builtin {
	return starlark.NewBuiltin(name, func(t *starlark.Thread, _ *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
		return fn(t, args, kwargs)
	})
}

// addBuiltins adds what programs have besides the language and the tools.
func (m *machine) addBuiltins() {
	for name, fn := range map[string]builtinFunc{
		"parallel": m.parallel,
		"attempt":  m.attempt,
		"print":    m.print,
		"help":     m.help,
		"sum":      m.sum,
		"round":    round,
	} {
		m.env[name] = builtin(name, fn)
	}
	loads, dumps := builtin("loads", m.loads), builtin("dumps", dumps)
	m.env["json"] = &starlarkstruct.Module{Name: "json", Members: starlark.StringDict{"loads": loads, "decode": loads, "dumps": dumps, "encode": dumps}}
	m.env["math"] = starmath.Module
}

func (m *machine) print(_ *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
	sep, end := " ", "\n"
	if err := starlark.UnpackArgs("print", nil, kwargs, "sep?", &sep, "end?", &end); err != nil {
		return nil, err
	}
	for i, v := range args {
		if i > 0 {
			m.write(sep)
		}
		m.write(textOf(v))
	}
	m.write(end)
	return starlark.None, nil
}

func textOf(v starlark.Value) string {
	if s, ok := starlark.AsString(v); ok {
		return s
	}
	return v.String()
}

func (m *machine) write(s string) {
	switch room := m.output - m.out.Len(); {
	case m.lost > 0:
		m.lost += len(s)
	case len(s) > room:
		m.lost = len(s) - room
		m.out.WriteString(strings.ToValidUTF8(s[:room], ""))
	default:
		m.out.WriteString(s)
	}
}

func (m *machine) help(_ *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
	var about starlark.Value = starlark.String("")
	if err := starlark.UnpackPositionalArgs("help", args, kwargs, 0, &about); err != nil {
		return nil, err
	}
	if b, ok := about.(*starlark.Builtin); ok {
		about = starlark.String(b.Name())
	}
	query, ok := starlark.AsString(about)
	if !ok {
		return nil, errors.New("help needs a function, or words to search for")
	}
	size := 0
	for _, f := range m.functions {
		size += 100 + len(f.doc)
	}
	if err := m.pay(size / 10); err != nil {
		return nil, err
	}
	return starlark.String(help(m.functions, cut(query, 200))), nil // the search takes longer with each word
}

func (m *machine) sum(_ *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
	var list starlark.Iterable
	var total starlark.Value = starlark.MakeInt(0)
	if err := starlark.UnpackArgs("sum", args, kwargs, "iterable", &list, "start?", &total); err != nil {
		return nil, err
	}
	it := list.Iterate()
	defer it.Done()
	for x := starlark.Value(nil); it.Next(&x); {
		var err error
		if total, err = m.binary(syntax.PLUS, total, x); err != nil {
			return nil, err
		}
	}
	return total, nil
}

func (m *machine) loads(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
	if len(args) != 1 {
		return nil, errors.New("json.loads needs a text")
	}
	text, ok := starlark.AsString(args[0])
	if !ok {
		return args[0], nil // the results of functions have been decoded already
	}
	return m.decode(text)
}

// dumps ignores the options it has in Python, which are about the looks.
func dumps(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
	if len(args) != 1 {
		return nil, errors.New("json.dumps needs a value")
	}
	b, err := encode(nil, args[0], 0)
	return starlark.String(b), err
}

// round does what the function of that name does in Python.
func round(_ *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
	var number, digits starlark.Value = nil, starlark.None
	if err := starlark.UnpackArgs("round", args, kwargs, "number", &number, "ndigits?", &digits); err != nil {
		return nil, err
	}
	if i, ok := number.(starlark.Int); ok {
		return i, nil
	}
	f, ok := number.(starlark.Float)
	if !ok {
		return nil, fmt.Errorf("round: got %s, want a number", number.Type())
	}
	if digits == starlark.None {
		return starlark.NumberToInt(starlark.Float(math.RoundToEven(float64(f))))
	}
	n, err := starlark.AsInt32(digits)
	if err != nil {
		return nil, fmt.Errorf("round: %w", err)
	}
	if n < 0 {
		by := math.Pow10(min(-n, 400))
		return starlark.Float(math.RoundToEven(float64(f)/by) * by), nil
	}
	rounded, err := strconv.ParseFloat(strconv.FormatFloat(float64(f), 'f', min(n, 400), 64), 64)
	return starlark.Float(rounded), err
}

// syntaxError explains why a program cannot be run at all.
func (m *machine) syntaxError(err error) error {
	var b strings.Builder
	b.WriteString("The program cannot be run, so nothing has happened.\n")
	add := func(pos syntax.Position, msg string) {
		if i := strings.Index(msg, " (did you mean $"); i >= 0 {
			msg = msg[:i]
		}
		line := m.line(pos.Line)
		fmt.Fprintf(&b, "Line %d: %s\n    %s\n", pos.Line, cut(msg, 500), line)
		for _, h := range hints {
			if h.when.MatchString(line) {
				b.WriteString(h.text + "\n")
				break
			}
		}
	}
	if e, ok := errors.AsType[syntax.Error](err); ok {
		add(e.Pos, e.Msg)
	} else if list, ok := errors.AsType[resolve.ErrorList](err); ok {
		for _, e := range list[:min(len(list), 5)] {
			add(e.Pos, e.Msg)
		}
	} else {
		b.WriteString(err.Error())
	}
	return llm.Retryf("%s", strings.TrimSpace(b.String()))
}

// hints are for those who take the language for Python.
var hints = []struct {
	when *regexp.Regexp
	text string
}{
	{regexp.MustCompile(`^\s*(import|from)\b`), "There is no import. json and math are there already; everything else has to be done with the functions."},
	{regexp.MustCompile(`^\s*(try|except|finally|raise)\b`), "There is no try and no raise. Use value, error = attempt(f, arguments…) and fail(\"message\")."},
	{regexp.MustCompile(`(^|[^\w])[fF]["']`), "There are no f-strings. Use \"…%s…\" % x or \"…{}…\".format(x)."},
	{regexp.MustCompile(`^\s*(class|with|async|global|nonlocal|del|assert)\b|\b(await|yield)\b`), "This part of Python does not exist here. Use functions, lists and dicts; a function can change a list or dict from outside, but not assign to a variable from outside. d.pop(key) removes an entry."},
	{regexp.MustCompile(`\*\*\s*[\w(]`), "There is no operator **. Use math.pow(x, y)."},
	{regexp.MustCompile(`\bis\b`), "There is no operator is. Use == None."},
	{regexp.MustCompile(`^\s*return\b`), "The value of the last line is the result of a program; return is for functions."},
	{regexp.MustCompile(`\bisinstance\b`), "Use type(x) == \"list\"."},
	{regexp.MustCompile(`[<>=]=?[^<>=]+[<>=]`), "Comparisons cannot be chained. Use a < b and b < c."},
}

func (m *machine) line(n int32) string {
	i := int32(1)
	for l := range strings.Lines(m.source) {
		if i == n {
			return cut(strings.TrimSpace(l), 200)
		}
		i++
	}
	return ""
}

// trace says where the program was when it failed.
func (m *machine) trace(err error) string {
	e, ok := errors.AsType[*starlark.EvalError](err)
	if !ok {
		return ""
	}
	var frames []starlark.CallFrame // the innermost one first
	for i := range e.CallStack {
		if f := e.CallStack.At(i); f.Pos.Filename() == fileName {
			frames = append(frames, f)
		}
	}
	var b strings.Builder
	for i, f := range frames {
		if i == 5 {
			fmt.Fprintf(&b, "… and %d more\n", len(frames)-i)
			break
		}
		where, in := "Line", ""
		if i > 0 {
			where = "called from line"
		}
		if f.Name != "<toplevel>" {
			in = " in " + cut(f.Name, 100)
		}
		fmt.Fprintf(&b, "%s %d%s: %s\n", where, f.Pos.Line, in, m.line(f.Pos.Line))
	}
	return b.String()
}
