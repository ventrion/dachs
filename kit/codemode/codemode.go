// Package codemode lets a model write programs that call the tools of its agent.
//
//	a, err := agent.New[string](model,
//		agent.Tools(findOrders, refund),
//		codemode.Tools(codemode.Config{}),
//	)
//
// Instead of the tools the model sees a single one, run_code, with their
// signatures in its description. What would take a request for every call takes
// one program, and only what that prints and returns gets into the conversation:
//
//	orders = find_orders(customer="C-7", status="late")
//	details = parallel(lambda o: track(id=o["id"]), orders)
//	[d["id"] for d in details if d["days"] > 10]
//
// The calls are made with [agent.Run.Call]. So the hooks of the agent see them,
// limits count them, and tools that need a person's approval ask for it: the run
// pauses with the calls the program is waiting for, not with the program. After
// the decision the program is run again from the start, whereby calls that were
// made already are not repeated but return what they returned before. The same
// happens in a durable workflow that was interrupted.
//
// # The language
//
// Programs are written in Starlark, a small dialect of Python, by way of
// go.starlark.net. It has functions, loops, comprehensions, strings, lists,
// dicts and sets, but no classes, exceptions, imports or f-strings, which the
// model is told. In addition there are parallel, attempt, sum, round, help, and
// the modules json and math.
//
// A program can do nothing but calculate and call the tools it is given. It has
// no access to files, the network, the environment, the time or random numbers,
// other than through tools. What it calculates is limited by [Config.Steps],
// which also bounds its memory. That does not depend on the speed of the
// machine, so that a program ends the same way each time it is run. Time limits
// are those of the tools: an [agent.ToolTimeout] holds for each call of a
// program, and [agent.Timeout] for all.
//
// # More
//
// With a [Library] the model can save programs as tools for later runs.
// [Orchestrate] is for programs that give tasks to other agents.
package codemode

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"errors"
	"maps"
	"slices"
	"strings"
	"sync"

	"go.starlark.net/starlark"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Config configures [Tools].
type Config struct {
	// Tools are the names of the tools that programs can call. The model does
	// not see them otherwise. By default these are all but those of the kind
	// tool.Thinks, with which the model plans or asks questions.
	Tools []string
	// Select chooses the tools in place of Tools.
	Select func(t tool.Tool) bool
	// Describe is how many bytes the descriptions of functions may take in the
	// prompt. The default is 20,000. Programs find the others, and those that
	// are marked with tool.Deferred, with the function help.
	Describe int
	// Calls is how many calls a program may make. The default is 100.
	Calls int
	// Parallel is how many of them are made at the same time. The default is 8.
	Parallel int
	// Steps limits the work of a program, not counting that of the tools it
	// calls. A step stands for a simple operation, or for 64 bytes of data. The
	// default is 3 million, which takes at most a second or two and some 300
	// megabytes of memory. Programs of an agent run one after the other.
	Steps int
	// Output is how many bytes of output the model reads. The default is 30,000.
	Output int
	// Keep lets a program use the variables of the programs before it, up to this
	// many bytes of JSON. They are stored with the result in the conversation, so
	// they are still there after a pause. Functions are not kept, and sets and
	// tuples become lists. Zero means that every program starts anew.
	Keep int
	// Library lets the model save programs as tools.
	Library *Library
}

const (
	codeTool = "run_code"

	defaultSteps    = 3_000_000
	defaultCalls    = 100
	defaultParallel = 8
	defaultOutput   = 30_000

	programMeta  = "codemode.program"   // of tools that run programs: the names of the tools reserved for them
	functionMeta = "codemode.function"  // the program tool that a tool is hidden behind
	varsMeta     = "codemode.variables" // of results

	codeRetries = 4 // programs are more often wrong than other arguments
)

// Tools hides tools of the agent behind a tool with which the model runs
// programs that call them. Add it after options that change tools.
func Tools(c Config) agent.Option {
	return func(s *agent.Setup) error {
		if c.Select != nil && len(c.Tools) > 0 {
			return errors.New("codemode: use either Tools or Select")
		}
		if c.Describe < 0 || c.Calls < 0 || c.Parallel < 0 || c.Steps < 0 || c.Output < 0 || c.Keep < 0 {
			return errors.New("codemode: limits cannot be negative")
		}
		k := &coder{
			name: codeTool, intro: codeIntro + "\n\n" + language, room: cmp.Or(c.Describe, 20_000), keep: c.Keep,
			takes: func(t tool.Tool) bool {
				switch {
				case c.Select != nil:
					return c.Select(t)
				case len(c.Tools) > 0:
					return slices.Contains(c.Tools, t.Name)
				}
				return t.Kind != tool.Thinks
			},
			runner: runner{
				budget: budget{steps: cmp.Or(c.Steps, defaultSteps), calls: cmp.Or(c.Calls, defaultCalls), output: cmp.Or(c.Output, defaultOutput)},
				gate:   gate{free: cmp.Or(c.Parallel, defaultParallel)},
			},
		}
		if c.Library != nil {
			if err := c.Library.open(s.Context(), k, s.Run() != nil); err != nil {
				return err
			}
		}
		return k.install(s)
	}
}

// coder lets the model of one run write programs.
type coder struct {
	runner
	name   string // of the tool
	intro  string
	room   int
	keep   int
	takes  func(t tool.Tool) bool
	claims []string // tools that programs of others cannot call
	saved  *shelf   // nil without a library

	mu   sync.Mutex
	vars map[string]jsontext.Value // since the start of the run
}

type codeArgs struct {
	Code string `json:"code" description:"The program"`
}

func (k *coder) install(s *agent.Setup) error {
	// Programs run one after the other, since each can use a lot of memory, and
	// may need what the one before has left.
	set := programTool(tool.New(k.name, k.intro, k.runCode, tool.Meta(programMeta, k.claims), tool.Exclusive()))
	if k.saved != nil {
		set = tool.Join(set, k.saved.tool())
	}
	s.Last(func(s *agent.Setup) error {
		s.Surround(agent.Hooks{Args: passConsent})
		return s.Apply(agent.Use(agent.Hooks{Tools: k.arrange}))
	})
	return s.Apply(agent.Tools(set))
}

// programTool completes a tool that runs programs. The calls of a program are
// steps of a workflow, but the program itself is not: it can pause, and has to
// be run again to know its variables. Its kind is harmless because its calls
// pass all checks themselves. It has no time limit, because one that depends on
// how fast others are would let a repeated workflow take another way.
func programTool(t tool.Tool) tool.Set {
	return durable.Volatile(t.With(tool.OfKind(tool.Thinks), tool.Retries(codeRetries), tool.Timeout(-1)))
}

// arrange is a Tools hook that hides the tools programs can call.
func (k *coder) arrange(ctx context.Context, tools []tool.Tool) ([]tool.Tool, error) {
	tools = slices.Clone(tools)
	if k.saved != nil {
		var err error
		if tools, err = k.saved.offer(ctx, tools); err != nil {
			return nil, err
		}
	}
	at := slices.IndexFunc(tools, func(t tool.Tool) bool { return t.Name == k.name && !t.Hidden })
	if at < 0 {
		return tools, nil // somebody does not want programs to be run
	}
	claimed := map[string]bool{saveTool: true}
	for _, t := range tools {
		if claims, ok := t.Meta[programMeta].([]string); ok {
			claimed[t.Name] = true
			for _, name := range claims {
				claimed[name] = t.Name != k.name
			}
		}
	}
	exclusive := false
	for i := range tools {
		t := &tools[i]
		if t.Hidden || claimed[t.Name] || t.Meta[savedMeta] != true && !k.takes(*t) {
			continue
		}
		t.Hidden = true
		t.Meta = maps.Clone(t.Meta)
		if t.Meta == nil {
			t.Meta = map[string]any{}
		}
		t.Meta[functionMeta] = k.name
		exclusive = exclusive || t.Exclusive
	}
	for i := range tools {
		if tools[i].Meta[savedMeta] == true {
			tools[i].Exclusive = exclusive // it may call any of the others
		}
	}
	functions := k.functions(tools)
	if len(functions) == 0 {
		return slices.Delete(tools, at, at+1), nil
	}
	text := []string{k.intro}
	if k.keep > 0 {
		text = append(text, keeping)
	}
	tools[at].Description = strings.Join(append(text, describe(functions, k.room)), "\n\n")
	return tools, nil
}

// functions returns the functions for programs among the tools of a step.
func (k *coder) functions(tools []tool.Tool) []function {
	var mine []tool.Tool
	for _, t := range tools {
		if t.Meta[functionMeta] == k.name && !slices.ContainsFunc(mine, func(o tool.Tool) bool { return o.Name == t.Name }) {
			mine = append(mine, t)
		}
	}
	return functionsOf(mine)
}

func (k *coder) runCode(ctx context.Context, in codeArgs) (any, error) {
	run := agent.RunFrom(ctx)
	functions := k.functions(run.Tools())
	x, err := k.execute(ctx, in.Code, functions, k.variables(run))
	if err != nil {
		return nil, err
	}
	res, err := x.result()
	if err != nil {
		return nil, err
	}
	if k.keep > 0 {
		vars, note := k.collect(x)
		k.mu.Lock()
		k.vars = vars
		k.mu.Unlock()
		res.Meta = map[string]any{varsMeta: vars}
		res.Value = res.Value.(string) + note
	}
	return res, nil
}

// variables returns what earlier programs have left.
func (k *coder) variables(run *agent.Run) map[string]jsontext.Value {
	if k.keep == 0 {
		return nil
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.vars != nil {
		return k.vars
	}
	for _, m := range slices.Backward(run.Messages()) {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range slices.Backward(r.Parts) {
			if res, ok := p.(*llm.ToolResultPart); ok && res.Tool == k.name && res.Meta[varsMeta] != nil {
				var vars map[string]jsontext.Value
				if jsonx.Convert(res.Meta[varsMeta], &vars) == nil {
					return vars
				}
			}
		}
	}
	return nil
}

// collect returns the variables of a program that are kept, and what to say
// about the others.
func (k *coder) collect(x *execution) (vars map[string]jsontext.Value, note string) {
	vars = map[string]jsontext.Value{}
	left := k.keep
	var lost []string
	for _, name := range slices.Sorted(maps.Keys(x.machine.globals)) {
		if reserved[name] || strings.HasPrefix(name, "_") || strings.HasPrefix(name, "$") || slices.ContainsFunc(x.functions, func(f function) bool { return f.name == name }) {
			continue
		}
		v := x.machine.globals[name]
		if _, ok := v.(starlark.Callable); ok {
			continue
		}
		if deep(left, v) > left {
			lost = append(lost, name)
			continue
		}
		b, err := encode(nil, v, 0)
		if err != nil || len(b) > left {
			lost = append(lost, name)
			continue
		}
		left -= len(b)
		vars[name] = b
	}
	if len(lost) > 0 {
		note = "\n[The next program will not have these variables, which are too large or cannot be expressed as JSON: " + cut(strings.Join(lost, ", "), 500) + "]"
	}
	return vars, note
}

const codeIntro = `Runs a program that calls functions. Use it to make many calls at once, to loop over results, and to filter and combine them: you see only what the program prints and the value of its last line.`

const language = `The language is Starlark, which looks like Python:
- The value of the last line is the result, as in a notebook. Return only what you need.
- Functions take keyword arguments and return decoded data: dicts (d["key"], d.get("key")), lists, strings, numbers.
- parallel(f, items) calls f(item) for all items at the same time and returns the list of the results. parallel([lambda: a(x=1), lambda: b()]) calls different functions. Use it whenever calls do not depend on each other.
- A call that fails ends the program. value, error = attempt(f, arg=1) goes on instead; error is None or a text.
- There are for, while, def, lambda, comprehensions, sorted(items, key=f, reverse=True), sum, min, max, round, zip, enumerate, json.loads, json.dumps and math.
- There are no imports, f-strings, classes, try, with or **. Write "%s: %d" % (name, n) or "{}: {}".format(name, n).
- Programs have no access to files, the network or the time, except through functions.`

const keeping = "Variables of earlier programs can be used again, but not their functions. A program that fails leaves them as they were."
