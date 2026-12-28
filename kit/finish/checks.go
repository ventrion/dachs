package finish

import (
	"cmp"
	"context"
	"path"
	"regexp"
	"slices"
	"strings"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Checks configures [WhenChecked].
type Checks struct {
	// Commands match the commands that check the work, such as tests. They are
	// compared with single commands, from their start, without variables that
	// are set in front of them. By default those of common tools count.
	Commands []*regexp.Regexp
	// Edits match commands that change files. They are compared in the same way.
	Edits []*regexp.Regexp
	// Exempt are patterns for the names of files that need no check, as in
	// [path.Match]. The default is documentation: *.md, *.mdx, *.rst, *.txt.
	Exempt []string
	// Attempts is how often the agent is sent back. The default is 2.
	Attempts int
	// Prompt replaces what it is told then.
	Prompt string
}

// Unchecked says that an agent has finished although its last changes were not
// checked successfully.
type Unchecked struct {
	Attempts int
	// Failed are the checks that have failed.
	Failed []string
}

// EventKind implements [agent.Event].
func (*Unchecked) EventKind() string { return "unchecked" }

// WhenChecked sends an agent that writes code back to work if it wants to
// finish without having checked its last change, or although a check fails.
//
// It goes by what tools have done, not by what the model says. Changes are
// calls of tools of the kind [tool.Edits], and commands known to change files.
// Checks are commands, run by tools of the kind [tool.Executes], whose exit code
// is zero. They have to be started after the last change, whatever it was, and
// must be run such that their exit code can be trusted: not in a pipe, for
// example.
//
// If the model has nothing to say but words when it is sent back, or has used
// its attempts, the run ends and there is an event [*Unchecked].
func WhenChecked(c Checks) agent.Option {
	if c.Commands == nil {
		c.Commands = []*regexp.Regexp{commonChecks}
	}
	if c.Edits == nil {
		c.Edits = []*regexp.Regexp{commonEdits}
	}
	if c.Exempt == nil {
		c.Exempt = []string{"*.md", "*.mdx", "*.rst", "*.txt"}
	}
	c.Attempts = cmp.Or(c.Attempts, 2)
	c.Prompt = cmp.Or(c.Prompt, "You have changed files, but no check has succeeded since the last change. Run the tests, the compiler or the linter that cover it now, as a command of their own, and fix what they find. If there is no way to check the change, explain why.")
	return func(s *agent.Setup) error {
		w := &work{config: &c, results: map[string]bool{}}
		return s.Apply(agent.Use(agent.Hooks{Tool: w.tool, Output: w.output}))
	}
}

// work is what a run has done.
type work struct {
	config *Checks

	mu       sync.Mutex
	looked   bool // whether the messages from before a pause were looked at
	edits    int  // counts the start and the end of changes
	open     bool // whether there are changes that need a check
	results  map[string]bool
	attempts int
	calls    int // number of tool calls
	sentAt   int // calls when the agent was sent back the last time
}

type effect int

const (
	nothing effect = iota
	edit
	check
)

func (w *work) tool(ctx context.Context, call *agent.ToolCall, next agent.ToolFunc) (any, error) {
	what, command := w.config.classify(call.Tool, call.Args)
	w.mu.Lock()
	w.calls++
	started := w.edits
	if what == edit {
		w.edits++
	}
	w.mu.Unlock()

	v, err := next(ctx, call)

	w.mu.Lock()
	defer w.mu.Unlock()
	switch what {
	case edit:
		// Even if a command fails, it may have changed something.
		if err == nil || command != "" {
			w.edits++
			w.open = true
			clear(w.results)
		}
	case check:
		delete(w.results, command)
		if passed, ended := succeeded(v, err); ended && started == w.edits {
			w.results[command] = passed
		}
	}
	return v, err
}

// succeeded reports how a command went, and whether that is known.
func succeeded(v any, err error) (passed, ended bool) {
	if err != nil {
		return false, true
	}
	res, _, err := tool.Render(v)
	code, ok := res.Meta["exit_code"]
	if err != nil || !ok {
		return false, false
	}
	var n int
	if jsonx.Convert(code, &n) != nil {
		return false, false
	}
	return n == 0 && !res.Failed, true
}

func (w *work) output(ctx context.Context, o *agent.OutputCall, next agent.OutputFunc) (any, error) {
	v, err := next(ctx, o)
	if err != nil {
		return v, err
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.lookBack(agent.RunFrom(ctx))
	var failed []string
	for command, passed := range w.results {
		if !passed {
			failed = append(failed, command)
		}
	}
	if !w.open || len(w.results) > 0 && len(failed) == 0 {
		return v, nil
	}
	onlyWords := w.attempts > 0 && w.calls == w.sentAt
	if w.attempts >= w.config.Attempts || onlyWords || wrappedUp(ctx) {
		slices.Sort(failed)
		agent.RunFrom(ctx).Emit(&Unchecked{Attempts: w.attempts, Failed: failed})
		w.open = false // once is enough
		return v, nil
	}
	w.attempts++
	w.sentAt = w.calls
	return nil, agent.KeepGoing(w.config.Prompt)
}

// lookBack finds the changes that were made before the run was paused.
func (w *work) lookBack(run *agent.Run) {
	if w.looked || len(w.results) > 0 {
		return
	}
	w.looked = true
	tools := map[string]tool.Tool{}
	for _, t := range run.Tools() {
		tools[t.Name] = t
	}
	done := map[string]bool{}
	for _, m := range slices.Backward(run.Messages()) {
		switch m := m.(type) {
		case *llm.Request:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.UserPart:
					return // what was done before is not part of this task
				case *llm.ToolResultPart:
					done[p.CallID] = p.Outcome == llm.Succeeded
				}
			}
		case *llm.Response:
			if m.RunID == run.ID() {
				clear(done)
				continue
			}
			for _, c := range m.ToolCalls() {
				if what, _ := w.config.classify(tools[c.Tool], []byte(c.Args)); what == edit && done[c.CallID] {
					w.open = true
				}
			}
			clear(done)
		}
	}
}

// classify says what a call does, and with which command.
func (c *Checks) classify(t tool.Tool, args []byte) (effect, string) {
	var in struct {
		Command string `json:"command"`
		Path    string `json:"path"`
	}
	switch t.Kind {
	case tool.Edits:
		_ = jsonx.Unmarshal(args, &in) // a tool may use other names
		if in.Path != "" && slices.ContainsFunc(c.Exempt, func(pattern string) bool {
			ok, _ := path.Match(pattern, path.Base(strings.ReplaceAll(in.Path, `\`, "/")))
			return ok
		}) {
			return nothing, ""
		}
		return edit, ""
	case tool.Executes:
		_ = jsonx.Unmarshal(args, &in)
		return c.command(in.Command), in.Command
	}
	return nothing, ""
}

func (c *Checks) command(line string) effect {
	steps := parse(line)
	matches := func(list []*regexp.Regexp, s step) bool {
		return slices.ContainsFunc(list, func(r *regexp.Regexp) bool {
			at := r.FindStringIndex(s.text)
			return at != nil && at[0] == 0
		})
	}
	for _, s := range steps {
		if s.writes || matches(c.Edits, s) && !onlyLooks.MatchString(s.text) {
			return edit
		}
	}
	// The exit code of the line is that of the last statement. In a && b && c it
	// is only zero if all of them have succeeded.
	for _, s := range slices.Backward(steps) {
		if s.hidden {
			break
		}
		if matches(c.Commands, s) && !asksForHelp.MatchString(s.text) {
			return check
		}
		if !s.afterAnd {
			break
		}
	}
	return nothing
}

// step is a single command of a line.
type step struct {
	text     string // without variables in front of it
	afterAnd bool   // it runs only if the step before has succeeded
	hidden   bool   // its exit code is not that of the line
	writes   bool   // its output goes to a file
}

var variables = regexp.MustCompile(`^(?:\w+=(?:"[^"]*"|'[^']*'|[^\s"']*)\s+)+`)

// parse splits a line of shell into its commands. It knows enough to tell
// operators from text in quotes, and takes everything else as it is.
func parse(line string) (steps []step) {
	var b strings.Builder
	current, quote := step{}, rune(0)
	end := func(hidden bool) {
		current.text = variables.ReplaceAllString(strings.TrimSpace(b.String()), "")
		current.hidden = hidden
		if current.text != "" {
			steps = append(steps, current)
		}
		current = step{}
		b.Reset()
	}
	rs := []rune(line)
	at := func(i int) rune {
		if i < 0 || i >= len(rs) {
			return 0
		}
		return rs[i]
	}
	for i := 0; i < len(rs); i++ {
		r := rs[i]
		switch {
		case quote != 0:
			if r == '\\' && quote == '"' {
				b.WriteRune(r)
				i++
				r = at(i)
			} else if r == quote {
				quote = 0
			}
		case r == '\'' || r == '"':
			quote = r
		case r == '\\':
			i++
			if r = at(i); r == '\n' {
				r = ' '
			}
		case r == '&' && at(i+1) == '&':
			end(false)
			current.afterAnd = true
			i++
			continue
		case r == '&' && (at(i-1) == '>' || at(i+1) == '>'): // a redirection such as 2>&1
		case r == '|' || r == '&':
			// a | b, a || b and a & b hide how a went. In the second case b may
			// not run at all.
			end(true)
			if r == '|' && (at(i+1) == '|' || at(i+1) == '&') {
				i++
			}
			current.hidden = r == '|'
			continue
		case r == ';' || r == '\n':
			end(current.hidden)
			continue
		case r == '>':
			target := strings.TrimLeft(string(rs[i+1:]), "> ")
			if !strings.HasPrefix(target, "&") && !strings.HasPrefix(target, "/dev/null") && at(i-1) != '-' && at(i-1) != '=' {
				current.writes = true
			}
		}
		b.WriteRune(r)
	}
	end(current.hidden)
	return steps
}

// runner is what can stand in front of the name of a program.
const runner = `(?:(?:(?:uv|poetry|pdm|hatch|pipenv|rye)\s+run\s+(?:-\S+\s+)*|(?:npx|bunx|pnpm\s+(?:exec|dlx)|yarn\s+(?:exec|dlx)|bundle\s+exec|python3?\s+-m|mise\s+(?:x|exec)\s+--|time|env)\s+))*(?:[\w./~-]*/)?`

var commonChecks = regexp.MustCompile(`^` + runner + `(?:` + strings.Join([]string{
	`go\s+(?:test|vet|build)`, `golangci-lint`, `staticcheck`, `gotestsum`,
	`pytest`, `tox`, `nox`, `unittest`, `mypy`, `pyright`, `basedpyright`, `ty\s+check`, `ruff\s+(?:check|format)`, `flake8`, `pylint`, `black`,
	`(?:npm|pnpm|yarn|bun|deno)(?:\s+-\S+)*\s+(?:run\s+)?(?:test|lint|build|check|typecheck|type-check|ci)(?:[:\w-]*)`, `node\s+--test`,
	`jest`, `vitest`, `mocha`, `playwright\s+test`, `tsc`, `eslint`, `prettier\s+(?:--check|-c)`, `biome\s+(?:check|lint|ci)`,
	`cargo\s+(?:\+\S+\s+)?(?:test|check|build|clippy|nextest|fmt)`,
	`(?:make|just|task|mage|rake)(?:\s+-\S+)*\s+(?:test|check|lint|build|ci|verify|all)[\w:-]*`,
	`mvnw?(?:\s+-\S+)*\s+(?:clean\s+)?(?:test|verify|package|compile|install)`, `gradlew?(?:\s+-\S+)*\s+(?:clean\s+)?\S*(?:test|check|build)`,
	`dotnet\s+(?:test|build)`, `mix\s+(?:test|compile|credo)`, `rspec`, `rubocop`, `phpunit`, `phpstan`, `swift\s+(?:test|build)`, `xcodebuild`,
	`zig\s+(?:build|test)`, `ctest`, `cmake\s+--build`, `ninja`, `bazel\s+(?:test|build)`, `shellcheck`, `terraform\s+validate`, `helm\s+lint`,
}, `|`) + `)(?:\s|$)`)

var commonEdits = regexp.MustCompile(`^(?:sudo\s+)?` + runner + `(?:` + strings.Join([]string{
	`sed\s+(?:\S+\s+)*?-\w*i`, `perl\s+(?:\S+\s+)*?-\w*i`, `(?:mv|rm|cp|ln|touch|truncate|patch|tee|dd|install|rsync|unzip|tar)`,
	`git\s+(?:checkout|switch|restore|reset|apply|am|stash|revert|merge|rebase|cherry-pick|pull|clean|rm|mv)`,
	`(?:gofmt|goimports|gofumpt)\s+(?:\S+\s+)*?-w`, `go\s+(?:fmt|generate|get|fix|mod|work)`, `golangci-lint\s+(?:fmt|run\s.*--fix)`,
	`ruff\s+format`, `ruff\s+check\s.*--fix`, `black`, `isort`, `autopep8`,
	`(?:prettier|eslint|biome|stylelint)\s.*(?:--write|--fix|-w)`, `(?:npm|pnpm|yarn|bun)\s+(?:install|add|remove|update|upgrade|i)`, `(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:format|fmt|fix|generate|codegen)[\w:-]*`,
	`cargo\s+(?:fmt|fix|add|remove|update)`, `cargo\s+clippy\s.*--fix`,
	`(?:ba|z|da|fi)?sh\s+-\w*c`, `python3?\s+(?:-c|-|\S+\.py)`, `node\s+(?:-e|--eval)`, `(?:make|just|task)\s+(?:fmt|format|fix|generate|gen)[\w:-]*`,
}, `|`) + `)(?:\s|$)`)

var (
	onlyLooks   = regexp.MustCompile(`\s(?:--check|--diff|--dry-run|--list|--stat|-d)(?:\s|=|$)`)
	asksForHelp = regexp.MustCompile(`\s(?:--version|--help|-h|-V|-VV)(?:\s|$)`)
)
