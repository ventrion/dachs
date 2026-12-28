package permit_test

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/kit/permit"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

type (
	shellArgs struct {
		Command     string            `json:"command"`
		Description string            `json:"description,omitzero"`
		Env         map[string]string `json:"env,omitempty"`
		Dir         string            `json:"dir,omitzero"`
	}
	writeArgs struct {
		Path    string `json:"path"`
		To      string `json:"to,omitzero"`
		Content string `json:"content,omitzero"`
	}
	deployArgs struct {
		Env   string `json:"env"`
		Count int    `json:"count,omitzero"`
	}
)

// tools returns one tool of each sort, which write down that they were called.
func tools(ran *[]string) agent.Option {
	note := func(name string) (string, error) { *ran = append(*ran, name); return "ok", nil }
	return agent.Tools(
		tool.New("shell", "", func(_ context.Context, in shellArgs) (string, error) { return note(in.Command) }, tool.OfKind(tool.Executes), tool.Exclusive()),
		tool.New("write", "", func(_ context.Context, in writeArgs) (string, error) { return note("write " + in.Path) }, tool.OfKind(tool.Edits), tool.Exclusive()),
		tool.New("read", "", func(_ context.Context, in writeArgs) (string, error) { return note("read " + in.Path) }, tool.OfKind(tool.Reads), tool.Exclusive()),
		tool.New("deploy", "", func(_ context.Context, in deployArgs) (string, error) { return note("deploy " + in.Env) }, tool.Exclusive()),
		tool.New("pay", "", func(_ context.Context, in deployArgs) (string, error) { return note("pay " + in.Env) }, tool.NeedsApproval(), tool.Exclusive()),
	)
}

func shell(command string) agenttest.Step {
	return agenttest.Call("shell", string(jsonx.MustMarshal(shellArgs{Command: command})))
}

// decide returns what happens to a call: allow, ask or deny.
func decide(t *testing.T, c permit.Config, call agenttest.Step) permit.Action {
	t.Helper()
	var ran []string
	var event *permit.Decided
	m := agenttest.Script(call, agenttest.Text("done"))
	m.Chunk = 100_000 // or else long commands take their time
	a, err := agent.New[string](m, tools(&ran), permit.Calls(c), agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if ev, ok := ev.(*permit.Decided); ok {
			event = ev
		}
	}))
	if err != nil {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), "Go.")
	got := permit.Deny
	if _, ok := errors.AsType[*agent.Paused](err); ok {
		got = permit.Ask
	} else if err != nil {
		t.Fatal(err)
	} else if len(ran) > 0 {
		got = permit.Allow
	} else if text := result(r.Conversation.Messages); !strings.Contains(text, "not permitted") {
		t.Errorf("the model was told %q", text)
	}
	if event != nil && event.Action != got {
		t.Errorf("the event says %q instead of %q", event.Action, got)
	}
	return got
}

// result returns the text of the last tool result.
func result(h llm.History) string {
	text := ""
	for _, m := range h {
		if m, ok := m.(*llm.Request); ok {
			for _, p := range m.Parts {
				if p, ok := p.(*llm.ToolResultPart); ok {
					text = p.Text
				}
			}
		}
	}
	return text
}

func TestModes(t *testing.T) {
	calls := map[string]agenttest.Step{
		"read":   agenttest.Call("read", `{"path":"a"}`),
		"write":  agenttest.Call("write", `{"path":"a"}`),
		"shell":  shell("ls"),
		"deploy": agenttest.Call("deploy", `{"env":"x"}`),
	}
	for mode, want := range map[permit.Mode]map[string]permit.Action{
		"":                {"read": "allow", "write": "ask", "shell": "ask", "deploy": "ask"},
		permit.Careful:    {"read": "allow", "write": "ask", "shell": "ask", "deploy": "ask"},
		permit.Edits:      {"read": "allow", "write": "allow", "shell": "ask", "deploy": "ask"},
		permit.Free:       {"read": "allow", "write": "allow", "shell": "allow", "deploy": "allow"},
		permit.ReadOnly:   {"read": "allow", "write": "deny", "shell": "deny", "deploy": "deny"},
		permit.Unattended: {"read": "allow", "write": "deny", "shell": "deny", "deploy": "deny"},
	} {
		for name, want := range want {
			if got := decide(t, permit.Config{Mode: mode}, calls[name]); got != want {
				t.Errorf("%s in mode %q: %s instead of %s", name, mode, got, want)
			}
		}
	}
	// Rules allow what the mode would ask about, but nothing in the mode ReadOnly.
	rules := []permit.Rule{{Action: permit.Allow, Tools: []string{"dep*"}}}
	for mode, want := range map[permit.Mode]permit.Action{permit.Careful: "allow", permit.Unattended: "allow", permit.ReadOnly: "deny"} {
		if got := decide(t, permit.Config{ModeOf: func(context.Context) permit.Mode { return mode }, Mode: permit.Free, Rules: rules}, calls["deploy"]); got != want {
			t.Errorf("a rule in mode %s: %s", mode, got)
		}
	}
}

func TestStrictestRuleWins(t *testing.T) {
	allow := permit.Rule{Action: permit.Allow, Tools: []string{"*"}}
	ask := permit.Rule{Action: permit.Ask, Args: map[string]string{"env": "PROD*"}}
	deny := permit.Rule{Action: permit.Deny, Kinds: []tool.Kind{tool.Edits}}
	for _, c := range []struct {
		rules []permit.Rule
		call  agenttest.Step
		want  permit.Action
	}{
		{[]permit.Rule{allow, ask, deny}, agenttest.Call("deploy", `{"env":"prod-eu"}`), "ask"},
		{[]permit.Rule{deny, ask, allow}, agenttest.Call("deploy", `{"env":"prod-eu"}`), "ask"},
		{[]permit.Rule{allow, ask, deny}, agenttest.Call("deploy", `{"env":"test"}`), "allow"},
		{[]permit.Rule{allow, ask, deny}, agenttest.Call("write", `{"path":"x"}`), "deny"},
		{[]permit.Rule{{Action: permit.Ask, Tools: []string{"deploy"}, Args: map[string]string{"environment": "prod"}}, allow}, agenttest.Call("deploy", `{"env":"prod"}`), "ask"}, // a wrong name
		{[]permit.Rule{{Action: permit.Allow, Args: map[string]string{"env": "test"}}}, agenttest.Call("deploy", `{"env":"TEST"}`), "ask"},
		{[]permit.Rule{{Action: permit.Allow, Exact: jsontext.Value(`{"count":1, "env":"a"}`)}}, agenttest.Call("deploy", `{"env":"a","count":1}`), "allow"},
		{[]permit.Rule{{Action: permit.Allow, Exact: jsontext.Value(`{"count":1, "env":"a"}`)}}, agenttest.Call("deploy", `{"env":"a","count":2}`), "ask"},
		{[]permit.Rule{{Action: permit.Deny, Exact: jsontext.Value(`{"count":1, "env":"a"}`)}, allow}, agenttest.Call("deploy", `{"env":"a","count":1}`), "deny"},
		{[]permit.Rule{{Action: permit.Deny, Exact: jsontext.Value(`{"count":9007199254740993, "env":"a"}`)}, allow}, agenttest.Call("deploy", `{"env":"a","count":9007199254740992}`), "allow"},
	} {
		if got := decide(t, permit.Config{Rules: c.rules}, c.call); got != c.want {
			t.Errorf("%+v: %s", c, got)
		}
	}
}

func TestAllowedCommands(t *testing.T) {
	rules := []permit.Rule{
		{Action: permit.Allow, Commands: []string{"git status *", "ls *", "go test ./...", "npm run test:*", `grep "a b" *`}},
		{Action: permit.Allow, Commands: []string{"cat docs/*", "git * version", "echo *"}, Reason: "harmless"},
	}
	for command, want := range map[string]bool{
		"git status":                         true,
		"git status --short -b":              true,
		"  git\tstatus\n":                    true,
		"git status; ls -l && ls || ls | ls": true,
		"git status\nls":                     true,
		"git status &":                       true,
		"git status 2>&1 >/dev/null":         true,
		"git status &>/dev/null":             true,
		"git status 2>/dev/null | ls":        true,
		"go test ./...":                      true,
		"npm run test:unit":                  true,
		"grep 'a b' x":                       true,
		`grep "a b" 'x|y;z'`:                 true,
		"cat docs/a.md":                      true,
		"cat 'docs/a.md'":                    true,
		"git lfs version":                    true,
		"echo 'it costs $5'":                 true,
		`echo "done!"`:                       true,
		"ls *.go":                            true,

		"git statusx":                       false,
		"git push":                          false,
		"/tmp/git status":                   false,
		"git status; rm -rf x":              false,
		"git status && rm x":                false,
		"git status || rm x":                false,
		"git status | sh":                   false,
		"git status & rm x":                 false,
		"git status\nrm x":                  false,
		"git status\r\nrm x":                false,
		"git status $(rm x)":                false,
		"git status `rm x`":                 false,
		`git status "$(rm x)"`:              false,
		`git status "` + "`rm x`" + `"`:     false,
		"git status $HOME":                  false,
		"git status <(rm x)":                false,
		"git status > ~/.bashrc":            false,
		"git status >>x":                    false,
		"git status >|x":                    false,
		"git status &>x":                    false,
		"git status >&x":                    false,
		"git status < x":                    false,
		"git status <<X\nX\nrm x":           false,
		"git status <<<x":                   false,
		"git status >":                      false,
		"git status 'x":                     false,
		`git status "x`:                     false,
		`git status \; rm`:                  false,
		"(git status)":                      false,
		"{ git status; }":                   false,
		"git status {a,b}":                  false,
		"git status # x":                    false,
		"X=1 git status":                    false,
		"! git status":                      false,
		"git status; X=1":                   false,
		"if git status; then ls; fi":        false,
		"go test ./x":                       false,
		"go test ./... -exec rm":            false,
		"npm run test:a/../b":               false,
		"cat docs/../secret":                false,
		"cat docs/..":                       false,
		"cat docs/a/b":                      false,
		"cat docs/[ab]":                     false,
		"cat docs/*":                        false,
		"cat docs/a /etc/passwd":            false,
		"git -calias.version=!rm version":   false,
		"git --exec-path=x version":         false,
		"echo a\x00b":                       false,
		"":                                  false,
		"# nothing":                         false,
		"ls " + strings.Repeat("x", 70_000): false,
	} {
		got := decide(t, permit.Config{Rules: rules}, shell(command)) == permit.Allow
		if got != want {
			t.Errorf("%.80q: allowed is %v", command, got)
		}
	}
	// What is given besides the command can change what it does.
	for args, want := range map[string]permit.Action{
		`{"command":"ls","description":"List."}`:    "allow",
		`{"command":"ls","env":{}}`:                 "allow",
		`{"command":"ls","env":{"LD_PRELOAD":"x"}}`: "ask",
		`{"command":"ls","dir":"docs"}`:             "allow",
		`{"command":"rm","command":"ls"}`:           "ask",
	} {
		if got := decide(t, permit.Config{Rules: rules}, agenttest.Call("shell", args)); got != want {
			t.Errorf("%s: %s", args, got)
		}
	}
	any := []permit.Rule{{Action: permit.Allow, Commands: []string{"*"}}}
	for command, want := range map[string]permit.Action{"rm -rf x; ls": "allow", "rm $X": "ask"} {
		if got := decide(t, permit.Config{Rules: any}, shell(command)); got != want {
			t.Errorf("%s: %s", command, got)
		}
	}
	// A path does not allow a command, and neither does the argument of another tool.
	docs := []permit.Rule{{Action: permit.Allow, Paths: []string{"docs/**"}}}
	if got := decide(t, permit.Config{Rules: docs}, agenttest.Call("shell", `{"command":"rm -rf /","dir":"docs/x"}`)); got != "ask" {
		t.Error(got)
	}
}

func TestStoppedCommands(t *testing.T) {
	rules := []permit.Rule{{Action: permit.Deny, Commands: []string{"rm -rf", "git push --force", "curl", "git commit --no-verify", "npm * publish"}, Reason: "No."}}
	for command, want := range map[string]permit.Action{
		"rm -rf x":                     "deny",
		"rm -fr x":                     "deny",
		"rm -r -f x":                   "deny",
		"rm -Rfv x":                    "deny",
		"alias r=rm\nr -rf x":          "ask",
		"trap 'rm -rf x' EXIT":         "deny",
		"trap curl EXIT":               "deny",
		"alias":                        "allow",
		"rm x -rf":                     "deny",
		"rm --recursive --force x":     "deny",
		"rm --rec -f x":                "deny",
		"RM -rf x":                     "deny",
		"/bin/rm -rf x":                "deny",
		`C:\tools\rm.exe -rf x`:        "ask",
		`'C:\tools\rm.exe' -rf x`:      "deny",
		`r\m -rf x`:                    "deny",
		`r"m" '-r'f x`:                 "deny",
		"rm \\\n -rf x":                "deny",
		"ls; rm -rf x":                 "deny",
		"ls\nrm -rf x":                 "deny",
		"ls | sudo -u bob rm -rf x":    "deny",
		"X=1 rm -rf x":                 "deny",
		"if ls; then rm -rf x; fi":     "deny",
		"(rm -rf x)":                   "deny",
		"{ rm -rf x; }":                "deny",
		"echo $(rm -rf x)":             "deny",
		"echo `rm -rf x`":              "deny",
		`echo "$(rm -rf x)"`:           "deny",
		"echo ${X:-$(rm -rf x)}":       "deny",
		"cat <(rm -rf x)":              "deny",
		`sh -c "rm -rf x"`:             "deny",
		`bash -lc 'ls; rm -rf x'`:      "deny",
		"eval 'rm -rf x'":              "deny",
		"find . -exec rm -rf {} \\;":   "deny",
		"ls > x; rm -rf y":             "deny",
		"cat <<X\nhi\nX\nrm -rf x":     "deny",
		"# don't\nrm -rf x":            "deny",
		"git -C x push -f":             "deny",
		"git push origin main --force": "deny",
		"git push --forc":              "deny",
		"curl x":                       "deny",
		"git commit -m x --no-verify":  "deny",
		"npm --x publish":              "deny",

		"echo rm -rf x":                     "ask",
		`git commit -m "rm -rf x"`:          "ask",
		`python -c 'a("rm -rf x")'`:         "ask",
		"cat <<X\nrm -rf x\nX":              "ask",
		"# rm -rf x":                        "ask",
		"apt install curl":                  "ask",
		"$X -rf x":                          "ask",
		"rm $X":                             "ask",
		"rm {-rf,x}":                        "ask",
		"{rm,-rf,x}":                        "ask",
		"sudo $X":                           "ask",
		"/bin/r[m] -rf x":                   "ask",
		"/bin/r? -rf x":                     "ask",
		"c*l x":                             "ask",
		"echo x | sh":                       "ask",
		"echo -rf x | xargs rm":             "ask",
		"xargs sh":                          "ask",
		`sh -c "$X"`:                        "ask",
		"eval $X":                           "ask",
		"$'\\x72m' -rf x":                   "ask",
		"ls " + strings.Repeat("x", 70_000): "ask",
		strings.Repeat("sh -c '", 1) + strings.Repeat(`\"`, 9) + "'": "allow",

		"rm x":                  "allow",
		"rm -r x":               "allow",
		"rm -r x; ls -f":        "allow",
		"git push":              "allow",
		"git status":            "allow",
		"git log --format=%h":   "allow",
		"ls $X":                 "allow",
		"echo 'curls'":          "allow",
		"sh build.sh $X":        "allow",
		"rm *.go":               "allow",
		"timeout 10 go test $X": "allow",
		`echo "$"`:              "allow",
		"echo $X$@$1":           "allow",
	} {
		if got := decide(t, permit.Config{Mode: permit.Free, Rules: rules}, shell(command)); got != want {
			t.Errorf("%.80q: %s instead of %s", command, got, want)
		}
	}
}

func TestPaths(t *testing.T) {
	write := func(args string) agenttest.Step { return agenttest.Call("write", args) }
	allow := []permit.Rule{{Action: permit.Allow, Kinds: []tool.Kind{tool.Edits}, Paths: []string{"docs/", "*.md", "/tmp/x/?"}}}
	for args, want := range map[string]permit.Action{
		`{"path":"docs/a/b"}`:             "allow",
		`{"path":"./docs//a"}`:            "allow",
		`{"path":"/work/docs/a"}`:         "allow",
		`{"path":"a.md"}`:                 "allow",
		`{"path":"/tmp/x/y"}`:             "allow",
		`{"path":"docs/a","to":"docs/b"}`: "allow",
		`{"path":"docs"}`:                 "ask",
		`{"path":"x/a.md"}`:               "ask",
		`{"path":"docs/../a"}`:            "ask",
		`{"path":"docs/a/../../a.md"}`:    "ask",
		`{"path":"/work/docs/../../a"}`:   "ask",
		`{"path":"/other/docs/a"}`:        "ask",
		`{"path":"DOCS/a"}`:               "ask",
		`{"path":"docs\\..\\a"}`:          "ask",
		`{"path":"docs/a\n"}`:             "ask",
		`{"path":"~/docs/a"}`:             "ask",
		`{"path":""}`:                     "ask",
		`{"path":"docs/a","to":"src/b"}`:  "ask",
	} {
		if got := decide(t, permit.Config{Rules: allow, Dir: "/work"}, write(args)); got != want {
			t.Errorf("%s: %s instead of %s", args, got, want)
		}
	}
	deny := []permit.Rule{{Action: permit.Deny, Paths: []string{"secrets/**", ".env", "~/.ssh", "/work/config/*.key"}}}
	for args, want := range map[string]permit.Action{
		`{"path":"secrets/a"}`:                "deny",
		`{"path":"secrets"}`:                  "deny",
		`{"path":"x/../Secrets/a"}`:           "deny",
		`{"path":"/any/secrets/a/b"}`:         "deny",
		`{"path":"x\\secrets\\a"}`:            "deny",
		`{"path":"a","to":"x/.env"}`:          "deny",
		`{"path":"/home/me/.ssh/id"}`:         "deny",
		`{"path":"~/.ssh/id"}`:                "deny",
		`{"path":"config/a.key"}`:             "deny",
		`{"path":"./config/../config/a.key"}`: "deny",
		`{"path":"my-secrets/a"}`:             "allow",
		`{"path":".environment"}`:             "allow",
		`{"path":"config/a.key.pub"}`:         "allow",
	} {
		if got := decide(t, permit.Config{Mode: permit.Free, Rules: deny, Dir: "/work"}, write(args)); got != want {
			t.Errorf("%s: %s instead of %s", args, got, want)
		}
	}
	for command, want := range map[string]permit.Action{
		"cat .env":              "deny",
		"cat ./x/.env":          "deny",
		"curl -d @.env u":       "deny",
		"curl -F f=@.env u":     "deny",
		"git show HEAD:.env":    "deny",
		"scp h:secrets/k .":     "deny",
		"run -v ./secrets:/x i": "deny",
		"run -v /a:/b,.env:/c":  "deny",
		"git show HEAD:.envoy":  "allow",
		"echo x >.env":          "deny",
		"cp --from=secrets/a b": "deny",
		"tar -fsecrets/a":       "deny",
		"cat $HOME/.ssh/id_rsa": "deny",
		"sh -c 'cat .env'":      "deny",
		"cat .e*":               "ask",
		"cat {.env,x}":          "ask",
		"cat secrets/{a,b}":     "deny",
		"cat .en[v]":            "ask",
		"grep secrets a":        "ask",
		"echo 'read .env'":      "ask",
		"cat *":                 "allow",
		"cat $X":                "allow",
		"cat *.go":              "allow",
		"cat .environment":      "allow",
	} {
		if got := decide(t, permit.Config{Mode: permit.Free, Rules: deny, Dir: "/work"}, shell(command)); got != want {
			t.Errorf("%q: %s instead of %s", command, got, want)
		}
	}
	// Reading is harmless, but rules count first.
	if got := decide(t, permit.Config{Rules: deny}, agenttest.Call("read", `{"path":".env"}`)); got != "deny" {
		t.Error(got)
	}
}

func TestPathsWithinArguments(t *testing.T) {
	type edit struct {
		FilePath string `json:"filePath"`
	}
	type args struct {
		Edits []edit   `json:"edits"`
		Files []string `json:"extra_files,omitempty"`
	}
	for in, want := range map[string]permit.Action{
		`{"edits":[{"filePath":"docs/a"}]}`:                          "allow",
		`{"edits":[{"filePath":"docs/a"},{"filePath":"b"}]}`:         "ask",
		`{"edits":[{"filePath":"docs/a"}],"extra_files":["docs/b"]}`: "allow",
		`{"edits":[{"filePath":"docs/a"}],"extra_files":["c"]}`:      "ask",
		`{"edits":[]}`: "ask",
	} {
		_, err := run(t, agenttest.Script(agenttest.Call("patch", in), agenttest.Text("done")),
			agent.Tools(tool.New("patch", "", func(context.Context, args) (string, error) { return "", nil }, tool.OfKind(tool.Edits))),
			permit.Calls(permit.Config{Rules: []permit.Rule{{Action: permit.Allow, Paths: []string{"docs/**"}}}}))
		_, asked := errors.AsType[*agent.Paused](err)
		if asked != (want == "ask") {
			t.Errorf("%s: %v", in, err)
		}
	}
}

func run(t *testing.T, m llm.Model, opts ...agent.Option) (*agent.Result[string], error) {
	t.Helper()
	a, err := agent.New[string](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a.Run(t.Context(), "Go.")
}

func TestWrongRules(t *testing.T) {
	for want, r := range map[string]permit.Rule{
		"the action is":           {Tools: []string{"x"}},
		"which calls it is about": {Action: permit.Allow},
		"about a single command":  {Action: permit.Deny, Commands: []string{"git add; git push"}},
		"missing at the end":      {Action: permit.Deny, Commands: []string{"echo 'a"}},
		"it is empty":             {Action: permit.Deny, Commands: []string{" "}},
		"must not contain ..":     {Action: permit.Allow, Paths: []string{"a/../b"}},
		`the path ""`:             {Action: permit.Allow, Paths: []string{""}},
		"Use commands":            {Action: permit.Allow, Args: map[string]string{"command": "git *"}},
		"the exact arguments":     {Action: permit.Allow, Exact: jsontext.Value(`[1]`)},
	} {
		_, err := agent.New[string](agenttest.Auto(), permit.Calls(permit.Config{Rules: []permit.Rule{r}}))
		if err == nil || !strings.Contains(err.Error(), want) || !strings.Contains(err.Error(), "rule 1") {
			t.Errorf("%s: %v", want, err)
		}
	}
	if _, err := agent.New[string](agenttest.Auto(), permit.Calls(permit.Config{Mode: "x"})); err == nil {
		t.Error("an unknown mode was accepted")
	}
	if _, err := run(t, agenttest.Script(shell("ls")), tools(new([]string)), permit.Calls(permit.Config{ModeOf: func(context.Context) permit.Mode { return "x" }})); err == nil || !strings.Contains(err.Error(), `no mode "x"`) {
		t.Error(err)
	}
	// An argument can be allowed literally.
	ok := permit.Rule{Action: permit.Allow, Args: map[string]string{"command": `ls \*`}}
	if got := decide(t, permit.Config{Rules: []permit.Rule{ok}}, shell("ls *")); got != "allow" {
		t.Error(got)
	}
	if got := decide(t, permit.Config{Rules: []permit.Rule{ok}}, shell("ls x")); got != "ask" {
		t.Error(got)
	}
}

func TestReasonsAndApproval(t *testing.T) {
	config := permit.Config{Rules: []permit.Rule{
		{Action: permit.Ask, Commands: []string{"git push"}, Reason: "This is seen by everybody."},
		{Action: permit.Deny, Commands: []string{"rm"}, Reason: "Use trash."},
	}}
	var ran []string
	var calls []agent.PendingCall
	m := agenttest.Script(shell("git push"), shell("rm x"), shell("$X"), agenttest.Text("done"))
	r, err := run(t, m, tools(&ran), permit.Calls(config), agent.OnPaused(func(_ context.Context, c []agent.PendingCall) (agent.Decisions, error) {
		calls = append(calls, c...)
		return agent.Decisions{c[0].CallID: agent.Approve()}, nil
	}))
	if err != nil || strings.Join(ran, ",") != "git push,$X" {
		t.Fatal(ran, err)
	}
	if calls[0].Meta["reason"] != "This is seen by everybody." || calls[1].Meta["reason"] != "This may be something that is not allowed. Use trash." {
		t.Error(calls)
	}
	var told []string
	for _, m := range r.Conversation.Messages {
		if m, ok := m.(*llm.Request); ok {
			for _, p := range m.Parts {
				if p, ok := p.(*llm.ToolResultPart); ok {
					told = append(told, p.Text)
				}
			}
		}
	}
	if len(told) != 3 || told[1] != "The call of shell was not made, because it is not permitted. Use trash. Do not try to reach the same in another way. If it is necessary, tell the user." {
		t.Errorf("%q", told)
	}
	// An approval does not help against a rule that denies, also if the person
	// has changed the arguments.
	ran = nil
	r, err = run(t, agenttest.Script(shell("git push"), agenttest.Text("done")), tools(&ran), permit.Calls(config), agent.OnPaused(func(_ context.Context, c []agent.PendingCall) (agent.Decisions, error) {
		return agent.Decisions{c[0].CallID: agent.Approve().WithArgs(shellArgs{Command: "rm x"})}, nil
	}))
	if err != nil || len(ran) != 0 || !strings.Contains(result(r.Conversation.Messages), "Use trash.") {
		t.Error(ran, err)
	}
}

func TestResume(t *testing.T) {
	var ran []string
	config := permit.Config{Grants: &permit.Grants{Store: &store.Memory{}, Owner: "me"}}
	a := agent.Must(agent.New[string](agenttest.Script(
		agenttest.Parts(
			&llm.ToolCallPart{Tool: "deploy", CallID: "1", Args: `{"env":"a"}`},
			&llm.ToolCallPart{Tool: "deploy", CallID: "2", Args: `{"env":"b"}`},
			&llm.ToolCallPart{Tool: "read", CallID: "3", Args: `{"path":"c"}`},
		),
		agenttest.Call("deploy", `{"env":"a"}`), agenttest.Text("done"),
	), tools(&ran), permit.Calls(config)))
	_, err := a.Run(t.Context(), "Go.")
	paused, ok := errors.AsType[*agent.Paused](err)
	if !ok || len(paused.Calls) != 2 || strings.Join(ran, ",") != "read c" {
		t.Fatal(ran, err)
	}
	// The decision is stored and comes back as JSON.
	var decisions agent.Decisions
	if err := jsonx.Convert(agent.Decisions{"1": permit.ApproveAlways(), "2": agent.Deny("no")}, &decisions); err != nil {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), "", agent.Resume(paused.Conversation, decisions))
	if err != nil || r.Output != "done" || strings.Join(ran, ",") != "read c,deploy a,deploy a" {
		t.Error(ran, err)
	}
}

func TestGrants(t *testing.T) {
	ctx := t.Context()
	s := &store.Memory{}
	always := func(rules ...permit.Rule) agent.Option {
		return agent.OnPaused(func(_ context.Context, c []agent.PendingCall) (agent.Decisions, error) {
			return agent.Decisions{c[0].CallID: permit.ApproveAlways(rules...)}, nil
		})
	}
	config := permit.Config{Grants: &permit.Grants{Store: s}, Rules: []permit.Rule{
		{Action: permit.Allow, Commands: []string{"ls"}},
		{Action: permit.Ask, Commands: []string{"git push"}},
		{Action: permit.Deny, Commands: []string{"rm -rf"}},
	}}
	grant := func(user string, step agenttest.Step, rules ...permit.Rule) {
		t.Helper()
		var ran []string
		if _, err := run(t, agenttest.Script(step, agenttest.Text("done")), tools(&ran), permit.Calls(config), agent.UserID(user), always(rules...)); err != nil || len(ran) != 1 {
			t.Fatal(ran, err)
		}
	}
	happens := func(user string, step agenttest.Step) permit.Action {
		t.Helper()
		var ran []string
		_, err := run(t, agenttest.Script(step, agenttest.Text("done")), tools(&ran), permit.Calls(config), agent.UserID(user))
		if _, ok := errors.AsType[*agent.Paused](err); ok {
			return permit.Ask
		}
		if err != nil {
			t.Fatal(err)
		}
		if len(ran) == 0 {
			return permit.Deny
		}
		return permit.Allow
	}
	grant("ann", agenttest.Call("shell", `{"command":"git push && ls","description":"Push."}`))
	grant("ann", agenttest.Call("write", `{"path":"a*","content":"1"}`))
	grant("ann", agenttest.Call("deploy", `{"env":"a","count":1}`))
	grant("ann", shell("make x"), permit.Rule{Commands: []string{"make *"}})
	grant("ann", shell("rm $X"))
	grant("ann", shell("sudo ls"), permit.Rule{Commands: []string{"sudo *"}})
	for _, c := range []struct {
		user string
		call agenttest.Step
		want permit.Action
	}{
		{"ann", agenttest.Call("shell", `{"command":"git push && ls","description":"Push again."}`), "allow"},
		{"ann", shell("git push"), "ask"},
		{"ann", agenttest.Call("shell", `{"command":"git push && ls","env":{"A":"b"}}`), "ask"},
		{"bob", shell("git push && ls"), "ask"},
		{"ann", agenttest.Call("write", `{"path":"a*","content":"2"}`), "allow"},
		{"ann", agenttest.Call("write", `{"path":"ab"}`), "ask"},
		{"ann", agenttest.Call("deploy", `{"count":1,"env":"a"}`), "allow"},
		{"ann", agenttest.Call("deploy", `{"count":2,"env":"a"}`), "ask"},
		{"ann", shell("make y; ls; make z"), "allow"}, // together with a rule
		{"ann", shell("make y; pwd"), "ask"},
		{"ann", shell("rm $X"), "allow"},
		{"ann", shell("rm $Y"), "ask"},
		{"ann", shell("sudo ls"), "allow"},
		{"ann", shell("sudo rm -rf x"), "deny"},
		{"ann", shell("sudo echo rm"), "allow"},
	} {
		if got := happens(c.user, c.call); got != c.want {
			r, _ := c.call(ctx, &llm.Prompt{})
			t.Errorf("%s: %s instead of %s", r.Parts[0].(*llm.ToolCallPart).Args, got, c.want)
		}
	}
	grants := permit.Grants{Store: s, Owner: "ann"}
	rules, err := grants.Rules(ctx)
	if err != nil || len(rules) != 6 {
		t.Fatal(rules, err)
	}
	if err := grants.Add(ctx, rules[0]); err != nil {
		t.Fatal(err)
	}
	if err := grants.Remove(ctx, rules[1]); err != nil {
		t.Fatal(err)
	}
	if left, err := grants.Rules(ctx); err != nil || len(left) != 5 {
		t.Error(left, err)
	}
	if got := happens("ann", agenttest.Call("write", `{"path":"a*","content":"2"}`)); got != "ask" {
		t.Error(got)
	}
	if err := grants.Add(ctx, permit.Rule{}); err == nil {
		t.Error("a grant for nothing was accepted")
	}
	if rules, err := (permit.Grants{Store: s, Owner: "bob"}).Rules(ctx); err != nil || rules != nil {
		t.Error(rules, err)
	}

	// It must be known whose grants they are.
	nobody := permit.Grants{Store: s}
	if _, err := nobody.Rules(ctx); err == nil {
		t.Error("no owner for Rules")
	}
	if err := nobody.Add(ctx, rules[0]); err == nil {
		t.Error("no owner for Add")
	}
	if _, err := run(t, agenttest.Script(agenttest.Text("done")), permit.Calls(config)); err == nil || !strings.Contains(err.Error(), "whose grants") {
		t.Error(err)
	}
}

func TestToolsThatAskThemselves(t *testing.T) {
	pay := agenttest.Call("pay", `{"env":"a"}`)
	s := &store.Memory{}
	grants := &permit.Grants{Store: s, Owner: "me"}
	if err := grants.Add(t.Context(), permit.Rule{Tools: []string{"pay"}, Args: map[string]string{"env": "b"}}); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		config permit.Config
		call   agenttest.Step
		want   permit.Action
	}{
		{permit.Config{}, pay, "ask"},
		{permit.Config{Mode: permit.Free}, pay, "ask"},
		{permit.Config{Rules: []permit.Rule{{Action: permit.Allow, Tools: []string{"pay"}}}}, pay, "allow"},
		{permit.Config{Rules: []permit.Rule{{Action: permit.Deny, Tools: []string{"pay"}}}}, pay, "deny"},
		{permit.Config{Mode: permit.ReadOnly}, pay, "deny"},
		{permit.Config{Mode: permit.Unattended}, pay, "deny"},
		{permit.Config{Grants: grants}, pay, "ask"},
		{permit.Config{Grants: grants}, agenttest.Call("pay", `{"env":"b"}`), "allow"},
	} {
		if got := decide(t, c.config, c.call); got != c.want {
			t.Errorf("%+v: %s", c.config, got)
		}
	}

	// A question that has a reason is not answered by a rule, since the rule does
	// not know it.
	ask := tool.New("drop", "", func(ctx context.Context, _ struct{}) (string, error) {
		if !tool.CallFrom(ctx).Approved {
			return "", tool.AskApproval(map[string]any{"rows": 1000})
		}
		return "ok", nil
	})
	_, err := run(t, agenttest.Script(agenttest.Call("drop", `{}`)), agent.Tools(ask), permit.Calls(permit.Config{Rules: []permit.Rule{{Action: permit.Allow, Tools: []string{"*"}}}}))
	if _, ok := errors.AsType[*agent.Paused](err); !ok {
		t.Error(err)
	}
}

func TestExternalTools(t *testing.T) {
	external := tool.External[writeArgs]("browse", "")
	for _, c := range []struct {
		config permit.Config
		denied bool
	}{
		{permit.Config{}, false},
		{permit.Config{Mode: permit.Unattended}, false},
		{permit.Config{Mode: permit.ReadOnly}, true},
		{permit.Config{Rules: []permit.Rule{{Action: permit.Deny, Tools: []string{"browse"}}}}, true},
		{permit.Config{Rules: []permit.Rule{{Action: permit.Ask, Tools: []string{"browse"}}}}, false},
	} {
		_, err := run(t, agenttest.Script(agenttest.Call("browse", `{"path":"x"}`), agenttest.Text("done")), agent.Tools(external), permit.Calls(c.config))
		if _, paused := errors.AsType[*agent.Paused](err); paused == c.denied {
			t.Errorf("%+v: %v", c.config, err)
		}
	}
}

func TestOtherAgents(t *testing.T) {
	var ran []string
	inner := agent.Must(agent.New[string](agenttest.Script(agenttest.Call("pay", `{"env":"x"}`), agenttest.Text("paid")), tools(&ran)))
	help := agent.AsTool(inner, "help", "", func(context.Context, struct{}) (string, []agent.Option, error) { return "Go.", nil, nil })
	_, err := run(t, agenttest.Script(agenttest.Call("help", `{}`), agenttest.Text("done")), agent.Tools(help),
		permit.Calls(permit.Config{Rules: []permit.Rule{{Action: permit.Allow, Tools: []string{"*"}}}}))
	paused, ok := errors.AsType[*agent.Paused](err)
	if !ok || paused.Calls[0].Tool != "pay" || len(ran) != 0 {
		t.Error("the call of another agent was approved:", ran, err)
	}
}

func TestWorkflow(t *testing.T) {
	var ran []string
	grants := &permit.Grants{Store: &store.Memory{}, Owner: "me"}
	asked, fail := 0, true
	a := agent.Must(agent.New[string](agenttest.Script(agenttest.Call("deploy", `{"env":"a"}`), agenttest.Text("done")),
		tools(&ran), permit.Calls(permit.Config{Grants: grants}), durable.Agent(), agent.OnPaused(func(ctx context.Context, c []agent.PendingCall) (agent.Decisions, error) {
			return durable.Step(ctx, "ask", func(context.Context) (agent.Decisions, error) {
				asked++
				return agent.Decisions{c[0].CallID: permit.ApproveAlways()}, nil
			})
		})))
	engine := &durable.Engine{Store: &store.Memory{}}
	flow := engine.Workflow("w", func(ctx context.Context, _ string) (string, error) {
		r, err := a.Run(ctx, "Go.")
		if err != nil {
			return "", err
		}
		if fail {
			fail = false
			return "", errors.New("crash")
		}
		return r.Output, nil
	})
	if _, err := flow.Run(t.Context(), "1", ""); err == nil {
		t.Fatal("no crash")
	}
	// Although the grant exists by now, the workflow has to take the same way.
	if err := engine.Restart(t.Context(), "1"); err != nil {
		t.Fatal(err)
	}
	if out, err := flow.Run(t.Context(), "1", ""); err != nil || out != "done" || asked != 1 || len(ran) != 1 {
		t.Fatal(out, err, asked, ran)
	}
}

func TestRegister(t *testing.T) {
	r := spec.New()
	permit.Register(r, &permit.Grants{Store: &store.Memory{}, Owner: "me"})
	s, err := spec.Parse([]byte(`{"use": [{"permissions": {"mode": "edits", "dir": "/work", "rules": [
		{"action": "allow", "commands": ["go test *", "git status"], "kinds": ["execute"]},
		{"action": "deny", "paths": [".env"], "reason": "Ask me."}
	]}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	opts, err := r.Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	var ran []string
	m := agenttest.Script(shell("go test ./x"), agenttest.Call("write", `{"path":"a"}`), agenttest.Call("write", `{"path":"/work/.env"}`), agenttest.Text("done"))
	if _, err := run(t, m, append(opts, tools(&ran))...); err != nil || strings.Join(ran, ",") != "go test ./x,write a" {
		t.Error(ran, err)
	}
	for _, bad := range []string{`{"mode": "x"}`, `{"rules": [{"action": "x", "tools": ["a"]}]}`, `{"rules": [{"action": "deny", "kinds": ["x"]}]}`} {
		s, err := spec.Parse([]byte(`{"use": [{"permissions": ` + bad + `}]}`))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := r.Options(t.Context(), s); err == nil {
			t.Errorf("%s was accepted", bad)
		}
	}
}

func TestLongCommandsAreQuick(t *testing.T) {
	config := permit.Config{Mode: permit.Free, Rules: []permit.Rule{{Action: permit.Deny, Commands: []string{"rm x y -z", "a*b*c*d*"}, Paths: []string{"**/a/**/b/**/c", "*a*b*c*"}}, {Action: permit.Deny, Commands: []string{"rm x y -z", "a*b*c*d*"}}}}
	start := time.Now()
	for _, piece := range []string{"rm ", "$(", "`", "sh -c '", `"`, "{", "<(", "x=", "\\", "[", "*", "a/", "<<x\n", "${", "sudo ", "sh ", "#\n"} {
		decide(t, config, shell(strings.Repeat(piece, 60_000/len(piece))))
	}
	if d := time.Since(start); d > 20*time.Second {
		t.Errorf("it took %v", d)
	}
}

// goodAndBad returns a function that has a real shell run a line, and says
// whether the program "bad" was started. The only other one is "good".
func goodAndBad(t *testing.T) (run func(line string) bool, dir string) {
	sh, err := exec.LookPath("bash")
	if err != nil {
		if sh, err = exec.LookPath("sh"); err != nil {
			t.Skip("there is no shell")
		}
	}
	bin, dir := t.TempDir(), t.TempDir()
	log := filepath.Join(bin, "log")
	for _, name := range []string{"good", "bad"} {
		if err := os.WriteFile(filepath.Join(bin, name), []byte("#!"+sh+"\necho "+name+" >>"+log+"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return func(line string) bool {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, sh, "-c", line)
		cmd.Dir, cmd.Env, cmd.WaitDelay = dir, []string{"PATH=" + bin}, time.Second
		_ = cmd.Run()
		ran, _ := os.ReadFile(log)
		return strings.Contains(string(ran), "bad")
	}, dir
}

// TestStoppedCommandsInShell has a real shell run what a rule does not stop, and
// looks whether it is what the rule is about.
func TestStoppedCommandsInShell(t *testing.T) {
	run, _ := goodAndBad(t)
	pieces := []string{
		"bad", "bad", "b", "ad", "ba", "d", "good", "good ", " ", " ", ";", "|", "&&", "||", "\n", "\t", "$(", ")", "(", "`", "'", "'", `"`, `"`, `""`, "''", `\`, "\\\n", "{", "}", "{ ", "; }",
		"<", ">/dev/null", " /dev/null", "1", "#", " #", "!", "! ", "=", "X=", "X=bad", "$X", "${X", "${X:-", ",", "x", "-", "EOF", "\nEOF\n", "<<EOF\n", "<<<", "<(", "$'", "$'", `$"`, `$"`, "$", `\x62`, `\142`, "eval ", "eval ", "trap ", " EXIT", "if ", "then ", "fi", "exec ", "command ", "time ", "[", "?", "*",
	}
	rounds := 4000
	if testing.Short() {
		rounds = 1000
	}
	random := rand.New(rand.NewPCG(3, 4))
	spell := func() string {
		word := ""
		for _, c := range []string{"b", "a", "d"} {
			if random.IntN(3) == 0 {
				word += []string{`""`, "''", "$X", "${X}", "$''", `$""`, "\\\n", "$(:)", "``", `"$X"`, "$@", "{,}"}[random.IntN(12)]
			}
			word += []string{c, c, `\` + c, "'" + c + "'", `"` + c + `"`, "$'" + c + "'", `$"` + c + `"`, fmt.Sprintf(`$'\x%x'`, c), "[" + c + "]"}[random.IntN(9)]
		}
		return word
	}
	ran := 0
	for range rounds {
		line := ""
		for range 1 + random.IntN(7) {
			if random.IntN(5) == 0 {
				line += spell()
			} else {
				line += pieces[random.IntN(len(pieces))]
			}
		}
		if functions.MatchString(line) || decide(t, permit.Config{Mode: permit.Free, Rules: []permit.Rule{{Action: permit.Deny, Commands: []string{"bad"}}}}, shell(line)) != permit.Allow {
			continue
		}
		ran++
		if run(line) {
			t.Fatalf("%q was not stopped", line)
		}
	}
	if ran < rounds/50 {
		t.Errorf("only %d lines were not stopped", ran)
	}
	t.Log(ran, "lines were not stopped")
}

// functions finds definitions of functions, which could call themselves.
var functions = regexp.MustCompile(`\(\s*\)`)

// TestAllowedCommandsInShell has a real shell run what rules allow, and looks
// whether anything else happens.
func TestAllowedCommandsInShell(t *testing.T) {
	run, dir := goodAndBad(t)
	pieces := []string{
		"good", "good", "good ", "bad", "bad ", " ", " ", ";", "|", "&", "&&", "||", "\n", "\r", "\t", "$", "$(", ")", "(", "`", "'", "'", `"`, `"`, `\`, "{", "}", "{ ", "; }",
		"<", ">", ">>", ">&", "&>", "<<", "<<<", "2>&1", ">/dev/null", " /dev/null", "1", "#", " #", "!", "~", "*", "?", "[a]", "=", "X=", "$X", "${X", ",", "x", "-", "EOF", "\nEOF\n", "<(", "$'", "\\n", "eval ", "if ", "then ", "fi",
	}
	rounds := 3000
	if testing.Short() {
		rounds = 300
	}
	random := rand.New(rand.NewPCG(1, 2))
	allowed := 0
	for range rounds {
		line := "good"
		for range 1 + random.IntN(7) {
			line += pieces[random.IntN(len(pieces))]
		}
		if decide(t, permit.Config{Rules: []permit.Rule{{Action: permit.Allow, Commands: []string{"good *"}}}}, shell(line)) != permit.Allow {
			continue
		}
		allowed++
		bad := run(line)
		if files, _ := os.ReadDir(dir); len(files) > 0 || bad {
			t.Fatalf("%q was allowed", line)
		}
	}
	if allowed < rounds/50 {
		t.Errorf("only %d lines were allowed", allowed)
	}
	t.Log(allowed, "lines were allowed")
}
