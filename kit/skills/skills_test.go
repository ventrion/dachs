package skills_test

import (
	"context"
	"encoding/json/v2"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/fstest"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/skills"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func folder(files map[string]string) fstest.MapFS {
	out := fstest.MapFS{}
	for name, text := range files {
		out[name] = &fstest.MapFile{Data: []byte(text)}
	}
	return out
}

func skill(description, more, text string) string {
	return "---\ndescription: " + description + "\n" + more + "\n---\n" + text
}

func library() fstest.MapFS {
	return folder(map[string]string{
		"release/SKILL.md":                skill("Publishes a version.", "when_to_use: When the user\n  wants a release.\nallowed-tools: git_* run", "Run ${SKILL_DIR}/scripts/tag.sh for $ARGUMENTS."),
		"release/scripts/tag.sh":          "git tag",
		"release/references/changelog.md": "Newest first.",
		"release/.git/config":             "hidden",
		"review/SKILL.md":                 skill("Reviews code.", "allowed-tools: [read]", "Be kind."),
		"chat/SKILL.md":                   skill("Talks.", "", "Say hello."),
		"commit/SKILL.md":                 skill("Commits.", "disable-model-invocation: true", "Commit what has changed."),
		"shared/notes.txt":                "no skill",
		"README.md":                       "no skill either",
	})
}

func start(t *testing.T, m llm.Model, c skills.Config, opts ...agent.Option) *agent.Result[string] {
	t.Helper()
	a, err := agent.New[string](m, append(opts, skills.Offer(c))...)
	if err != nil {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), "Go.")
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func results(h llm.History) (texts []string) {
	for _, m := range h {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				if p, ok := p.(*llm.ToolResultPart); ok {
					texts = append(texts, p.Text)
				}
			}
		}
	}
	return texts
}

// expect checks that texts contain what is wanted, or lack what begins with "!".
func expect(t *testing.T, got []string, want ...[]string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%d texts instead of %d: %q", len(got), len(want), got)
	}
	for i := range want {
		for _, w := range want[i] {
			w, not := strings.CutPrefix(w, "!")
			if strings.Contains(got[i], w) == not {
				t.Errorf("text %d: %q (unwanted: %v) in %.1000s", i, w, not, got[i])
			}
		}
	}
}

func TestOffer(t *testing.T) {
	files := library()
	files["release/data.bin"] = &fstest.MapFile{Data: []byte{0xff, 0xfe}}
	files["release/long.txt"] = &fstest.MapFile{Data: []byte(strings.Repeat("ä", 50_001))}
	c := skills.Config{Libraries: []skills.Library{{Files: files, Dir: "/skills"}}}
	m := agenttest.Script(
		agenttest.Call("load_capability", `{"id":"release"}`),
		agenttest.Call("read_skill_file", `{"skill":"release","path":"references/changelog.md"}`),
		agenttest.Call("read_skill_file", `{"skill":"release","path":"/skills/release/scripts"}`),
		agenttest.Call("read_skill_file", `{"skill":"release","path":"../chat/SKILL.md"}`),
		agenttest.Call("read_skill_file", `{"skill":"release","path":"changelog.md"}`),
		agenttest.Call("read_skill_file", `{"skill":"release","path":"data.bin"}`),
		agenttest.Call("read_skill_file", `{"skill":"other","path":"x"}`),
		agenttest.Call("read_skill_file", `{"skill":"release","path":"long.txt"}`),
		agenttest.Call("read_skill_file", `{"skill":"release","path":"long.txt","from":50000}`),
		agenttest.Text("ok"),
	)
	r := start(t, m, c)
	text := m.Prompts()[0].SystemText()
	expect(t, []string{text}, []string{"- release: Publishes a version. When the user wants a release.\n", "- review: Reviews code.", "- chat:", "!commit", "!Be kind", "!hidden"})
	expect(t, results(r.Conversation.Messages),
		[]string{"# Skill: release\n\nRun /skills/release/scripts/tag.sh for (what the user has asked for).", "- references/changelog.md\n- scripts/tag.sh", "in the folder /skills/release", "!config", "!SKILL.md"},
		[]string{"Newest first."},
		[]string{"- scripts/tag.sh", "!changelog"},
		[]string{"cannot leave"},
		[]string{"There is no file changelog.md", "- references/changelog.md"},
		[]string{"not a text"},
		[]string{`no skill "other"`},
		[]string{"äää", "[characters 0 to 50000 of 50001; go on with from=50000]"},
		[]string{"ä", "!characters"},
	)
	// Loading a skill does not change the tools, so the prompt stays in the cache.
	if n := len(m.Prompts()[9].Tools); n != 2 || len(m.Prompts()[0].Tools) != 2 {
		t.Error(n)
	}

	// Changes take effect with the next run, or when the skill is loaded.
	files["chat/SKILL.md"].Data = []byte(skill("Talks a lot.", "", "Say goodbye."))
	files["new/SKILL.md"] = &fstest.MapFile{Data: []byte(skill("New.", "", "x"))}
	m = agenttest.Script(
		func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			files["chat/SKILL.md"].Data = []byte(skill("Talks a lot.", "", "Say nothing."))
			delete(files, "new/SKILL.md")
			return agenttest.Parts(
				&llm.ToolCallPart{Tool: "load_capability", CallID: "1", Args: `{"id":"chat"}`},
				&llm.ToolCallPart{Tool: "load_capability", CallID: "2", Args: `{"id":"new"}`},
			)(ctx, p)
		},
		agenttest.Text("ok"),
	)
	r = start(t, m, c)
	expect(t, append(results(r.Conversation.Messages), m.Prompts()[0].SystemText()), []string{"Say nothing."}, []string{"cannot be loaded"}, []string{"Talks a lot.", "- new: New."})
}

// What the model has loaded stays in effect when the conversation is shortened.
func TestShortened(t *testing.T) {
	files := library()
	m := agenttest.Script(
		agenttest.Call("load_capability", `{"id":"chat"}`),
		agenttest.Parts(&llm.CompactionPart{Summary: "We talked."}, &llm.TextPart{Text: "ok"}),
		agenttest.Text("ok"),
		agenttest.Text("ok"),
	)
	c := skills.Config{Libraries: []skills.Library{{Files: files}}}
	r := start(t, m, c)
	r = start(t, m, c, agent.Continue(r.Conversation))
	expect(t, []string{m.Prompts()[1].SystemText(), m.Prompts()[2].SystemText()}, []string{"!Say hello."}, []string{"# Skill: chat\n\nSay hello."})
	gone := agent.InstructionsFunc(func(context.Context) (string, error) { delete(files, "chat/SKILL.md"); return "", nil })
	start(t, m, c, gone, agent.Continue(r.Conversation))
	expect(t, []string{m.Prompts()[3].SystemText()}, []string{"skill chat are no longer available"})
}

func TestLoad(t *testing.T) {
	first, second := library(), folder(map[string]string{
		"release/SKILL.md": skill("Another one.", "", "x"),
		"pdf/SKILL.md":     skill("Reads PDF files.", "license: MIT\ncompatibility: Needs python\nuser-invocable: false\nmetadata:\n  author: Ann\nallowed-tools: Read, Bash(git add:*) edit", "x"),
	})
	list, err := skills.Load(skills.Library{Files: first}, skills.Library{Files: second, Dir: "/lib"}, skills.Library{Files: os.DirFS("/does/not/exist"), Optional: true})
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, sk := range list {
		names = append(names, sk.Name)
	}
	if !slices.Equal(names, []string{"chat", "commit", "pdf", "release", "review"}) || list[3].Description == "Another one." || !list[1].UserOnly {
		t.Errorf("%+v", list)
	}
	pdf := list[2]
	if data, err := fs.ReadFile(pdf.Files, "SKILL.md"); err != nil || len(data) == 0 {
		t.Error(err)
	}
	pdf.Files = nil
	if want := (skills.Skill{Name: "pdf", Description: "Reads PDF files.", Text: "x", License: "MIT", Compatibility: "Needs python", ModelOnly: true, Metadata: map[string]string{"author": "Ann"}, Tools: []string{"Read", "Bash(git add:*)", "edit"}, Dir: "/lib/pdf"}); !reflect.DeepEqual(pdf, want) {
		t.Errorf("got %+v", pdf)
	}

	list, err = skills.Load(skills.Library{Files: folder(map[string]string{
		"good/SKILL.md":     skill("Good.", "metadata:\nallowed-tools:", "x"),
		"empty/SKILL.md":    "",
		"nothing/SKILL.md":  "---\n---\n",
		"Upper/SKILL.md":    skill("x", "", "x"),
		"name/SKILL.md":     skill("x", "name: other", "x"),
		"long/SKILL.md":     skill(strings.Repeat("x", 1025), "compatibility: "+strings.Repeat("x", 501), "x"),
		"colon/SKILL.md":    skill("Use when: always", "allowed-tools:\n  a: b", "x"),
		"types/SKILL.md":    skill("[x]", "metadata: x\nuser-invocable: maybe", "x"),
		"wrong/skill.md":    skill("x", "", "x"),
		"textless/SKILL.md": skill("x", "", " "),
	})}, skills.Library{}, skills.Dir("/does/not/exist"))
	if len(list) != 1 || list[0].Name != "good" {
		t.Errorf("%+v", list)
	}
	expect(t, []string{err.Error()}, []string{
		"skills: empty/SKILL.md: line 1: the file has to begin",
		"skills: nothing/SKILL.md: the description is missing",
		"skills: nothing/SKILL.md: there are no instructions",
		`skills: Upper/SKILL.md: the name "Upper" has to consist of`,
		`skills: name/SKILL.md: line 3: the name is "other", but the folder is "name"`,
		"skills: long/SKILL.md: the description has 1025 characters",
		"skills: long/SKILL.md: compatibility has 501 characters",
		"skills: colon/SKILL.md: line 2: put quotes",
		"skills: colon/SKILL.md: line 3: allowed-tools has to be a list",
		"!colon/SKILL.md: the description is missing",
		"skills: types/SKILL.md: line 2: description has to be a text",
		"skills: types/SKILL.md: line 3: metadata has to consist of",
		"skills: types/SKILL.md: line 4: user-invocable has to be true or false",
		"skills: wrong/skill.md has to be named SKILL.md",
		"skills: textless/SKILL.md: there are no instructions",
		"a Library needs Files",
		"does/not/exist",
	})
}

func TestConfig(t *testing.T) {
	bad := folder(map[string]string{"bad/SKILL.md": "x", "good/SKILL.md": skill("Good.", "", "x")})
	lib := []skills.Library{{Files: library()}}
	inCode := skills.Skill{Name: "chat", Description: "Mine.", Text: "x"}
	for _, c := range []struct {
		name string
		skills.Config
		want []string // of the instructions
		err  string
	}{
		{"none", skills.Config{}, []string{"!load_capability"}, ""},
		{"only", skills.Config{Libraries: lib, Only: []string{"chat"}}, []string{"- chat:", "!- review:"}, ""},
		{"without", skills.Config{Libraries: lib, Without: []string{"chat"}}, []string{"!- chat:", "- review:"}, ""},
		{"unknown", skills.Config{Libraries: lib, Without: []string{"chta"}}, nil, `no skill "chta"`},
		{"code", skills.Config{Libraries: lib, Skills: []skills.Skill{inCode}}, []string{"- chat: Mine.", "- review:"}, ""},
		{"wrong code", skills.Config{Skills: []skills.Skill{{Name: "x"}}}, nil, "skills: x: the description is missing"},
		{"invalid", skills.Config{Libraries: []skills.Library{{Files: bad}}}, nil, "skills: bad/SKILL.md"},
		{"skipped", skills.Config{Libraries: []skills.Library{{Files: bad}}, SkipInvalid: true}, []string{"- good:"}, ""},
		{"arguments", skills.Config{Skills: []skills.Skill{{Name: "x", Description: "x", Text: "x", Tools: []string{"Bash(git:*)"}}}, Restrict: true}, nil, `restricted to "Bash(git:*)"`},
	} {
		m := agenttest.Script(agenttest.Text("ok"))
		skipped := 0
		a, err := agent.New[string](m, skills.Offer(c.Config), agent.Instructions("Be good."), agent.OnEvent(func(_ context.Context, ev agent.Event) {
			if ev, ok := ev.(*skills.Skipped); ok && strings.Contains(ev.Err.Error(), "bad/SKILL.md") {
				skipped++
			}
		}))
		if c.err != "" {
			if err == nil || !strings.Contains(err.Error(), c.err) {
				t.Errorf("%s: %v", c.name, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if _, err := a.Run(t.Context(), "Go."); err != nil {
			t.Errorf("%s: %v", c.name, err)
		}
		expect(t, []string{m.Prompts()[0].SystemText()}, c.want)
		if (skipped == 1) != c.SkipInvalid {
			t.Errorf("%s: %d events", c.name, skipped)
		}
	}

	// A skill in code has no files to read.
	m := agenttest.Script(agenttest.Call("read_skill_file", `{"skill":"chat","path":"x"}`), agenttest.Text("ok"))
	r := start(t, m, skills.Config{Libraries: lib, Skills: []skills.Skill{inCode}})
	expect(t, results(r.Conversation.Messages), []string{"no other files"})
}

func TestPrompt(t *testing.T) {
	sk := skills.Skill{Name: "x", Text: "Commit $ARGUMENTS with ${CLAUDE_SKILL_DIR}/run.", Dir: "/x"}
	if got := sk.Prompt("all"); got != "# Skill: x\n\nCommit all with /x/run." {
		t.Error(got)
	}
	sk.Text = "Commit."
	if got := sk.Prompt("Only a.go"); got != "# Skill: x\n\nCommit.\n\nOnly a.go" {
		t.Error(got)
	}
}

// Links do not lead out of the folder of a skill.
func TestLinks(t *testing.T) {
	dir := t.TempDir()
	put := func(name, text string) {
		t.Helper()
		name = filepath.Join(dir, name)
		if err := errors.Join(os.MkdirAll(filepath.Dir(name), 0o755), os.WriteFile(name, []byte(text), 0o644)); err != nil {
			t.Fatal(err)
		}
	}
	put("secret.txt", "secret")
	put("elsewhere/linked/SKILL.md", skill("Linked.", "", "x"))
	put("lib/plain/SKILL.md", skill("Plain.", "", "x"))
	put("lib/plain/a.txt", "inside")
	put("lib/other/SKILL.md", skill("Other.", "", "x"))
	for from, to := range map[string]string{"lib/linked": "../elsewhere/linked", "lib/plain/out.txt": "../../secret.txt", "lib/plain/in.txt": "a.txt", "lib/plain/sibling": "../other"} {
		if err := os.Symlink(to, filepath.Join(dir, from)); err != nil {
			t.Skip(err)
		}
	}
	read := func(path string) agenttest.Step {
		return agenttest.Call("read_skill_file", `{"skill":"plain","path":"`+path+`"}`)
	}
	for _, c := range []struct {
		lib  skills.Library
		want string // of the link inside
	}{{skills.Dir(filepath.Join(dir, "lib")), "inside"}, {skills.Library{Files: os.DirFS(filepath.Join(dir, "lib"))}, "in.txt is a link"}} {
		m := agenttest.Script(read("out.txt"), read("a.txt"), read("sibling/SKILL.md"), read("a.txt"), read("in.txt"), agenttest.Text("ok"))
		r := start(t, m, skills.Config{Libraries: []skills.Library{c.lib}})
		expect(t, append(results(r.Conversation.Messages), m.Prompts()[0].SystemText()), []string{"!secret"}, []string{"inside"}, []string{"!Other"}, []string{"inside"}, []string{c.want}, []string{"- linked: Linked."})
	}
}

func do(name string, opts ...tool.Option) tool.Tool {
	return tool.New(name, "", func(context.Context, struct{}) (string, error) { return name + " done", nil }, opts...)
}

func TestRestrict(t *testing.T) {
	c := skills.Config{Libraries: []skills.Library{{Files: library()}}, Restrict: true, Always: []string{"ask_*"}}
	tools := agent.Tools(do("git_tag"), do("run", tool.NeedsApproval()), do("read"), do("write"), do("ask_ann"), do("think", tool.OfKind(tool.Thinks)))
	m := agenttest.Script(
		agenttest.Call("load_capability", `{"id":"release"}`),
		agenttest.Call("run", `{}`),
		agenttest.Call("load_capability", `{"id":"review"}`),
		agenttest.Call("load_capability", `{"id":"chat"}`),
		agenttest.Text("ok"),
		agenttest.Text("ok"),
	)
	a := agent.Must(agent.New[string](m, skills.Offer(c), tools))
	_, err := a.Run(t.Context(), "Publish it.")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok {
		t.Fatal(err)
	}
	// The run goes on in another process.
	var stored agent.Conversation
	if data, err := json.Marshal(p.Conversation); err != nil || json.Unmarshal(data, &stored) != nil {
		t.Fatal("not stored:", err)
	}
	r, err := a.Run(t.Context(), "", agent.Resume(stored, agent.Decisions{"call_run": agent.Approve()}))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = a.Run(t.Context(), "Thanks.", agent.Continue(r.Conversation)); err != nil {
		t.Fatal(err)
	}
	always := []string{"ask_ann", "load_capability", "read_skill_file", "think"}
	all := []string{"ask_ann", "git_tag", "load_capability", "read", "read_skill_file", "run", "think", "write"}
	for i, want := range [][]string{all, append([]string{"git_tag", "run"}, always...), append([]string{"git_tag", "run"}, always...), append([]string{"git_tag", "run", "read"}, always...), all, all} {
		var got []string
		for _, t := range m.Prompts()[i].Tools {
			got = append(got, t.Name)
		}
		slices.Sort(got)
		slices.Sort(want)
		if !slices.Equal(got, want) {
			t.Errorf("request %d has the tools %v", i+1, got)
		}
	}
}

// dying ends a workflow when the text is stored.
type dying struct {
	store.Store
	text string
	kill context.CancelFunc
}

func (d *dying) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	rev, err := d.Store.Put(ctx, key, value, revision)
	if strings.Contains(string(value), d.text) {
		d.kill()
	}
	return rev, err
}

func TestInWorkflow(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		files := library()
		c := skills.Config{Libraries: []skills.Library{{Files: files}}, Restrict: true}
		m := agenttest.Script(agenttest.Call("load_capability", `{"id":"review"}`), agenttest.Call("read", `{}`), agenttest.Text("ok"))
		a := agent.Must(agent.New[string](m, agent.Tools(do("read"), do("write")), skills.Offer(c), durable.Agent()))
		db := &store.Memory{}
		work := func(ctx context.Context, s store.Store) (string, error) {
			return (&durable.Engine{Store: s}).Workflow("work", func(ctx context.Context, in string) (string, error) {
				r, err := a.Run(ctx, in)
				if err != nil {
					return "", err
				}
				return r.Output, nil
			}).Run(ctx, "1", "Go.")
		}
		ctx, kill := context.WithCancel(t.Context())
		if out, err := work(ctx, &dying{db, "read done", kill}); err == nil {
			t.Fatal("not interrupted:", out)
		}
		time.Sleep(time.Minute)
		clear(files) // read already
		if out, err := work(t.Context(), db); err != nil || out != "ok" {
			t.Fatal(out, err)
		}
		if n := len(m.Prompts()[2].Tools); n != 3 {
			t.Error("not restricted any more:", m.Prompts()[2].Tools)
		}
	})
}

func TestRegister(t *testing.T) {
	r := spec.New()
	skills.Register(r, skills.Library{Files: library()})
	s, err := spec.Parse([]byte(`{"use":[{"skills":{"only":["chat","review"],"without":["review"],"restrict":true,"always":["x"]}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	opts, err := r.Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	m := agenttest.Script(agenttest.Text("ok"))
	if _, err := agent.Must(agent.New[string](m, opts...)).Run(t.Context(), "Go."); err != nil {
		t.Fatal(err)
	}
	expect(t, []string{m.Prompts()[0].SystemText()}, []string{"- chat:", "!review", "!release"})
}
