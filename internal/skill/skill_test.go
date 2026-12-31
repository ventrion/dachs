package skill

import (
	"encoding/json/v2"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/skills"
	"github.com/ventrion/dachs/llm"
)

const (
	library = "../../skills"
	name    = "dachs-go-agents"
)

func asText(h llm.History) string {
	data, _ := json.Marshal(h)
	return string(data)
}

func guide(t *testing.T) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(library, name, "references/guide.md"))
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

// The skill can be used by an agent made with this module.
func TestLoad(t *testing.T) {
	list, err := skills.Load(skills.Dir(library))
	if err != nil || len(list) != 1 || list[0].Name != name {
		t.Fatal(list, err)
	}
	m := agenttest.Script(
		agenttest.Call("load_capability", `{"id":"`+name+`"}`),
		agenttest.Call("read_skill_file", `{"skill":"`+name+`","path":"references/guide.md"}`),
		agenttest.Text("I have read it."),
	)
	a, err := agent.New[string](m, skills.Offer(skills.Config{Libraries: []skills.Library{skills.Dir(library)}}))
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "Write an agent.")
	if err != nil || res.Usage.Requests != 3 {
		t.Fatal(res, err)
	}
	if text := asText(res.Messages()); !strings.Contains(text, "Rules that prevent mistakes") {
		t.Error("the model has not got the guide")
	}
	for _, m := range regexp.MustCompile(`\]\(([^):]+)\)`).FindAllStringSubmatch(list[0].Text, -1) {
		if _, err := os.Stat(filepath.Join(library, name, m[1])); err != nil {
			t.Error(err)
		}
	}
}

// The code in the guide compiles, and its tests pass.
func TestGuide(t *testing.T) {
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	pkg := regexp.MustCompile(`(?m)^package (\w+)`)
	blocks := regexp.MustCompile("(?s)```go\n(.*?)```").FindAllStringSubmatch(guide(t), -1)
	if len(blocks) < 5 {
		t.Fatalf("only %d blocks of code", len(blocks))
	}
	for i, b := range blocks {
		p := pkg.FindStringSubmatch(b[1])
		if p == nil {
			t.Fatalf("this is not a whole file:\n%s", b[1])
		}
		file := fmt.Sprintf("block%d.go", i)
		if strings.Contains(b[1], `"testing"`) {
			file = fmt.Sprintf("block%d_test.go", i)
		}
		if err := os.MkdirAll(filepath.Join(dir, p[1]), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, p[1], file), []byte(b[1]), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, args := range [][]string{
		{"mod", "init", "example.test/guide"},
		{"mod", "edit", "-require=github.com/ventrion/dachs@v0.0.0", "-replace=github.com/ventrion/dachs=" + root},
		{"vet", "./..."},
		{"test", "./..."},
	} {
		cmd := exec.CommandContext(t.Context(), "go", args...)
		cmd.Dir = dir
		cmd.Env = append(os.Environ(), "GOWORK=off", "GOFLAGS=-mod=mod", "GOPROXY=off")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("go %s: %v\n%s", strings.Join(args, " "), err, out)
		}
	}
	if out, err := exec.CommandContext(t.Context(), "gofmt", "-l", dir).CombinedOutput(); err != nil || len(out) > 0 {
		t.Errorf("gofmt: %s %v", out, err)
	}
}

// The guide names one version, and what it links to in this repository exists.
func TestLinks(t *testing.T) {
	text := guide(t)
	versions := map[string]bool{}
	for _, m := range regexp.MustCompile(`v\d+\.\d+\.\d+`).FindAllString(text, -1) {
		versions[m] = true
	}
	if len(versions) != 1 {
		t.Errorf("versions: %v", versions)
	}
	links := regexp.MustCompile(`githubusercontent\.com/ventrion/dachs/([^/]+)/([^)\s]+)`).FindAllStringSubmatch(text, -1)
	if len(links) == 0 {
		t.Error("no links")
	}
	for _, m := range links {
		if !versions[m[1]] {
			t.Errorf("%s is not a link to the release", m[0])
		}
		if _, err := os.Stat(filepath.Join("../..", m[2])); err != nil {
			t.Error(err)
		}
	}
	for _, m := range regexp.MustCompile("`((?:kit|ui|durable)/[a-z]+|[a-z][a-z0-9]+)`").FindAllStringSubmatch(text[strings.Index(text, "| Task | Package |"):strings.Index(text, "## Complete programs")], -1) {
		if _, err := os.Stat(filepath.Join("../..", m[1])); err != nil {
			t.Error(err)
		}
	}
}
