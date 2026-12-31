// Check tests the published guide: go run check/main.go
//
// It compiles and tests the Go code in agents.md with the version the guide
// names, downloaded from Go's proxy like anybody would, and makes sure that this
// is the latest one, that the other files name the same, that links work, and that
// the sitemap has the dates of the last changes.
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

const module = "github.com/ventrion/dachs"

var (
	failed bool
	mu     sync.Mutex
	client = http.Client{Timeout: 30 * time.Second}
)

func problem(format string, args ...any) {
	mu.Lock()
	defer mu.Unlock()
	failed = true
	fmt.Printf("problem: "+format+"\n", args...)
}

func main() {
	texts := map[string]string{}
	for _, name := range []string{"agents.md", "llms.txt", "index.html"} {
		data, err := os.ReadFile(name)
		if err != nil {
			fmt.Println(err)
			os.Exit(1)
		}
		texts[name] = string(data)
	}
	m := regexp.MustCompile(`go get ` + module + `@(v\S+)`).FindStringSubmatch(texts["agents.md"])
	if m == nil {
		fmt.Println("agents.md does not name a version")
		os.Exit(1)
	}
	version := m[1]
	fmt.Println("the guide is for", version)

	latest(version)
	same(texts["agents.md"], version)
	versions(texts, version)
	code(texts["agents.md"], version)
	links(texts)
	dates()
	if failed {
		os.Exit(1)
	}
	fmt.Println("all good")
}

func latest(version string) {
	res, err := client.Get("https://proxy.golang.org/" + module + "/@latest")
	if err != nil {
		problem("%v", err)
		return
	}
	defer res.Body.Close()
	var info struct{ Version string }
	if err := json.NewDecoder(res.Body).Decode(&info); err != nil || info.Version != version {
		problem("the latest release is %q, but the guide is for %s (%v)", info.Version, version, err)
	}
}

// same makes sure that the guide is the one that was released with the skill.
func same(guide, version string) {
	res, err := client.Get("https://raw.githubusercontent.com/ventrion/dachs/" + version + "/skills/dachs-go-agents/references/guide.md")
	if err != nil {
		problem("%v", err)
		return
	}
	defer res.Body.Close()
	data, err := io.ReadAll(res.Body)
	if err != nil || res.StatusCode != 200 || string(data) != guide {
		problem("agents.md is not the guide of the skill in %s (%s, %v)", version, res.Status, err)
	}
}

var reference = regexp.MustCompile(`(?:dachs[/a-z]*@|ventrion/dachs/(?:blob/|tree/)?|"version": "|Current version )(v?\d+\.\d+\.\d+)`)

func versions(texts map[string]string, version string) {
	for name, text := range texts {
		found := reference.FindAllStringSubmatch(text, -1)
		if len(found) == 0 {
			problem("%s names no version", name)
		}
		for _, f := range found {
			if strings.TrimPrefix(f[1], "v") != version[1:] {
				problem("%s: %s instead of %s", name, f[0], version)
			}
		}
		if name != "index.html" && strings.Contains(text, "/dachs/master/") {
			problem("%s has links to master, which can be ahead of the release", name)
		}
	}
}

func code(guide, version string) {
	dir, err := os.MkdirTemp("", "guide")
	if err != nil {
		problem("%v", err)
		return
	}
	defer os.RemoveAll(dir)
	pkg := regexp.MustCompile(`(?m)^package (\w+)`)
	blocks := regexp.MustCompile("(?s)```go\n(.*?)```").FindAllStringSubmatch(guide, -1)
	for i, b := range blocks {
		p := pkg.FindStringSubmatch(b[1])
		if p == nil {
			problem("block %d is not a whole file", i)
			continue
		}
		name := fmt.Sprintf("block%d.go", i)
		if strings.Contains(b[1], `"testing"`) {
			name = fmt.Sprintf("block%d_test.go", i)
		}
		if err := os.MkdirAll(filepath.Join(dir, p[1]), 0o755); err != nil {
			problem("%v", err)
		}
		if err := os.WriteFile(filepath.Join(dir, p[1], name), []byte(b[1]), 0o644); err != nil {
			problem("%v", err)
		}
	}
	for _, args := range [][]string{
		{"go", "mod", "init", "example.test/guide"},
		{"go", "get", module + "@" + version},
		{"go", "vet", "./..."},
		{"go", "test", "-race", "./..."},
		{"go", "doc", module + "/agent.Limits"},
	} {
		cmd := exec.Command(args[0], args[1:]...)
		cmd.Dir = dir
		cmd.Env = append(os.Environ(), "GOWORK=off", "GOFLAGS=")
		if out, err := cmd.CombinedOutput(); err != nil {
			problem("%s: %v\n%s", strings.Join(args, " "), err, out)
			return
		}
	}
	if out, err := exec.Command("gofmt", "-l", dir).CombinedOutput(); err != nil || len(out) > 0 {
		problem("gofmt: %s %v", out, err)
	}
	fmt.Println(len(blocks), "blocks of code compile, and their tests pass")
}

var page = regexp.MustCompile(`<loc>https://dachs\.ventrion\.dev/(.*?)</loc><lastmod>(.*?)</lastmod>`)

// dates finds pages that have changed after the date in the sitemap.
func dates() {
	git := func(args ...string) string {
		cmd := exec.Command("git", args...)
		cmd.Env = append(os.Environ(), "TZ=UTC")
		out, err := cmd.Output()
		if err != nil {
			problem("git %s: %v", strings.Join(args, " "), err)
		}
		return strings.TrimSpace(string(out))
	}
	if git("rev-parse", "--is-shallow-repository") == "true" {
		fmt.Println("dates not checked: this clone has no history")
		return
	}
	data, err := os.ReadFile("sitemap.xml")
	if err != nil {
		problem("%v", err)
	}
	pages := page.FindAllStringSubmatch(string(data), -1)
	if n := strings.Count(string(data), "<loc>"); n == 0 || len(pages) != n {
		problem("sitemap.xml: %d of %d pages have a date", len(pages), n)
	}
	for _, p := range pages {
		file, date := p[1], p[2]
		if file == "" {
			file = "index.html"
		}
		changed := git("log", "-1", "--date=format-local:%Y-%m-%d", "--format=%cd", "--", file)
		if git("status", "--porcelain", "--", file) != "" {
			changed = time.Now().UTC().Format(time.DateOnly)
		}
		if changed == "" || date < changed || date > time.Now().UTC().Format(time.DateOnly) {
			problem("sitemap.xml: %s has changed on %q, not %s", file, changed, date)
		}
	}
	fmt.Println(len(pages), "dates in the sitemap")
}

func links(texts map[string]string) {
	urls := map[string]bool{}
	for _, text := range texts {
		for _, u := range regexp.MustCompile("https://[^\" )<>`\\\\]+").FindAllString(text, -1) {
			u = strings.TrimRight(u, ".,:")
			if !strings.Contains(u, "schema.org") && !strings.HasPrefix(u, "https://dachs.ventrion.dev") {
				urls[u] = true
			}
		}
	}
	var wg sync.WaitGroup
	slots := make(chan struct{}, 6)
	for u := range urls {
		wg.Go(func() {
			slots <- struct{}{}
			defer func() { <-slots }()
			status := ""
			for try := range 3 { // one failure can be a coincidence
				time.Sleep(time.Duration(try) * 3 * time.Second)
				res, err := client.Get(u)
				if err != nil {
					status = err.Error()
					continue
				}
				io.Copy(io.Discard, res.Body)
				res.Body.Close()
				if status = res.Status; res.StatusCode == 200 {
					return
				}
			}
			problem("%s: %s", u, status)
		})
	}
	wg.Wait()
	fmt.Println(len(urls), "links tried")
}
