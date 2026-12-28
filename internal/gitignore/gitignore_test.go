package gitignore

import (
	"os/exec"
	"strings"
	"testing"
)

func TestGlob(t *testing.T) {
	for _, c := range []struct {
		pattern, matches, not string
	}{
		{"*.go", "a.go|x/a.go|.go", "a.gox|a.go/x"},
		{"/*.go", "a.go", "x/a.go"},
		{"src/*.go", "src/a.go", "x/src/a.go|src/x/a.go"},
		{"src/**/*.go", "src/a.go|src/x/y/a.go", "a.go|srcx/a.go"},
		{"**/a", "a|x/a|x/y/a", "xa"},
		{"a/**", "a/b|a/b/c", "a|b/a/c"},
		{"**", "a|a/b", ""},
		{"a**b", "ab|axxb", "a/b"},
		{"?.txt", "a.txt|ä.txt", "ab.txt|/.txt"},
		{"[a-c].txt", "a.txt", "d.txt"},
		{"[!a-c].txt", "d.txt", "a.txt"},
		{"[^a-c].txt", "d.txt", "a.txt"},
		{"[]a].txt", "].txt|a.txt", "b.txt"},
		{"[!]a].txt", "b.txt", "].txt|a.txt"},
		{"[a\\-z].x", "-.x|a.x|z.x", "b.x"},
		{"*.{ts,tsx}", "a.ts|b/a.tsx", "a.t"},
		{"{a,b/c}/d", "a/d|b/c/d", "c/d"},
		{"a}", "a}", "a"},
		{"a,b", "a,b", "a"},
		{`\*`, "*", "a"},
		{"a+(b).c$", "a+(b).c$", "aab.c"},
		{"ümläut*", "ümläut.txt", "umlaut"},
		{"line\nfeed*", "line\nfeed\n", "line"},
		{"build/", "build/", "build"},
	} {
		re, err := Glob(c.pattern, false)
		if err != nil {
			t.Errorf("%s: %v", c.pattern, err)
			continue
		}
		for s := range strings.SplitSeq(c.matches, "|") {
			if !re.MatchString(s) {
				t.Errorf("%s (%v) does not match %q", c.pattern, re, s)
			}
		}
		for s := range strings.SplitSeq(c.not, "|") {
			if c.not != "" && re.MatchString(s) {
				t.Errorf("%s (%v) matches %q", c.pattern, re, s)
			}
		}
	}
	for _, bad := range []string{"[a", "[", "[!", "[!a", "[]", "{a,b", "[z-a]"} {
		if _, err := Glob(bad, false); err == nil {
			t.Errorf("%s: no error", bad)
		}
	}
}

// Whoever writes the file must not be able to make others wait.
func TestLimits(t *testing.T) {
	r := Parse(strings.Repeat("a*", 5000) + "\nfirst\n" + strings.Repeat("a*b*c\n", 100_000) + "last")
	first, _ := r.Match("first", false)
	last, _ := r.Match("last", false)
	if len(r) != maxRules || !first || last {
		t.Errorf("%d rules, %v, %v", len(r), first, last)
	}
}

func TestFold(t *testing.T) {
	r := Fold(".git", ".env.*", "!.env.example", "*.pem")
	for path, want := range map[string]bool{
		".git": true, ".git/config": true, "sub/.GIT/x/y": true, ".gitignore": false, ".env.local": true, ".ENV.x": true,
		".env.example": false, "a/B.PEM": true, "a.pem/x": true, "main.go": false,
	} {
		if got := r.MatchTree(path); got != want {
			t.Errorf("%s: %v", path, got)
		}
	}
}

// The rules must agree with git itself.
func TestLikeGit(t *testing.T) {
	git := func(input string, args ...string) (string, error) {
		c := exec.Command("git", args...)
		c.Dir = t.TempDir()
		c.Stdin = strings.NewReader(input)
		out, err := c.Output()
		return string(out), err
	}
	if _, err := git("", "version"); err != nil {
		t.Skip(err)
	}
	patterns := []string{
		"*.log", "!keep.log", "/root", "dir/", "a/b", "**/deep", "x/**/y", "x/**", "# comment", `\#file`, `\!file`, "trail  ", `space\ `, "[ab].c", "[!ab].d", "q?", "*.", "foo*bar", "a**z", "/", "!",
	}
	paths := []string{
		"a.log", "keep.log", "d/a.log", "root", "d/root", "dir", "d/dir", "a/b", "d/a/b", "deep", "p/q/deep", "x/y", "x/p/q/y", "x/z", "# comment", "#file", "!file",
		"trail", "trail  ", "space ", "space", "a.c", "c.c", "a.d", "c.d", "q1", "q12", "f.", "foo/bar", "fooxbar", "az", "axz", "a/z",
	}
	dir := t.TempDir()
	run := func(input string, args ...string) string {
		c := exec.Command("git", append([]string{"-C", dir, "-c", "core.excludesFile="}, args...)...)
		c.Stdin = strings.NewReader(input)
		out, _ := c.Output() // the status says whether something matched
		return string(out)
	}
	run("", "init", "-q")
	for _, pattern := range patterns {
		rules := Parse(pattern)
		file := dir + "/.git/info/exclude"
		if err := exec.Command("/bin/sh", "-c", `printf '%s\n' "$1" >"$2"`, "sh", pattern, file).Run(); err != nil {
			t.Skip(err)
		}
		for _, path := range paths {
			want := run(path+"\x00", "check-ignore", "-z", "--stdin", "--no-index") != ""
			got := false
			for i := range path { // git also asks for the directories above
				if path[i] == '/' {
					ignored, _ := rules.Match(path[:i], true)
					got = got || ignored
				}
			}
			ignored, _ := rules.Match(path, false)
			if got = got || ignored; got != want {
				t.Errorf("pattern %q, path %q: %v, git says %v", pattern, path, got, want)
			}
		}
	}
}
