package shell

import (
	"errors"
	"math/rand/v2"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
)

func TestCovered(t *testing.T) {
	t.Parallel()
	rules := []string{"ls *", "git status", "go test *", "cat [ab]*.txt", "echo *", "printf *", "/usr/bin/env go *", "find *"}
	for _, line := range []string{
		"ls", "ls -la /tmp", "git status", "go test ./...", "  ls  ;  git status ; ", "ls && go test ./... || echo failed", "ls | cat a1.txt", "ls &", "ls\ngit status\n",
		"go test ./... 2>&1 | echo", "ls 2>/dev/null", "ls >/dev/null 2>&1", "ls &>/dev/null", "ls >> /dev/null; ls", "ls </dev/null", "ls $HOME ${HOME} $1 *.go {a,b} ~", `ls 'a b' "c $HOME d" e\ f`,
		`git "status"`, `g'i't st\atus`, "git \\\n status", "ls # rm x", "echo a#b", `echo "a > b; rm \$x"`, `echo '$(rm)'`, `echo $`, `echo "$"`, "/usr/bin/env go vet", `echo "it's" 'say "x"'`, "echo a\rb", "echo 5 2>&1",
	} {
		if err := covered(line, rules); err != nil {
			t.Errorf("%q: %v", line, err)
		}
	}
	for _, line := range []string{
		"", "  ", ";", "rm x", "git", "git status -s", "git push", "ls; rm x", "ls && rm x", "ls || rm x", "ls | rm x", "ls & rm x", "ls\nrm x", "ls |& rm x", "ls;rm x", "ls;\nrm x",
		"ls $(rm x)", "ls `rm x`", `ls "$(rm x)"`, "ls \"`rm x`\"", "ls <(rm x)", "ls >(rm x)", "ls ${x:-$(rm x)}", "ls ${x@P}", "ls $((x))", "ls $[x]", `echo "$[x]"`, "ls $'\\x3b'", `ls $"x"`,
		"ls > x", "ls >x", "ls >> x", "ls >| x", "ls 2> x", "ls &> x", "ls >&x", "cat < a1.txt", "ls <<EOF\nEOF", "ls <<< x", "ls > /dev/null/../x", "ls >/dev/nullx", "ls <> x", "ls >/dev/null >x", "ls 2>&1>x", "ls >/dev/null\r", "ls >&1\ra",
		"(ls)", "{ ls; }", "if ls; then ls; fi", "for i in a; do ls; done", "! ls", "time ls", "ls() { rm x; }; ls", "function ls { rm x; }", "case a in a) ls;; esac", "[[ a ]]", "((x))", "a=(1)",
		"A=1 ls", "A=1", "PATH=. ls", "LD_PRELOAD=x ls", "ls; A=1 ls", "$x", "$x ls", "l? x", "{ls,-la}", "l{s,x}", "~/ls", "./ls", "/bin/ls", "lsx", `"ls -la"`, `ls\ -la`,
		`ls "a`, `ls 'a`, `ls a\`, "ls\x00", "cat a.txt/x", "cat c.txt", "cat a1.txt b", "/usr/bin/env rm", "go $x", "go te?t",
		`printf -v 'a[$(rm x)]' y`, "echo 'a[`rm x`]'", "ls\u00a0-la; rm\u00a0x", "exec ls", "eval ls", "coproc ls", ". ls",
	} {
		if Covered(line, rules...) {
			t.Errorf("%q is covered", line)
		}
	}
	if !Covered("anything --at all", "*") || Covered("x > y", "*") || Covered("ls", "") || Covered("ls", "[") || Covered("ls") {
		t.Error("special rules")
	}
}

// What is taken for harmless must be read by a shell in the same way.
func TestCommandsLikeShell(t *testing.T) {
	t.Parallel()
	for _, line := range []string{
		`a b  "c d" 'e f' g\ h "i\j" "k\"l" 'm\n' o"p"'q'`, `a "" ''`, "a \\\nb", "a b\\\nc", `a "b\
c"`, "a a#b # c d", `a "$" $ 'x$y'`, `a \$x "\$x" "\\"`, "a\tb\t", "a 'x;y' \"x|y\" x\\&y", `a 3 2>&1`, "a \"2\">&1", "a x2>/dev/null y", "a ä 'ö ü'", `a "x'y" 'x"y'`, "a ''#b", "a x\\#y", `a "\a\b\$"`,
	} {
		all, err := commands(line)
		if err != nil || len(all) != 1 {
			t.Errorf("%q: %v %v", line, all, err)
			continue
		}
		var got []string
		for _, w := range all[0][1:] {
			got = append(got, w.text)
		}
		for _, sh := range []string{"sh", "bash"} {
			// a prints its arguments to a stream that the line does not redirect.
			out, err := exec.Command(sh, "-c", "exec 9>&1\na() { printf '%s\\0' \"$@\" >&9; }\n"+line+"\n").Output()
			if e, ok := errors.AsType[*exec.ExitError](err); ok {
				t.Errorf("%s: %q: %v %s", sh, line, err, e.Stderr)
				continue
			} else if err != nil {
				t.Skip(err)
			}
			if want := strings.TrimSuffix(string(out), "\x00"); want != strings.Join(got, "\x00") {
				t.Errorf("%s: %q: %q, not %q", sh, line, want, got)
			}
		}
	}
}

// Random lines that are covered by a rule for the program a must not do anything
// but run a.
func TestCoveredRandom(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	if err := os.WriteFile(dir+"/a", []byte("#!/bin/true\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	pieces := []string{"a", "a ", "a ", "a", "b", "b", " ", " ", ";", "|", "&", ">", "<", "$", "(", ")", "`", "'", "'", "\"", "\"", "\\", "\n", "#", "{", "}", ",", "=", "x", "*", "[", "]", "/dev/null", "2>&1", ">/dev/null", "!", "~", "-", "$x", "&&", "||", "\t", "\r", "1"}
	n := 600
	if s := os.Getenv("DACHS_RANDOM_LINES"); s != "" {
		n, _ = strconv.Atoi(s)
	}
	random := rand.New(rand.NewPCG(1, 2))
	for tested := 0; tested < n; {
		var b strings.Builder
		for range 2 + random.IntN(9) {
			b.WriteString(pieces[random.IntN(len(pieces))])
		}
		line := b.String()
		if !Covered(line, "a *") {
			continue
		}
		tested++
		for _, sh := range []string{"/bin/sh", "/bin/bash"} {
			c := exec.Command(sh, "-c", line)
			c.Dir, c.Env = dir, []string{"PATH=" + dir, "x=;b"}
			out, err := c.CombinedOutput()
			if _, ok := errors.AsType[*exec.ExitError](err); err != nil && !ok {
				t.Skip(err)
			}
			entries, _ := os.ReadDir(dir)
			wrong := len(out) > 0 && !strings.Contains(strings.ToLower(string(out)), "syntax error") // then nothing runs
			if wrong || strings.Contains(string(out), "not found") || len(entries) != 1 {
				t.Fatalf("%s: %q: %s %v", sh, line, out, entries)
			}
		}
	}
}

func TestMentions(t *testing.T) {
	t.Parallel()
	for _, c := range []struct{ rule, yes, no string }{
		{"rm", "rm x|/bin/rm x|sudo rm x|ls; rm x|ls && 'rm' x|r\\m x|r'm' x|\"r\"m x|echo $(rm x)|echo `rm x`|sh -c 'rm x'|sh -c \"r\\m x\"|xargs rm|find . -exec rm {} ;|{rm,-rf,x}|x=rm; $x y|if true; then rm x; fi|cat <<E\nrm x\nE|RM x|rm\tx|rm$IFS-rf|eval 'r'm x|(rm x)|env -i rm x|bash <<<'rm x'",
			"ls|rmdir x|echo rmx|git-rm|armor|ls r"},
		{"git push", "git push|git -C x push -f|sudo git push|git  'push'|git \\\n push|cd x && git push|git commit && git push", "git pull|git status; echo push|push git|git log | grep push|git stash\npush"},
		{"rm -r", "rm -r x|rm -rf x|rm -fr x|rm -f -r x|rm x -r", "rm x|rm --recursive x|rm -f x|rm x-r"},
		{"find -exec", "find . -name x -exec rm {} +", "find . -executable"},
		{"docker run *", "docker run x|docker --debug run", "docker ps"},
		{"npm publish", "npm --workspace=x publish", "npm run publisher"},
		{"mkfs*", "mkfs.ext4 /dev/sda|/sbin/mkfs x", "ls mk"},
		{"*", "x", ""},
	} {
		for line := range strings.SplitSeq(c.yes, "|") {
			if !mentions(line, c.rule) {
				t.Errorf("%q does not mention %q", line, c.rule)
			}
		}
		for line := range strings.SplitSeq(c.no, "|") {
			if c.no != "" && mentions(line, c.rule) {
				t.Errorf("%q mentions %q", line, c.rule)
			}
		}
	}
}

func TestClean(t *testing.T) {
	t.Parallel()
	for in, want := range map[string]string{
		"\x1b[31mred\x1b[0m\n":             "red",
		"\x1b]0;title\x07x\x1b(B":          "x",
		"1%\r2%\r100%\ndone\r\n":           "100%\ndone",
		"a\x00b\x08c\td":                   "abc\td",
		"\xff\xfe":                         "\uFFFD",
		"\x1b]8;;http://x\x1b\\link\x1b[K": "link",
		"  indented\n\n":                   "  indented",
	} {
		if got := clean(in); got != want {
			t.Errorf("%q: %q", in, got)
		}
	}
}

func TestOutput(t *testing.T) {
	t.Parallel()
	write := func(max int, pieces ...string) *output {
		o := &output{max: max, changed: make(chan struct{})}
		for _, p := range pieces {
			o.Write([]byte(p))
		}
		return o
	}
	check := func(o *output, from int64, before, after string, dropped int64) {
		t.Helper()
		b, a, d, _ := o.since(from)
		if string(b) != before || string(a) != after || d != dropped {
			t.Errorf("since %d: %q %q %d, not %q %q %d", from, b, a, d, before, after, dropped)
		}
	}
	o := write(12, "abc", "defg")
	check(o, 0, "abcdefg", "", 0)
	check(o, 4, "efg", "", 0)
	check(o, 6, "g", "", 0)
	check(o, 7, "", "", 0)
	o = write(12, "0123456789", "ab", "c")
	check(o, 0, "0123", "6789abc", 2)
	check(o, 3, "3", "6789abc", 2)
	check(o, 5, "", "6789abc", 1)
	check(o, 8, "89abc", "", 0)
	check(o, 13, "", "", 0)
	o = write(12, "0123456789", "abcd", "ef")
	check(o, 0, "0123", "cdef", 8)
	o = write(12, strings.Repeat("x", 100)+"1234")
	check(o, 0, "xxxx", "1234", 96)
}
