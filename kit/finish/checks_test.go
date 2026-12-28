package finish

import (
	"regexp"
	"testing"
)

func TestCommands(t *testing.T) {
	c := &Checks{Commands: []*regexp.Regexp{commonChecks}, Edits: []*regexp.Regexp{commonEdits}}
	for want, lines := range map[effect][]string{
		check: {
			"go test ./...", "cd pkg; pytest -x", "make build && pytest", "CI=1 X='a b' pytest", "uv run --no-sync pyright", ".venv/bin/pytest",
			"ruff format --check .", "pnpm -r test", "cargo build", "go vet ./... 2>&1", "npm run test:unit", "go build -o /dev/null .",
			"python -m pytest", "npx tsc --noEmit", "cd a && go test ./... && echo ok", "server & go test", "gofmt -l . && go test",
			"go test ./... \\\n -run X", "git status\ngo test", "just ci", "./gradlew :app:test", "go test 2>/dev/null", `pytest -k "a | b; c > d"`,
			"FOO=1 BAR=\"x y\" go test", "black --check .", "go test -run 'a->b'",
		},
		edit: {
			"ruff format .", "sed -i s/a/b/ f", "sed -e s/a/b/ -i f", "git checkout main", "mv a b", "rm -rf x", "bash -lc 'ls'", "python -c 'x'", "node -e 1",
			"echo a > f", "cat a >> b", "go test ./... && gofmt -w .", "ruff check --fix && pytest", "cd x && cp a b; go test", "go mod tidy", "sudo mv a b",
			"go test > log.txt", "npm install", "python gen.py", "npm run format", "echo x | tee f",
		},
		nothing: {
			"", "ls -la", "pytest; echo done", "pytest | tail -5", "pytest || true", "go test &", "pytest --version", "cargo test --help",
			"echo 'go test'", "echo \"a > b\"", "grep -r 'x => y' .", "cat f 2>/dev/null", "ls 2>&1", "git diff --stat", "git log", "x && ls || go test",
			"echo go test", "ls >&2", `echo "a \" > b"`, "go version", "sed -n 1p f", "go testdata",
		},
	} {
		for _, line := range lines {
			if got := c.command(line); got != want {
				t.Errorf("%q: %d, want %d", line, got, want)
			}
		}
	}
}
