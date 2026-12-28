package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"syscall"
	"testing"
	"unsafe"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/ui/term"
	"github.com/ventrion/dachs/workspace"
)

// pseudoTerminal returns the two ends of a terminal.
func pseudoTerminal(t *testing.T) (screen, program *os.File) {
	screen, err := os.OpenFile("/dev/ptmx", os.O_RDWR|syscall.O_NOCTTY, 0)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(func() { screen.Close() })
	var locked, number uint32
	for request, value := range map[uintptr]*uint32{syscall.TIOCSPTLCK: &locked, syscall.TIOCGPTN: &number} {
		if _, _, e := syscall.Syscall(syscall.SYS_IOCTL, screen.Fd(), request, uintptr(unsafe.Pointer(value))); e != 0 {
			t.Skip(e)
		}
	}
	program, err = os.OpenFile(fmt.Sprintf("/dev/pts/%d", number), os.O_RDWR|syscall.O_NOCTTY, 0)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(func() { program.Close() })
	return screen, program
}

// With -p the answer goes to a program as it is, but not to a terminal.
func TestPrintedAnswer(t *testing.T) {
	const answer = "\x1b]52;c;cm0gLXJmIH4K\a\x1b[2Jhi"
	a := agent.Must(agent.New[string](agenttest.Func(agenttest.Text(answer))))
	var pipe bytes.Buffer
	if err := printed(t.Context(), &pipe, a, "x", term.Options{}); err != nil || pipe.String() != answer+"\n" {
		t.Errorf("%q, %v", pipe.String(), err)
	}
	screen, program := pseudoTerminal(t)
	if err := printed(t.Context(), program, a, "x", term.Options{}); err != nil {
		t.Fatal(err)
	}
	const want = "]52;c;cm0gLXJmIH4K[2Jhi\r\n"
	shown := make([]byte, len(want))
	if n, err := io.ReadFull(screen, shown); string(shown[:n]) != want {
		t.Errorf("%q, %v", shown[:n], err)
	}
}

// Commands in the sandbox can use git, but not have it do something later.
func TestSandboxOfRepository(t *testing.T) {
	for _, name := range []string{"git", "bwrap"} {
		if _, err := exec.LookPath(name); err != nil {
			t.Skip(err)
		}
	}
	dir := t.TempDir()
	if out, err := exec.Command("git", "init", "-q", dir).CombinedOutput(); err != nil {
		t.Skipf("%v: %s", err, out)
	}
	if err := os.MkdirAll(dir+"/.git/hooks", 0o755); err != nil {
		t.Fatal(err)
	}
	c := &command{dir: dir, sandbox: true}
	for line, ok := range map[string]bool{
		"git status": true,
		"echo a >a && git add a && git -c user.name=a -c user.email=a@example.com commit -qm x && git switch -qc b": true,
		"echo evil >.git/hooks/post-commit": false,
		"git config core.hooksPath x":       false,
		"mv .git old":                       false,
	} {
		var out bytes.Buffer
		exit, err := c.workspace().Run(t.Context(), &workspace.Command{Args: []string{"/bin/sh", "-c", line}, Stdout: &out, Stderr: &out})
		if errors.Is(err, workspace.ErrUnavailable) {
			t.Skip(err)
		}
		if err != nil || (exit == 0) != ok {
			t.Errorf("%s: %d, %v, %s", line, exit, err, out.String())
		}
	}
}
