package workspace

import (
	"io/fs"
	"os"
	"os/exec"
	"strconv"
	"syscall"
)

const nonBlocking = 0

var extensions = []string{".com", ".exe", ".bat", ".cmd", ""}

func executable(fs.FileInfo) bool { return true }

func badFormat(err error) bool { return false }

func newSession() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP}
}

// signal ends a program at once, because Windows has no signal that asks for it.
func (p *process) signal(child *os.Process, kill bool) {
	if !p.client {
		exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(child.Pid)).Run()
	}
	child.Kill()
}

// killRest does nothing: once the first process has ended, Windows does not
// know what it has started.
func (p *process) killRest(int) {}

func exitStatus(s *os.ProcessState) int { return s.ExitCode() }

func keepOwner(*os.File, fs.FileInfo) {}
