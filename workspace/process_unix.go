//go:build unix

package workspace

import (
	"errors"
	"io/fs"
	"os"
	"syscall"
	"time"
)

const nonBlocking = syscall.O_NONBLOCK

var extensions = []string{""}

func executable(info fs.FileInfo) bool { return info.Mode()&0o111 != 0 }

func badFormat(err error) bool { return errors.Is(err, syscall.ENOEXEC) }

// newSession separates a program from the terminal, so that it can neither
// read from it nor ask for a password there. The session is also a process group.
func newSession() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setsid: true} }

func (p *process) signal(child *os.Process, kill bool) {
	sig := syscall.SIGTERM
	if kill {
		sig = syscall.SIGKILL
	}
	switch {
	case p.client:
		syscall.Kill(child.Pid, sig)
	case kill:
		syscall.Kill(-child.Pid, sig)
	case p.supervised:
		signalMarked(p.id, sig, child.Pid)
	default:
		syscall.Kill(-child.Pid, sig)
		signalMarked(p.id, sig, child.Pid)
	}
}

// killRest kills what is left of a program after its first process has ended.
func (p *process) killRest(pid int) {
	syscall.Kill(-pid, syscall.SIGKILL)
	// New processes can appear while the others are looked for.
	for end := time.Now().Add(drainTime); signalMarked(p.id, syscall.SIGKILL, pid) && time.Now().Before(end); {
		time.Sleep(time.Millisecond)
	}
}

func exitStatus(s *os.ProcessState) int {
	if ws, ok := s.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
		return 128 + int(ws.Signal())
	}
	return s.ExitCode()
}

// keepOwner gives a file the owner of the one it replaces. It only matters, and
// only works, for a privileged user.
func keepOwner(f *os.File, old fs.FileInfo) {
	st, ok := old.Sys().(*syscall.Stat_t)
	if ok && (int(st.Uid) != os.Geteuid() || int(st.Gid) != os.Getegid()) {
		f.Chown(int(st.Uid), int(st.Gid))
	}
}
