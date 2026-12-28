package workspace

import (
	"bytes"
	"os"
	"strconv"
	"syscall"
	"unsafe"
)

// awaitExit blocks until the process has ended but does not reap it. It returns
// false if that is not possible.
func awaitExit(p *os.Process) bool {
	const byPID = 1     // P_PID
	var info [16]uint64 // siginfo_t, 128 bytes
	for {
		_, _, errno := syscall.Syscall6(syscall.SYS_WAITID, byPID, uintptr(p.Pid), uintptr(unsafe.Pointer(&info)), syscall.WEXITED|syscall.WNOWAIT, 0, 0)
		if errno != syscall.EINTR {
			return errno == 0
		}
	}
}

// signalMarked sends a signal to all processes that have the marker in their
// environment, except one, and reports whether there were any. It reaches those
// which have moved to a session of their own, as daemons do.
func signalMarked(id string, sig syscall.Signal, except int) bool {
	entry := []byte(marker + "=" + id)
	marked := func(pid string) bool {
		env, err := os.ReadFile("/proc/" + pid + "/environ")
		return err == nil && (bytes.HasPrefix(env, entry) || bytes.Contains(env, append([]byte{0}, entry...)))
	}
	proc, err := os.Open("/proc")
	if err != nil {
		return false
	}
	defer proc.Close()
	names, _ := proc.Readdirnames(-1)
	found := false
	for _, name := range names {
		pid, err := strconv.Atoi(name)
		if err != nil || pid == except || !marked(name) {
			continue
		}
		// The handle refers to this process even if its ID is used again. That
		// it is still the marked one has to be checked once more.
		if p, err := os.FindProcess(pid); err == nil {
			if marked(name) {
				found = true
				p.Signal(sig)
			}
			p.Release()
		}
	}
	return found
}
