//go:build unix && !linux

package workspace

import "syscall"

// signalMarked only works on Linux. Elsewhere a process that has moved to a
// session of its own is not found.
func signalMarked(string, syscall.Signal, int) bool { return false }
