//go:build !linux

package workspace

import "os"

func awaitExit(*os.Process) bool { return false }
