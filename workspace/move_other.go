//go:build !linux

package workspace

import "os"

// move renames a file. Between the check of the paths and this another process
// can still exchange a directory for a link.
func move(from, to *target) error { return os.Rename(from.abs, to.abs) }
