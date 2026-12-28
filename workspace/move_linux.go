package workspace

import "syscall"

// move renames a file within the two directories that were opened, wherever
// their paths lead now.
func move(from, to *target) error {
	src, err := from.root.Open(".")
	if err != nil {
		return err
	}
	defer src.Close()
	dst, err := to.root.Open(".")
	if err != nil {
		return err
	}
	defer dst.Close()
	return syscall.Renameat(int(src.Fd()), from.path, int(dst.Fd()), to.path)
}
