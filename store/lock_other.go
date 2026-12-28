//go:build !unix || solaris || illumos || aix

package store

import (
	"errors"
	"io/fs"
	"os"
	"time"
)

func lockFile(path string) (func(), error) {
	for start := time.Now(); ; time.Sleep(5 * time.Millisecond) {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err == nil {
			f.Close()
			return func() { os.Remove(path) }, nil
		}
		if !errors.Is(err, fs.ErrExist) && !errors.Is(err, fs.ErrPermission) || time.Since(start) > 2*age {
			return nil, err
		}
		if info, err := os.Stat(path); err == nil && time.Since(info.ModTime()) > age {
			os.Remove(path) // its owner has crashed
		}
	}
}
