//go:build darwin || linux || freebsd || openbsd || netbsd || dragonfly

package media

import (
	"os"
	"syscall"
)

func setRange(file *os.File, kind int16) error {
	lock := syscall.Flock_t{Type: kind, Whence: 0, Start: sqliteLockStart, Len: sqliteLockLength}
	return syscall.FcntlFlock(file.Fd(), syscall.F_SETLK, &lock)
}
func lockRange(file *os.File) error   { return setRange(file, syscall.F_WRLCK) }
func unlockRange(file *os.File) error { return setRange(file, syscall.F_UNLCK) }
func isLockBusy(err error) bool       { return err == syscall.EACCES || err == syscall.EAGAIN }
