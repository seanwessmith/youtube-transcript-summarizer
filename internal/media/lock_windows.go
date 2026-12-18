//go:build windows

package media

import (
	"os"
	"syscall"
	"unsafe"
)

var (
	kernel32     = syscall.NewLazyDLL("kernel32.dll")
	lockFileEx   = kernel32.NewProc("LockFileEx")
	unlockFileEx = kernel32.NewProc("UnlockFileEx")
)

func lockOffset() *syscall.Overlapped {
	return &syscall.Overlapped{Offset: uint32(sqliteLockStart)}
}
func lockRange(file *os.File) error {
	overlap := lockOffset()
	ok, _, err := lockFileEx.Call(file.Fd(), 3, 0, uintptr(sqliteLockLength), 0, uintptr(unsafe.Pointer(overlap)))
	if ok == 0 {
		return err
	}
	return nil
}
func unlockRange(file *os.File) error {
	overlap := lockOffset()
	ok, _, err := unlockFileEx.Call(file.Fd(), 0, uintptr(sqliteLockLength), 0, uintptr(unsafe.Pointer(overlap)))
	if ok == 0 {
		return err
	}
	return nil
}
func isLockBusy(err error) bool { return err == syscall.Errno(33) || err == syscall.Errno(158) }
