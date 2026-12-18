//go:build !darwin && !linux && !freebsd && !openbsd && !netbsd && !dragonfly && !windows

package media

import (
	"errors"
	"os"
)

func lockRange(*os.File) error {
	return errors.New("transcription locking is unsupported on this platform")
}
func unlockRange(*os.File) error { return nil }
func isLockBusy(error) bool      { return false }
