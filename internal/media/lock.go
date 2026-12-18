package media

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
)

// SQLite's byte-range lock covers this range. Keeping the same lock file and
// range allows the Go and Bun implementations to reject concurrent work.
const sqliteLockStart int64 = 0x40000000
const sqliteLockLength int64 = 512

var activeLocks = struct {
	sync.Mutex
	paths map[string]bool
}{paths: make(map[string]bool)}

type jobLock struct {
	file *os.File
	path string
}

func privateDirectory(dir string) error {
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	return os.Chmod(dir, 0700)
}

func lockJob(dir string) (*jobLock, error) {
	if err := privateDirectory(dir); err != nil {
		return nil, err
	}
	path, err := filepath.Abs(filepath.Join(dir, "lock.sqlite"))
	if err != nil {
		return nil, err
	}
	activeLocks.Lock()
	defer activeLocks.Unlock()
	if activeLocks.paths[path] {
		return nil, fmt.Errorf("this video transcription is already running in another process")
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}
	if err = file.Chmod(0600); err != nil {
		file.Close()
		return nil, err
	}
	if err = lockRange(file); err != nil {
		file.Close()
		if isLockBusy(err) {
			return nil, fmt.Errorf("this video transcription is already running in another process")
		}
		return nil, err
	}
	activeLocks.paths[path] = true
	return &jobLock{file, path}, nil
}

func (l *jobLock) close() {
	activeLocks.Lock()
	defer activeLocks.Unlock()
	_ = unlockRange(l.file)
	_ = l.file.Close()
	delete(activeLocks.paths, l.path)
}
