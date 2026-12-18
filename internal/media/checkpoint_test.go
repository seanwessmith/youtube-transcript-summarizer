package media

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func testJob(t *testing.T) transcriptionJob {
	t.Helper()
	return transcriptionJob{
		CacheRoot: filepath.Join(t.TempDir(), "cache"),
		Identity:  transcriptionIdentity{"https://example.com/a?b=1&c=2", "en", "a", "t", "f"},
		Prepare: func(_ string, dir string) ([]string, error) {
			names := []string{"chunk_000.wav", "chunk_001.wav", "chunk_002.wav"}
			for _, name := range names {
				if err := os.WriteFile(filepath.Join(dir, name), []byte(name), 0600); err != nil {
					return nil, err
				}
			}
			return names, nil
		},
		Transcribe: func(_, _ string, index, _ int) (string, error) { return fmt.Sprintf("text %d", index), nil },
	}
}

func TestIdentityMatchesBun(t *testing.T) {
	key, err := identityKey(transcriptionIdentity{"https://example.com/a?b=1&c=2", "en", "a", "t", "f"})
	if err != nil || key != "c9b7450406f5304da6fea35fb5c62a011a0e9943be7019b07a3ec615dcad4704" {
		t.Fatal(key, err)
	}
}

func TestResumeAndAcknowledge(t *testing.T) {
	job := testJob(t)
	preparations := 0
	prepare := job.Prepare
	job.Prepare = func(a, b string) ([]string, error) { preparations++; return prepare(a, b) }
	fail := true
	var calls []int
	job.Transcribe = func(_, _ string, index, _ int) (string, error) {
		calls = append(calls, index)
		if fail && index == 1 {
			return "", errors.New("interrupted")
		}
		return fmt.Sprintf("text %d", index), nil
	}
	if _, err := transcribeResumably(job); err == nil || err.Error() != "interrupted" {
		t.Fatal(err)
	}
	fail = false
	result, err := transcribeResumably(job)
	if err != nil || result.Text != "text 0\n\ntext 1\n\ntext 2" {
		t.Fatal(result, err)
	}
	if preparations != 1 || !reflect.DeepEqual(calls, []int{0, 1, 1, 2}) {
		t.Fatal(preparations, calls)
	}
	info, err := os.Stat(filepath.Join(result.directory, "checkpoint.json"))
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatal(info, err)
	}
	files, err := os.ReadDir(filepath.Join(result.directory, "chunks"))
	if err != nil || len(files) != 0 {
		t.Fatal(files, err)
	}
	again, err := transcribeResumably(job)
	if err != nil || again.Text != result.Text || len(calls) != 4 {
		t.Fatal(again, err, calls)
	}
	if err := result.Acknowledge(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(result.directory, "checkpoint.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	if _, err := transcribeResumably(job); err != nil || preparations != 2 {
		t.Fatal(err, preparations)
	}
	if err := result.Acknowledge(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(result.directory, "checkpoint.json")); err != nil {
		t.Fatal("old acknowledgement removed new generation", err)
	}
}

func TestResumeRejectsCorruptedChunk(t *testing.T) {
	job := testJob(t)
	job.Transcribe = func(_, _ string, index, _ int) (string, error) {
		if index == 1 {
			return "", errors.New("interrupted")
		}
		return "first", nil
	}
	if _, err := transcribeResumably(job); err == nil {
		t.Fatal("expected interruption")
	}
	key, _ := identityKey(job.Identity)
	dir := filepath.Join(job.CacheRoot, key)
	if err := os.WriteFile(filepath.Join(dir, "chunks", "chunk_001.wav"), []byte("changed"), 0600); err != nil {
		t.Fatal(err)
	}
	_, err := transcribeResumably(job)
	if err == nil || !strings.Contains(err.Error(), "Cached audio chunk changed") {
		t.Fatal(err)
	}
	cp, err := readCheckpoint(filepath.Join(dir, "checkpoint.json"), key)
	if err != nil || cp.Chunks[0].Text == nil || *cp.Chunks[0].Text != "first" {
		t.Fatal(cp, err)
	}
}

func TestCheckpointRejectsUnsafeNames(t *testing.T) {
	file := filepath.Join(t.TempDir(), "checkpoint.json")
	cp := &checkpoint{Version: 1, Key: "key", Generation: "gen", Chunks: []chunk{{Name: "../chunk_000.wav", SHA256: strings.Repeat("a", 64)}}}
	if err := saveCheckpoint(file, cp); err != nil {
		t.Fatal(err)
	}
	if _, err := readCheckpoint(file, "key"); err == nil {
		t.Fatal("unsafe checkpoint accepted")
	}
}

func TestLockChildProcess(t *testing.T) {
	dir := os.Getenv("MEDIA_LOCK_TEST_DIR")
	if dir == "" {
		return
	}
	lock, err := lockJob(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.close()
	fmt.Println("locked")
	_, _ = bufio.NewReader(os.Stdin).ReadString('\n')
}

func TestLockExcludesOtherProcesses(t *testing.T) {
	dir := t.TempDir()
	cmd := exec.Command(os.Args[0], "-test.run=^TestLockChildProcess$")
	cmd.Env = append(os.Environ(), "MEDIA_LOCK_TEST_DIR="+dir)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { stdin.Close(); _ = cmd.Wait() }()
	scanner := bufio.NewScanner(stdout)
	if !scanner.Scan() || scanner.Text() != "locked" {
		t.Fatal("child failed to lock")
	}
	if lock, err := lockJob(dir); err == nil {
		lock.close()
		t.Fatal("expected lock contention")
	} else if !strings.Contains(err.Error(), "already running") {
		t.Fatal(err)
	}
}

// Bun is optional. When installed, exercise the legacy SQLite lock in both
// directions against the Go implementation using only a temporary lock file.
func TestBunLockCompatibility(t *testing.T) {
	bun, err := exec.LookPath("bun")
	if err != nil {
		t.Skip("Bun is not installed")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "lock.sqlite")
	script := `import { Database } from "bun:sqlite";
const db = new Database(process.argv[1]);
db.exec("PRAGMA busy_timeout=0; BEGIN EXCLUSIVE;");
console.log("locked");
await new Promise(resolve => process.stdin.once("data", resolve));
db.close();`
	cmd := exec.Command(bun, "-e", script, path)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	scanner := bufio.NewScanner(stdout)
	ready := scanner.Scan() && scanner.Text() == "locked"
	if !ready {
		stdin.Close()
		_ = cmd.Wait()
		t.Fatal("Bun failed to acquire lock")
	}
	if lock, err := lockJob(dir); err == nil {
		lock.close()
		stdin.Close()
		_ = cmd.Wait()
		t.Fatal("Go acquired a lock held by Bun")
	} else if !strings.Contains(err.Error(), "already running") {
		t.Error(err)
	}
	_, _ = stdin.Write([]byte("done"))
	stdin.Close()
	if err := cmd.Wait(); err != nil {
		t.Fatal(err)
	}

	lock, err := lockJob(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.close()
	attempt := `import { Database } from "bun:sqlite";
try {
  const db = new Database(process.argv[1]);
  db.exec("PRAGMA busy_timeout=0; BEGIN EXCLUSIVE;");
  db.close();
  process.exit(1);
} catch (error) {
  if (error.code !== "SQLITE_BUSY") { console.error(error); process.exit(2); }
}`
	out, err := exec.Command(bun, "-e", attempt, path).CombinedOutput()
	if err != nil {
		t.Fatalf("Bun did not observe Go lock: %v: %s", err, out)
	}
}
