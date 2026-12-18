package media

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

type transcriptionIdentity struct {
	VideoURL    string `json:"videoUrl"`
	Language    string `json:"language"`
	ModelHash   string `json:"modelHash"`
	ToolVersion string `json:"toolVersion"`
	AudioFormat string `json:"audioFormat"`
}

type chunk struct {
	Name   string  `json:"name"`
	SHA256 string  `json:"sha256"`
	Text   *string `json:"text"`
}
type checkpoint struct {
	Version    int     `json:"version"`
	Generation string  `json:"generation"`
	Key        string  `json:"key"`
	Chunks     []chunk `json:"chunks"`
}

type transcriptionJob struct {
	CacheRoot  string
	Identity   transcriptionIdentity
	Prepare    func(downloadDirectory, chunkDirectory string) ([]string, error)
	Transcribe func(chunkPath, workDirectory string, index, total int) (string, error)
	Progress   func(completed, total int)
}

// Transcript stays cached until Acknowledge is called after durable storage.
type Transcript struct {
	Text       string
	directory  string
	key        string
	generation string
}

// Acknowledge removes this generation's cached transcript. A stale
// acknowledgement cannot remove a later generation.
func (t *Transcript) Acknowledge() error {
	if t == nil || t.directory == "" {
		return nil
	}
	lock, err := lockJob(t.directory)
	if err != nil {
		return err
	}
	defer lock.close()
	cpPath := filepath.Join(t.directory, "checkpoint.json")
	cp, err := readCheckpoint(cpPath, t.key)
	if err != nil {
		return err
	}
	if cp == nil || cp.Generation != t.generation {
		return nil
	}
	if err := os.Remove(cpPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	for _, name := range []string{"chunks", "download", "work"} {
		if err := os.RemoveAll(filepath.Join(t.directory, name)); err != nil {
			return err
		}
	}
	return nil
}

func hashFile(file string) (string, error) {
	f, err := os.Open(file)
	if err != nil {
		return "", err
	}
	defer f.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

func identityKey(identity transcriptionIdentity) (string, error) {
	// The field order and escaping match JSON.stringify in the Bun CLI.
	value := struct {
		Version int `json:"version"`
		transcriptionIdentity
	}{1, identity}
	var data bytes.Buffer
	encoder := json.NewEncoder(&data)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return "", err
	}
	sum := sha256.Sum256(bytes.TrimSuffix(data.Bytes(), []byte("\n")))
	return hex.EncodeToString(sum[:]), nil
}

func newGeneration() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16]), nil
}

var chunkName = regexp.MustCompile(`(?i)^chunk_[0-9]+\.[a-z0-9]+$`)
var sha256String = regexp.MustCompile(`^[a-f0-9]{64}$`)

func readCheckpoint(filename, key string) (*checkpoint, error) {
	data, err := os.ReadFile(filename)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var cp checkpoint
	if err := json.Unmarshal(data, &cp); err != nil {
		return nil, fmt.Errorf("invalid transcription checkpoint: %s: %w", filename, err)
	}
	valid := cp.Version == 1 && cp.Key == key && cp.Generation != "" && len(cp.Chunks) > 0
	seen := make(map[string]bool)
	for _, chunk := range cp.Chunks {
		if !chunkName.MatchString(chunk.Name) || !sha256String.MatchString(chunk.SHA256) || seen[chunk.Name] {
			valid = false
		}
		seen[chunk.Name] = true
	}
	if !valid {
		return nil, fmt.Errorf("invalid transcription checkpoint: %s", filename)
	}
	return &cp, nil
}

func saveCheckpoint(filename string, cp *checkpoint) error {
	data, err := json.Marshal(cp)
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(filename), "checkpoint-*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if _, err = f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err = f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	if err = os.Rename(tmp, filename); err != nil {
		return err
	}
	// Persist the rename where directory synchronization is supported.
	if dir, openErr := os.Open(filepath.Dir(filename)); openErr == nil {
		_ = dir.Sync()
		_ = dir.Close()
	}
	return nil
}

func transcribeResumably(job transcriptionJob) (*Transcript, error) {
	key, err := identityKey(job.Identity)
	if err != nil {
		return nil, err
	}
	if err = privateDirectory(job.CacheRoot); err != nil {
		return nil, err
	}
	dir := filepath.Join(job.CacheRoot, key)
	lock, err := lockJob(dir)
	if err != nil {
		return nil, err
	}
	defer lock.close()
	cpPath := filepath.Join(dir, "checkpoint.json")
	chunksDir := filepath.Join(dir, "chunks")
	downloadDir := filepath.Join(dir, "download")
	workDir := filepath.Join(dir, "work")
	defer os.RemoveAll(workDir)
	cp, err := readCheckpoint(cpPath, key)
	if err != nil {
		return nil, err
	}
	if cp == nil {
		if err = privateDirectory(downloadDir); err != nil {
			return nil, err
		}
		if err = os.RemoveAll(chunksDir); err != nil {
			return nil, err
		}
		if err = privateDirectory(chunksDir); err != nil {
			return nil, err
		}
		names, err := job.Prepare(downloadDir, chunksDir)
		if err != nil {
			return nil, err
		}
		seen := make(map[string]bool)
		if len(names) == 0 {
			return nil, errors.New("invalid transcription chunk list")
		}
		for _, name := range names {
			if !chunkName.MatchString(name) || seen[name] {
				return nil, errors.New("invalid transcription chunk list")
			}
			seen[name] = true
		}
		generation, err := newGeneration()
		if err != nil {
			return nil, err
		}
		cp = &checkpoint{Version: 1, Generation: generation, Key: key}
		for _, name := range names {
			hash, err := hashFile(filepath.Join(chunksDir, name))
			if err != nil {
				return nil, err
			}
			cp.Chunks = append(cp.Chunks, chunk{Name: name, SHA256: hash})
		}
		if err = saveCheckpoint(cpPath, cp); err != nil {
			return nil, err
		}
	}
	if err = os.RemoveAll(downloadDir); err != nil {
		return nil, err
	}
	completed := 0
	for _, c := range cp.Chunks {
		if c.Text != nil {
			completed++
		}
	}
	if job.Progress != nil {
		job.Progress(completed, len(cp.Chunks))
	}
	for index := range cp.Chunks {
		c := &cp.Chunks[index]
		chunkPath := filepath.Join(chunksDir, c.Name)
		if c.Text == nil {
			hash, err := hashFile(chunkPath)
			if err != nil {
				return nil, err
			}
			if hash != c.SHA256 {
				return nil, fmt.Errorf("Cached audio chunk changed: %s", c.Name)
			}
			if err = os.RemoveAll(workDir); err != nil {
				return nil, err
			}
			if err = privateDirectory(workDir); err != nil {
				return nil, err
			}
			text, err := job.Transcribe(chunkPath, workDir, index, len(cp.Chunks))
			if err != nil {
				return nil, err
			}
			text = strings.TrimSpace(text)
			c.Text = &text
			if err = saveCheckpoint(cpPath, cp); err != nil {
				return nil, err
			}
			completed++
			if job.Progress != nil {
				job.Progress(completed, len(cp.Chunks))
			}
		}
		if err = os.Remove(chunkPath); err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
	}
	var parts []string
	for _, c := range cp.Chunks {
		if c.Text != nil && *c.Text != "" {
			parts = append(parts, *c.Text)
		}
	}
	text := strings.TrimSpace(strings.Join(parts, "\n\n"))
	if text == "" {
		return nil, errors.New("Whisper returned an empty transcript.")
	}
	return &Transcript{Text: text, directory: dir, key: key, generation: cp.Generation}, nil
}
