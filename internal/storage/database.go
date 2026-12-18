package storage

import (
	"compress/gzip"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

const SchemaVersion = 3
const maxBackups = 10

type Store struct {
	db       *sql.DB
	path     string
	readOnly bool
}

// ResolvePath follows the Bun application's search order. An explicit setting
// is used even if it does not yet exist.
func ResolvePath(projectDir string) string {
	absolute := func(p string) string {
		v, err := filepath.Abs(p)
		if err != nil {
			return p
		}
		return v
	}
	if p := strings.TrimSpace(os.Getenv("TRANSCRIPTS_DB")); p != "" {
		return absolute(p)
	}
	cwd, _ := os.Getwd()
	home, _ := os.UserHomeDir()
	candidates := []string{filepath.Join(cwd, "transcripts.sqlite"), filepath.Join(projectDir, "transcripts.sqlite")}
	if home != "" {
		candidates = append(candidates, filepath.Join(home, "transcripts.sqlite"), filepath.Join(home, "Documents", "transcripts.sqlite"))
	}
	first := ""
	seen := map[string]bool{}
	for _, candidate := range candidates {
		p := absolute(candidate)
		if seen[p] {
			continue
		}
		seen[p] = true
		if _, err := os.Stat(p); err != nil {
			continue
		}
		if first == "" {
			first = p
		}
		s, err := OpenReadOnly(p)
		if err != nil {
			continue
		}
		var n int
		err = s.db.QueryRow("SELECT count(*) FROM content").Scan(&n)
		s.Close()
		if err == nil && n > 0 {
			return p
		}
	}
	if first != "" {
		return first
	}
	return absolute(filepath.Join(projectDir, "transcripts.sqlite"))
}

func connect(path string, readOnly bool) (*Store, error) {
	absolute, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	u := url.URL{Scheme: "file", Path: absolute}
	q := u.Query()
	if readOnly {
		q.Set("mode", "ro")
	} else {
		q.Set("mode", "rwc")
	}
	q.Add("_pragma", "foreign_keys(1)")
	q.Add("_pragma", "busy_timeout(5000)")
	u.RawQuery = q.Encode()
	db, err := sql.Open("sqlite", u.String())
	if err != nil {
		return nil, err
	}
	// One connection also keeps read-only search's temporary index local.
	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)
	if err = db.Ping(); err != nil {
		db.Close()
		return nil, err
	}
	return &Store{db: db, path: absolute, readOnly: readOnly}, nil
}

func Open(path string) (*Store, error) {
	if path == "" {
		return nil, errors.New("database path is empty")
	}
	absolute, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	info, statErr := os.Stat(absolute)
	if statErr != nil && !os.IsNotExist(statErr) {
		return nil, statErr
	}
	existing := statErr == nil && info.Size() > 0
	if err = os.MkdirAll(filepath.Dir(absolute), 0700); err != nil {
		return nil, err
	}
	s, err := connect(absolute, false)
	if err != nil {
		return nil, err
	}
	if existing {
		if err = s.backup(); err != nil {
			s.Close()
			return nil, fmt.Errorf("back up database: %w", err)
		}
	}
	if err = s.migrate(); err != nil {
		s.Close()
		return nil, fmt.Errorf("migrate database: %w", err)
	}
	return s, nil
}

// OpenReadOnly never migrates or backs up the source database.
func OpenReadOnly(path string) (*Store, error) {
	if path == "" {
		return nil, errors.New("database path is empty")
	}
	s, err := connect(path, true)
	if err != nil {
		return nil, err
	}
	version, err := s.SchemaVersion()
	if err != nil || version > SchemaVersion {
		s.Close()
		if err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("database schema version %d is newer than supported version %d", version, SchemaVersion)
	}
	return s, nil
}

func (s *Store) Close() error { return s.db.Close() }

func (s *Store) SchemaVersion() (int, error) {
	var version int
	err := s.db.QueryRow("PRAGMA user_version").Scan(&version)
	return version, err
}

func (s *Store) backup() error {
	dir := filepath.Join(filepath.Dir(s.path), "db_backups")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	ext := filepath.Ext(s.path)
	base := strings.TrimSuffix(filepath.Base(s.path), ext)
	if ext == "" {
		ext = ".sqlite"
	}
	var random [16]byte
	if _, err := rand.Read(random[:]); err != nil {
		return err
	}
	random[6] = (random[6] & 0x0f) | 0x40
	random[8] = (random[8] & 0x3f) | 0x80
	id := hex.EncodeToString(random[:])
	id = id[:8] + "-" + id[8:12] + "-" + id[12:16] + "-" + id[16:20] + "-" + id[20:]
	stamp := strings.ReplaceAll(time.Now().UTC().Format("2006-01-02T15-04-05.000Z"), ".", "-")
	target := filepath.Join(dir, base+"."+stamp+"."+id+ext)
	partial := target + ".partial"
	defer os.Remove(partial)
	// VACUUM INTO reads a consistent snapshot, including committed WAL frames.
	if _, err := s.db.Exec("VACUUM INTO ?", partial); err != nil {
		return err
	}
	if err := os.Chmod(partial, 0600); err != nil {
		return err
	}
	f, err := os.Open(partial)
	if err != nil {
		return err
	}
	err = f.Sync()
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if err = os.Rename(partial, target); err != nil {
		return err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	// Only prune snapshots generated by this app. A manual backup may share the prefix.
	pattern := regexp.MustCompile("^" + regexp.QuoteMeta(base) + `\.\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d{3}Z\.[a-f0-9-]{36}` + regexp.QuoteMeta(ext) + "$")
	var backups []string
	for _, e := range entries {
		if e.Type().IsRegular() && pattern.MatchString(e.Name()) {
			backups = append(backups, e.Name())
		}
	}
	sort.Sort(sort.Reverse(sort.StringSlice(backups)))
	for _, name := range backups[min(len(backups), maxBackups):] {
		if err = os.Remove(filepath.Join(dir, name)); err != nil && !os.IsNotExist(err) {
			return err
		}
	}
	return nil
}

func (s *Store) migrate() error {
	version, err := s.SchemaVersion()
	if err != nil {
		return err
	}
	if version > SchemaVersion {
		return fmt.Errorf("database schema version %d is newer than supported version %d", version, SchemaVersion)
	}
	for _, migration := range []struct {
		version int
		sql     string
	}{
		{1, `
CREATE TABLE IF NOT EXISTS content (
 content_id TEXT PRIMARY KEY, content_type TEXT NOT NULL, title TEXT, author TEXT,
 audio_url TEXT, transcript BLOB, summary TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS qa (
 id INTEGER PRIMARY KEY AUTOINCREMENT, content_id TEXT NOT NULL, question TEXT NOT NULL,
 answer TEXT NOT NULL, created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY (content_id) REFERENCES content(content_id)
);
CREATE TABLE IF NOT EXISTS content_embeddings (
 content_id TEXT NOT NULL, embedding_kind TEXT NOT NULL, model TEXT NOT NULL,
 source_text TEXT NOT NULL, embedding TEXT NOT NULL, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
 PRIMARY KEY (content_id, embedding_kind, model), FOREIGN KEY (content_id) REFERENCES content(content_id)
);
CREATE TABLE IF NOT EXISTS transcript_chunk_embeddings (
 content_id TEXT NOT NULL, model TEXT NOT NULL, chunk_index INTEGER NOT NULL,
 start_word INTEGER NOT NULL, end_word INTEGER NOT NULL, text TEXT NOT NULL,
 embedding TEXT NOT NULL, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
 PRIMARY KEY (content_id, model, chunk_index), FOREIGN KEY (content_id) REFERENCES content(content_id)
);
CREATE INDEX IF NOT EXISTS idx_content_type_created_at ON content (content_type, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_qa_content_created_at ON qa (content_id, created_at DESC);
`},
		{2, `
ALTER TABLE content ADD COLUMN summary_model TEXT;
ALTER TABLE content ADD COLUMN summary_input_tokens INTEGER;
ALTER TABLE content ADD COLUMN summary_cached_input_tokens INTEGER;
ALTER TABLE content ADD COLUMN summary_output_tokens INTEGER;
ALTER TABLE content ADD COLUMN summary_duration_ms INTEGER;
ALTER TABLE content ADD COLUMN summary_cost_microusd INTEGER;
ALTER TABLE qa ADD COLUMN model TEXT;
ALTER TABLE qa ADD COLUMN input_tokens INTEGER;
ALTER TABLE qa ADD COLUMN cached_input_tokens INTEGER;
ALTER TABLE qa ADD COLUMN output_tokens INTEGER;
ALTER TABLE qa ADD COLUMN duration_ms INTEGER;
ALTER TABLE qa ADD COLUMN cost_microusd INTEGER;
`},
		{3, `
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_search USING fts5(
 content_id UNINDEXED, chunk_index UNINDEXED, start_word UNINDEXED, end_word UNINDEXED,
 title, author, text, tokenize = 'unicode61'
);
CREATE TABLE IF NOT EXISTS transcript_search_indexed (content_id TEXT PRIMARY KEY);
CREATE TRIGGER IF NOT EXISTS transcript_search_delete AFTER DELETE ON content BEGIN
 DELETE FROM transcript_search WHERE content_id = old.content_id;
 DELETE FROM transcript_search_indexed WHERE content_id = old.content_id;
END;
CREATE TRIGGER IF NOT EXISTS transcript_search_update
AFTER UPDATE OF transcript, title, author, content_id ON content BEGIN
 DELETE FROM transcript_search WHERE content_id = old.content_id;
 DELETE FROM transcript_search_indexed WHERE content_id = old.content_id;
END;
`},
	} {
		if migration.version <= version {
			continue
		}
		tx, err := s.db.Begin()
		if err != nil {
			return err
		}
		if _, err = tx.Exec(migration.sql); err == nil {
			_, err = tx.Exec(fmt.Sprintf("PRAGMA user_version = %d", migration.version))
		}
		if err != nil {
			tx.Rollback()
			return err
		}
		if err = tx.Commit(); err != nil {
			return err
		}
	}
	return nil
}

func EncodeTranscript(text string) ([]byte, error) {
	var b strings.Builder
	w := gzip.NewWriter(&b)
	if _, err := io.WriteString(w, text); err != nil {
		return nil, err
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	return []byte(b.String()), nil
}

func DecodeTranscript(raw any) string {
	var data []byte
	switch v := raw.(type) {
	case nil:
		return ""
	case string:
		return v
	case []byte:
		data = v
	default:
		return fmt.Sprint(v)
	}
	if len(data) >= 2 && data[0] == 0x1f && data[1] == 0x8b {
		if r, err := gzip.NewReader(strings.NewReader(string(data))); err == nil {
			decoded, readErr := io.ReadAll(r)
			r.Close()
			if readErr == nil {
				return string(decoded)
			}
		}
	}
	return string(data)
}
