package storage

import (
	"database/sql"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func openTestStore(t *testing.T) (*Store, string) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "transcripts.sqlite")
	s, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s, p
}
func mustSave(t *testing.T, s *Store, session Session) {
	t.Helper()
	if err := s.Save(session); err != nil {
		t.Fatal(err)
	}
}
func TestSessionLifecycleAndCaches(t *testing.T) {
	s, _ := openTestStore(t)
	cost := int64(123)
	metrics := &Metrics{Model: "test", InputTokens: 20, CachedInputTokens: 3, OutputTokens: 4, DurationMS: 50, CostMicrousd: &cost}
	mustSave(t, s, Session{ID: "youtube:abc", Type: "youtube", Title: "Synthetic", Transcript: "moss grows here", Summary: "summary", SummaryMetrics: metrics})
	got, err := s.Get("youtube:abc")
	if err != nil || got == nil || got.Transcript != "moss grows here" || got.SummaryMetrics == nil || *got.SummaryMetrics.CostMicrousd != cost {
		t.Fatalf("get: %+v %v", got, err)
	}
	if err = s.AddQA(QA{ContentID: got.ID, Question: "why?", Answer: "because", Metrics: metrics}); err != nil {
		t.Fatal(err)
	}
	if err = s.Insert(Session{ID: got.ID, Type: got.Type, Transcript: "replacement"}); err == nil {
		t.Fatal("duplicate insert succeeded")
	}
	if unchanged, err := s.Get(got.ID); err != nil || unchanged.Transcript != "moss grows here" {
		t.Fatalf("duplicate insert changed session: %+v %v", unchanged, err)
	}
	qa, err := s.ListQA(got.ID)
	if err != nil || len(qa) != 1 || qa[0].Metrics.InputTokens != 20 {
		t.Fatalf("qa: %+v %v", qa, err)
	}
	if err = s.PutContentEmbedding(got.ID, "find_summary", "model", "summary", []float64{1, 2}); err != nil {
		t.Fatal(err)
	}
	source, embedding, found, err := s.GetContentEmbedding(got.ID, "find_summary", "model")
	if err != nil || !found || source != "summary" || len(embedding) != 2 {
		t.Fatalf("embedding %v %v %v %v", source, embedding, found, err)
	}
	chunks := []ChunkEmbedding{{Index: 0, StartWord: 0, EndWord: 3, Text: "moss grows here", Embedding: []float64{3, 4}}}
	if err = s.PutChunkEmbeddings(got.ID, "model", chunks); err != nil {
		t.Fatal(err)
	}
	if entries, err := s.GetChunkEmbeddings(got.ID, "model"); err != nil || len(entries) != 1 || entries[0].Embedding[0] != 3 {
		t.Fatalf("chunks: %v %v", entries, err)
	}
	if err = s.PutChunkEmbeddings(got.ID, "model", []ChunkEmbedding{{Embedding: []float64{math.NaN()}}}); err == nil {
		t.Fatal("expected invalid embedding error")
	}
	if entries, err := s.GetChunkEmbeddings(got.ID, "model"); err != nil || len(entries) != 1 {
		t.Fatalf("rollback: %v %v", entries, err)
	}
	mustSave(t, s, Session{ID: got.ID, Type: got.Type, Title: "Changed", Transcript: "new source"})
	if qa, err = s.ListQA(got.ID); err != nil || len(qa) != 0 {
		t.Fatalf("cleared qa: %v %v", qa, err)
	}
	if _, _, found, err = s.GetContentEmbedding(got.ID, "find_summary", "model"); err != nil || found {
		t.Fatalf("uncleared embedding: %v %v", found, err)
	}
	if err = s.AddQA(QA{ContentID: got.ID, Question: "q", Answer: "a"}); err != nil {
		t.Fatal(err)
	}
	deleted, err := s.Delete(got.ID)
	if err != nil || deleted.QAChanges != 1 || deleted.ContentChanges != 1 {
		t.Fatalf("delete: %+v %v", deleted, err)
	}
	if got, err = s.Get(got.ID); err != nil || got != nil {
		t.Fatalf("deleted get: %v %v", got, err)
	}
}
func TestSearchIndexAndReadOnly(t *testing.T) {
	s, p := openTestStore(t)
	words := strings.Repeat("filler ", 399) + "moss substrate " + strings.Repeat("other ", 100)
	mustSave(t, s, Session{ID: "a", Type: "youtube", Title: "Forest", Author: "Botanist", Transcript: words})
	mustSave(t, s, Session{ID: "b", Type: "vimeo", Title: "Moss title", Transcript: "ocean waves"})
	hits, err := s.Search("moss", 10, "", false)
	if err != nil || len(hits) < 2 {
		t.Fatalf("search: %+v %v", hits, err)
	}
	hits, err = s.Search("moss", 10, "", true)
	if err != nil || len(hits) != 2 || hits[0].ContentID != "a" || (hits[0].StartWord+hits[1].StartWord != 342) {
		t.Fatalf("text search: %+v %v", hits, err)
	}
	mustSave(t, s, Session{ID: "a", Type: "youtube", Title: "Forest", Transcript: "lichen grows"})
	hits, err = s.Search("moss", 10, "", true)
	if err != nil || len(hits) != 0 {
		t.Fatalf("invalidation: %+v %v", hits, err)
	}
	ro, err := OpenReadOnly(p)
	if err != nil {
		t.Fatal(err)
	}
	defer ro.Close()
	hits, err = ro.Search("lichen", 10, "", true)
	if err != nil || len(hits) != 1 {
		t.Fatalf("readonly search: %+v %v", hits, err)
	}
	if err = ro.Save(Session{ID: "x", Type: "x"}); err == nil {
		t.Fatal("readonly save succeeded")
	}
	if _, err = s.Search("\"", 10, "", false); err == nil {
		t.Fatal("invalid FTS query succeeded")
	}
	if _, err = s.Delete("a"); err != nil {
		t.Fatal(err)
	}
	hits, err = s.Search("lichen", 10, "", true)
	if err != nil || len(hits) != 0 {
		t.Fatalf("delete invalidation: %+v %v", hits, err)
	}
}
func TestMigrationBackupAndLegacyEncoding(t *testing.T) {
	p := filepath.Join(t.TempDir(), "legacy.sqlite")
	db, err := sql.Open("sqlite", p)
	if err != nil {
		t.Fatal(err)
	}
	_, err = db.Exec(`CREATE TABLE content(content_id TEXT PRIMARY KEY,content_type TEXT NOT NULL,title TEXT,author TEXT,audio_url TEXT,transcript BLOB,summary TEXT,created_at DATETIME DEFAULT CURRENT_TIMESTAMP);
	CREATE TABLE qa(id INTEGER PRIMARY KEY AUTOINCREMENT,content_id TEXT NOT NULL,question TEXT NOT NULL,answer TEXT NOT NULL,created_at DATETIME DEFAULT CURRENT_TIMESTAMP);
	INSERT INTO content(content_id,content_type,transcript,summary) VALUES('legacy','youtube','plain text','original'); PRAGMA user_version=1;`)
	if err != nil {
		t.Fatal(err)
	}
	db.Close()
	s, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	version, err := s.SchemaVersion()
	if err != nil || version != 3 {
		t.Fatalf("version %d %v", version, err)
	}
	v, err := s.Get("legacy")
	if err != nil || v.Transcript != "plain text" || v.Summary != "original" {
		t.Fatalf("legacy: %+v %v", v, err)
	}
	files, err := os.ReadDir(filepath.Join(filepath.Dir(p), "db_backups"))
	if err != nil || len(files) != 1 {
		t.Fatalf("backups: %v %v", files, err)
	}
	backup := filepath.Join(filepath.Dir(p), "db_backups", files[0].Name())
	info, err := os.Stat(backup)
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatalf("backup permissions: %v %v", info, err)
	}
	b, err := OpenReadOnly(backup)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	version, err = b.SchemaVersion()
	if err != nil || version != 1 {
		t.Fatalf("backup version: %d %v", version, err)
	}
	data, err := EncodeTranscript("Unicode café 世界")
	if err != nil || DecodeTranscript(data) != "Unicode café 世界" {
		t.Fatalf("gzip: %v", err)
	}
}
func TestRejectFutureSchema(t *testing.T) {
	p := filepath.Join(t.TempDir(), "future.sqlite")
	db, err := sql.Open("sqlite", p)
	if err != nil {
		t.Fatal(err)
	}
	_, err = db.Exec("PRAGMA user_version=999")
	db.Close()
	if err != nil {
		t.Fatal(err)
	}
	if s, err := OpenReadOnly(p); err == nil {
		s.Close()
		t.Fatal("future schema accepted")
	}
	if s, err := Open(p); err == nil {
		s.Close()
		t.Fatal("future schema accepted")
	}
}

func TestBackupIncludesWALAndPrunesBunNames(t *testing.T) {
	s, p := openTestStore(t)
	if _, err := s.db.Exec("PRAGMA journal_mode=WAL"); err != nil {
		t.Fatal(err)
	}
	mustSave(t, s, Session{ID: "wal", Type: "youtube", Transcript: "committed"})
	reader, err := sql.Open("sqlite", p)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	tx, err := reader.Begin()
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback()
	var count int
	if err = tx.QueryRow("SELECT count(*) FROM content").Scan(&count); err != nil {
		t.Fatal(err)
	}
	mustSave(t, s, Session{ID: "later", Type: "youtube", Transcript: "in WAL"})
	dir := filepath.Join(filepath.Dir(p), "db_backups")
	if err = os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 12; i++ {
		name := fmt.Sprintf("transcripts.2020-01-%02dT00-00-00-000Z.00000000-0000-4000-8000-000000000000.sqlite", i+1)
		if err = os.WriteFile(filepath.Join(dir, name), []byte("old"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err = s.backup(); err != nil {
		t.Fatal(err)
	}
	files, err := os.ReadDir(dir)
	if err != nil || len(files) != 10 {
		t.Fatalf("prune: %v %v", files, err)
	}
	var newest string
	for _, f := range files {
		if f.Name() > newest {
			newest = f.Name()
		}
	}
	backup, err := OpenReadOnly(filepath.Join(dir, newest))
	if err != nil {
		t.Fatal(err)
	}
	defer backup.Close()
	got, err := backup.Get("later")
	if err != nil || got == nil || got.Transcript != "in WAL" {
		t.Fatalf("WAL snapshot: %+v %v", got, err)
	}
}
