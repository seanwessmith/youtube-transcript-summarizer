package retrieval

import (
	"context"
	"errors"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"transcripts/internal/storage"
)

func fixture(t *testing.T) *storage.Store {
	t.Helper()
	db, err := storage.Open(filepath.Join(t.TempDir(), "test.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}

func TestLocalAndSemantic(t *testing.T) {
	db := fixture(t)
	for _, s := range []storage.Session{
		{ID: "a", Type: "youtube", Title: "Moss", Summary: "forest", Transcript: "moss and water"},
		{ID: "b", Type: "vimeo", Title: "Sky", Summary: "clouds", Transcript: "the sky"},
	} {
		if err := db.Save(s); err != nil {
			t.Fatal(err)
		}
	}
	inputs := 0
	e := Engine{DB: db, Model: "test", Embed: func(_ context.Context, _ string, texts []string) ([][]float64, error) {
		inputs += len(texts)
		out := make([][]float64, len(texts))
		for i, text := range texts {
			out[i] = []float64{1, 0}
			if text == "forest" {
				out[i] = []float64{0, 1}
			}
		}
		return out, nil
	}}
	for range 2 {
		s, err := e.Find(t.Context(), "atmosphere")
		if err != nil || s.ID != "b" {
			t.Fatalf("find: %+v %v", s, err)
		}
	}
	if inputs != 4 {
		t.Fatalf("expected two queries and two summaries, got %d", inputs)
	}
	e.Embed = offline
	s, err := e.Find(t.Context(), "water")
	if err != nil || s.ID != "a" {
		t.Fatalf("offline: %+v %v", s, err)
	}
	if _, err = e.Find(t.Context(), "missing"); err == nil {
		t.Fatal("expected an error")
	}
}

func offline(context.Context, string, []string) ([][]float64, error) {
	return nil, errors.New("offline")
}

func TestChunkFallback(t *testing.T) {
	db := fixture(t)
	e := Engine{DB: db, Model: "test", Embed: offline}
	s := storage.Session{ID: "a", Type: "youtube", Title: "titleOnly", Transcript: strings.Repeat("grass ", 86000) + "moss"}
	if err := db.Save(s); err != nil {
		t.Fatal(err)
	}
	chunks, err := e.Excerpts(t.Context(), &s, "What about moss?")
	if err != nil || len(chunks) != 1 || !strings.Contains(chunks[0].Text, "moss") {
		t.Fatalf("wrong passage %d %v", len(chunks), err)
	}
	if _, err = e.Excerpts(t.Context(), &s, "titleOnly"); err == nil {
		t.Fatal("title matched as evidence")
	}
	n := 0
	e.Embed = func(_ context.Context, _ string, texts []string) ([][]float64, error) {
		if len(texts) > 1 {
			n++
		}
		v := make([][]float64, len(texts))
		for i := range v {
			v[i] = []float64{1}
		}
		return v, nil
	}
	for range 2 {
		chunks, err = e.Excerpts(t.Context(), &s, "moss")
		if err != nil || len(chunks) != 4 || !strings.Contains(chunks[3].Text, "moss") {
			t.Fatalf("hybrid chunks: %d %v", len(chunks), err)
		}
	}
	if n != 1 {
		t.Fatal("chunk embeddings were not reused")
	}
}
func TestRanking(t *testing.T) {
	if got := keywords("What is ＭＯＳＳ? moss OR café", "AND"); got != `"moss" AND "café"` {
		t.Fatal(got)
	}
	if !slices.Equal(fuse([]int{1, 1, 2}, []int{3, 2}), []int{2, 1, 3}) {
		t.Fatal("unexpected rank fusion")
	}
}
