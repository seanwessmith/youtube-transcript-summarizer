package cli

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"transcripts/internal/ai"
	"transcripts/internal/media"
	"transcripts/internal/retrieval"
	"transcripts/internal/storage"
)

func TestFlags(t *testing.T) {
	for _, args := range [][]string{{"--search", ""}, {"--search", "moss", "--delete", "demo"}, {"--out-dir", "dir"}, {"--audit", "topic"}, {"--find", "q", "--url", "video"}, {"--delete", ""}, {"--rerun", "x", "--delete", "y"}} {
		if _, err := parse(args); err == nil {
			t.Errorf("accepted %v", args)
		}
	}
	o, err := parse([]string{"https://vimeo.com/123456", "--audit", "product", "--transcript-file", "source"})
	if err != nil || o.file != "source" || o.topic != "product" {
		t.Fatalf("%+v %v", o, err)
	}
}

func fakeApp(t *testing.T) *app {
	t.Helper()
	tmp := t.TempDir()
	t.Chdir(tmp)
	t.Setenv("HOME", tmp)
	path := filepath.Join(tmp, "db.sqlite")
	t.Setenv("TRANSCRIPTS_DB", path)
	db, err := storage.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	script := filepath.Join(tmp, "yt-dlp")
	err = os.WriteFile(script, []byte(`#!/bin/sh
while [ "$#" -gt 0 ]; do
 case "$1" in
 --dump-single-json) echo '{"subtitles":{"en":[{}]}}'; exit 0 ;;
 -o) printf 'WEBVTT\n\n00:00:00.000 --> 00:00:03.000\nMoss grows in shade.\n' > "$(dirname "$2")/AZdR.en.vtt"; exit 0 ;;
 esac
 shift
done
exit 1
`), 0700)
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Instructions, Input string }
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			w.WriteHeader(400)
			return
		}
		text := "## Main Points\n- Moss grows in shade."
		if strings.Contains(body.Instructions, "Audit a topic") {
			text = `{"findings":[{"point":"Shade","kind":"claim","quotes":["Moss grows in shade."]}]}`
			if strings.Contains(body.Input, "Proposed findings") {
				text = `{"keep":[0],"findings":[]}`
			}
		} else if strings.Contains(body.Input, "Question:") {
			text = "In shade."
		}
		json.NewEncoder(w).Encode(map[string]any{"output_text": text, "usage": map[string]int{"input_tokens": 10, "output_tokens": 4}})
	}))
	t.Cleanup(server.Close)
	c := ai.NewClient("mock")
	c.BaseURL = server.URL
	return &app{ctx: t.Context(), cfg: ai.ConfigFromEnv(func(string) string { return "" }), client: c, media: media.Config{Language: "en", YTDLP: script}, db: db, engine: retrieval.Engine{DB: db}}
}

func TestSessionLifecycle(t *testing.T) {
	a := fakeApp(t)
	const url = "https://www.ispot.tv/ad/AZdR/fixture"
	s, err := a.process(url, false)
	if err != nil {
		t.Fatal(err)
	}
	if s.ID != "ispot:AZdR" || s.Transcript != "Moss grows in shade." || s.SummaryMetrics.InputTokens != 10 {
		t.Fatalf("%+v", s)
	}
	if err = a.question(s, "Where?", false); err != nil {
		t.Fatal(err)
	}
	if err = a.question(s, "Moss", true); err != nil {
		t.Fatal(err)
	}
	rows, err := a.db.ListQA(s.ID)
	if err != nil || len(rows) != 2 || rows[0].Answer != "In shade." || !strings.Contains(rows[1].Answer, "Shade") {
		t.Fatalf("%+v %v", rows, err)
	}
	if err = a.evaluate([]string{"--content-id", s.ID, "--profiles", "cheap,cheap"}); err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob("eval-results/*")
	if len(files) != 2 {
		t.Fatal(files)
	}
	a.client.APIKey = ""
	if _, err = a.process(url, false); err != nil {
		t.Fatal("reopening must be offline", err)
	}
	if _, err = a.process(url, true); err == nil {
		t.Fatal("expected rerun failure")
	}
	if rows, err = a.db.ListQA(s.ID); err != nil || len(rows) != 2 {
		t.Fatal("failed rerun erased history")
	}
	a.client.APIKey = "mock"
	if _, err = a.process(url, true); err != nil {
		t.Fatal(err)
	}
	if rows, err = a.db.ListQA(s.ID); err != nil || len(rows) != 0 {
		t.Fatal("rerun failed to invalidate history")
	}
	if err = a.delete(s.ID); err != nil {
		t.Fatal(err)
	}
	if got, err := a.db.Get(s.ID); err != nil || got != nil {
		t.Fatal("delete failed")
	}
}

func TestRawBeforeFailedAudit(t *testing.T) {
	a := fakeApp(t)
	a.client.APIKey = ""
	if err := os.WriteFile("source", []byte("raw transcript"), 0600); err != nil {
		t.Fatal(err)
	}
	err := a.raw(databasePath(), options{url: "https://vimeo.com/123456", file: "source", topic: "test", dir: "output"})
	if err == nil {
		t.Fatal("audit succeeded without key")
	}
	files, _ := filepath.Glob("output/*.txt")
	if len(files) != 1 {
		t.Fatal(files)
	}
	b, err := os.ReadFile(files[0])
	if err != nil || string(b) != "raw transcript" {
		t.Fatal(fmt.Sprint(err), string(b))
	}
	if rows, err := a.db.List(); err != nil || len(rows) != 0 {
		t.Fatal("audit modified database")
	}
}
