package output

import (
	"os"
	"strings"
	"testing"
	"transcripts/internal/storage"
)

func TestRender(t *testing.T) {
	s := storage.Session{Title: "Odyssey <script>", URL: "https://example.com/", Summary: "## Main Points\n- A *long* journey\n  - A detail\n\n## Exact Quotes\n- <unsafe>\n\n[Unsafe](javascript:alert(1)) ![tracker](https://tracker.example)"}
	data, err := HTML(&s)
	if err != nil {
		t.Fatal(err)
	}
	html := string(data)
	for _, fragment := range []string{"Content-Security-Policy", "<blockquote>", "&lt;unsafe", "<em>long</em>", `href="https://example.com/"`, "<ul>", "<link rel=\"icon\""} {
		if !strings.Contains(html, fragment) {
			t.Errorf("missing %q", fragment)
		}
	}
	for _, fragment := range []string{"<script>", "javascript:", "tracker.example"} {
		if strings.Contains(html, fragment) {
			t.Errorf("unsafe %q", fragment)
		}
	}
	txt := Terminal("Title", s.Summary, 48, false)
	for _, fragment := range []string{"• A long journey", "◦ A detail", "Exact Quotes"} {
		if !strings.Contains(txt, fragment) {
			t.Error(txt)
		}
	}
}
func TestExports(t *testing.T) {
	t.Chdir(t.TempDir())
	t.Setenv("HOME", t.TempDir())
	s := storage.Session{ID: "abc", Title: "../test", Transcript: "original"}
	for _, kind := range []string{"md", "json", "html", "txt"} {
		path, err := Export(&s, kind, []storage.QA{{Question: "why", Answer: "because"}})
		if err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(path)
		if err != nil || len(b) == 0 {
			t.Error(path, err)
		}
		if kind == "txt" && string(b) != "original" {
			t.Fatal("modified source")
		}
	}
}
