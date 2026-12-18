package output

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"html/template"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/ast"
	"github.com/yuin/goldmark/text"
	"transcripts/internal/storage"
)

const note = "Based on the stored transcript. Not independently fact-checked."

//go:embed summary.html
var page string

var (
	heading  = regexp.MustCompile(`^#{1,6}\s+(.+)$`)
	bullet   = regexp.MustCompile(`^(\s*)[-*+]\s+(.+)$`)
	inline   = regexp.MustCompile("\\[([^]]+)\\]\\([^)]+\\)|[*_\x60]+([^*_\x60]+)[*_\x60]+")
	filename = regexp.MustCompile(`[^a-zA-Z0-9]+`)
)

func plain(s string) string { return strings.TrimSpace(inline.ReplaceAllString(s, "$1$2")) }

func Terminal(title, summary string, width int, color bool) string {
	width = max(40, min(width, 120))
	style := func(s, code string) string {
		if color {
			return "\033[" + code + "m" + s + "\033[0m"
		}
		return s
	}
	lines := []string{style(title, "1;37"), style(strings.Repeat("─", min(width, max(40, utf8.RuneCountInString(title)))), "2"), style(note, "2")}
	quotes := false
	for _, line := range strings.Split(strings.TrimSpace(summary), "\n") {
		if h := heading.FindStringSubmatch(line); h != nil {
			name := plain(h[1])
			quotes = strings.EqualFold(name, "Exact Quotes")
			if lines[len(lines)-1] != "" {
				lines = append(lines, "")
			}
			lines = append(lines, style(name, "1;36"), "")
			continue
		}
		if strings.TrimSpace(line) == "" {
			if lines[len(lines)-1] != "" {
				lines = append(lines, "")
			}
			continue
		}
		prefix, continuation := "  ", "  "
		b := bullet.FindStringSubmatch(line)
		if b != nil {
			marker := "• "
			if len(b[1]) >= 2 {
				marker = "◦ "
			}
			prefix = b[1] + "  " + marker
			continuation = b[1] + "    "
			line = b[2]
		}
		add := func(s string) {
			if quotes && b != nil {
				s = style(s, "3")
			}
			lines = append(lines, s)
		}
		buf := ""
		for _, word := range strings.Fields(plain(line)) {
			if buf != "" && utf8.RuneCountInString(prefix+buf+" "+word) > width {
				add(prefix + buf)
				prefix = continuation
				buf = ""
			}
			if buf != "" {
				buf += " "
			}
			buf += word
		}
		if buf != "" {
			add(prefix + buf)
		}
		if b != nil {
			lines = append(lines, "")
		}
	}
	return strings.TrimRight(strings.Join(lines, "\n"), "\n")
}

func web(raw string) bool {
	u, err := url.Parse(raw)
	return err == nil && u.Host != "" && (u.Scheme == "https" || u.Scheme == "http")
}
func HTML(s *storage.Session) ([]byte, error) {
	lines := strings.Split(strings.ReplaceAll(s.Summary, "<", "&lt;"), "\n")
	quotes := false
	for i, line := range lines {
		if h := heading.FindStringSubmatch(line); h != nil {
			quotes = strings.EqualFold(plain(h[1]), "Exact Quotes")
		}
		if b := bullet.FindStringSubmatch(line); quotes && b != nil {
			lines[i] = "> " + b[2]
		}
	}
	source := []byte(strings.Join(lines, "\n"))
	md := goldmark.New()
	doc := md.Parser().Parse(text.NewReader(source))
	// Allow only web links. Discard image destinations even when HTTPS.
	var strip []ast.Node
	ast.Walk(doc, func(n ast.Node, enter bool) (ast.WalkStatus, error) {
		if enter {
			switch v := n.(type) {
			case *ast.Image:
				strip = append(strip, n)
			case *ast.Link:
				if !web(string(v.Destination)) {
					strip = append(strip, n)
				}
			}
		}
		return ast.WalkContinue, nil
	})
	for _, n := range strip {
		p := n.Parent()
		for n.FirstChild() != nil {
			c := n.FirstChild()
			n.RemoveChild(n, c)
			p.InsertBefore(p, n, c)
		}
		p.RemoveChild(p, n)
	}
	var body, out bytes.Buffer
	if err := md.Renderer().Render(&body, source, doc); err != nil {
		return nil, err
	}
	link := s.URL
	if !web(link) {
		link = ""
	}
	tmpl, err := template.New("summary").Parse(page)
	if err != nil {
		return nil, err
	}
	err = tmpl.Execute(&out, struct {
		Title, URL, Note string
		Body             template.HTML
	}{s.Title, link, note, template.HTML(body.String())})
	return out.Bytes(), err
}

func Root(id string) string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".codex", "youtube-transcripts", filepath.Base(id))
}
func Raw(dir, transcript string) (string, error) {
	if err := os.MkdirAll(dir, 0700); err != nil {
		return "", err
	}
	f, err := os.CreateTemp(dir, "transcript-*.txt")
	if err != nil {
		return "", err
	}
	_, err = f.WriteString(transcript)
	return f.Name(), errors.Join(err, f.Close())
}
func Export(s *storage.Session, kind string, rows []storage.QA) (string, error) {
	now := time.Now().UTC()
	name := strings.Trim(filename.ReplaceAllString(s.Title, "_"), "_")
	if name == "" {
		name = "video"
	}
	date := now.Format(time.DateOnly)
	var path string
	var data []byte
	var err error
	switch kind {
	case "txt":
		return Raw(Root(s.ID), s.Transcript)
	case "html", "open":
		data, err = HTML(s)
		path = name[:min(60, len(name))] + "_summary_" + date + ".html"
		if kind == "open" && err == nil {
			var dir string
			dir, err = os.MkdirTemp("", "video-summary-")
			path = filepath.Join(dir, "summary.html")
		}
	case "md", "json":
		if len(rows) == 0 {
			return "", errors.New("no Q&A to export")
		}
		path = name[:min(50, len(name))] + "_qa_" + date + "." + kind
		stamp := now.Format(time.RFC3339Nano)
		qa := make([]map[string]string, 0, len(rows))
		var md strings.Builder
		fmt.Fprintf(&md, "# Q&A Export: %s\n\n*Exported: %s*\n\n", s.Title, stamp)
		for i, r := range rows {
			qa = append(qa, map[string]string{"question": r.Question, "answer": r.Answer, "created_at": r.CreatedAt})
			fmt.Fprintf(&md, "## Question %d\n\n**Q:** %s\n\n**A:** %s\n\n---\n\n", i+1, r.Question, r.Answer)
		}
		if kind == "md" {
			data = []byte(md.String())
		} else {
			data, err = json.MarshalIndent(map[string]any{"title": s.Title, "content_id": s.ID, "exported_at": stamp, "qa": qa}, "", "  ")
		}
	default:
		return "", errors.New("unknown export format")
	}
	if err != nil {
		return "", err
	}
	if err = os.WriteFile(path, data, 0600); err != nil {
		return "", err
	}
	if kind == "open" {
		cmd := "xdg-open"
		if runtime.GOOS == "darwin" {
			cmd = "open"
		}
		if err = exec.Command(cmd, path).Run(); err != nil {
			return path, fmt.Errorf("could not open browser, summary saved to %s: %w", path, err)
		}
	}
	return path, nil
}
