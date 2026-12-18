package cli

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/spf13/pflag"
	"golang.org/x/term"
	"transcripts/internal/ai"
	"transcripts/internal/media"
	"transcripts/internal/output"
	"transcripts/internal/retrieval"
	"transcripts/internal/storage"
)

type options struct {
	url, rerun, find, search, remove, topic, file, dir string
	doctor, export, help                               bool
}

func parse(args []string) (options, error) {
	var o options
	f := pflag.NewFlagSet("transcripts", pflag.ContinueOnError)
	f.StringVarP(&o.url, "url", "u", "", "process a YouTube, Vimeo, X or iSpot URL")
	f.StringVarP(&o.rerun, "rerun", "r", "", "replace a session from its source and clear Q&A")
	f.StringVarP(&o.find, "find", "f", "", "find a saved session using meaning and keywords")
	f.StringVar(&o.search, "search", "", "search saved passages locally using SQLite FTS5")
	f.StringVarP(&o.remove, "delete", "d", "", "delete a session and its Q&A by URL")
	f.BoolVar(&o.doctor, "doctor", false, "validate tools, SQLite and OpenAI access")
	f.StringVar(&o.topic, "audit", "", "audit a topic across all sections")
	f.BoolVar(&o.export, "export-transcript", false, "save raw transcript without a model request")
	f.StringVar(&o.file, "transcript-file", "", "use a local UTF-8 file for audit/export")
	f.StringVar(&o.dir, "out-dir", "", "audit/export destination")
	f.BoolVarP(&o.help, "help", "h", false, "show usage")
	if err := f.Parse(args); err != nil {
		return o, err
	}
	if o.help {
		fmt.Println("Usage: transcripts [URL] [options]\n       transcripts eval --content-id ID [--profiles cheap,balanced,quality]\n\nWith no arguments, paste a URL or search saved sessions.\n" + f.FlagUsages())
		return o, nil
	}
	if f.NArg() > 1 || f.NArg() == 1 && f.Changed("url") {
		return o, errors.New("specify a single URL")
	}
	if f.NArg() == 1 {
		o.url = f.Arg(0)
	}
	for k, v := range map[string]string{"url": o.url, "rerun": o.rerun, "find": o.find, "search": o.search, "delete": o.remove, "audit": o.topic, "transcript-file": o.file, "out-dir": o.dir} {
		if f.Changed(k) && strings.TrimSpace(v) == "" {
			return o, fmt.Errorf("--%s requires a nonempty value", k)
		}
	}
	count := 0
	for _, set := range []bool{o.url != "", o.rerun != "", o.find != "", o.search != "", o.remove != "", o.doctor} {
		if set {
			count++
		}
	}
	if count > 1 {
		return o, errors.New("use a single action at a time")
	}
	if o.topic != "" || o.export {
		if o.url == "" {
			return o, errors.New("audit/export requires a URL")
		}
	} else if o.file != "" || o.dir != "" {
		return o, errors.New("--transcript-file and --out-dir require --audit or --export-transcript")
	}
	return o, nil
}

type app struct {
	ctx    context.Context
	cfg    ai.Config
	client *ai.Client
	media  media.Config
	db     *storage.Store
	engine retrieval.Engine
}

func projectDir() string {
	exe, err := os.Executable()
	if err == nil {
		dir := filepath.Dir(exe)
		if filepath.Base(dir) == "bin" {
			dir = filepath.Dir(dir)
		}
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
	}
	return "."
}

func databasePath() string { return storage.ResolvePath(projectDir()) }

func Run(ctx context.Context, args []string) error {
	a := app{ctx: ctx, cfg: ai.LoadConfig(), client: ai.NewClient(os.Getenv("OPENAI_API_KEY")), media: media.ConfigFromEnv()}
	if len(args) > 0 && args[0] == "eval" {
		return a.evaluate(args[1:])
	}
	o, err := parse(args)
	if err != nil || o.help {
		return err
	}
	path := databasePath()
	if o.doctor {
		return a.doctor(path)
	}
	if o.topic != "" || o.export {
		return a.raw(path, o)
	}
	if o.search != "" {
		if _, err := os.Stat(path); os.IsNotExist(err) {
			fmt.Println("No saved transcript database. Save a video session first.")
			return nil
		}
	}
	if o.url != "" || o.rerun != "" || o.remove != "" {
		if _, ok := media.ParseContentInput(cmp.Or(o.url, o.rerun, o.remove)); !ok {
			return invalidURL
		}
	}
	tty := term.IsTerminal(int(os.Stdin.Fd())) && term.IsTerminal(int(os.Stdout.Fd()))
	if !tty && cmp.Or(o.url, o.rerun, o.remove, o.search, o.find) == "" {
		return errors.New("provide a URL or action, or run in an interactive terminal")
	}
	a.db, err = storage.Open(path)
	if err != nil {
		return err
	}
	defer a.db.Close()
	a.engine = retrieval.Engine{DB: a.db, Model: a.cfg.EmbeddingModel, Embed: a.client.Embeddings}
	var s *storage.Session
	switch {
	case o.search != "":
		return a.search(o.search)
	case o.remove != "":
		c, _ := media.ParseContentInput(o.remove)
		return a.delete(c.ContentID)
	case o.find != "":
		s, err = a.engine.Find(ctx, o.find)
	case o.rerun != "":
		s, err = a.process(o.rerun, true)
	case o.url != "":
		s, err = a.process(o.url, false)
	default:
		s, err = a.pick()
		if err == io.EOF {
			return nil
		}
	}
	if err != nil {
		return err
	}
	if s == nil {
		return errors.New("session no longer exists")
	}
	display(s, tty)
	if tty {
		return a.menu(s)
	}
	return nil
}

func canonical(kind, id string) string { return media.CanonicalURL(kind, media.SourceID(kind, id)) }

func (a *app) search(q string) error {
	hits, err := a.db.Search(q, 10, "", false)
	if err != nil {
		return err
	}
	fmt.Printf("Local transcript search: %s\n", q)
	for _, h := range hits {
		title := h.Title
		if title == "" {
			title = h.ContentID
		}
		if h.Author != "" {
			title += " — " + h.Author
		}
		fmt.Printf("\n%s\n%s\nWords %d-%d: %s\n", title, canonical(h.ContentType, h.ContentID), h.StartWord, h.EndWord, h.Excerpt)
	}
	if len(hits) == 0 {
		fmt.Println("No matching passages. Try related words or a broader query.")
	} else {
		fmt.Printf("%d matching passages (up to 10 shown). Word ranges refer to source chunks, not timestamps.\n", len(hits))
	}
	return nil
}

func (a *app) delete(id string) error {
	result, err := a.db.Delete(id)
	if err != nil {
		return err
	}
	if result.ContentChanges == 0 {
		fmt.Println("No entry found for", id)
		return nil
	}
	fmt.Printf("Deleted %s and %d Q&A entries\n", id, result.QAChanges)
	return nil
}

func (a *app) doctor(path string) error {
	checks := a.media.Doctor(a.ctx)
	db, err := storage.OpenReadOnly(path)
	detail := path
	if err == nil {
		var v int
		v, err = db.SchemaVersion()
		db.Close()
		detail += fmt.Sprintf(" (schema %d, read-only)", v)
	} else if _, statErr := os.Stat(path); os.IsNotExist(statErr) {
		err = nil
		detail += " (will be created on first run)"
	}
	if err != nil {
		detail = err.Error()
	}
	checks = append(checks, media.Check{Label: "SQLite", OK: err == nil, Detail: detail})
	key := a.client.APIKey != ""
	checks = append(checks, media.Check{Label: "OpenAI key", OK: key})
	if key {
		ctx, cancel := context.WithTimeout(a.ctx, 20*time.Second)
		defer cancel()
		err = a.client.Models(ctx)
		checks = append(checks, media.Check{Label: "OpenAI access", OK: err == nil})
	}
	ok := true
	for _, c := range checks {
		mark := "✓"
		if !c.OK {
			ok = false
			mark = "✗"
		}
		fmt.Println(mark, c.Label, c.Detail)
	}
	fmt.Printf("Language: %s\nModels: %s summary, %s Q&A\n", a.media.Language, a.cfg.Summary.Model, a.cfg.QA.Model)
	if !ok {
		return errors.New("one or more checks failed")
	}
	return nil
}

func display(s *storage.Session, tty bool) {
	if s.URL == "" {
		s.URL = canonical(s.Type, s.ID)
	}
	if s.Title == "" {
		s.Title = s.ID
	}
	s.Summary = ai.ValidateExactQuotes(s.Summary, s.Transcript)
	width := 88
	if tty {
		if w, _, err := term.GetSize(int(os.Stdout.Fd())); err == nil {
			width = w - 2
		}
	}
	_, noColor := os.LookupEnv("NO_COLOR")
	fmt.Println(output.Terminal(s.Title, s.Summary, width, tty && !noColor))
	if m := s.SummaryMetrics; m != nil {
		v := ai.Metrics{Model: m.Model, InputTokens: int(m.InputTokens), CachedInputTokens: int(m.CachedInputTokens), OutputTokens: int(m.OutputTokens), DurationMS: int(m.DurationMS)}
		if m.CostMicrousd != nil {
			cost := int(*m.CostMicrousd)
			v.EstimatedCostMicrousd = &cost
		}
		fmt.Println("Summary usage:", ai.FormatRequestMetrics(v))
	}
}
