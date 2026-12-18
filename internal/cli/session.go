package cli

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"transcripts/internal/ai"
	"transcripts/internal/media"
	"transcripts/internal/output"
	"transcripts/internal/storage"
)

var invalidURL = errors.New("provide a valid YouTube, Vimeo, X or iSpot URL")

func metrics(m ai.Metrics) *storage.Metrics {
	out := &storage.Metrics{Model: m.Model, InputTokens: int64(m.InputTokens), CachedInputTokens: int64(m.CachedInputTokens), OutputTokens: int64(m.OutputTokens), DurationMS: int64(m.DurationMS)}
	if m.EstimatedCostMicrousd != nil {
		cost := int64(*m.EstimatedCostMicrousd)
		out.CostMicrousd = &cost
	}
	return out
}

func (a *app) acquire(c media.Content, url string) (*storage.Session, *media.Transcript, error) {
	ctx, cancel := context.WithCancel(a.ctx)
	defer cancel()
	title := make(chan string, 1)
	go func() { title <- a.media.FetchTitle(ctx, c) }()
	src := media.FetchableURL(url, c)
	text, err := a.media.FetchCaptions(ctx, src, c.SourceID)
	if err != nil {
		return nil, nil, err
	}
	var resume *media.Transcript
	if text == "" {
		resume, err = a.media.Transcribe(ctx, src, func(done, total int) { fmt.Fprintf(os.Stderr, "Transcribed %d/%d\n", done, total) })
		if err != nil {
			return nil, nil, err
		}
		text = resume.Text
	}
	if strings.TrimSpace(text) == "" {
		return nil, nil, errors.New("the transcript is empty")
	}
	return &storage.Session{ID: c.ContentID, Type: c.ContentType, URL: src, Transcript: text, Title: <-title}, resume, nil
}

func acknowledge(resume *media.Transcript) {
	if resume != nil {
		if err := resume.Acknowledge(); err != nil {
			fmt.Fprintln(os.Stderr, "Saved transcript, but could not remove the resume cache:", err)
		}
	}
}

func (a *app) process(url string, force bool) (*storage.Session, error) {
	c, ok := media.ParseContentInput(url)
	if !ok {
		return nil, invalidURL
	}
	if !force {
		s, err := a.db.Get(c.ContentID)
		if err != nil || s != nil {
			return s, err
		}
	}
	if a.client.APIKey == "" {
		return nil, errors.New("OPENAI_API_KEY is required for a new summary")
	}
	s, resume, err := a.acquire(c, url)
	if err != nil {
		return nil, err
	}
	fmt.Fprintln(os.Stderr, "Summarizing with", a.cfg.Summary.Model)
	result, err := ai.Summarize(a.ctx, s.Transcript, a.cfg.Summary, a.client.Complete, ai.SummaryChunkConcurrency())
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(result.Text) == "" {
		return nil, errors.New("empty summary, original session preserved")
	}
	s.Summary = result.Text
	s.SummaryMetrics = metrics(result.Metrics)
	if force {
		err = a.db.Save(*s)
	} else {
		err = a.db.Insert(*s)
	}
	if err != nil {
		return nil, err
	}
	acknowledge(resume)
	return s, nil
}

func saved(path, id string) (*storage.Session, error) {
	if _, err := os.Stat(path); os.IsNotExist(err) {
		return nil, nil
	}
	db, err := storage.OpenReadOnly(path)
	if err != nil {
		return nil, err
	}
	defer db.Close()
	return db.Get(id)
}

func (a *app) raw(path string, o options) error {
	c, ok := media.ParseContentInput(o.url)
	if !ok {
		return invalidURL
	}
	s, err := saved(path, c.ContentID)
	if err != nil {
		return err
	}
	var resume *media.Transcript
	if o.file != "" {
		b, err := os.ReadFile(o.file)
		if err != nil {
			return err
		}
		if !utf8.Valid(b) {
			return errors.New("expected UTF-8 transcript")
		}
		if s == nil {
			s = &storage.Session{ID: c.ContentID, Type: c.ContentType, URL: c.CanonicalURL, Title: c.ContentID}
		}
		s.Transcript = string(b)
	} else if s == nil || s.Transcript == "" {
		s, resume, err = a.acquire(c, o.url)
		if err != nil {
			return err
		}
	}
	if strings.TrimSpace(s.Transcript) == "" {
		return errors.New("the transcript is empty")
	}
	if o.dir == "" {
		o.dir = output.Root(s.ID)
	}
	filename, err := output.Raw(o.dir, s.Transcript)
	if err != nil {
		return err
	}
	acknowledge(resume)
	fmt.Println("Transcript saved:", filename)
	if o.topic != "" {
		s.URL = c.CanonicalURL
		_, err = a.audit(s, o.topic, o.dir)
	}
	return err
}

func (a *app) audit(s *storage.Session, topic, root string) (ai.CompletionResult, error) {
	audit, err := ai.AuditTopic(a.ctx, s.Transcript, topic, ai.AuditSource{ID: s.ID, Title: s.Title, URL: s.URL},
		func(ctx context.Context, instructions, input string) (ai.CompletionResult, error) {
			return a.client.Complete(ctx, a.cfg.QA, instructions, input)
		}, func(section, total, pass int) {
			fmt.Fprintf(os.Stderr, "Auditing section %d/%d, pass %d/2\n", section, total, pass)
		})
	if err != nil {
		return ai.CompletionResult{}, err
	}
	dir, err := ai.SaveTopicAudit(audit, s.Transcript, filepath.Join(root, "audits"))
	if err != nil {
		return ai.CompletionResult{}, err
	}
	text := ai.RenderTopicAudit(audit)
	fmt.Printf("%s\nAudit usage: %s\nSaved audit and source: %s\n", text, ai.FormatRequestMetrics(audit.Metrics), dir)
	return ai.CompletionResult{Text: text, Metrics: audit.Metrics}, nil
}

func (a *app) question(s *storage.Session, q string, audit bool) error {
	var answer ai.CompletionResult
	var err error
	if audit {
		answer, err = a.audit(s, q, output.Root(s.ID))
		q = "Topic audit: " + q
	} else {
		excerpts, e := a.engine.Excerpts(a.ctx, s, q)
		if e != nil {
			return e
		}
		answer, err = ai.Answer(a.ctx, q, s.Transcript, a.cfg.QA, excerpts, a.client.Complete)
		if err == nil {
			fmt.Printf("Answer: %s\nQ&A usage: %s\n", answer.Text, ai.FormatRequestMetrics(answer.Metrics))
		}
	}
	if err != nil {
		return err
	}
	return a.db.AddQA(storage.QA{ContentID: s.ID, Question: q, Answer: answer.Text, Metrics: metrics(answer.Metrics)})
}
