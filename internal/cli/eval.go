package cli

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/spf13/pflag"
	"transcripts/internal/ai"
)

type check struct {
	Value  string `json:"value"`
	Passed bool   `json:"passed"`
}

func checks(text string, values []string, forbid, exact bool) []check {
	out := make([]check, 0, len(values))
	if !exact {
		text = strings.ToLower(text)
	}
	for _, v := range values {
		needle := v
		if !exact {
			needle = strings.ToLower(v)
		}
		out = append(out, check{v, strings.Contains(text, needle) != forbid})
	}
	return out
}

func (a *app) evaluate(args []string) error {
	flags := pflag.NewFlagSet("eval", pflag.ContinueOnError)
	id := flags.String("content-id", "", "saved session ID (required)")
	profiles := flags.String("profiles", "cheap,balanced,quality", "comma-separated profiles")
	fixture := flags.String("fixture", "", "JSON file with required and forbidden strings")
	help := flags.BoolP("help", "h", false, "show usage")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *help {
		fmt.Println("Usage: transcripts eval --content-id ID [options]\nMakes paid OpenAI API requests.\n" + flags.FlagUsages())
		return nil
	}
	if strings.TrimSpace(*id) == "" || flags.NArg() > 0 {
		return errors.New("eval requires --content-id and no positional arguments")
	}
	var names []string
	for _, name := range strings.Split(*profiles, ",") {
		name = strings.TrimSpace(name)
		switch name {
		case "cheap", "balanced", "quality":
		default:
			return errors.New("profiles must be cheap, balanced or quality")
		}
		if !slices.Contains(names, name) {
			names = append(names, name)
		}
	}
	var terms struct{ Required, Forbidden []string }
	if *fixture != "" {
		b, err := os.ReadFile(*fixture)
		if err != nil {
			return err
		}
		if err = json.Unmarshal(b, &terms); err != nil {
			return err
		}
	}
	if a.client.APIKey == "" {
		return errors.New("OPENAI_API_KEY is required")
	}
	s, err := saved(databasePath(), *id)
	if err != nil {
		return err
	}
	if s == nil || strings.TrimSpace(s.Transcript) == "" {
		return errors.New("no saved transcript for the specified content ID")
	}
	headings := []string{"## Overall Summary", "## Main Points", "## Important Details", "## Exact Quotes", "## People & References", "## Explicit Recommendations"}
	var results []map[string]any
	var md strings.Builder
	fmt.Fprintf(&md, "# Model evaluation: %s\n\n", s.Title)
	for _, name := range names {
		profile := ai.ConfigFromEnv(func(key string) string {
			if key == "MODEL_PROFILE" {
				return name
			}
			return ""
		}).Summary
		fmt.Printf("Evaluating %s (%s)...\n", name, profile.Model)
		r, err := ai.Summarize(a.ctx, s.Transcript, profile, a.client.Complete, ai.SummaryChunkConcurrency())
		if err != nil {
			return err
		}
		results = append(results, map[string]any{"profile": name, "text": r.Text, "metrics": r.Metrics, "checks": map[string][]check{
			"headings": checks(r.Text, headings, false, true), "required": checks(r.Text, terms.Required, false, false), "forbidden": checks(r.Text, terms.Forbidden, true, false)}})
		fmt.Fprintf(&md, "## %s\n\n%s\n\n%s\n\n", name, ai.FormatRequestMetrics(r.Metrics), r.Text)
	}
	if err = os.MkdirAll("eval-results", 0700); err != nil {
		return err
	}
	base := filepath.Join("eval-results", regexp.MustCompile(`[^a-zA-Z0-9_-]`).ReplaceAllString(*id, "_")+"-"+time.Now().UTC().Format("20060102T150405.000000000Z"))
	data, err := json.MarshalIndent(map[string]any{"contentId": *id, "title": s.Title, "results": results}, "", "  ")
	if err != nil {
		return err
	}
	if err = os.WriteFile(base+".json", data, 0600); err != nil {
		return err
	}
	if err = os.WriteFile(base+".md", []byte(md.String()), 0600); err != nil {
		return err
	}
	fmt.Println("Saved", base+".md and", base+".json")
	return nil
}
