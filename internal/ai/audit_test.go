package ai

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLocateAuditQuote(t *testing.T) {
	chunk := Chunk{StartWord: 100, EndWord: 109, Text: "The assistants >> share details >> and figure out schedules."}
	q := LocateAuditQuote("share details and figure out schedules", chunk)
	if q == nil || q.StartWord != 104 || q.EndWord != 110 || q.Text != "share details and figure out schedules" {
		t.Fatalf("quote %+v", q)
	}
	for _, quote := range []string{"Share details", "share the details", "hare", "schedulesx"} {
		if LocateAuditQuote(quote, chunk) != nil {
			t.Fatalf("accepted %q", quote)
		}
	}
	if LocateAuditQuote("évent", Chunk{Text: "préévent."}) != nil {
		t.Fatal("Unicode word boundary")
	}
}

func TestAuditReviewAndArtifacts(t *testing.T) {
	transcript := "Instinct uses messages. It adds events to my calendar. Walnuts taste good."
	source := AuditSource{ID: "fixture", Title: "Example video", URL: "https://example.com/video"}
	pass := 0
	var progress []int
	complete := func(ctx context.Context, instructions, prompt string) (CompletionResult, error) {
		pass++
		if !strings.Contains(prompt, transcript) {
			t.Fatal("missing source")
		}
		if pass == 1 {
			return testCompletion(TaskProfile{Model: "test"}, `{"findings":[{"point":"Uses messages","kind":"experience","quotes":["Instinct uses messages."]},{"point":"Walnuts taste good","kind":"claim","quotes":["Walnuts taste good."]}]}`), nil
		}
		if !strings.Contains(prompt, "Reject unrelated") || !strings.Contains(prompt, "Uses messages") {
			t.Fatal("missing review input")
		}
		return testCompletion(TaskProfile{Model: "test"}, `{"keep":[0],"findings":[{"point":"Adds calendar events","kind":"experience","quotes":["It adds events to my calendar."]},{"point":"Free forever","kind":"claim","quotes":["It is free forever."]}]}`), nil
	}
	audit, err := AuditTopic(context.Background(), transcript, " Instinct ", source, complete, func(chunk, total, p int) { progress = append(progress, p) })
	if err != nil {
		t.Fatal(err)
	}
	if pass != 2 || len(progress) != 2 || len(audit.Findings) != 2 || len(audit.Rejected) != 2 || len(audit.UncoveredMentions) != 0 || audit.Findings[1].Quotes[0].StartWord != 4 || audit.Findings[1].Quotes[0].EndWord != 9 || audit.Metrics.InputTokens != 20 {
		t.Fatalf("bad audit: %+v", audit)
	}
	hash := sha256.Sum256([]byte(transcript))
	if audit.Source.SHA256 != hex.EncodeToString(hash[:]) {
		t.Fatal("source hash")
	}
	root := t.TempDir()
	dir, err := SaveTopicAudit(audit, transcript, root)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"audit.md", "audit.json", "transcript.txt"} {
		info, err := os.Stat(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != 0600 {
			t.Fatalf("%s permissions %v", name, info.Mode())
		}
	}
	content, err := os.ReadFile(filepath.Join(dir, "audit.json"))
	if err != nil {
		t.Fatal(err)
	}
	var decoded TopicAudit
	if err = json.Unmarshal(content, &decoded); err != nil || decoded.Source.SHA256 != audit.Source.SHA256 {
		t.Fatalf("JSON %v %s", err, content)
	}
	if !strings.Contains(RenderTopicAudit(audit), "Rejected model candidates") {
		t.Fatal("missing rejected candidates")
	}
	dir2, err := SaveTopicAudit(audit, transcript, root)
	if err != nil || dir2 == dir {
		t.Fatalf("unique directory %s %v", dir2, err)
	}
}

func TestAuditCoverageAndInvalidOutput(t *testing.T) {
	var words []string
	for i := 0; i < 6000; i++ {
		words = append(words, fmt.Sprintf("word%d", i))
	}
	transcript := strings.Join(words, " ")
	calls := 0
	complete := func(ctx context.Context, instructions, prompt string) (CompletionResult, error) {
		calls++
		return testCompletion(TaskProfile{Model: "test"}, `{"keep":[],"findings":[]}`), nil
	}
	audit, err := AuditTopic(context.Background(), transcript, "absent", AuditSource{}, complete, nil)
	if err != nil || len(audit.Coverage) != 3 || calls != 6 || audit.Coverage[0].StartWord != 1 || audit.Coverage[2].EndWord != 6000 {
		t.Fatalf("coverage %+v calls %d err %v", audit.Coverage, calls, err)
	}
	_, err = AuditTopic(context.Background(), "Source.", "topic", AuditSource{}, func(context.Context, string, string) (CompletionResult, error) {
		return CompletionResult{Text: "not JSON"}, nil
	}, nil)
	if err == nil || !strings.Contains(err.Error(), "No complete audit") {
		t.Fatalf("invalid output: %v", err)
	}
}

func TestAuditUncoveredAndMalformed(t *testing.T) {
	audit, err := AuditTopic(context.Background(), "Instinct is mentioned.", "Instinct", AuditSource{}, func(context.Context, string, string) (CompletionResult, error) {
		return testCompletion(TaskProfile{Model: "test"}, `{"keep":[],"findings":[{"point":"Missing evidence"}]}`), nil
	}, nil)
	if err != nil || len(audit.Findings) != 0 || len(audit.Rejected) != 2 || len(audit.UncoveredMentions) != 1 || audit.UncoveredMentions[0].Text != "Instinct is mentioned." {
		t.Fatalf("audit %+v err %v", audit, err)
	}
}
