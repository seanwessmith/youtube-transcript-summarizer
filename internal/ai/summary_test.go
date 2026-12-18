package ai

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func testCompletion(profile TaskProfile, text string) CompletionResult {
	cost := 2
	return CompletionResult{Text: text, Metrics: Metrics{Model: profile.Model, InputTokens: 10, OutputTokens: 2, DurationMS: 5, EstimatedCostMicrousd: &cost}}
}

func TestQuoteValidation(t *testing.T) {
	summary := "## Main Points\n- Test\n\n## Exact Quotes\n- “A real quote.”\n- Made up quote.\n- \"Another quote!\"\n\n## People & References\n- None"
	got := ValidateExactQuotes(summary, "A real quote. Another quote!")
	if !strings.Contains(got, "- “A real quote.”") || !strings.Contains(got, "- \"Another quote!\"") || strings.Contains(got, "Made up") {
		t.Fatalf("bad quote validation: %s", got)
	}
	got = ValidateExactQuotes("## Exact Quotes\n- Not said.\n\n## People & References\n- None", "source")
	if !strings.Contains(got, "## Exact Quotes\n- None") {
		t.Fatalf("missing None: %s", got)
	}
}

func TestChunkingAndContextBoundary(t *testing.T) {
	if !ShouldUseDirectContext(strings.Repeat("x", 500000)) || ShouldUseDirectContext(strings.Repeat("x", 500001)) {
		t.Fatal("direct context boundary")
	}
	if !ShouldUseDirectContext(strings.Repeat("😀", 250000)) || ShouldUseDirectContext(strings.Repeat("😀", 250001)) {
		t.Fatal("UTF-16 boundary")
	}
	var words []string
	for i := 0; i < 100; i++ {
		words = append(words, fmt.Sprintf("word%03d", i))
	}
	chunks := ChunkTranscriptForSummary(strings.Join(words, " "), 100, 0, 740)
	if len(chunks) != 2 || chunks[0].EndWord != chunks[1].StartWord || chunks[1].EndWord != 100 {
		t.Fatalf("bad chunks: %+v", chunks)
	}
	for _, chunk := range chunks {
		if charCount(chunk.Text) > 740 || chunk.EndWord-chunk.StartWord < 45 || chunk.EndWord-chunk.StartWord > 55 {
			t.Fatalf("unbalanced: %+v", chunk)
		}
	}
	chunks = ChunkText(" a   b\nc d e f ", 4, 2)
	if len(chunks) != 2 || chunks[1].StartWord != 2 || chunks[1].EndWord != 6 || chunks[1].Text != "c d e f" {
		t.Fatalf("overlap: %+v", chunks)
	}
}

func TestSummaryDirectFallbackAndError(t *testing.T) {
	profile := TaskProfile{"test", "low", "medium"}
	calls := 0
	complete := func(ctx context.Context, p TaskProfile, instructions, prompt string) (CompletionResult, error) {
		calls++
		if calls == 1 {
			if !strings.Contains(instructions, "obvious caption glitches") || !strings.Contains(prompt, "complete transcript") {
				t.Fatal("expected direct request")
			}
			return CompletionResult{}, &RequestError{Status: 400, Message: "maximum context length"}
		}
		if !strings.Contains(prompt, "transcript excerpt") {
			t.Fatal("expected chunk fallback")
		}
		return testCompletion(p, "## Exact Quotes\n- Fabricated."), nil
	}
	got, err := Summarize(context.Background(), "A short transcript.", profile, complete, 3)
	if err != nil || calls != 2 || strings.Contains(got.Text, "Fabricated") || !strings.Contains(got.Text, "None") {
		t.Fatalf("fallback %+v %v calls %d", got, err, calls)
	}
	sentinel := errors.New("other failure")
	_, err = Summarize(context.Background(), "short", profile, func(context.Context, TaskProfile, string, string) (CompletionResult, error) {
		return CompletionResult{}, sentinel
	}, 1)
	if !errors.Is(err, sentinel) {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestSummaryChunkConcurrencyAndMetrics(t *testing.T) {
	transcript := strings.Repeat("word ", 110000)
	profile := TaskProfile{"test", "low", "medium"}
	var active, peak, calls atomic.Int32
	var prompts sync.Map
	complete := func(ctx context.Context, p TaskProfile, instructions, prompt string) (CompletionResult, error) {
		calls.Add(1)
		prompts.Store(prompt, true)
		n := active.Add(1)
		for old := peak.Load(); n > old; old = peak.Load() {
			if peak.CompareAndSwap(old, n) {
				break
			}
		}
		time.Sleep(time.Millisecond)
		active.Add(-1)
		return testCompletion(p, "summary"), nil
	}
	got, err := Summarize(context.Background(), transcript, profile, complete, 3)
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() < 3 || peak.Load() > 3 || got.Metrics.InputTokens != int(calls.Load())*10 || got.Metrics.EstimatedCostMicrousd == nil || *got.Metrics.EstimatedCostMicrousd != int(calls.Load())*2 {
		t.Fatalf("calls %d peak %d result %+v", calls.Load(), peak.Load(), got)
	}
}

func TestOversizedChunkSplitsAgain(t *testing.T) {
	profile := TaskProfile{"test", "low", "medium"}
	calls := 0
	complete := func(ctx context.Context, p TaskProfile, instructions, prompt string) (CompletionResult, error) {
		calls++
		if calls == 1 {
			return CompletionResult{}, &RequestError{Status: 400, Message: "too many tokens"}
		}
		return testCompletion(p, "summary"), nil
	}
	got, err := summarizeChunk(context.Background(), strings.Repeat("word ", 1600), 1, 1, profile, complete)
	if err != nil || calls < 4 || got.Metrics.InputTokens != (calls-1)*10 {
		t.Fatalf("calls %d result %+v err %v", calls, got, err)
	}
}

func TestAnswerRouting(t *testing.T) {
	profile := TaskProfile{"unknown", "low", "low"}
	var prompt string
	complete := func(ctx context.Context, p TaskProfile, system, input string) (CompletionResult, error) {
		prompt = input
		return testCompletion(p, "answer"), nil
	}
	got, err := Answer(context.Background(), "What?", "short text", profile, nil, complete)
	if err != nil || got.Text != "answer" || !strings.Contains(prompt, "Complete transcript:\nshort text") {
		t.Fatalf("short: %+v %v %s", got, err, prompt)
	}
	long := strings.Repeat("x", 500001)
	got, err = Answer(context.Background(), "What?", long, profile, []Chunk{{StartWord: 20, EndWord: 22, Text: "relevant words"}}, complete)
	if err != nil || got.Text != "answer" || !strings.Contains(prompt, "Excerpt 1 (words 21-22):\nrelevant words") || strings.Contains(prompt, long) {
		t.Fatalf("long: %+v %v %s", got, err, prompt)
	}
	got, err = Answer(context.Background(), "What?", long, profile, nil, complete)
	if err != nil || got.Text != unsupportedAnswer || got.Metrics.EstimatedCostMicrousd != nil {
		t.Fatalf("unsupported: %+v %v", got, err)
	}
}

func TestUnbulletedQuotesAndEmptyCompletions(t *testing.T) {
	got := ValidateExactQuotes("## Exact Quotes\n> \"Real words.\"\nInvented words.\n\n## Next\nText", "Real words.")
	if !strings.Contains(got, `> "Real words."`) || strings.Contains(got, "Invented words") {
		t.Fatalf("quotes: %s", got)
	}
	empty := func(context.Context, TaskProfile, string, string) (CompletionResult, error) {
		return CompletionResult{Text: "  "}, nil
	}
	if _, err := Summarize(context.Background(), "source", TaskProfile{}, empty, 1); err == nil {
		t.Fatal("empty summary accepted")
	}
	if _, err := Answer(context.Background(), "question", "source", TaskProfile{}, nil, empty); err == nil {
		t.Fatal("empty answer accepted")
	}
}
