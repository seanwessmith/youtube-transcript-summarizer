package ai

import (
	"context"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf16"

	"golang.org/x/text/unicode/norm"
)

const DirectContextMaxChars = 500000

type Chunk struct {
	Index     int    `json:"index"`
	StartWord int    `json:"startWord"`
	EndWord   int    `json:"endWord"`
	Text      string `json:"text"`
}

func CountWords(text string) int { return len(strings.Fields(text)) }

func ChunkText(text string, maxWords, overlapWords int) []Chunk {
	words := strings.Fields(text)
	if len(words) == 0 {
		return nil
	}
	maxWords = max(1, maxWords)
	overlapWords = min(max(0, overlapWords), maxWords-1)
	var chunks []Chunk
	for start := 0; start < len(words); {
		end := min(start+maxWords, len(words))
		chunks = append(chunks, Chunk{Index: len(chunks), StartWord: start, EndWord: end, Text: strings.Join(words[start:end], " ")})
		if end == len(words) {
			break
		}
		start = end - overlapWords
	}
	return chunks
}

func charCount(s string) int {
	count := 0
	for _, r := range s {
		if utf16.RuneLen(r) == 2 {
			count += 2
		} else {
			count++
		}
	}
	return count
}

func ShouldUseDirectContext(text string) bool { return charCount(text) <= DirectContextMaxChars }

func FormatContext(chunks []Chunk) string {
	var pieces []string
	for i, chunk := range chunks {
		pieces = append(pieces, fmt.Sprintf("Excerpt %d (words %d-%d):\n%s", i+1, chunk.StartWord+1, chunk.EndWord, chunk.Text))
	}
	return strings.Join(pieces, "\n\n")
}

// ChunkTranscriptForSummary splits on word boundaries, balancing character-budget pieces.
func ChunkTranscriptForSummary(text string, maxWords, overlapWords, maxChars int) []Chunk {
	if maxWords <= 0 {
		maxWords = 4000
	}
	if maxChars <= 0 {
		maxChars = 22000
	}
	var result []Chunk
	for _, chunk := range ChunkText(text, maxWords, overlapWords) {
		if charCount(chunk.Text) <= maxChars {
			chunk.Index = len(result)
			result = append(result, chunk)
			continue
		}
		words := strings.Fields(chunk.Text)
		prefix := make([]int, len(words)+1)
		for i, word := range words {
			prefix[i+1] = prefix[i] + charCount(word)
		}
		rangeLength := func(start, end int) int { return prefix[end] - prefix[start] + max(0, end-start-1) }
		partCount := max(1, int(math.Ceil(float64(rangeLength(0, len(words)))/float64(maxChars))))
		partIndex := 0
		for start := 0; start < len(words); partIndex++ {
			remainingParts := max(1, partCount-partIndex)
			target := (rangeLength(start, len(words)) + remainingParts - 1) / remainingParts
			end := start
			currentLength := 0
			for end < len(words) {
				next := currentLength + charCount(words[end])
				if end > start {
					next++
				}
				if currentLength > 0 && next > maxChars {
					break
				}
				currentLength = next
				end++
				if remainingParts > 1 && len(words)-end >= remainingParts-1 && currentLength >= target {
					break
				}
			}
			if end == start {
				end++
			}
			result = append(result, Chunk{Index: len(result), StartWord: chunk.StartWord + start, EndWord: chunk.StartWord + end, Text: strings.Join(words[start:end], " ")})
			start = end
		}
	}
	return result
}

type CompletionFunc func(context.Context, TaskProfile, string, string) (CompletionResult, error)

const chunkSummaryInstructions = `You are a careful transcript summarizer. Your job is faithful compression, not creative interpretation.

Rules:
- Use only information explicitly supported by the transcript.
- Do not invent quotes, names, titles, books, papers, tools, companies, or recommendations.
- Preserve technical terms and proper nouns exactly as written when they are clear.
- If the transcript is ambiguous, noisy, or incomplete, say so briefly instead of guessing.
- Quotes must be exact text from the transcript and clean enough to read verbatim. Omit quotes with obvious caption glitches, duplicated words, broken grammar, or distracting filler rather than silently repairing them. If no strong clean quote stands out, write "None".
- Recommendations belong in the final section only if the speaker clearly gives advice, steps, or actions.
- Distinguish speaker opinions or claims from established facts when the wording makes that distinction clear.
- Preserve temporal relationships and label flashbacks or flash-forwards.
- Do not merge distinct events or transfer actions, causes, or consequences between them.

Return Markdown with exactly these sections:

## Main Points
- 3-5 bullets with concrete supporting detail when present

## Evidence & Examples
- 2-4 notable details, caveats, disagreements, or examples; write "None" if unsupported

## Exact Quotes
- 0-2 short exact quotes; write "None" if none stand out

## People & References
- Include only clearly mentioned people, works, companies, products, or tools that materially support the main argument or evidence. Omit incidental name-drops and decorative analogies; write "None" if absent

## Explicit Recommendations
- Advice or actions clearly stated by the speaker; write "None" if absent`

const finalSummaryInstructions = `You are producing a final faithful summary of a video transcript.

Rules:
- Use only information in the supplied transcript or part analyses.
- Deduplicate repetition without losing important one-off details.
- Preserve material caveats, disagreements, conditions, and chronology.
- Do not elevate speculation into fact or invent names, references, quotes, or recommendations.
- Keep only exact transcript quotes that are clean enough to read verbatim. Omit quotes with obvious caption glitches, duplicated words, broken grammar, or distracting filler rather than silently repairing them.
- Keep only clearly stated recommendations.
- Do not merge distinct events or transfer actions, causes, or consequences between them.
- Prefer accuracy and signal over completeness. Write "None" for unsupported sections.

Return Markdown with exactly these sections:

## Overall Summary
- 1 short paragraph capturing the central thesis or purpose

## Main Points
- 4-8 bullets covering the most important ideas with supporting detail

## Important Details
- 3-6 notable examples, caveats, disagreements, or rare important details

## Exact Quotes
- 0-3 strong exact quotes; write "None" if absent

## People & References
- Consolidate only clearly mentioned people, works, companies, products, or tools that materially support the main argument or evidence. Omit incidental name-drops and decorative analogies

## Explicit Recommendations
- Advice or actions clearly stated by the speaker; write "None" if absent`

var headingPattern = regexp.MustCompile(`^#{1,6}\s+(.+)$`)
var bulletPattern = regexp.MustCompile(`^\s*[-*+]\s+(.+)$`)
var nonePattern = regexp.MustCompile(`(?i)^none[.!]?$`)
var extraNewlines = regexp.MustCompile(`\n{3,}`)
var quoteReplacer = strings.NewReplacer("‘", "'", "’", "'", "“", "\"", "”", "\"", "–", "-", "—", "-")

func normalizeQuote(s string) string {
	return strings.Join(strings.Fields(quoteReplacer.Replace(norm.NFKC.String(s))), " ")
}

func quoteCandidate(value string) string {
	candidate := strings.TrimSpace(value)
	candidate = strings.TrimPrefix(strings.TrimPrefix(candidate, "**"), "__")
	candidate = strings.TrimSuffix(strings.TrimSuffix(candidate, "**"), "__")
	candidate = strings.TrimSpace(candidate)
	runes := []rune(candidate)
	if len(runes) > 2 && (runes[0] == '"' || runes[0] == '“') {
		end := len(runes) - 1
		if strings.ContainsRune(".!?", runes[end]) {
			end--
		}
		if end > 0 && (runes[end] == '"' || runes[end] == '”') {
			candidate = strings.TrimSpace(string(runes[1:end]))
		}
	}
	return candidate
}

func ValidateExactQuotes(summary, transcript string) string {
	source := normalizeQuote(transcript)
	lines := strings.Split(strings.ReplaceAll(summary, "\r\n", "\n"), "\n")
	var output []string
	inSection, hasContent := false, false
	finish := func() {
		if inSection && !hasContent {
			for len(output) > 0 && strings.TrimSpace(output[len(output)-1]) == "" {
				output = output[:len(output)-1]
			}
			output = append(output, "- None", "")
		}
	}
	for _, line := range lines {
		if match := headingPattern.FindStringSubmatch(line); match != nil {
			finish()
			inSection = strings.EqualFold(strings.TrimSpace(match[1]), "exact quotes")
			hasContent = false
			output = append(output, line)
			continue
		}
		if !inSection {
			output = append(output, line)
			continue
		}
		if strings.TrimSpace(line) == "" {
			output = append(output, line)
			continue
		}
		value := strings.TrimSpace(line)
		if match := bulletPattern.FindStringSubmatch(line); match != nil {
			value = match[1]
		} else {
			value = strings.TrimSpace(strings.TrimPrefix(value, ">"))
		}
		candidate := quoteCandidate(value)
		if nonePattern.MatchString(candidate) || candidate != "" && strings.Contains(source, normalizeQuote(candidate)) {
			hasContent = true
			output = append(output, line)
		}
	}
	finish()
	return strings.TrimSpace(extraNewlines.ReplaceAllString(strings.Join(output, "\n"), "\n\n"))
}

func summarizeChunk(ctx context.Context, text string, number, total int, profile TaskProfile, complete CompletionFunc) (CompletionResult, error) {
	info := ""
	if total > 1 {
		info = fmt.Sprintf("This is part %d of %d. ", number, total)
	}
	result, err := complete(ctx, profile, chunkSummaryInstructions, info+"Analyze this transcript excerpt and keep the summary faithful to this excerpt only.\n\n"+text)
	if err == nil || !IsRequestTooLarge(err) || CountWords(text) <= 800 {
		return result, err
	}
	parts := ChunkTranscriptForSummary(text, max(800, (CountWords(text)+1)/2), 80, 11000)
	if len(parts) <= 1 {
		return CompletionResult{}, errors.New("unable to split oversized transcript chunk any further")
	}
	var summaries []CompletionResult
	for i, part := range parts {
		summary, err := summarizeChunk(ctx, part.Text, i+1, len(parts), profile, complete)
		if err != nil {
			return CompletionResult{}, err
		}
		summaries = append(summaries, summary)
	}
	pieces := make([]string, len(summaries))
	var metrics []Metrics
	for i, summary := range summaries {
		pieces[i] = fmt.Sprintf("=== Subpart %d ===\n%s", i+1, summary.Text)
		metrics = append(metrics, summary.Metrics)
	}
	combined, err := complete(ctx, profile, "You are combining summaries from smaller pieces of one transcript part. Preserve only claims supported by those piece summaries and keep the same section format.", fmt.Sprintf("Combine these smaller summaries back into one summary for original part %d of %d:\n\n%s", number, total, strings.Join(pieces, "\n\n")))
	if err != nil {
		return CompletionResult{}, err
	}
	metrics = append(metrics, combined.Metrics)
	combined.Metrics = AggregateMetrics(profile.Model, metrics)
	return combined, nil
}

func summarizeChunked(ctx context.Context, transcript string, profile TaskProfile, complete CompletionFunc, concurrency int) (CompletionResult, error) {
	chunks := ChunkTranscriptForSummary(transcript, 4000, 180, 22000)
	if len(chunks) <= 1 {
		return summarizeChunk(ctx, transcript, 0, 0, profile, complete)
	}
	if concurrency < 1 {
		concurrency = 3
	}
	concurrency = min(8, concurrency, len(chunks))
	results := make([]CompletionResult, len(chunks))
	workCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int)
	var wg sync.WaitGroup
	var firstErr error
	var once sync.Once
	for w := 0; w < concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				if workCtx.Err() != nil {
					continue
				}
				r, err := summarizeChunk(workCtx, chunks[i].Text, i+1, len(chunks), profile, complete)
				if err != nil {
					once.Do(func() { firstErr = err; cancel() })
					continue
				}
				results[i] = r
			}
		}()
	}
	for i := range chunks {
		select {
		case jobs <- i:
		case <-workCtx.Done():
		}
		if workCtx.Err() != nil {
			break
		}
	}
	close(jobs)
	wg.Wait()
	if firstErr != nil {
		return CompletionResult{}, firstErr
	}
	if err := ctx.Err(); err != nil {
		return CompletionResult{}, err
	}
	pieces := make([]string, len(results))
	var metrics []Metrics
	for i, r := range results {
		pieces[i] = fmt.Sprintf("=== Part %d ===\n%s", i+1, r.Text)
		metrics = append(metrics, r.Metrics)
	}
	combined, err := complete(ctx, profile, finalSummaryInstructions, "Synthesize these part analyses into one final summary:\n\n"+strings.Join(pieces, "\n\n"))
	if err != nil {
		return CompletionResult{}, err
	}
	metrics = append(metrics, combined.Metrics)
	combined.Metrics = AggregateMetrics(profile.Model, metrics)
	return combined, nil
}

func Summarize(ctx context.Context, transcript string, profile TaskProfile, complete CompletionFunc, concurrency int) (CompletionResult, error) {
	if complete == nil {
		return CompletionResult{}, errors.New("completion function is required")
	}
	original := complete
	complete = func(ctx context.Context, p TaskProfile, instructions, prompt string) (CompletionResult, error) {
		result, err := original(ctx, p, instructions, prompt)
		if err == nil && strings.TrimSpace(result.Text) == "" {
			return CompletionResult{}, errors.New("OpenAI returned an empty summary")
		}
		return result, err
	}
	started := time.Now()
	var result CompletionResult
	var err error
	if ShouldUseDirectContext(transcript) {
		result, err = complete(ctx, profile, finalSummaryInstructions, "Summarize this complete transcript faithfully.\n\n"+transcript)
		if err != nil && !IsRequestTooLarge(err) {
			return CompletionResult{}, err
		}
	} else {
		err = errors.New("chunked context")
	}
	if err != nil {
		result, err = summarizeChunked(ctx, transcript, profile, complete, concurrency)
		if err != nil {
			return CompletionResult{}, err
		}
	}
	result.Text = ValidateExactQuotes(result.Text, transcript)
	result.Metrics.DurationMS = int(time.Since(started).Milliseconds())
	return result, nil
}

const unsupportedAnswer = "I couldn't find support for that in the retrieved transcript excerpts."

const qaInstructions = `You answer questions about a video transcript.

Rules:
- Use only the supplied transcript text
- If the answer is not supported by the transcript, say so clearly
- Quote or reference the most relevant passage when helpful
- Preserve chronology and distinguish separate events
- Be concise but specific`

func BuildQaPromptInput(question, transcript, retrievedContext string) string {
	if ShouldUseDirectContext(transcript) {
		return "Question: " + question + "\n\nComplete transcript:\n" + transcript
	}
	return "Question: " + question + "\n\nRetrieved transcript excerpts:\n" + retrievedContext
}

func Answer(ctx context.Context, question, transcript string, profile TaskProfile, excerpts []Chunk, complete CompletionFunc) (CompletionResult, error) {
	if !ShouldUseDirectContext(transcript) && len(excerpts) == 0 {
		return CompletionResult{Text: unsupportedAnswer, Metrics: Metrics{Model: profile.Model, EstimatedCostMicrousd: EstimateCostMicrousd(profile.Model, TokenUsage{})}}, nil
	}
	if complete == nil {
		return CompletionResult{}, errors.New("completion function is required")
	}
	result, err := complete(ctx, profile, qaInstructions, BuildQaPromptInput(question, transcript, FormatContext(excerpts)))
	if err == nil && strings.TrimSpace(result.Text) == "" {
		return CompletionResult{}, errors.New("OpenAI returned an empty answer")
	}
	return result, err
}
