import { describe, expect, test } from "bun:test";

import {
  DIRECT_CONTEXT_MAX_CHARS,
  OpenAIRequestError,
  WHISPER_AUDIO_FORMAT_SELECTOR,
  buildQaPromptInput,
  chunkTranscriptForSummary,
  extractVttText,
  getQaContextMode,
  getSummaryChunkConcurrency,
  getVideoId,
  getCanonicalContentUrl,
  getYtDlpConcurrentFragments,
  parseContentInput,
  sanitizeColorEnv,
  shouldUseDirectContext,
  summarizeTranscript,
  validateExactQuotes,
} from "./youtube.ts";

describe("validateExactQuotes", () => {
  test("keeps transcript quotes while removing unsupported paraphrases", () => {
    const summary = `## Overall Summary
A discussion.

## Exact Quotes
- “You have to move through and around the blockers.”
- “A polished sentence that was never spoken.”

## Explicit Recommendations
- Keep searching`;
    const transcript = "You have to move through and around the blockers. Keep searching.";

    const validated = validateExactQuotes(summary, transcript);

    expect(validated).toContain("You have to move through and around the blockers.");
    expect(validated).not.toContain("polished sentence");
    expect(validated).toContain("## Explicit Recommendations");
  });

  test("writes None when no proposed exact quote occurs in the transcript", () => {
    const validated = validateExactQuotes(
      "## Exact Quotes\n- \"A repaired quote.\"\n\n## People & References\n- Ada",
      "Different source words."
    );

    expect(validated).toContain("## Exact Quotes\n- None");
    expect(validated).toContain("## People & References");
  });
});

describe("getVideoId", () => {
  test("parses common YouTube URL forms", () => {
    expect(getVideoId("https://www.youtube.com/watch?v=dQw4w9WgXcQ")).toBe(
      "dQw4w9WgXcQ"
    );
    expect(getVideoId("https://youtu.be/dQw4w9WgXcQ?t=12")).toBe("dQw4w9WgXcQ");
    expect(getVideoId("youtube.com/shorts/dQw4w9WgXcQ")).toBe("dQw4w9WgXcQ");
    expect(getVideoId("dQw4w9WgXcQ")).toBe("dQw4w9WgXcQ");
  });

  test("rejects non-YouTube input", () => {
    expect(getVideoId("https://example.com/watch?v=dQw4w9WgXcQ")).toBe("");
    expect(getVideoId("https://vimeo.com/1194116856?fl=pl&fe=sh")).toBe("");
    expect(getVideoId("https://x.com/JohnathanBi/status/2068710558975590739")).toBe("");
    expect(getVideoId("not a video")).toBe("");
  });
});

describe("parseContentInput", () => {
  test("parses YouTube input with legacy storage IDs", () => {
    expect(parseContentInput("https://youtu.be/dQw4w9WgXcQ?t=12")).toEqual({
      contentType: "youtube",
      sourceId: "dQw4w9WgXcQ",
      contentId: "dQw4w9WgXcQ",
      canonicalUrl: "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    });
  });

  test("parses Vimeo URL forms with provider-prefixed storage IDs", () => {
    expect(parseContentInput("https://vimeo.com/1194116856?fl=pl&fe=sh")).toEqual({
      contentType: "vimeo",
      sourceId: "1194116856",
      contentId: "vimeo:1194116856",
      canonicalUrl: "https://vimeo.com/1194116856",
    });

    expect(parseContentInput("https://player.vimeo.com/video/1194116856")).toEqual({
      contentType: "vimeo",
      sourceId: "1194116856",
      contentId: "vimeo:1194116856",
      canonicalUrl: "https://vimeo.com/1194116856",
    });
  });

  test("parses iSpot ad pages and keeps their identity separate from video providers", () => {
    const url = "https://www.ispot.tv/ad/AZdR/comcast-business-stuck-on-hold";
    expect(parseContentInput(url)).toEqual({
      contentType: "ispot",
      sourceId: "AZdR",
      contentId: "ispot:AZdR",
      canonicalUrl: "https://www.ispot.tv/ad/AZdR",
    });
    expect(parseContentInput("ispot.tv/ad/AZdR?campaign=1")?.contentId).toBe("ispot:AZdR");
    expect(parseContentInput("https://example.com/ad/AZdR/comcast-business-stuck-on-hold")).toBeNull();
    expect(getCanonicalContentUrl("ispot", "AZdR")).toBe("https://www.ispot.tv/ad/AZdR");
  });

  test("parses X and Twitter status URLs with provider-prefixed storage IDs", () => {
    expect(
      parseContentInput("https://x.com/JohnathanBi/status/2068710558975590739")
    ).toEqual({
      contentType: "x",
      sourceId: "2068710558975590739",
      contentId: "x:2068710558975590739",
      canonicalUrl: "https://x.com/i/status/2068710558975590739",
    });

    expect(
      parseContentInput("https://twitter.com/i/web/status/2068710558975590739")
    ).toEqual({
      contentType: "x",
      sourceId: "2068710558975590739",
      contentId: "x:2068710558975590739",
      canonicalUrl: "https://x.com/i/status/2068710558975590739",
    });
  });

  test("routes X broadcasts to processing and preserves their identity in saved links", () => {
    const canonicalUrl = "https://x.com/i/broadcasts/1AGRnZvqoEVGl";
    for (const url of [canonicalUrl, "twitter.com/i/broadcasts/1AGRnZvqoEVGl?s=20", "https://www.x.com/i/broadcasts/1AGRnZvqoEVGl/"]) {
      expect(parseContentInput(url)).toEqual({
        contentType: "x",
        sourceId: "broadcast:1AGRnZvqoEVGl",
        contentId: "x:broadcast:1AGRnZvqoEVGl",
        canonicalUrl,
      });
    }
    const savedSourceId = "x:broadcast:1AGRnZvqoEVGl".slice("x:".length);
    expect(getCanonicalContentUrl("x", savedSourceId)).toBe(canonicalUrl);
    expect(getCanonicalContentUrl("x", "2068710558975590739")).toBe("https://x.com/i/status/2068710558975590739");
  });

  test("rejects malformed broadcasts and unrelated hosts", () => {
    for (const url of [
      "https://example.com/i/broadcasts/1AGRnZvqoEVGl",
      "https://x.com/i/broadcasts/",
      "https://x.com/i/broadcasts/short",
      "https://x.com/i/broadcasts/1AGRnZvqoEVGl/extra",
    ]) expect(parseContentInput(url)).toBeNull();
  });

});

describe("extractVttText", () => {
  test("removes VTT metadata, cue timing, and inline tags", () => {
    const vtt = `WEBVTT

NOTE generated by test

1
00:00:00.000 --> 00:00:02.000
<v Speaker>First line</v>

2
00:00:02.000 --> 00:00:04.000
Second <c>line</c>
`;

    expect(extractVttText(vtt)).toBe("First line Second line");
  });

  test("deduplicates YouTube rolling captions", () => {
    const vtt = `WEBVTT
Kind: captions
Language: en

00:00:00.240 --> 00:00:02.790 align:start position:0%
This<00:00:00.480><c> is</c><00:00:00.719><c> the</c><00:00:01.040><c> story</c>

00:00:02.790 --> 00:00:02.800 align:start position:0%
This is the story

00:00:02.800 --> 00:00:05.030 align:start position:0%
This is the story
of<00:00:03.120><c> the</c><00:00:03.280><c> Odyssey.</c>

00:00:05.030 --> 00:00:05.040 align:start position:0%
of the Odyssey.

00:00:05.040 --> 00:00:08.310 align:start position:0%
of the Odyssey.
It<00:00:05.600><c> begins</c><00:00:05.920><c> after</c><00:00:06.640><c> Troy.</c>
`;

    expect(extractVttText(vtt)).toBe(
      "This is the story of the Odyssey. It begins after Troy."
    );
  });

  test("preserves repeated words spoken within one rolling cue", () => {
    const vtt = `WEBVTT

00:00:00.000 --> 00:00:02.000
No<00:00:00.500><c> no,</c><00:00:01.000><c> keep</c><00:00:01.500><c> going.</c>
`;

    expect(extractVttText(vtt)).toBe("No no, keep going.");
  });
});

describe("sanitizeColorEnv", () => {
  test("prefers NO_COLOR when FORCE_COLOR is also set", () => {
    const originalNoColor = process.env.NO_COLOR;
    const originalForceColor = process.env.FORCE_COLOR;

    process.env.NO_COLOR = "1";
    process.env.FORCE_COLOR = "1";
    sanitizeColorEnv();

    expect(process.env.NO_COLOR).toBe("1");
    expect(process.env.FORCE_COLOR).toBeUndefined();

    if (originalNoColor === undefined) {
      delete process.env.NO_COLOR;
    } else {
      process.env.NO_COLOR = originalNoColor;
    }

    if (originalForceColor === undefined) {
      delete process.env.FORCE_COLOR;
    } else {
      process.env.FORCE_COLOR = originalForceColor;
    }
  });
});

describe("chunkTranscriptForSummary", () => {
  test("enforces both word and character budgets", () => {
    const transcript = Array.from({ length: 80 }, (_, index) =>
      `word${index}_${"x".repeat(90)}`
    ).join(" ");

    const chunks = chunkTranscriptForSummary(
      transcript,
      { maxWords: 50, overlapWords: 5 },
      600
    );

    expect(chunks.length).toBeGreaterThan(2);
    expect(chunks.every((chunk) => chunk.text.length <= 600)).toBe(true);
    expect(chunks.every((chunk) => chunk.text.split(/\s+/).length <= 50)).toBe(true);
    expect(chunks.map((chunk) => chunk.index)).toEqual(
      chunks.map((_, index) => index)
    );
  });

  test("balances character-budget splits instead of emitting tiny tails", () => {
    const transcript = Array.from({ length: 100 }, (_, index) =>
      `word${index.toString().padStart(3, "0")}`
    ).join(" ");

    const chunks = chunkTranscriptForSummary(
      transcript,
      { maxWords: 100, overlapWords: 0 },
      740
    );
    const wordCounts = chunks.map((chunk) => chunk.text.split(/\s+/).length);

    expect(chunks).toHaveLength(2);
    expect(chunks.every((chunk) => chunk.text.length <= 740)).toBe(true);
    expect(Math.min(...wordCounts)).toBeGreaterThanOrEqual(45);
    expect(Math.max(...wordCounts)).toBeLessThanOrEqual(55);
    expect(chunks.map((chunk) => chunk.index)).toEqual([0, 1]);
    expect(chunks[0].startWord).toBe(0);
    expect(chunks[0].endWord).toBe(chunks[1].startWord);
    expect(chunks[1].endWord).toBe(100);
  });
});

describe("getSummaryChunkConcurrency", () => {
  test("defaults invalid values and caps high values", () => {
    expect(getSummaryChunkConcurrency(undefined)).toBe(3);
    expect(getSummaryChunkConcurrency("0")).toBe(3);
    expect(getSummaryChunkConcurrency("4")).toBe(4);
    expect(getSummaryChunkConcurrency("100")).toBe(8);
  });
});

describe("Whisper audio download settings", () => {
  test("prefers speech-grade audio with a full-quality fallback", () => {
    expect(WHISPER_AUDIO_FORMAT_SELECTOR).toBe("bestaudio[abr<=80]/bestaudio/best");
  });

  test("defaults invalid fragment concurrency and caps high values", () => {
    expect(getYtDlpConcurrentFragments(undefined)).toBe(8);
    expect(getYtDlpConcurrentFragments("0")).toBe(8);
    expect(getYtDlpConcurrentFragments("12")).toBe(12);
    expect(getYtDlpConcurrentFragments("100")).toBe(16);
  });
});

describe("long-context routing", () => {
  test("uses the inclusive 500,000-character boundary", () => {
    expect(shouldUseDirectContext("x".repeat(DIRECT_CONTEXT_MAX_CHARS - 1))).toBe(true);
    expect(shouldUseDirectContext("x".repeat(DIRECT_CONTEXT_MAX_CHARS))).toBe(true);
    expect(shouldUseDirectContext("x".repeat(DIRECT_CONTEXT_MAX_CHARS + 1))).toBe(false);
  });

  test("builds full-transcript prompts for short inputs and retrieval prompts for long ones", () => {
    const shortTranscript = "opening fact ... closing fact";
    expect(getQaContextMode(shortTranscript)).toBe("full");
    expect(buildQaPromptInput("What happened?", shortTranscript)).toContain(
      `Complete transcript:\n${shortTranscript}`
    );

    const longTranscript = "x".repeat(DIRECT_CONTEXT_MAX_CHARS + 1);
    expect(getQaContextMode(longTranscript)).toBe("retrieval");
    const prompt = buildQaPromptInput("What happened?", longTranscript, "Excerpt 1");
    expect(prompt).toContain("Retrieved transcript excerpts:\nExcerpt 1");
    expect(prompt).not.toContain(longTranscript);
  });

  test("falls back to chunked summarization when a direct request is too large", async () => {
    let calls = 0;
    const result = await summarizeTranscript(
      "A short transcript that should normally use direct context.",
      async (profile) => {
        calls += 1;
        if (calls === 1) {
          throw new OpenAIRequestError({ status: 400, message: "maximum context length" });
        }
        return {
          text: "fallback summary",
          metrics: {
            model: profile.model,
            inputTokens: 10,
            cachedInputTokens: 0,
            outputTokens: 2,
            durationMs: 5,
            estimatedCostMicrousd: 4,
          },
        };
      }
    );
    expect(calls).toBe(2);
    expect(result.text).toBe("fallback summary");
  });

  test("asks direct summaries to reject broken quotes and incidental references", async () => {
    let instructions = "";
    await summarizeTranscript("A normal transcript.", async (profile, system) => {
      instructions = system;
      return {
        text: "summary",
        metrics: {
          model: profile.model,
          inputTokens: 1,
          cachedInputTokens: 0,
          outputTokens: 1,
          durationMs: 1,
          estimatedCostMicrousd: 1,
        },
      };
    });
    expect(instructions).toContain("obvious caption glitches");
    expect(instructions).toContain("rather than silently repairing them");
    expect(instructions).toContain("Omit incidental name-drops and decorative analogies");
  });
});
