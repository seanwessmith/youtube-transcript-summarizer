import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { auditTopic, locateAuditQuote, renderTopicAudit, saveTopicAudit } from "./topic-audit.ts";
import { chunkText } from "./rag.ts";
import type { CompletionResult } from "./openai-metrics.ts";

const source = { id: "fixture", title: "Example video", url: "https://example.com/video" };
const result = (findings: unknown[], keep: number[] = []): CompletionResult => ({
  text: JSON.stringify({ findings, keep }),
  metrics: { model: "test", inputTokens: 10, cachedInputTokens: 0, outputTokens: 5, durationMs: 1, estimatedCostMicrousd: null },
});
const finding = (point: string, quote: string) => ({ point, kind: "experience", quotes: [quote] });

describe("topic audit evidence and coverage", () => {
  test("visits every section twice even beyond the normal full-context limit", async () => {
    const transcript = Array.from({ length: 6000 }, (_, i) => `word${i}${"x".repeat(90)}`).join(" ");
    expect(transcript.length).toBeGreaterThan(500_000);
    const chunks = chunkText(transcript, { maxWords: 2500, overlapWords: 250 });
    const calls: string[] = [];
    const audit = await auditTopic(transcript, "absent", source, async (_, prompt) => {
      calls.push(prompt); return result([]);
    });
    expect(calls).toHaveLength(chunks.length * 2);
    for (const chunk of chunks) {
      expect(calls[chunk.index * 2]).toContain(chunk.text);
      expect(calls[chunk.index * 2 + 1]).toContain(chunk.text);
    }
    expect(audit.coverage[0].startWord).toBe(1);
    expect(audit.coverage.at(-1)?.endWord).toBe(6000);
    expect(audit.metrics.inputTokens).toBe(calls.length * 10);
  });

  test("adds indirect details on the second pass and rejects fabricated quotes", async () => {
    const transcript = "Instinct uses messages. It adds events to my calendar.";
    let pass = 0;
    const audit = await auditTopic(transcript, "Instinct", source, async (_, prompt) => {
      if (++pass === 1) return result([finding("Uses messages", "Instinct uses messages.")]);
      expect(prompt).toContain("Uses messages");
      return result([
        finding("Adds calendar events", "It adds events to my calendar."),
        finding("Free forever", "It is free forever."),
      ], [0]);
    });
    expect(audit.findings.map((f) => f.point)).toEqual(["Uses messages", "Adds calendar events"]);
    expect(audit.findings[1].quotes[0]).toEqual({ text: "It adds events to my calendar.", startWord: 4, endWord: 9 });
    expect(audit.rejected).toHaveLength(1);
    expect(audit.uncoveredMentions).toEqual([]);
    expect(renderTopicAudit(audit)).toContain("Rejected model candidates");
  });

  test("does not silently discard malformed entries or unaccounted literal mentions", async () => {
    const audit = await auditTopic("Instinct is mentioned.", "Instinct", source, async () => result([{ point: "Missing evidence" }]));
    expect(audit.findings).toEqual([]);
    expect(audit.rejected).toHaveLength(2);
    expect(audit.uncoveredMentions[0].text).toBe("Instinct is mentioned.");
  });

  test("second review can remove an unrelated finding even when its quote is exact", async () => {
    let pass = 0;
    const audit = await auditTopic("Instinct uses messages. Walnuts taste good.", "Instinct", source, async (_, prompt) => {
      if (++pass === 1) return result([finding("Uses messages", "Instinct uses messages."), finding("Walnuts taste good", "Walnuts taste good.")]);
      expect(prompt).toContain("Reject unrelated");
      return result([], [0]);
    });
    expect(audit.findings.map((f) => f.point)).toEqual(["Uses messages"]);
    expect(audit.rejected[0].reason).toBe("Rejected by relevance/evidence review");
  });

  test("fails invalid output rather than reporting a complete audit", async () => {
    await expect(auditTopic("Source.", "topic", source, async () => ({ ...result([]), text: "not JSON" }))).rejects.toThrow("No complete audit was produced");
  });

  test("quote matching keeps punctuation and case exact and uses whole words", () => {
    const chunk = { index: 0, startWord: 100, endWord: 104, text: "A   B. C D." };
    expect(locateAuditQuote("A B.", chunk)?.startWord).toBe(101);
    expect(locateAuditQuote("a B.", chunk)).toBeNull();
    expect(locateAuditQuote("B", chunk)?.startWord).toBe(102);
    expect(locateAuditQuote("eve", { ...chunk, text: "events" })).toBeNull();
    expect(locateAuditQuote("B. C", chunk)?.endWord).toBe(103);
  });

  test("ignores speaker markers without losing original word positions or changing spoken words", () => {
    const chunk = { index: 0, startWord: 0, endWord: 9, text: "The assistants >> share details >> and figure out schedules." };
    expect(locateAuditQuote("share details and figure out schedules", chunk)).toEqual({ text: "share details and figure out schedules", startWord: 4, endWord: 10 });
    expect(locateAuditQuote("share the details", chunk)).toBeNull();
  });

  test("saves independent reports with source hash and raw transcript", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "topic-audit-test-"));
    try {
      const transcript = "Exact source.";
      const audit = await auditTopic(transcript, "../topic", source, async () => result([]));
      expect(audit.source.sha256).toBe(createHash("sha256").update(transcript).digest("hex"));
      const first = saveTopicAudit(audit, transcript, root);
      const second = saveTopicAudit(audit, transcript, root);
      expect(first).not.toBe(second);
      expect(path.dirname(first)).toBe(root);
      expect(fs.readFileSync(path.join(first, "transcript.txt"), "utf8")).toBe(transcript);
      expect(JSON.parse(fs.readFileSync(path.join(first, "audit.json"), "utf8")).source.sha256).toBe(audit.source.sha256);
    } finally { fs.rmSync(root, { recursive: true, force: true }); }
  });
});
