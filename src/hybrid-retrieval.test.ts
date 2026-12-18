import { afterEach, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { encodeTranscript, openDatabase, type DatabaseHandle } from "./database.ts";
import { chunksForKeywordHits, fuseRanks, hybridChunks, keywordQuery } from "./hybrid-retrieval.ts";
import { chunkText, type TextChunk } from "./rag.ts";
import { answerQuestion, findKeywordSessions, restoreSession } from "./youtube.ts";

const fixtures: Array<{ directory: string; database: DatabaseHandle }> = [];
const fixture = () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "hybrid-retrieval-"));
  const database = openDatabase(path.join(directory, "transcripts.sqlite"));
  fixtures.push({ directory, database });
  for (const [id, title, transcript] of [
    ["dQw4w9WgXcQ", "A gardening conversation", "Taxiphyllum barbieri grows here."],
    ["abcdefghijk", "A second discussion", "Semantic concept with no botanical name."],
  ]) {
    database.db.query(`INSERT INTO content (content_id, content_type, title, transcript, summary)
      VALUES (?, 'youtube', ?, ?, 'Saved summary')`).run(id, title, encodeTranscript(transcript));
  }
  return database;
};
afterEach(() => {
  for (const { directory, database } of fixtures.splice(0)) {
    database.db.close();
    fs.rmSync(directory, { recursive: true, force: true });
  }
});

test("normal questions become safe keyword expressions without needing FTS syntax", () => {
  expect(keywordQuery("What did they say about Taxiphyllum barbieri?")).toBe('"taxiphyllum" AND "barbieri"');
  expect(keywordQuery('AI / infra: "index', "any")).toBe('"ai" OR "infra" OR "index"');
  expect(keywordQuery("moss NOT aquatic")).toBe('"moss" AND "not" AND "aquatic"');
  expect(keywordQuery("the video please")).toBe("");
  expect(keywordQuery("Café Café")).toBe('"café"');
});

test("fusion rewards agreement without duplicate votes or comparing incompatible scores", () => {
  expect(fuseRanks([["a", "b"], ["b", "c", "c", "c"]], x => x)).toEqual(["b", "a", "c"]);
});

test("long Q&A retains both lexical and conceptual evidence, in source order", async () => {
  const chunks = chunkText("one two three four five six seven eight nine ten", { maxWords: 4, overlapWords: 1 });
  const lexical = chunksForKeywordHits(chunks, [{ startWord: 8, endWord: 10 }, { startWord: 8, endWord: 10 }]);
  expect(lexical.map(c => c.index)).toEqual([2]);
  expect((await hybridChunks(async () => [chunks[0]], () => lexical, 4)).map(c => c.index)).toEqual([0, 2]);
  expect((await hybridChunks(async () => { throw new Error("embedding down"); }, () => lexical, 4)).map(c => c.index)).toEqual([2]);
  expect((await hybridChunks(async () => [chunks[0]], () => { throw new Error("index down"); }, 4)).map(c => c.index)).toEqual([0]);
  await expect(hybridChunks(async () => { throw new Error("embedding down"); }, () => [], 4)).rejects.toThrow("embedding down");
});

test("ordinary session suggestions discover names inside transcripts and deduplicate passages", () => {
  const { db } = fixture();
  const rows = [{ contentId: "dQw4w9WgXcQ", title: "A gardening conversation" }];
  expect(findKeywordSessions(db, "What about Taxiphyllum barbieri?", rows)).toEqual(rows);
  expect(findKeywordSessions(db, "gardening", rows)).toEqual(rows);
  expect(findKeywordSessions(db, "unknownname", rows)).toEqual([]);
  expect(findKeywordSessions(db, " ", rows)).toEqual([]);
});

test("submitted find combines semantic and transcript candidates and preserves semantic-only recall", async () => {
  const database = fixture();
  const embeddings = async (_: DatabaseHandle, rows: Array<{ contentId: string }>) =>
    rows.map(row => row.contentId === "dQw4w9WgXcQ" ? [0.9, 0.1] : [1, 0]);
  const hybrid = await restoreSession(database, "Taxiphyllum barbieri", async () => [1, 0], embeddings);
  expect(hybrid.contentId).toBe("dQw4w9WgXcQ"); // agreement beats the other semantic leader
  const conceptual = await restoreSession(database, "unmentionedconcept", async () => [1, 0], embeddings);
  expect(conceptual.contentId).toBe("abcdefghijk");
  await expect(restoreSession(database, "unmentionedconcept", async () => [0, 1], embeddings)).rejects.toThrow("No close match");
});

test("normal --find works from transcript keywords without a key or new flags", () => {
  const database = fixture();
  const result = Bun.spawnSync([process.execPath, "run", "src/youtube.ts", "--find", "Taxiphyllum barbieri"], {
    cwd: path.resolve(import.meta.dir, ".."),
    env: { ...process.env, OPENAI_API_KEY: "", TRANSCRIPTS_DB: database.path, NO_COLOR: "1" },
    stdout: "pipe", stderr: "pipe",
  });
  expect(result.exitCode).toBe(0);
  expect(new TextDecoder().decode(result.stdout)).toContain("A gardening conversation");
  expect(new TextDecoder().decode(result.stderr)).toContain("using local transcript matches");
});

const mockResult = {
  text: "Grounded answer", metrics: { model: "mock", inputTokens: 0, cachedInputTokens: 0,
    outputTokens: 0, durationMs: 0, estimatedCostMicrousd: null },
};
test("short Q&A still supplies full source without retrieval or extra requests", async () => {
  let prompt = "";
  await answerQuestion("The complete original source.", "What happened?", {
    getIndex: async () => { throw new Error("must not embed"); },
    keywordChunks: () => { throw new Error("must not retrieve"); },
  }, async (_profile, _system, input) => { prompt = input; return mockResult; });
  expect(prompt).toContain("Complete transcript:\nThe complete original source.");
});

test("long Q&A can answer from keyword evidence when embeddings fail", async () => {
  const transcript = "padding ".repeat(65000) + "Rare source evidence at the end.";
  const chunks = chunkText(transcript, { maxWords: 1200, overlapWords: 150 });
  const last = chunks.at(-1) as TextChunk;
  let prompt = "";
  const result = await answerQuestion(transcript, "What is the rare evidence?", {
    getIndex: async () => { throw new Error("embedding unavailable"); },
    keywordChunks: () => [last],
  }, async (_profile, _system, input) => { prompt = input; return mockResult; });
  expect(result.text).toBe("Grounded answer");
  expect(prompt).toContain("Rare source evidence at the end.");
  expect(prompt).toContain(`words ${last.startWord + 1}-${last.endWord}`);
  expect(prompt).not.toContain("Complete transcript:");
});
