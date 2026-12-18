import { afterEach, expect, test } from "bun:test";
import { Database } from "bun:sqlite";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { encodeTranscript, openDatabase } from "./database.ts";
import { refreshTranscriptSearch, searchTranscripts } from "./transcript-search.ts";

const directories: string[] = [];
const handles: Database[] = [];
const fixture = () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "transcript-search-"));
  directories.push(dir);
  const dbPath = path.join(dir, "transcripts.sqlite");
  const { db } = openDatabase(dbPath);
  handles.push(db);
  return { db, dbPath, dir };
};
afterEach(() => {
  for (const db of handles.splice(0)) db.close();
  for (const dir of directories.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});
const save = (db: Database, id: string, transcript: string, compressed = true) => {
  db.query("INSERT INTO content (content_id, content_type, title, transcript) VALUES (?, 'youtube', ?, ?)")
    .run(id, `Video ${id}`, compressed ? encodeTranscript(transcript) : transcript);
};

test("searches compressed and legacy transcripts with phrases, booleans, Unicode and source ranges", () => {
  const { db } = fixture();
  save(db, "a", "Café. Taxiphyllum barbieri needs water. Mold in substrate.");
  save(db, "b", "Mold on wood. Taxiphyllum alternans.", false);
  expect(searchTranscripts(db, '"Taxiphyllum barbieri"').map(r => r.contentId)).toEqual(["a"]);
  expect(searchTranscripts(db, "mold AND substrate").map(r => r.contentId)).toEqual(["a"]);
  expect(searchTranscripts(db, "mold NOT substrate").map(r => r.contentId)).toEqual(["b"]);
  const result = searchTranscripts(db, "cafe")[0];
  expect(result.startWord).toBe(1);
  expect(result.endWord).toBe(8);
  expect(result.excerpt).toContain("[Café]");
  expect(searchTranscripts(db, "unmentioned")).toEqual([]);
  expect(refreshTranscriptSearch(db)).toBe(0);
});

test("finds a phrase across a chunk boundary and retains original word positions", () => {
  const { db } = fixture();
  save(db, "a", [...Array(399).fill("filler"), "rare", "orchid", ...Array(100).fill("tail")].join(" "));
  const hits = searchTranscripts(db, '"rare orchid"');
  expect(hits).toHaveLength(1);
  expect(hits[0].startWord).toBe(341);
  expect(hits[0].endWord).toBe(501);
  expect(hits[0].excerpt).toContain("[rare orchid]");
});

test("invalidates reruns and title edits; deletes remove derived text immediately", () => {
  const { db } = fixture();
  save(db, "a", "old moss");
  searchTranscripts(db, "moss");
  db.query("UPDATE content SET transcript = ?, title = 'New title' WHERE content_id = 'a'")
    .run(encodeTranscript("fresh fern"));
  expect(searchTranscripts(db, "moss")).toEqual([]);
  expect(searchTranscripts(db, "fern")[0].title).toBe("New title");
  db.run("UPDATE content SET title = 'Updated heading' WHERE content_id = 'a'");
  expect(searchTranscripts(db, '"Updated heading"')).toHaveLength(1);
  db.run("DELETE FROM content WHERE content_id = 'a'");
  expect(db.query("SELECT count(*) AS n FROM transcript_search").get()).toEqual({ n: 0 });
  expect(db.query("SELECT count(*) AS n FROM transcript_search_indexed").get()).toEqual({ n: 0 });
  expect(searchTranscripts(db, "fern")).toEqual([]);
});

test("Q&A keyword retrieval stays within the active transcript and excludes title-only matches", () => {
  const { db } = fixture();
  save(db, "a", "fern source evidence");
  save(db, "b", "orchid source evidence");
  db.run("UPDATE content SET title = 'orchid talk' WHERE content_id = 'a'");
  expect(searchTranscripts(db, "orchid", 10, { contentId: "a", textOnly: true })).toEqual([]);
  expect(searchTranscripts(db, "fern", 10, { contentId: "a", textOnly: true })[0].contentId).toBe("a");
});

test("rejects empty and malformed queries without losing source data", () => {
  const { db } = fixture();
  save(db, "a", "source moss");
  expect(() => searchTranscripts(db, " ")).toThrow("Enter a keyword");
  expect(() => searchTranscripts(db, '"unclosed')).toThrow("Could not search");
  expect(() => searchTranscripts(db, "moss", -1)).toThrow("Search limit");
  expect(searchTranscripts(db, "moss")).toHaveLength(1);
  expect(db.query("SELECT count(*) AS n FROM content").get()).toEqual({ n: 1 });
});

test("backs up v2 before migration and indexes its saved transcript without models", () => {
  const { db, dbPath, dir } = fixture();
  save(db, "old", "Previously saved terrarium evidence.");
  db.exec(`DROP TRIGGER transcript_search_update; DROP TRIGGER transcript_search_delete;
    DROP TABLE transcript_search; DROP TABLE transcript_search_indexed; PRAGMA user_version = 2;`);
  const reopened = openDatabase(dbPath);
  handles.push(reopened.db);
  const backups = fs.readdirSync(path.join(dir, "db_backups"));
  expect(backups).toHaveLength(1);
  const backup = new Database(path.join(dir, "db_backups", backups[0]), { readonly: true });
  try {
    expect(backup.query("PRAGMA user_version").get()).toEqual({ user_version: 2 });
    expect(backup.query("SELECT count(*) AS n FROM content").get()).toEqual({ n: 1 });
  } finally { backup.close(); }
  expect(searchTranscripts(reopened.db, "terrarium")[0].contentId).toBe("old");
  expect(reopened.db.query("PRAGMA integrity_check").get()).toEqual({ integrity_check: "ok" });
});

test("CLI searches saved sources without an API key and rejects incompatible actions", () => {
  const { db, dbPath } = fixture();
  save(db, "dQw4w9WgXcQ", "Distinctive terrarium evidence.");
  const run = (...args: string[]) => Bun.spawnSync([process.execPath, "run", "src/youtube.ts", ...args], {
    cwd: path.resolve(import.meta.dir, ".."),
    env: { ...process.env, OPENAI_API_KEY: "", TRANSCRIPTS_DB: dbPath, NO_COLOR: "1" },
    stdout: "pipe", stderr: "pipe",
  });
  const result = run("--search", "terrarium");
  expect(result.exitCode).toBe(0);
  const output = new TextDecoder().decode(result.stdout);
  expect(output).toContain("https://www.youtube.com/watch?v=dQw4w9WgXcQ");
  expect(output).toContain("Words 1-3");
  expect(output).toContain("[terrarium]");
  expect(run("--search", "terrarium", "--delete", "dQw4w9WgXcQ").exitCode).toBe(1);
  expect(run("--search", '"unclosed').exitCode).toBe(1);
  expect(db.query("SELECT count(*) AS n FROM content").get()).toEqual({ n: 1 });
});
