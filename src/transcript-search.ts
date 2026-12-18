import { type Database } from "bun:sqlite";
import { decodeTranscript } from "./database.ts";
import { chunkText } from "./rag.ts";

export interface TranscriptSearchResult {
  contentId: string;
  contentType: string;
  title: string;
  author: string;
  startWord: number;
  endWord: number;
  excerpt: string;
}

// Compressed transcripts must be decoded in the app. Update/delete triggers
// invalidate derived rows; only pending sources are decoded on the next search.
export const refreshTranscriptSearch = (db: Database): number => db.transaction(() => {
  const pending = db.query(`
    SELECT content_id, title, author, transcript FROM content
    WHERE NOT EXISTS (
      SELECT 1 FROM transcript_search_indexed i WHERE i.content_id = content.content_id
    )
  `).all() as Array<{ content_id: string; title: string | null; author: string | null; transcript: unknown }>;
  const insert = db.query(`INSERT INTO transcript_search
    (content_id, chunk_index, start_word, end_word, title, author, text)
    VALUES (?, ?, ?, ?, ?, ?, ?)`);
  const mark = db.query("INSERT INTO transcript_search_indexed (content_id) VALUES (?)");
  for (const row of pending) {
    const chunks = chunkText(decodeTranscript(row.transcript), { maxWords: 400, overlapWords: 60 });
    for (const chunk of chunks) {
      insert.run(row.content_id, chunk.index, chunk.startWord, chunk.endWord,
        row.title || "", row.author || "", chunk.text);
    }
    mark.run(row.content_id);
  }
  return pending.length;
})();

export const searchTranscripts = (
  db: Database, query: string, limit = 10,
  options: { contentId?: string; textOnly?: boolean } = {}
): TranscriptSearchResult[] => {
  if (!query.trim()) throw new Error("Enter a keyword or FTS5 expression to search.");
  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new Error("Search limit must be an integer from 1 to 100.");
  }
  // Keep refresh and retrieval in one snapshot, including concurrent reruns.
  return db.transaction(() => {
    refreshTranscriptSearch(db);
    try {
      return db.query(`
        SELECT s.content_id AS contentId, c.content_type AS contentType,
          s.title, s.author, s.start_word + 1 AS startWord, s.end_word AS endWord,
          snippet(transcript_search, 6, '[', ']', ' … ', 48) AS excerpt
        FROM transcript_search s JOIN content c ON c.content_id = s.content_id
        WHERE transcript_search MATCH ? AND (? IS NULL OR s.content_id = ?)
        ORDER BY bm25(transcript_search, 0, 0, 0, 0, 2, 1, 1), s.content_id, s.chunk_index
        LIMIT ?
      `).all(options.textOnly ? `text : (${query})` : query,
        options.contentId ?? null, options.contentId ?? null, limit) as TranscriptSearchResult[];
    } catch (error) {
      throw new Error(`Could not search transcripts. Use keywords, a quoted phrase, or an FTS5 expression such as 'mold AND substrate'. ${error instanceof Error ? error.message : String(error)}`);
    }
  })();
};
