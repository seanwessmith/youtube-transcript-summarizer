import { type TextChunk } from "./rag.ts";

const STOP_WORDS = new Set(`a an the and or but if then of in on at to for from by with
  about into as is are was were be been being do does did have has had can could
  would should will may might i me my we our you your he she it its they their them
  this that these those what which who when where why how tell say said says explain
  please find search video videos transcript transcripts session sessions saved`.split(/\s+/));

// Normal search boxes accept prose, not FTS syntax. Quote every token so names,
// punctuation and words such as NOT cannot accidentally become query operators.
export const keywordQuery = (text: string, mode: "all" | "any" = "all"): string => {
  const tokens = [...new Set((text.normalize("NFKC").toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [])
    .filter(token => !STOP_WORDS.has(token)))].slice(0, 24);
  return tokens.map(token => `"${token}"`).join(mode === "all" ? " AND " : " OR ");
};

// Reciprocal rank fusion combines orders without comparing cosine and BM25
// scores, which measure different things. Duplicate hits get only one vote/list.
export const fuseRanks = <T>(lists: T[][], key: (value: T) => string): T[] => {
  const scores = new Map<string, { value: T; score: number; order: number }>();
  for (const list of lists) {
    const seen = new Set<string>();
    let rank = 0;
    for (const value of list) {
      const id = key(value);
      if (seen.has(id)) continue;
      seen.add(id);
      const entry = scores.get(id) || { value, score: 0, order: scores.size };
      entry.score += 1 / (60 + ++rank);
      scores.set(id, entry);
    }
  }
  return [...scores.values()].sort((a, b) => b.score - a.score || a.order - b.order).map(e => e.value);
};

export const chunksForKeywordHits = (
  chunks: TextChunk[], hits: Array<{ startWord: number; endWord: number }>
): TextChunk[] => {
  const selected = new Map<number, TextChunk>();
  for (const hit of hits) {
    let best: TextChunk | undefined;
    let overlap = 0;
    for (const chunk of chunks) {
      // Search results are one-based inclusive; RAG chunks are zero-based/half-open.
      const size = Math.min(chunk.endWord, hit.endWord) - Math.max(chunk.startWord, hit.startWord - 1);
      if (size > overlap) { best = chunk; overlap = size; }
    }
    if (best) selected.set(best.index, best);
  }
  return [...selected.values()];
};

export const hybridChunks = async (
  semantic: () => Promise<TextChunk[]>, lexical: () => TextChunk[], limit: number
): Promise<TextChunk[]> => {
  let keywordChunks: TextChunk[] = [];
  try { keywordChunks = lexical(); } catch { /* Semantic retrieval remains available. */ }
  let semanticChunks: TextChunk[];
  try { semanticChunks = await semantic(); }
  catch (error) {
    if (!keywordChunks.length) throw error;
    semanticChunks = [];
  }
  return fuseRanks([semanticChunks, keywordChunks], chunk => String(chunk.index))
    .slice(0, limit).sort((a, b) => a.index - b.index);
};
