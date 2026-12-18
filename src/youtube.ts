export const sanitizeColorEnv = (): void => {
  if (process.env.NO_COLOR !== undefined && process.env.FORCE_COLOR !== undefined) {
    delete process.env.FORCE_COLOR;
  }
};

sanitizeColorEnv();

import { Database } from "bun:sqlite";
import { $ } from "bun";
import { confirm, expand, input, search, select } from "@inquirer/prompts";
import axios from "axios";
import * as dotenv from "dotenv";
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { parseArgs } from "node:util";
import OpenAI from "openai";

import { selectCaptionTracks, tryCaptionTracks } from "./captions.ts";
import { searchTranscripts } from "./transcript-search.ts";
import { chunksForKeywordHits, fuseRanks, hybridChunks, keywordQuery } from "./hybrid-retrieval.ts";
import { getYtDlpAuthArgs, describeYtDlpFailure, isCaptionRateLimit } from "./ytdlp-auth.ts";
import { getAppConfig, type ModelTaskProfile } from "./config.ts";
import { auditTopic, renderTopicAudit, saveTopicAudit } from "./topic-audit.ts";
import { hashFile, transcribeResumably, type ResumableTranscript } from "./transcription-checkpoint.ts";
import {
  backupDatabaseIfNeeded,
  clearCachedEmbeddings,
  decodeTranscript,
  encodeTranscript,
  openDatabase,
  resolveDatabasePath,
  type DatabaseHandle,
} from "./database.ts";

import {
  buildRagIndex,
  chunkText,
  cosineSimilarity,
  countWords,
  formatContext,
  selectRelevantChunks,
  type RagIndex,
  type TextChunk,
} from "./rag.ts";
import {
  exportSummaryHtml,
  formatSummaryForTerminal,
  openSummaryInBrowser,
  type SummaryDocument,
} from "./summary-output.ts";
import {
  aggregateMetrics,
  estimateCostMicrousd,
  formatRequestMetrics,
  normalizeTokenUsage,
  type CompletionResult,
  type RequestMetrics,
} from "./openai-metrics.ts";

dotenv.config({ quiet: true });

const isUsableExecutable = (candidate: string, validationArgs: string[]): boolean => {
  try {
    fs.accessSync(candidate, fs.constants.X_OK);
  } catch {
    return false;
  }

  if (validationArgs.length === 0) return true;

  const result = spawnSync(candidate, validationArgs, {
    stdio: "ignore",
    timeout: 5000,
  });
  return result.status === 0;
};

const findExecutable = (name: string, validationArgs: string[] = []): string | null => {
  const candidates = [
    ...new Set([
      ...((process.env.PATH || "")
        .split(path.delimiter)
        .filter(Boolean)
        .map((dirPath) => path.join(dirPath, name))),
      path.join(process.env.HOME || "", ".darkbloom", "bin", name),
      `/opt/homebrew/bin/${name}`,
      `/usr/local/bin/${name}`,
    ]),
  ];

  for (const candidate of candidates) {
    if (isUsableExecutable(candidate, validationArgs)) {
      return candidate;
    }
  }

  return null;
};

const resolveConfiguredExecutable = (
  configuredValue: string | undefined,
  defaultName: string,
  validationArgs: string[] = []
): string => {
  const configured = configuredValue?.trim();
  if (configured) {
    return configured.includes(path.sep)
      ? configured
      : findExecutable(configured, validationArgs) || configured;
  }

  return findExecutable(defaultName, validationArgs) || defaultName;
};

const YTDLP_BIN = resolveConfiguredExecutable(process.env.YTDLP_BIN, "yt-dlp", [
  "--version",
]);
const FFMPEG_BIN = resolveConfiguredExecutable(process.env.FFMPEG_BIN, "ffmpeg", [
  "-version",
]);
const WHISPER_CLI_BIN =
  process.env.WHISPER_CLI_BIN || "./whisper.cpp/build/bin/whisper-cli";
const WHISPER_MODEL_PATH =
  process.env.WHISPER_MODEL_PATH || "./whisper.cpp/models/ggml-large-v3-turbo.bin";

const DEFAULT_SUMMARY_CHUNK_CONCURRENCY = 3;
const MAX_SUMMARY_CHUNK_CONCURRENCY = 8;
const DEFAULT_YTDLP_CONCURRENT_FRAGMENTS = 8;
const MAX_YTDLP_CONCURRENT_FRAGMENTS = 16;
export const WHISPER_AUDIO_FORMAT_SELECTOR = "bestaudio[abr<=80]/bestaudio/best";

export const getSummaryChunkConcurrency = (
  rawValue = process.env.SUMMARY_CHUNK_CONCURRENCY
): number => {
  const parsed = Number.parseInt(rawValue?.trim() ?? "", 10);
  if (!Number.isFinite(parsed) || parsed < 1) {
    return DEFAULT_SUMMARY_CHUNK_CONCURRENCY;
  }

  return Math.min(parsed, MAX_SUMMARY_CHUNK_CONCURRENCY);
};

export const getYtDlpConcurrentFragments = (
  rawValue = process.env.YTDLP_CONCURRENT_FRAGMENTS
): number => {
  const parsed = Number.parseInt(rawValue?.trim() ?? "", 10);
  if (!Number.isFinite(parsed) || parsed < 1) {
    return DEFAULT_YTDLP_CONCURRENT_FRAGMENTS;
  }

  return Math.min(parsed, MAX_YTDLP_CONCURRENT_FRAGMENTS);
};

const appConfig = getAppConfig();
const PROVIDERS = {
  SUMMARY: appConfig.summary,
  QA: appConfig.qa,
  EMBEDDING_MODEL: appConfig.embeddingModel,
};
const TRANSCRIPT_LANGUAGE = appConfig.transcriptLanguage;

const SUMMARY_CHUNK_CONFIG = { maxWords: 4000, overlapWords: 180 };
const SUMMARY_MAX_CHARS = 22000;
const SUMMARY_RETRY_SPLIT_MIN_WORDS = 800;
const SUMMARY_RETRY_SPLIT_OVERLAP_WORDS = 80;
const SUMMARY_CHUNK_CONCURRENCY = getSummaryChunkConcurrency();
const YTDLP_CONCURRENT_FRAGMENTS = getYtDlpConcurrentFragments();
export const DIRECT_CONTEXT_MAX_CHARS = 500_000;
const QA_CHUNK_CONFIG = { maxWords: 1200, overlapWords: 150 };
const QA_CONTEXT_CHUNKS = 4;
const QA_MIN_RELEVANCE_SCORE = 0.2;
const FIND_MATCH_THRESHOLD = 0.8;
const FIND_EMBEDDING_KIND = "find_summary";
const EMBEDDING_BATCH_SIZE = 16;
const UNSUPPORTED_ANSWER =
  "I couldn't find support for that in the retrieved transcript excerpts.";
const NO_CAPTION_PATTERNS = [
  /there are no subtitles/i,
  /has no subtitles/i,
  /requested subtitles.*not available/i,
  /requested languages?.*not available/i,
  /no automatic captions/i,
  /subtitles are not available/i,
  /video doesn't have subtitles/i,
];

const SUPPORTED_CONTENT_TYPES = ["youtube", "vimeo", "x", "ispot"] as const;
type ContentType = (typeof SUPPORTED_CONTENT_TYPES)[number];


interface ContentData {
  contentId: string;
  contentType: ContentType;
  sourceId: string;
  sourceUrl: string;
  title: string;
  transcript: string;
  summary: string;
  summaryMetrics?: RequestMetrics | null;
  createdAt?: string;
}

interface StoredContentRow {
  content_id: string;
  content_type: string;
  title: string | null;
  audio_url: string | null;
  transcript: unknown;
  summary: string | null;
  summary_model?: string | null;
  summary_input_tokens?: number | null;
  summary_cached_input_tokens?: number | null;
  summary_output_tokens?: number | null;
  summary_duration_ms?: number | null;
  summary_cost_microusd?: number | null;
  created_at?: string;
}

interface QARow {
  id: number;
  question: string;
  answer: string;
  model?: string | null;
  input_tokens?: number | null;
  cached_input_tokens?: number | null;
  output_tokens?: number | null;
  duration_ms?: number | null;
  cost_microusd?: number | null;
  created_at?: string;
}

interface TranscriptOptions {
  forceRefresh?: boolean;
}


const clearTerminal = () => {
  if (!process.stdout.isTTY) return;
  process.stdout.write("\x1b[2J\x1b[3J\x1b[H");
};

const printSummary = (data: ContentData, options: { clearBefore?: boolean } = {}) => {
  if (options.clearBefore) clearTerminal();
  const terminalWidth = process.stdout.columns
    ? Math.max(40, process.stdout.columns - 2)
    : 88;
  const useColor = Boolean(process.stdout.isTTY && process.env.NO_COLOR === undefined);
  console.log(
    `\n${formatSummaryForTerminal(data.title, data.summary, {
      width: terminalWidth,
      useColor,
    })}\n`
  );
  if (data.summaryMetrics) {
    console.log(`Summary usage: ${formatRequestMetrics(data.summaryMetrics)}\n`);
  }
};

interface StoredContentEmbeddingRow {
  content_id: string;
  source_text: string;
  embedding: string;
}

interface StoredChunkEmbeddingRow {
  chunk_index: number;
  start_word: number;
  end_word: number;
  text: string;
  embedding: string;
}

interface PersistedChunkEmbedding {
  chunk: TextChunk;
  embedding: number[];
}

export interface OpenAIErrorDetails {
  status?: number;
  code?: string;
  type?: string;
  message: string;
  requestId?: string;
}

export class OpenAIRequestError extends Error {
  details: OpenAIErrorDetails;

  constructor(details: OpenAIErrorDetails) {
    super(`OpenAI API Error: ${formatOpenAIError(details)}`);
    this.name = "OpenAIRequestError";
    this.details = details;
  }
}

let openaiClient: OpenAI | undefined;

const getOpenAIClient = (): OpenAI => {
  const apiKey = process.env.OPENAI_API_KEY?.trim();
  if (!apiKey) {
    throw new Error("OPENAI_API_KEY is required for this action.");
  }

  if (!openaiClient) {
    openaiClient = new OpenAI({
      apiKey,
      maxRetries: 0,
      organization: null,
      project: null,
    });
  }
  return openaiClient;
};


const encodeEmbedding = (embedding: number[]): string => JSON.stringify(embedding);

const decodeEmbedding = (raw: string): number[] => {
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) && parsed.every((value) => typeof value === "number")
      ? parsed
      : [];
  } catch {
    return [];
  }
};

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function mapWithConcurrency<T, R>(
  items: T[],
  concurrency: number,
  mapper: (item: T, index: number) => Promise<R>
): Promise<R[]> {
  if (items.length === 0) return [];

  const results = new Array<R>(items.length);
  const workerCount = Math.min(Math.max(1, Math.floor(concurrency)), items.length);
  let nextIndex = 0;

  const workers = Array.from({ length: workerCount }, async () => {
    while (true) {
      const currentIndex = nextIndex;
      nextIndex += 1;

      if (currentIndex >= items.length) return;

      results[currentIndex] = await mapper(items[currentIndex], currentIndex);
    }
  });

  await Promise.all(workers);
  return results;
}

const getHeaderValue = (
  headers: Headers | Record<string, string> | undefined,
  key: string
): string | undefined => {
  if (!headers) return undefined;
  if (headers instanceof Headers) {
    return headers.get(key) ?? undefined;
  }

  const match = Object.entries(headers).find(
    ([headerKey]) => headerKey.toLowerCase() === key.toLowerCase()
  );
  return match?.[1];
};

const getOpenAIErrorDetails = (error: unknown): OpenAIErrorDetails => {
  const candidate = error as {
    status?: number;
    statusCode?: number;
    code?: string;
    type?: string;
    message?: string;
    request_id?: string;
    headers?: Headers | Record<string, string>;
    error?: {
      code?: string;
      type?: string;
      message?: string;
    };
    response?: {
      headers?: Headers | Record<string, string>;
      data?: {
        error?: {
          code?: string;
          type?: string;
          message?: string;
        };
      };
    };
  };

  const responseError = candidate.response?.data?.error;
  const nestedError = candidate.error;
  const status = candidate.status ?? candidate.statusCode;
  const message =
    responseError?.message ||
    nestedError?.message ||
    candidate.message ||
    (error instanceof Error ? error.message : String(error));
  const code = responseError?.code || nestedError?.code || candidate.code;
  const type = responseError?.type || nestedError?.type || candidate.type;
  const requestId =
    candidate.request_id ||
    getHeaderValue(candidate.headers, "x-request-id") ||
    getHeaderValue(candidate.response?.headers, "x-request-id");

  return {
    status,
    code,
    type,
    message,
    requestId,
  };
};

const formatOpenAIError = (details: OpenAIErrorDetails): string =>
  [
    details.message.trim(),
    details.code ? `code=${details.code}` : "",
    details.type ? `type=${details.type}` : "",
    details.status ? `status=${details.status}` : "",
    details.requestId ? `request_id=${details.requestId}` : "",
  ]
    .filter(Boolean)
    .join(" | ");

const isOpenAIRequestTooLarge = (details: OpenAIErrorDetails): boolean => {
  const message = details.message.toLowerCase();
  return (
    details.status === 431 ||
    details.code === "request_headers_too_large" ||
    message.includes("too large") ||
    message.includes("context length") ||
    message.includes("too many tokens") ||
    message.includes("maximum context")
  );
};

const createTempDir = (prefix: string): string =>
  fs.mkdtempSync(path.join(os.tmpdir(), prefix));

const removeDir = (dirPath: string) => {
  fs.rmSync(dirPath, { recursive: true, force: true });
};

const listMatchingFiles = (
  dirPath: string,
  predicate: (fileName: string) => boolean
): string[] =>
  fs
    .readdirSync(dirPath)
    .filter(predicate)
    .sort((a, b) => a.localeCompare(b))
    .map((fileName) => path.join(dirPath, fileName));

const readProcessOutput = (value: unknown): string => {
  if (!value) return "";
  if (typeof value === "string") return value;
  if (value instanceof Uint8Array) return new TextDecoder().decode(value);
  if (value instanceof ArrayBuffer) {
    return new TextDecoder().decode(new Uint8Array(value));
  }
  if (ArrayBuffer.isView(value)) {
    return new TextDecoder().decode(
      new Uint8Array(value.buffer, value.byteOffset, value.byteLength)
    );
  }
  return String(value);
};

const collapseWhitespace = (text: string): string =>
  text.replace(/\s+/g, " ").trim();

const getProcessFailureOutput = (error: unknown): string => {
  const failure = error as { stderr?: unknown; stdout?: unknown };
  return [
    readProcessOutput(failure.stderr),
    readProcessOutput(failure.stdout),
    error instanceof Error ? error.message : String(error),
  ]
    .filter(Boolean)
    .join("\n")
    .trim();
};

const describeProcessError = (error: unknown): string => {
  const output = getProcessFailureOutput(error);
  if (!output) return "unknown process failure";

  const bestLine = output
    .split(/\r?\n/)
    .map((line) => collapseWhitespace(line))
    .find(Boolean);

  return bestLine || collapseWhitespace(output);
};

const ensureLocalFile = (filePath: string, description: string) => {
  if (!filePath.includes(path.sep)) return;
  if (!fs.existsSync(filePath)) {
    throw new Error(`${description} not found: ${filePath}`);
  }
};

const normalizeTranscriptText = (text: string): string =>
  text.replace(/\r/g, "").replace(/\n{3,}/g, "\n\n").trim();

interface VttCue {
  text: string;
  words: string[];
}

const cleanVttCueText = (lines: string[]): string =>
  lines
    .join(" ")
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();

const parseVttCues = (raw: string): VttCue[] =>
  raw
    .replace(/\r/g, "")
    .split(/\n{2,}/)
    .flatMap((block) => {
      const lines = block.split("\n");
      const timingLineIndex = lines.findIndex((line) => line.includes("-->"));
      if (timingLineIndex < 0) return [];

      const text = cleanVttCueText(lines.slice(timingLineIndex + 1));
      return text ? [{ text, words: text.split(/\s+/) }] : [];
    });

const findRollingCueOverlap = (
  transcriptWords: string[],
  cueWords: string[]
): number => {
  const maxOverlap = Math.min(transcriptWords.length, cueWords.length);

  for (let overlap = maxOverlap; overlap > 0; overlap -= 1) {
    const transcriptStart = transcriptWords.length - overlap;
    let matches = true;

    for (let index = 0; index < overlap; index += 1) {
      if (transcriptWords[transcriptStart + index] !== cueWords[index]) {
        matches = false;
        break;
      }
    }

    if (matches) return overlap;
  }

  return 0;
};

export const extractVttText = (raw: string): string => {
  const cues = parseVttCues(raw);
  const usesRollingCues = /<\d{2}:\d{2}(?::\d{2})?\.\d{3}>/.test(raw);

  if (!usesRollingCues) {
    return cues.map((cue) => cue.text).join(" ").trim();
  }

  const transcriptWords: string[] = [];
  for (const cue of cues) {
    const overlap = findRollingCueOverlap(transcriptWords, cue.words);
    transcriptWords.push(...cue.words.slice(overlap));
  }

  return transcriptWords.join(" ").trim();
};

export const getVideoId = (input: string): string => {
  const trimmed = input.trim();
  if (/^[A-Za-z0-9_-]{11}$/.test(trimmed)) return trimmed;

  const withProtocol = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;

  try {
    const url = new URL(withProtocol);

    if (url.hostname === "youtu.be") {
      const candidate = url.pathname.split("/").filter(Boolean)[0] ?? "";
      return /^[A-Za-z0-9_-]{11}$/.test(candidate) ? candidate : "";
    }

    if (
      url.hostname === "youtube.com" ||
      url.hostname === "www.youtube.com" ||
      url.hostname === "m.youtube.com"
    ) {
      const watchId = url.searchParams.get("v");
      if (watchId && /^[A-Za-z0-9_-]{11}$/.test(watchId)) return watchId;

      const parts = url.pathname.split("/").filter(Boolean);
      const marker = parts.findIndex((part) =>
        ["embed", "shorts", "live"].includes(part)
      );
      if (marker >= 0) {
        const candidate = parts[marker + 1] ?? "";
        return /^[A-Za-z0-9_-]{11}$/.test(candidate) ? candidate : "";
      }
    }
  } catch {
    // Fall back to the regex below.
  }

  const fallbackMatch = trimmed.match(
    /(?:youtu\.be\/|youtube\.com\/(?:embed|shorts|live)\/|\/(?:embed|shorts|live)\/)([A-Za-z0-9_-]{11})/
  );
  return fallbackMatch?.[1] ?? "";
};

const getVimeoId = (input: string): string => {
  const trimmed = input.trim();
  if (/^\d{6,}$/.test(trimmed)) return trimmed;

  const withProtocol = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;

  try {
    const url = new URL(withProtocol);
    const hostname = url.hostname.replace(/^www\./, "");
    const parts = url.pathname.split("/").filter(Boolean);

    if (hostname === "vimeo.com") {
      const numericPart = parts.find((part) => /^\d+$/.test(part));
      return numericPart ?? "";
    }

    if (hostname === "player.vimeo.com") {
      const marker = parts.findIndex((part) => part === "video");
      const candidate = marker >= 0 ? parts[marker + 1] ?? "" : "";
      return /^\d+$/.test(candidate) ? candidate : "";
    }
  } catch {
    // Fall back to the regex below.
  }

  const fallbackMatch = trimmed.match(
    /(?:vimeo\.com\/(?:.*\/)?|player\.vimeo\.com\/video\/)(\d+)/
  );
  return fallbackMatch?.[1] ?? "";
};

const getXPostId = (input: string): string => {
  const trimmed = input.trim();
  const withProtocol = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;

  try {
    const url = new URL(withProtocol);
    const hostname = url.hostname.replace(/^www\./, "");
    const parts = url.pathname.split("/").filter(Boolean);

    if (
      hostname === "x.com" ||
      hostname === "twitter.com" ||
      hostname === "mobile.twitter.com"
    ) {
      const marker = parts.findIndex((part) =>
        ["status", "statuses"].includes(part)
      );
      const candidate = marker >= 0 ? parts[marker + 1] ?? "" : "";
      return /^\d{10,}$/.test(candidate) ? candidate : "";
    }
  } catch {
    // Fall back to the regex below.
  }

  const fallbackMatch = trimmed.match(
    /(?:x\.com|twitter\.com|mobile\.twitter\.com)\/[^/]+\/status(?:es)?\/(\d{10,})/
  );
  return fallbackMatch?.[1] ?? "";
};

// Broadcast IDs are alphanumeric and identify a different X resource than posts.
const getXBroadcastId = (input: string): string => {
  try {
    const trimmed = input.trim();
    const url = new URL(/^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`);
    const hostname = url.hostname.replace(/^www\./, "").toLowerCase();
    if (!["x.com", "twitter.com", "mobile.twitter.com"].includes(hostname)) return "";
    return url.pathname.match(/^\/i\/broadcasts\/([A-Za-z0-9]{13})\/?$/)?.[1] ?? "";
  } catch {
    return "";
  }
};

export const getCanonicalContentUrl = (contentType: ContentType, sourceId: string): string => {
  if (contentType === "youtube") return `https://www.youtube.com/watch?v=${sourceId}`;
  if (contentType === "vimeo") return `https://vimeo.com/${sourceId}`;
  if (contentType === "ispot") return `https://www.ispot.tv/ad/${sourceId}`;
  return sourceId.startsWith("broadcast:")
    ? `https://x.com/i/broadcasts/${sourceId.slice("broadcast:".length)}`
    : `https://x.com/i/status/${sourceId}`;
};

const isContentType = (value: string): value is ContentType =>
  SUPPORTED_CONTENT_TYPES.includes(value as ContentType);

const getContentTypeLabel = (contentType: ContentType): string => {
  switch (contentType) {
    case "youtube":
      return "YouTube";
    case "vimeo":
      return "Vimeo";
    case "x":
      return "X";
    case "ispot":
      return "iSpot";
  }
};

const getISpotAdId = (input: string): string => {
  try {
    const trimmed = input.trim();
    const url = new URL(/^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`);
    const hostname = url.hostname.replace(/^www\./, "").toLowerCase();
    if (hostname !== "ispot.tv") return "";
    return url.pathname.match(/^\/ad\/([A-Za-z0-9]+)(?:\/[^/]*)?\/?$/)?.[1] ?? "";
  } catch {
    return "";
  }
};

const getStorageContentId = (contentType: ContentType, sourceId: string): string =>
  contentType === "youtube" ? sourceId : `${contentType}:${sourceId}`;

const getSourceIdFromStorage = (
  contentId: string,
  contentType: ContentType
): string => {
  const prefix = `${contentType}:`;
  return contentId.startsWith(prefix) ? contentId.slice(prefix.length) : contentId;
};

interface ParsedContentInput {
  contentType: ContentType;
  sourceId: string;
  contentId: string;
  canonicalUrl: string;
}

export const parseContentInput = (input: string): ParsedContentInput | null => {
  const youtubeId = getVideoId(input);
  if (youtubeId) {
    return {
      contentType: "youtube",
      sourceId: youtubeId,
      contentId: getStorageContentId("youtube", youtubeId),
      canonicalUrl: `https://www.youtube.com/watch?v=${youtubeId}`,
    };
  }

  const vimeoId = getVimeoId(input);
  if (vimeoId) {
    return {
      contentType: "vimeo",
      sourceId: vimeoId,
      contentId: getStorageContentId("vimeo", vimeoId),
      canonicalUrl: `https://vimeo.com/${vimeoId}`,
    };
  }

  const iSpotAdId = getISpotAdId(input);
  if (iSpotAdId) {
    return {
      contentType: "ispot",
      sourceId: iSpotAdId,
      contentId: getStorageContentId("ispot", iSpotAdId),
      canonicalUrl: getCanonicalContentUrl("ispot", iSpotAdId),
    };
  }

  const xBroadcastId = getXBroadcastId(input);
  if (xBroadcastId) {
    const sourceId = `broadcast:${xBroadcastId}`;
    return {
      contentType: "x",
      sourceId,
      contentId: getStorageContentId("x", sourceId),
      canonicalUrl: getCanonicalContentUrl("x", sourceId),
    };
  }

  const xPostId = getXPostId(input);
  if (xPostId) {
    return {
      contentType: "x",
      sourceId: xPostId,
      contentId: getStorageContentId("x", xPostId),
      canonicalUrl: `https://x.com/i/status/${xPostId}`,
    };
  }

  return null;
};

const getContentUrl = (data: ContentData): string => {
  if (data.sourceUrl) return data.sourceUrl;

  return getCanonicalContentUrl(data.contentType, data.sourceId);
};

const getSummaryDocument = (data: ContentData): SummaryDocument => ({
  contentId: data.contentId,
  title: data.title,
  summary: data.summary,
  sourceUrl: getContentUrl(data),
});

const getFetchableUrl = (input: string, content: ParsedContentInput): string => {
  const trimmed = input.trim();
  return /^(https?:\/\/|www\.)/i.test(trimmed) ? trimmed : content.canonicalUrl;
};

const formatProviderLabel = (contentType: string): string =>
  isContentType(contentType) ? getContentTypeLabel(contentType) : "Video";

const isNoCaptionFailure = (output: string): boolean =>
  NO_CAPTION_PATTERNS.some((pattern) => pattern.test(output));

const getSearchText = (row: ContentData): string =>
  row.summary.trim() || row.title.trim() || row.contentId;

const metricsFromStoredValues = (values: {
  model?: string | null;
  inputTokens?: number | null;
  cachedInputTokens?: number | null;
  outputTokens?: number | null;
  durationMs?: number | null;
  costMicrousd?: number | null;
}): RequestMetrics | null =>
  values.model
    ? {
        model: values.model,
        inputTokens: values.inputTokens ?? 0,
        cachedInputTokens: values.cachedInputTokens ?? 0,
        outputTokens: values.outputTokens ?? 0,
        durationMs: values.durationMs ?? 0,
        estimatedCostMicrousd: values.costMicrousd ?? null,
      }
    : null;

const toContentData = (row: StoredContentRow | null): ContentData | null => {
  if (!row) return null;
  const contentType = isContentType(row.content_type) ? row.content_type : "youtube";
  const sourceId = getSourceIdFromStorage(row.content_id, contentType);
  const providerLabel = getContentTypeLabel(contentType);

  return {
    contentId: row.content_id,
    contentType,
    sourceId,
    sourceUrl: row.audio_url?.trim() || "",
    title: row.title?.trim() || `${providerLabel} video ${sourceId}`,
    transcript: decodeTranscript(row.transcript),
    summary: validateExactQuotes(row.summary?.trim() || "", decodeTranscript(row.transcript)),
    summaryMetrics: metricsFromStoredValues({
      model: row.summary_model,
      inputTokens: row.summary_input_tokens,
      cachedInputTokens: row.summary_cached_input_tokens,
      outputTokens: row.summary_output_tokens,
      durationMs: row.summary_duration_ms,
      costMicrousd: row.summary_cost_microusd,
    }),
    createdAt: row.created_at,
  };
};

async function fetchContentTitle(content: ParsedContentInput): Promise<string> {
  const providerLabel = getContentTypeLabel(content.contentType);
  if (content.contentType === "ispot") {
    return `${providerLabel} ad ${content.sourceId}`;
  }
  try {
    const url = (() => {
      switch (content.contentType) {
        case "youtube":
          return `https://www.youtube.com/oembed?url=${encodeURIComponent(
            content.canonicalUrl
          )}&format=json`;
        case "vimeo":
          return `https://vimeo.com/api/oembed.json?url=${encodeURIComponent(
            content.canonicalUrl
          )}`;
        case "x":
          return `https://publish.twitter.com/oembed?url=${encodeURIComponent(
            content.canonicalUrl
          )}`;
      }
    })();
    const { data } = await axios.get<{ title?: string; author_name?: string }>(url);
    return (
      data.title?.trim() ||
      data.author_name?.trim() ||
      `${providerLabel} video ${content.sourceId}`
    );
  } catch {
    return `${providerLabel} video ${content.sourceId}`;
  }
}

export async function fetchCaptionsWithYtDlp(
  videoUrl: string,
  sourceId: string
): Promise<string | null> {
  ensureLocalFile(YTDLP_BIN, "yt-dlp binary");

  const tmpDir = createTempDir("yt-captions-");
  const outputTemplate = path.join(tmpDir, "%(id)s.%(ext)s");

  try {
    const metadataResult = await $`${YTDLP_BIN} ${getYtDlpAuthArgs()} --no-warnings --skip-download --dump-single-json ${videoUrl}`.quiet();
    const metadata = JSON.parse(metadataResult.stdout.toString());
    const tracks = selectCaptionTracks(metadata, TRANSCRIPT_LANGUAGE);
    return await tryCaptionTracks(tracks, async (track) => {
      // Keep failed/partial downloads out of subsequent attempts.
      for (const file of listMatchingFiles(tmpDir, () => true)) fs.unlinkSync(file);
      const flags = track.automatic
        ? ["--write-auto-sub", "--no-write-sub"]
        : ["--write-sub", "--no-write-auto-sub"];
      const languagePattern = track.language.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      await $`${YTDLP_BIN} ${getYtDlpAuthArgs()} --no-warnings --skip-download ${flags} --sub-lang ${languagePattern} --sub-format vtt -o ${outputTemplate} ${videoUrl}`.quiet();
      const files = listMatchingFiles(tmpDir, (name) => name.endsWith(".vtt"));
      const file = files.find((file) => path.basename(file).startsWith(sourceId)) ?? files[0];
      return file ? extractVttText(fs.readFileSync(file, "utf8")) || null : null;
    }, (error) => {
      const output = getProcessFailureOutput(error);
      return isCaptionRateLimit(output) || isNoCaptionFailure(output);
    });
  } catch (error) {
    const output = getProcessFailureOutput(error);
    if (/live event will begin/i.test(output)) {
      throw new Error(
        "Cannot process upcoming live streams. Wait until the stream has finished."
      );
    }
    if (/this video is unavailable/i.test(output)) {
      throw new Error("Video is unavailable or private.");
    }
    if (isCaptionRateLimit(output)) {
      console.warn("YouTube rate-limited captions; trying audio download and local Whisper transcription.");
      return null;
    }
    if (isNoCaptionFailure(output)) {
      console.warn("Captions unavailable, falling back to Whisper.");
      return null;
    }

    throw new Error(`yt-dlp caption fetch failed: ${describeYtDlpFailure(describeProcessError(error))}`);
  } finally {
    removeDir(tmpDir);
  }
}

async function transcribeVideoWithWhisper(videoUrl: string): Promise<ResumableTranscript> {
  ensureLocalFile(YTDLP_BIN, "yt-dlp binary");
  ensureLocalFile(FFMPEG_BIN, "ffmpeg binary");
  ensureLocalFile(WHISPER_CLI_BIN, "Whisper CLI binary");
  ensureLocalFile(WHISPER_MODEL_PATH, "Whisper model");
  const whisperInfo = fs.statSync(WHISPER_CLI_BIN);
  return transcribeResumably({
    cacheRoot: process.env.TRANSCRIPTION_CACHE_DIR || path.join(os.homedir(), ".cache", "youtube-transcript-summarizer", "transcriptions"),
    identity: {
      videoUrl, language: TRANSCRIPT_LANGUAGE, modelHash: await hashFile(WHISPER_MODEL_PATH),
      toolVersion: `${path.resolve(WHISPER_CLI_BIN)}:${whisperInfo.size}:${whisperInfo.mtimeMs}`,
      audioFormat: WHISPER_AUDIO_FORMAT_SELECTOR,
    },
    progress(completed, total) {
      if (completed) console.log(`Resuming transcription: ${completed}/${total} chunks already saved.`);
    },
    async prepare(downloadDirectory, chunkDirectory) {
      let audioFile = listMatchingFiles(downloadDirectory, (name) => /^audio\.[a-z0-9]+$/i.test(name))[0];
      if (!audioFile) {
        const template = path.join(downloadDirectory, "audio.%(ext)s");
        try {
          await $`${YTDLP_BIN} ${getYtDlpAuthArgs()} --no-warnings --concurrent-fragments ${YTDLP_CONCURRENT_FRAGMENTS} -f ${WHISPER_AUDIO_FORMAT_SELECTOR} -o ${template} ${videoUrl}`.quiet();
        } catch (error) { throw new Error(`yt-dlp audio download failed: ${describeYtDlpFailure(describeProcessError(error))}`); }
        audioFile = listMatchingFiles(downloadDirectory, (name) => /^audio\.[a-z0-9]+$/i.test(name))[0];
      }
      if (!audioFile) throw new Error("yt-dlp did not produce an audio file for transcription.");
      const extension = path.extname(audioFile);
      if (!extension) throw new Error("yt-dlp produced audio without a usable extension.");
      const template = path.join(chunkDirectory, `chunk_%03d${extension}`);
      try {
        await $`${FFMPEG_BIN} -y -hide_banner -loglevel error -i ${audioFile} -map 0:a:0 -vn -f segment -segment_time 600 -c:a copy ${template}`.quiet();
      } catch (error) { throw new Error(`ffmpeg audio segmentation failed: ${describeProcessError(error)}`); }
      return listMatchingFiles(chunkDirectory, (name) => name.startsWith("chunk_") && path.extname(name) === extension).map((file) => path.basename(file));
    },
    async transcribe(chunkFile, workDirectory, index, total) {
      const wavPath = path.join(workDirectory, "audio.wav");
      const outputBase = path.join(workDirectory, "transcript");
      console.log(`Transcribing chunk ${index + 1}/${total}...`);
      try {
        await $`${FFMPEG_BIN} -y -hide_banner -loglevel error -i ${chunkFile} -ar 16000 -ac 1 ${wavPath}`.quiet();
      } catch (error) { throw new Error(`ffmpeg WAV conversion failed for chunk ${index + 1}: ${describeProcessError(error)}`); }
      try {
        await $`${WHISPER_CLI_BIN} --flash-attn --no-prints --output-txt --output-file ${outputBase} --language ${TRANSCRIPT_LANGUAGE} --model ${WHISPER_MODEL_PATH} --file ${wavPath}`.quiet();
      } catch (error) { throw new Error(`Whisper transcription failed for chunk ${index + 1}: ${describeProcessError(error)}`); }
      const transcriptPath = `${outputBase}.txt`;
      if (!fs.existsSync(transcriptPath)) throw new Error("Whisper did not produce a chunk transcript.");
      return normalizeTranscriptText(fs.readFileSync(transcriptPath, "utf8"));
    },
  });
}

const storeQA = (
  database: DatabaseHandle,
  contentId: string,
  question: string,
  result: CompletionResult
) => {
  backupDatabaseIfNeeded(database);
  database.db.run(
    `INSERT INTO qa (
       content_id, question, answer, model, input_tokens, cached_input_tokens,
       output_tokens, duration_ms, cost_microusd
     ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      contentId,
      question,
      result.text,
      result.metrics.model,
      result.metrics.inputTokens,
      result.metrics.cachedInputTokens,
      result.metrics.outputTokens,
      result.metrics.durationMs,
      result.metrics.estimatedCostMicrousd,
    ]
  );
};

const deleteSession = (
  database: DatabaseHandle,
  contentId: string
): { qaChanges: number; contentChanges: number } => {
  let qaChanges = 0;
  let contentChanges = 0;

  const tx = database.db.transaction(() => {
    qaChanges = database.db.run("DELETE FROM qa WHERE content_id = ?", [
      contentId,
    ]).changes;
    clearCachedEmbeddings(database.db, contentId);
    contentChanges = database.db.run(
      "DELETE FROM content WHERE content_id = ?",
      [contentId]
    ).changes;
  });

  backupDatabaseIfNeeded(database);
  tx();

  return { qaChanges, contentChanges };
};

async function getOrCreateTranscript(
  database: DatabaseHandle,
  url: string,
  options: TranscriptOptions = {}
): Promise<ContentData> {
  const content = parseContentInput(url);
  if (!content) {
    throw new Error("Only YouTube, Vimeo, X, and supported iSpot ad URLs are supported.");
  }
  const fetchableUrl = getFetchableUrl(url, content);

  const existing = toContentData(
    database.db
      .query(
        "SELECT * FROM content WHERE content_id = ? AND content_type = ?"
      )
      .get(content.contentId, content.contentType) as StoredContentRow | null
  );

  if (existing && !options.forceRefresh) return existing;

  const titlePromise = fetchContentTitle(content);

  let transcript = await fetchCaptionsWithYtDlp(fetchableUrl, content.sourceId);
  let transcription: ResumableTranscript | undefined;
  if (!transcript) {
    transcription = await transcribeVideoWithWhisper(fetchableUrl);
    transcript = transcription.text;
  }

  const title = await titlePromise;
  const summaryResult = await summarizeTranscript(transcript);
  const summary = summaryResult.text;

  backupDatabaseIfNeeded(database);

  if (existing) {
    let clearedQaCount = 0;
    const tx = database.db.transaction(() => {
      clearedQaCount = database.db.run("DELETE FROM qa WHERE content_id = ?", [
        content.contentId,
      ]).changes;
      clearCachedEmbeddings(database.db, content.contentId);
      database.db.run(
        `UPDATE content
         SET title = ?, author = ?, audio_url = ?, transcript = ?, summary = ?,
             summary_model = ?, summary_input_tokens = ?,
             summary_cached_input_tokens = ?, summary_output_tokens = ?,
             summary_duration_ms = ?, summary_cost_microusd = ?,
             created_at = CURRENT_TIMESTAMP
         WHERE content_id = ? AND content_type = ?`,
        [
          title,
          "",
          fetchableUrl,
          encodeTranscript(transcript),
          summary,
          summaryResult.metrics.model,
          summaryResult.metrics.inputTokens,
          summaryResult.metrics.cachedInputTokens,
          summaryResult.metrics.outputTokens,
          summaryResult.metrics.durationMs,
          summaryResult.metrics.estimatedCostMicrousd,
          content.contentId,
          content.contentType,
        ]
      );
    });
    tx();
    console.log(
      `Re-ran ${content.contentId} and cleared ${clearedQaCount} cached Q&A entr${clearedQaCount === 1 ? "y" : "ies"}.`
    );
  } else {
    const tx = database.db.transaction(() => {
      database.db.run(
        `INSERT INTO content (
           content_id, content_type, title, author, audio_url, transcript, summary,
           summary_model, summary_input_tokens, summary_cached_input_tokens,
           summary_output_tokens, summary_duration_ms, summary_cost_microusd
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
          content.contentId,
          content.contentType,
          title,
          "",
          fetchableUrl,
          encodeTranscript(transcript),
          summary,
          summaryResult.metrics.model,
          summaryResult.metrics.inputTokens,
          summaryResult.metrics.cachedInputTokens,
          summaryResult.metrics.outputTokens,
          summaryResult.metrics.durationMs,
          summaryResult.metrics.estimatedCostMicrousd,
        ]
      );
      clearCachedEmbeddings(database.db, content.contentId);
    });
    tx();
    console.log("Transcript stored for", content.contentId);
  }

  try { transcription?.acknowledge(); }
  catch { console.warn("Transcript saved; its local resume cache could not yet be removed."); }

  return {
    contentId: content.contentId,
    contentType: content.contentType,
    sourceId: content.sourceId,
    sourceUrl: fetchableUrl,
    title,
    transcript,
    summary,
    summaryMetrics: summaryResult.metrics,
  };
}

async function retryWithBackoff<T>(
  fn: () => Promise<T>,
  maxRetries = 6,
  initialDelayMs = 5000
): Promise<T> {
  let lastError: unknown;

  for (let attempt = 0; attempt < maxRetries; attempt += 1) {
    try {
      return await fn();
    } catch (error) {
      lastError = error;
      const details = getOpenAIErrorDetails(error);
      const message = details.message;
      const isStatus429 = details.status === 429;
      const isInsufficientQuota =
        details.code === "insufficient_quota" ||
        details.type === "insufficient_quota" ||
        /insufficient_quota/i.test(message);
      const isRateLimit =
        !isInsufficientQuota &&
        (details.code === "rate_limit_exceeded" ||
          /rate limit/i.test(message) ||
          /too many requests/i.test(message) ||
          isStatus429);
      const isTimeout =
        message.toLowerCase().includes("timeout") ||
        message.includes("AbortError");

      if ((!isRateLimit && !isTimeout) || attempt === maxRetries - 1) {
        throw new OpenAIRequestError(details);
      }

      const backoffMs = initialDelayMs * 2 ** attempt + Math.random() * 1000;
      console.log(
        `${isTimeout ? "Timeout" : "Rate limited"} (${formatOpenAIError(details)}). Waiting ${Math.round(
          backoffMs / 1000
        )}s before retry ${attempt + 1}/${maxRetries}...`
      );
      await sleep(backoffMs);
    }
  }

  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

async function completeChat(
  profile: ModelTaskProfile,
  system: string,
  prompt: string
): Promise<CompletionResult> {
  const startedAt = performance.now();
  const response = await retryWithBackoff(() =>
    getOpenAIClient().responses.create({
      model: profile.model,
      instructions: system,
      input: prompt,
      reasoning: { effort: profile.reasoningEffort },
      text: { verbosity: profile.verbosity },
      store: false,
    })
  );
  const usage = normalizeTokenUsage(response.usage);
  return {
    text: response.output_text?.trim() || "",
    metrics: {
      model: profile.model,
      ...usage,
      durationMs: Math.max(0, Math.round(performance.now() - startedAt)),
      estimatedCostMicrousd: estimateCostMicrousd(profile.model, usage),
    },
  };
}

const splitByCharacterBudget = (
  chunk: TextChunk,
  maxChars: number
): TextChunk[] => {
  if (chunk.text.length <= maxChars) return [chunk];

  const words = chunk.text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];

  const safeMaxChars = Math.max(1, maxChars);
  const wordLengthPrefix = [0];
  for (const word of words) {
    wordLengthPrefix.push(wordLengthPrefix[wordLengthPrefix.length - 1] + word.length);
  }

  const rangeCharLength = (start: number, end: number): number =>
    wordLengthPrefix[end] - wordLengthPrefix[start] + Math.max(0, end - start - 1);

  const partCount = Math.max(1, Math.ceil(rangeCharLength(0, words.length) / safeMaxChars));
  const chunks: TextChunk[] = [];
  let startOffset = 0;

  while (startOffset < words.length) {
    const remainingParts = Math.max(1, partCount - chunks.length);
    const targetChars = Math.ceil(
      rangeCharLength(startOffset, words.length) / remainingParts
    );
    let endOffset = startOffset;
    let currentLength = 0;

    while (endOffset < words.length) {
      const nextLength =
        currentLength +
        (endOffset > startOffset ? 1 : 0) +
        words[endOffset].length;

      if (currentLength > 0 && nextLength > safeMaxChars) break;

      currentLength = nextLength;
      endOffset += 1;

      const remainingWords = words.length - endOffset;
      const remainingSlots = remainingParts - 1;
      if (
        remainingSlots > 0 &&
        remainingWords >= remainingSlots &&
        currentLength >= targetChars
      ) {
        break;
      }
    }

    if (endOffset === startOffset) {
      endOffset += 1;
    }

    chunks.push({
      index: chunks.length,
      startWord: chunk.startWord + startOffset,
      endWord: chunk.startWord + endOffset,
      text: words.slice(startOffset, endOffset).join(" "),
    });
    startOffset = endOffset;
  }

  return chunks;
};

export const chunkTranscriptForSummary = (
  transcript: string,
  wordOptions = SUMMARY_CHUNK_CONFIG,
  maxChars = SUMMARY_MAX_CHARS
): TextChunk[] =>
  chunkText(transcript, wordOptions)
    .flatMap((chunk) => splitByCharacterBudget(chunk, maxChars))
    .map((chunk, index) => ({ ...chunk, index }));

export const shouldUseDirectContext = (transcript: string): boolean =>
  transcript.length <= DIRECT_CONTEXT_MAX_CHARS;

type CompletionFunction = (
  profile: ModelTaskProfile,
  system: string,
  prompt: string
) => Promise<CompletionResult>;

const CHUNK_SUMMARY_INSTRUCTIONS = `You are a careful transcript summarizer. Your job is faithful compression, not creative interpretation.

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
- Advice or actions clearly stated by the speaker; write "None" if absent`;

const FINAL_SUMMARY_INSTRUCTIONS = `You are producing a final faithful summary of a video transcript.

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
- Advice or actions clearly stated by the speaker; write "None" if absent`;

const normalizeQuoteMatchText = (value: string): string =>
  value
    .normalize("NFKC")
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/[\u2013\u2014]/g, "-")
    .replace(/\s+/g, " ")
    .trim();

const quoteCandidateFromBullet = (value: string): string => {
  const withoutMarkdown = value
    .replace(/^\s*(?:\*\*|__)?/, "")
    .replace(/(?:\*\*|__)?\s*$/, "")
    .trim();
  const quoted = withoutMarkdown.match(/^["\u201C](.+)["\u201D][.!?]?$/);
  return (quoted?.[1] ?? withoutMarkdown).trim();
};

export const validateExactQuotes = (summary: string, transcript: string): string => {
  const normalizedTranscript = normalizeQuoteMatchText(transcript);
  const lines = summary.split(/\r?\n/);
  const output: string[] = [];
  let inQuoteSection = false;
  let quoteSectionHasContent = false;

  const finishQuoteSection = () => {
    if (inQuoteSection && !quoteSectionHasContent) {
      while (output.at(-1)?.trim() === "") output.pop();
      output.push("- None", "");
    }
  };

  for (const line of lines) {
    const heading = line.match(/^#{1,6}\s+(.+)$/);
    if (heading) {
      finishQuoteSection();
      inQuoteSection = heading[1].trim().toLowerCase() === "exact quotes";
      quoteSectionHasContent = false;
      output.push(line);
      continue;
    }

    if (!inQuoteSection) {
      output.push(line);
      continue;
    }

    const bullet = line.match(/^(\s*[-*+]\s+)(.+)$/);
    if (!bullet) {
      if (line.trim()) quoteSectionHasContent = true;
      output.push(line);
      continue;
    }

    const candidate = quoteCandidateFromBullet(bullet[2]);
    if (/^none[.!]?$/i.test(candidate)) {
      quoteSectionHasContent = true;
      output.push(line);
    } else if (
      candidate.length > 0 &&
      normalizedTranscript.includes(normalizeQuoteMatchText(candidate))
    ) {
      quoteSectionHasContent = true;
      output.push(line);
    }
  }

  finishQuoteSection();
  return output.join("\n").replace(/\n{3,}/g, "\n\n").trim();
};

async function summarizeOversizedChunk(
  chunk: string,
  chunkNum?: number,
  totalChunks?: number,
  complete: CompletionFunction = completeChat,
  profile: ModelTaskProfile = PROVIDERS.SUMMARY
): Promise<CompletionResult> {
  const wordCount = countWords(chunk);
  const splitWordCount = Math.max(
    SUMMARY_RETRY_SPLIT_MIN_WORDS,
    Math.ceil(wordCount / 2)
  );
  const parts = chunkTranscriptForSummary(
    chunk,
    {
      maxWords: splitWordCount,
      overlapWords: Math.min(SUMMARY_RETRY_SPLIT_OVERLAP_WORDS, splitWordCount - 1),
    },
    Math.max(4000, Math.floor(SUMMARY_MAX_CHARS / 2))
  );

  if (parts.length <= 1) {
    throw new Error("Unable to split oversized transcript chunk any further.");
  }

  console.log(
    `OpenAI rejected part ${chunkNum ?? "?"}${
      totalChunks ? `/${totalChunks}` : ""
    } as too large; retrying as ${parts.length} smaller parts...`
  );

  const summaries: CompletionResult[] = [];
  for (const part of parts) {
    summaries.push(
      await summarizeChunk(part.text, part.index + 1, parts.length, complete, profile)
    );
  }

  const combined = await complete(
    profile,
    `You are combining summaries from smaller pieces of one transcript part. Preserve only claims supported by those piece summaries and keep the same section format.`,
    `Combine these smaller summaries back into one summary for original part ${
      chunkNum ?? "?"
    }${totalChunks ? ` of ${totalChunks}` : ""}:\n\n${summaries
      .map((summary, index) => `=== Subpart ${index + 1} ===\n${summary.text}`)
      .join("\n\n")}`
  );
  return {
    text: combined.text,
    metrics: aggregateMetrics(profile.model, [
      ...summaries.map((summary) => summary.metrics),
      combined.metrics,
    ]),
  };
}

async function summarizeChunk(
  chunk: string,
  chunkNum?: number,
  totalChunks?: number,
  complete: CompletionFunction = completeChat,
  profile: ModelTaskProfile = PROVIDERS.SUMMARY
): Promise<CompletionResult> {
  const chunkInfo = totalChunks && totalChunks > 1
    ? `This is part ${chunkNum} of ${totalChunks}. `
    : "";
  console.log(`Sending ${countWords(chunk)} words to ${profile.model}...`);

  try {
    return await complete(
      profile,
      CHUNK_SUMMARY_INSTRUCTIONS,
      `${chunkInfo}Analyze this transcript excerpt and keep the summary faithful to this excerpt only.\n\n${chunk}`
    );
  } catch (error) {
    if (
      error instanceof OpenAIRequestError &&
      isOpenAIRequestTooLarge(error.details) &&
      countWords(chunk) > SUMMARY_RETRY_SPLIT_MIN_WORDS
    ) {
      return summarizeOversizedChunk(chunk, chunkNum, totalChunks, complete, profile);
    }

    throw error;
  }
}

async function summarizeTranscriptChunked(
  transcript: string,
  complete: CompletionFunction,
  profile: ModelTaskProfile
): Promise<CompletionResult> {
  const chunks = chunkTranscriptForSummary(transcript);
  if (chunks.length <= 1) {
    return summarizeChunk(transcript, undefined, undefined, complete, profile);
  }

  console.log(
    `Long transcript, splitting into ${chunks.length} chunks with up to ${SUMMARY_CHUNK_CONCURRENCY} concurrent summaries...`
  );
  const chunkSummaries = await mapWithConcurrency(
    chunks,
    SUMMARY_CHUNK_CONCURRENCY,
    async (chunk) => {
      console.log(`Summarizing chunk ${chunk.index + 1}/${chunks.length}...`);
      return summarizeChunk(chunk.text, chunk.index + 1, chunks.length, complete, profile);
    }
  );

  const combined = await complete(
    profile,
    FINAL_SUMMARY_INSTRUCTIONS,
    `Synthesize these part analyses into one final summary:\n\n${chunkSummaries
      .map((summary, index) => `=== Part ${index + 1} ===\n${summary.text}`)
      .join("\n\n")}`
  );
  return {
    text: combined.text,
    metrics: aggregateMetrics(profile.model, [
      ...chunkSummaries.map((summary) => summary.metrics),
      combined.metrics,
    ]),
  };
}

export async function summarizeTranscript(
  transcript: string,
  complete: CompletionFunction = completeChat,
  profile: ModelTaskProfile = PROVIDERS.SUMMARY
): Promise<CompletionResult> {
  const startedAt = performance.now();
  const withWallClockDuration = (result: CompletionResult): CompletionResult => ({
    ...result,
    metrics: {
      ...result.metrics,
      durationMs: Math.max(0, Math.round(performance.now() - startedAt)),
    },
  });
  console.log(
    `Summarizing ${countWords(transcript)} words with ${profile.model}...`
  );
  if (shouldUseDirectContext(transcript)) {
    try {
      console.log("Using one-pass long-context summarization...");
      const result = await complete(
          profile,
          FINAL_SUMMARY_INSTRUCTIONS,
          `Summarize this complete transcript faithfully.\n\n${transcript}`
        );
      return withWallClockDuration({
        ...result,
        text: validateExactQuotes(result.text, transcript),
      });
    } catch (error) {
      if (!(error instanceof OpenAIRequestError) || !isOpenAIRequestTooLarge(error.details)) {
        throw error;
      }
      console.log("Direct summary request was too large; falling back to chunked summarization...");
    }
  }
  const result = await summarizeTranscriptChunked(transcript, complete, profile);
  return withWallClockDuration({
    ...result,
    text: validateExactQuotes(result.text, transcript),
  });
}

async function getEmbeddings(texts: string[]): Promise<number[][]> {
  if (texts.length === 0) return [];

  const embeddings = texts.map((): number[] => []);
  const nonEmptyInputs = texts
    .map((text, index) => ({ index, text: text.trim() }))
    .filter((item) => item.text.length > 0);

  for (let index = 0; index < nonEmptyInputs.length; index += EMBEDDING_BATCH_SIZE) {
    const batch = nonEmptyInputs.slice(index, index + EMBEDDING_BATCH_SIZE);
    const response = await retryWithBackoff(() =>
      getOpenAIClient().embeddings.create({
        model: PROVIDERS.EMBEDDING_MODEL,
        input: batch.map((item) => item.text),
      })
    );

    if (response.data.length !== batch.length) {
      throw new Error(
        `Expected ${batch.length} embeddings, received ${response.data.length}.`
      );
    }

    response.data.forEach((item, batchIndex) => {
      embeddings[batch[batchIndex].index] = item.embedding ?? [];
    });
  }

  return embeddings;
}

async function getEmbedding(text: string): Promise<number[]> {
  const [embedding] = await getEmbeddings([text]);
  return embedding ?? [];
}

async function getOrCreateFindEmbeddings(
  database: DatabaseHandle,
  rows: ContentData[]
): Promise<number[][]> {
  if (rows.length === 0) return [];

  const storedRows = database.db
    .query(
      `SELECT content_id, source_text, embedding
       FROM content_embeddings
       WHERE embedding_kind = ? AND model = ?`
    )
    .all(FIND_EMBEDDING_KIND, PROVIDERS.EMBEDDING_MODEL) as StoredContentEmbeddingRow[];

  const storedById = new Map(storedRows.map((row) => [row.content_id, row]));
  const embeddingsById = new Map<string, number[]>();
  const pending = rows
    .map((row) => ({
      contentId: row.contentId,
      sourceText: getSearchText(row),
      stored: storedById.get(row.contentId),
    }))
    .filter((entry) => {
      const cached = entry.stored ? decodeEmbedding(entry.stored.embedding) : [];
      if (
        entry.stored &&
        entry.stored.source_text === entry.sourceText &&
        cached.length > 0
      ) {
        embeddingsById.set(entry.contentId, cached);
        return false;
      }
      return true;
    });

  if (pending.length > 0) {
    const freshEmbeddings = await getEmbeddings(
      pending.map((entry) => entry.sourceText)
    );

    const tx = database.db.transaction(
      (entries: Array<{ contentId: string; sourceText: string; embedding: number[] }>) => {
        for (const entry of entries) {
          database.db.run(
            `INSERT INTO content_embeddings (
               content_id,
               embedding_kind,
               model,
               source_text,
               embedding,
               updated_at
             )
             VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
             ON CONFLICT(content_id, embedding_kind, model)
             DO UPDATE SET
               source_text = excluded.source_text,
               embedding = excluded.embedding,
               updated_at = CURRENT_TIMESTAMP`,
            [
              entry.contentId,
              FIND_EMBEDDING_KIND,
              PROVIDERS.EMBEDDING_MODEL,
              entry.sourceText,
              encodeEmbedding(entry.embedding),
            ]
          );
        }
      }
    );

    backupDatabaseIfNeeded(database);
    tx(
      pending.map((entry, index) => ({
        contentId: entry.contentId,
        sourceText: entry.sourceText,
        embedding: freshEmbeddings[index] ?? [],
      }))
    );

    pending.forEach((entry, index) => {
      embeddingsById.set(entry.contentId, freshEmbeddings[index] ?? []);
    });
  }

  return rows.map((row) => embeddingsById.get(row.contentId) ?? []);
}

async function buildQaIndex(
  database: DatabaseHandle,
  contentId: string,
  transcript: string
): Promise<RagIndex> {
  const chunks = chunkText(transcript, QA_CHUNK_CONFIG);
  if (chunks.length === 0) {
    return { chunks: [], embeddings: [] };
  }

  const storedRows = database.db
    .query(
      `SELECT chunk_index, start_word, end_word, text, embedding
       FROM transcript_chunk_embeddings
       WHERE content_id = ? AND model = ?
       ORDER BY chunk_index ASC`
    )
    .all(contentId, PROVIDERS.EMBEDDING_MODEL) as StoredChunkEmbeddingRow[];

  const storedEmbeddings = storedRows.map((row) => decodeEmbedding(row.embedding));
  const canReuse =
    storedRows.length === chunks.length &&
    storedRows.every((row, index) => {
      const chunk = chunks[index];
      return (
        row.chunk_index === chunk.index &&
        row.start_word === chunk.startWord &&
        row.end_word === chunk.endWord &&
        row.text === chunk.text &&
        storedEmbeddings[index].length > 0
      );
    });

  if (canReuse) {
    return { chunks, embeddings: storedEmbeddings };
  }

  const index = await buildRagIndex(transcript, getEmbeddings, QA_CHUNK_CONFIG);
  const tx = database.db.transaction((entries: PersistedChunkEmbedding[]) => {
    database.db.run(
      "DELETE FROM transcript_chunk_embeddings WHERE content_id = ? AND model = ?",
      [contentId, PROVIDERS.EMBEDDING_MODEL]
    );

    for (const entry of entries) {
      database.db.run(
        `INSERT INTO transcript_chunk_embeddings (
           content_id,
           model,
           chunk_index,
           start_word,
           end_word,
           text,
           embedding,
           updated_at
         )
         VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)`,
        [
          contentId,
          PROVIDERS.EMBEDDING_MODEL,
          entry.chunk.index,
          entry.chunk.startWord,
          entry.chunk.endWord,
          entry.chunk.text,
          encodeEmbedding(entry.embedding),
        ]
      );
    }
  });

  backupDatabaseIfNeeded(database);
  tx(
    index.chunks.map((chunk, indexPosition) => ({
      chunk,
      embedding: index.embeddings[indexPosition] ?? [],
    }))
  );

  return index;
}

export type QaContextMode = "full" | "retrieval";

export const getQaContextMode = (transcript: string): QaContextMode =>
  shouldUseDirectContext(transcript) ? "full" : "retrieval";

export const buildQaPromptInput = (
  question: string,
  transcript: string,
  retrievedContext?: string
): string =>
  getQaContextMode(transcript) === "full"
    ? `Question: ${question}\n\nComplete transcript:\n${transcript}`
    : `Question: ${question}\n\nRetrieved transcript excerpts:\n${retrievedContext ?? ""}`;

export async function answerQuestion(
  transcript: string,
  question: string,
  retrieval?: { getIndex: () => Promise<RagIndex>; keywordChunks: () => TextChunk[] },
  complete = completeChat
): Promise<CompletionResult> {
  let context: string | undefined;
  if (getQaContextMode(transcript) === "retrieval") {
    if (!retrieval) throw new Error("A Q&A retrieval index is required for long transcripts.");
    const contextChunks = await hybridChunks(async () => {
      const index = await retrieval.getIndex();
      return (await selectRelevantChunks(index, question, getEmbedding,
        QA_CONTEXT_CHUNKS, QA_MIN_RELEVANCE_SCORE))
        .sort((a, b) => b.score - a.score).map(entry => entry.chunk);
    }, retrieval.keywordChunks, QA_CONTEXT_CHUNKS);
    if (contextChunks.length === 0) {
      const usage = { inputTokens: 0, cachedInputTokens: 0, outputTokens: 0 };
      return {
        text: UNSUPPORTED_ANSWER,
        metrics: {
          model: PROVIDERS.QA.model,
          ...usage,
          durationMs: 0,
          estimatedCostMicrousd: estimateCostMicrousd(PROVIDERS.QA.model, usage),
        },
      };
    }
    context = formatContext(contextChunks);
  }

  return complete(
    PROVIDERS.QA,
    `You answer questions about a video transcript.

Rules:
- Use only the supplied transcript text
- If the answer is not supported by the transcript, say so clearly
- Quote or reference the most relevant passage when helpful
- Preserve chronology and distinguish separate events
- Be concise but specific`,
    buildQaPromptInput(question, transcript, context)
  );
}

export async function restoreSession(
  database: DatabaseHandle,
  narrative: string,
  embedQuery = getEmbedding,
  embedSessions = getOrCreateFindEmbeddings
): Promise<ContentData> {
  if (!narrative.trim()) throw new Error("Enter a search term.");
  const rows = (
    database.db
      .query("SELECT * FROM content WHERE content_type IN ('youtube', 'vimeo', 'x', 'ispot')")
      .all() as StoredContentRow[]
  )
    .map((row) => toContentData(row))
    .filter((row): row is ContentData => Boolean(row));

  if (rows.length === 0) throw new Error("No video sessions saved.");

  const lexical = findKeywordSessions(database.db, narrative, rows);
  let semantic: ContentData[] = [];
  try {
    const queryEmbedding = await embedQuery(narrative);
    if (queryEmbedding.length === 0) throw new Error("Could not embed the search query.");
    const summaryEmbeddings = await embedSessions(database, rows);
    semantic = rows.map((row, index) => ({ row,
      score: cosineSimilarity(queryEmbedding, summaryEmbeddings[index] || []) }))
      .filter(entry => entry.score >= FIND_MATCH_THRESHOLD)
      .sort((a, b) => b.score - a.score).map(entry => entry.row);
  } catch (error) {
    if (!lexical.length) throw error;
    console.warn("Semantic search unavailable; using local transcript matches.");
  }
  const ranked = fuseRanks([semantic, lexical], row => row.contentId);
  if (!ranked.length) {
    throw new Error("No close match found.");
  }
  return ranked[0];
}

export const findKeywordSessions = <T extends { contentId: string; title: string }>(
  db: Database, narrative: string, rows: T[]
): T[] => {
  if (!narrative.trim()) return [];
  const query = keywordQuery(narrative);
  const byId = new Map(rows.map(row => [row.contentId, row]));
  let hits: T[] = [];
  if (query) {
    try {
      hits = searchTranscripts(db, query, 100)
        .map(hit => byId.get(hit.contentId)).filter((row): row is T => Boolean(row));
    } catch { /* Title and semantic search can still work if the local index fails. */ }
  }
  const titleMatches = rows.filter(row => row.title.toLowerCase().includes(narrative.trim().toLowerCase()));
  return fuseRanks([titleMatches, hits], row => row.contentId);
};

async function exportQA(
  db: Database,
  contentId: string,
  title: string,
  format: "markdown" | "json"
): Promise<string> {
  const qaRows = db
    .query(
      "SELECT id, question, answer, created_at FROM qa WHERE content_id = ? ORDER BY created_at ASC"
    )
    .all(contentId) as QARow[];

  if (qaRows.length === 0) {
    throw new Error("No Q&A to export.");
  }

  const safeTitle = title.replace(/[^a-zA-Z0-9]/g, "_").slice(0, 50) || "video";
  const timestamp = new Date().toISOString().split("T")[0];

  if (format === "json") {
    const exportData = {
      title,
      content_id: contentId,
      exported_at: new Date().toISOString(),
      qa: qaRows.map((row) => ({
        question: row.question,
        answer: row.answer,
        created_at: row.created_at,
      })),
    };

    const filename = `${safeTitle}_qa_${timestamp}.json`;
    await Bun.write(filename, JSON.stringify(exportData, null, 2));
    return filename;
  }

  const markdown = [
    `# Q&A Export: ${title}`,
    "",
    `*Exported: ${new Date().toISOString()}*`,
    "",
    ...qaRows.flatMap((row, index) => [
      `## Question ${index + 1}`,
      "",
      `**Q:** ${row.question}`,
      "",
      `**A:** ${row.answer}`,
      "",
      "---",
      "",
    ]),
  ].join("\n");

  const filename = `${safeTitle}_qa_${timestamp}.md`;
  await Bun.write(filename, markdown);
  return filename;
}

interface DoctorCheck {
  label: string;
  ok: boolean;
  detail: string;
}

export const runDoctor = async (): Promise<boolean> => {
  const checks: DoctorCheck[] = [
    { label: "yt-dlp", ok: isUsableExecutable(YTDLP_BIN, ["--version"]), detail: YTDLP_BIN },
    { label: "ffmpeg", ok: isUsableExecutable(FFMPEG_BIN, ["-version"]), detail: FFMPEG_BIN },
    { label: "Whisper CLI", ok: isUsableExecutable(WHISPER_CLI_BIN, []), detail: WHISPER_CLI_BIN },
    { label: "Whisper model", ok: fs.existsSync(WHISPER_MODEL_PATH), detail: WHISPER_MODEL_PATH },
    {
      label: "OpenAI key",
      ok: Boolean(process.env.OPENAI_API_KEY?.trim()),
      detail: process.env.OPENAI_API_KEY?.trim() ? "configured" : "missing",
    },
  ];

  try {
    const databasePath = resolveDatabasePath();
    if (!fs.existsSync(databasePath)) {
      checks.push({
        label: "SQLite",
        ok: true,
        detail: `${databasePath} (will be created on first run)`,
      });
    } else {
      const database = new Database(databasePath, { readonly: true });
      database.query("SELECT 1 AS ok").get();
      const version = database.query("PRAGMA user_version").get() as {
        user_version: number;
      };
      database.close(true);
      checks.push({
        label: "SQLite",
        ok: true,
        detail: `${databasePath} (schema ${version.user_version}; read-only check)`,
      });
    }
  } catch (error) {
    checks.push({
      label: "SQLite",
      ok: false,
      detail: error instanceof Error ? error.message : String(error),
    });
  }

  if (process.env.OPENAI_API_KEY?.trim()) {
    try {
      await getOpenAIClient().models.list();
      checks.push({ label: "OpenAI access", ok: true, detail: "API reachable" });
    } catch (error) {
      checks.push({ label: "OpenAI access", ok: false, detail: getOpenAIErrorDetails(error).message });
    }
  }

  console.log("Video Transcript Summarizer doctor\n");
  for (const check of checks) {
    console.log(`${check.ok ? "✓" : "✗"} ${check.label}: ${check.detail}`);
  }
  console.log(`\nLanguage: ${TRANSCRIPT_LANGUAGE}`);
  console.log(`Models: ${PROVIDERS.SUMMARY.model} summary, ${PROVIDERS.QA.model} Q&A`);
  return checks.every((check) => check.ok);
};

async function runTopicAudit(
  transcript: string,
  topic: string,
  source: { id: string; title: string; url: string },
) {
  return auditTopic(transcript, topic, source,
    (instructions, prompt) => completeChat(PROVIDERS.QA, instructions, prompt),
    (chunk, total, pass) => console.log(`Auditing section ${chunk}/${total}, pass ${pass}/2...`));
}

function exportRawTranscript(data: ContentData): string {
  const directory = path.join(os.homedir(), ".codex", "youtube-transcripts", data.contentId);
  fs.mkdirSync(directory, { recursive: true, mode: 0o700 });
  const filename = path.join(directory, `transcript-${Date.now()}.txt`);
  fs.writeFileSync(filename, data.transcript, { mode: 0o600 });
  return filename;
}

async function main() {
  const { values, positionals } = parseArgs({
    args: Bun.argv.slice(2),
    options: {
      url: { type: "string", short: "u" },
      rerun: { type: "string", short: "r" },
      find: { type: "string", short: "f" },
      search: { type: "string" },
      delete: { type: "string", short: "d" },
      doctor: { type: "boolean" },
      audit: { type: "string" },
      "transcript-file": { type: "string" },
      "export-transcript": { type: "boolean" },
      "out-dir": { type: "string" },
      help: { type: "boolean", short: "h" },
    },
    allowPositionals: true,
  });

  if (values.help) {
    console.log(`
Usage: bun run src/youtube.ts [url] [options]

Options:
  -u, --url <url>      Process a YouTube, Vimeo, X, or iSpot URL directly (non-interactive)
  -r, --rerun <url>    Re-fetch and re-summarize a saved video or iSpot URL
  -f, --find <text>    Find a saved video session using meaning and keywords
      --search <query> Search saved transcript passages locally with FTS5 (no API)
  -d, --delete <url>   Delete a saved video session and its Q&A
      --doctor         Validate local tools, storage, and OpenAI access
      --audit <topic>   Review every transcript section twice; save quote-checked audit
      --transcript-file <path>  Use a local transcript for audit/export (requires URL)
      --export-transcript      Save raw transcript without summary or model requests
      --out-dir <path>  Artifact destination directory for audit/export
  -h, --help           Show this help message

Interactive mode:
  Run without options to paste a video URL or search saved transcripts.
`);
    return;
  }

  if (values.doctor) {
    if (!(await runDoctor())) process.exitCode = 1;
    return;
  }

  if (values.search !== undefined) {
    let database: DatabaseHandle | undefined;
    try {
      if (values.url || values.rerun || values.find || values.delete || values.audit !== undefined ||
          values["export-transcript"] || values["transcript-file"] || values["out-dir"] || positionals.length) {
        throw new Error("Use --search on its own to search saved transcripts.");
      }
      if (!values.search.trim()) throw new Error("Enter a keyword or FTS5 expression to search.");
      const dbPath = resolveDatabasePath();
      if (!fs.existsSync(dbPath)) {
        console.log("No saved transcript database. Save a video session first.");
        return;
      }
      database = openDatabase(dbPath);
      const results = searchTranscripts(database.db, values.search);
      console.log(`Local transcript search: ${values.search}\n`);
      for (const result of results) {
        const sourceUrl = isContentType(result.contentType)
          ? getCanonicalContentUrl(result.contentType, getSourceIdFromStorage(result.contentId, result.contentType))
          : result.contentId;
        console.log(`${result.title || result.contentId}${result.author ? ` — ${result.author}` : ""}`);
        console.log(`${sourceUrl}\nWords ${result.startWord}-${result.endWord}: ${result.excerpt}\n`);
      }
      console.log(results.length ? `${results.length} matching passages (up to 10 shown). Word ranges refer to source chunks, not timestamps.` : "No matching passages. Try related words or a broader query.");
    } catch (error) {
      console.error("Error:", error instanceof Error ? error.message : String(error));
      process.exitCode = 1;
    } finally {
      database?.db.close();
    }
    return;
  }

  if (values.audit !== undefined || values["export-transcript"]) {
    try {
      if (values.rerun || values.find || values.delete) throw new Error("Audit/export requires a URL and cannot be combined with rerun, find, or delete.");
      if (values.audit !== undefined && !values.audit.trim()) throw new Error("Enter a topic to audit.");
      const url = values.url?.trim() || positionals[0]?.trim() || "";
      const content = parseContentInput(url);
      if (!content) throw new Error("Provide a YouTube, Vimeo, X, or iSpot URL for audit/export.");
      let transcript: string | undefined;
      let title = `${formatProviderLabel(content.contentType)} video ${content.sourceId}`;
      const dbPath = resolveDatabasePath();
      if (fs.existsSync(dbPath)) {
        const savedDb = new Database(dbPath, { readonly: true });
        try {
          const row = savedDb.query("SELECT * FROM content WHERE content_id = ? AND content_type = ?").get(content.contentId, content.contentType) as StoredContentRow | null;
          const saved = toContentData(row);
          if (saved) { transcript = saved.transcript; title = saved.title; }
        } finally { savedDb.close(); }
      }
      let transcription: ResumableTranscript | undefined;
      if (values["transcript-file"]) {
        transcript = fs.readFileSync(path.resolve(values["transcript-file"]), "utf8");
        title = await fetchContentTitle(content);
      } else if (!transcript) {
        title = await fetchContentTitle(content);
        transcript = await fetchCaptionsWithYtDlp(getFetchableUrl(url, content), content.sourceId) ?? undefined;
        if (!transcript) {
          transcription = await transcribeVideoWithWhisper(getFetchableUrl(url, content));
          transcript = transcription.text;
        }
      }
      if (!transcript.trim()) throw new Error("The transcript is empty.");
      const root = path.resolve(values["out-dir"] || path.join(os.homedir(), ".codex", "youtube-transcripts", content.contentId));
      fs.mkdirSync(root, { recursive: true, mode: 0o700 });
      // Preserve retrieved source before any model request so an audit failure loses no transcript.
      const filename = path.join(root, `transcript-${Date.now()}.txt`);
      fs.writeFileSync(filename, transcript, { mode: 0o600 });
      transcription?.acknowledge();
      console.log(`Transcript saved: ${filename}`);
      if (values.audit !== undefined) {
        const audit = await runTopicAudit(transcript, values.audit, { id: content.contentId, title, url: content.canonicalUrl });
        const directory = saveTopicAudit(audit, transcript, path.join(root, "audits"));
        console.log(renderTopicAudit(audit));
        console.log(`\nAudit usage: ${formatRequestMetrics(audit.metrics)}\nSaved audit and source: ${directory}`);
      }
    } catch (error) {
      console.error("Error:", error instanceof Error ? error.message : String(error));
      process.exitCode = 1;
    }
    return;
  }
  if (values["transcript-file"] || values["out-dir"]) {
    console.error("--transcript-file and --out-dir require --audit or --export-transcript.");
    process.exitCode = 1;
    return;
  }

  const database = openDatabase();
  const { db } = database;

  try {
    let data: ContentData;
    const positionalUrl = positionals[0]?.trim();
    const directUrl =
      values.url?.trim() ||
      (positionalUrl && parseContentInput(positionalUrl) ? positionalUrl : "");

    if (values.delete) {
      const content = parseContentInput(values.delete.trim());
      if (!content) {
        throw new Error("Please provide a valid YouTube, Vimeo, X, or iSpot URL to delete.");
      }

      const existing = db
        .query(
          "SELECT title FROM content WHERE content_id = ? AND content_type = ?"
        )
        .get(content.contentId, content.contentType) as { title: string | null } | null;

      if (!existing) {
        console.log(`No ${getContentTypeLabel(content.contentType)} entry found for: ${content.sourceId}`);
        return;
      }

      const result = deleteSession(database, content.contentId);
      console.log(`Deleted "${existing.title || content.contentId}"`);
      console.log(`  - Removed ${result.qaChanges} Q&A entries`);
      console.log(`  - Removed ${result.contentChanges} content entry`);
      return;
    }

    if (directUrl) {
      data = await getOrCreateTranscript(database, directUrl);
      printSummary(data, { clearBefore: true });
    } else if (values.rerun) {
      data = await getOrCreateTranscript(database, values.rerun.trim(), {
        forceRefresh: true,
      });
      printSummary(data, { clearBefore: true });
    } else if (values.find) {
      console.log(`Searching for: "${values.find}"...`);
      data = await restoreSession(database, values.find);
      printSummary(data);
    } else {
      const sessions = db
        .query(
          `SELECT content_id, content_type, title, DATE(created_at) AS created
           FROM content
           WHERE content_type IN ('youtube', 'vimeo', 'x', 'ispot')
           ORDER BY created_at DESC`
        )
        .all() as {
          content_id: string;
          content_type: string;
          title: string | null;
          created: string;
        }[];

      let lastTerm = "";
      const pick = await search({
        message: "Paste a video URL or search saved transcripts:",
        source: async (term) => {
          lastTerm = term || "";

          if (!term) {
            return [
              { name: "Start new session", value: "__new" },
              ...sessions.map((session) => ({
                name: `${
                  session.title || session.content_id
                } (${formatProviderLabel(session.content_type)}) [${session.created}]`,
                value: session.content_id,
              })),
            ];
          }

          const isUrl = Boolean(parseContentInput(term));
          if (isUrl) {
            return [{ name: `Process URL: ${term}`, value: `__url:${term}` }];
          }

          return findKeywordSessions(db, term, sessions.map(session => ({
            ...session, contentId: session.content_id, title: session.title || session.content_id,
          })))
            .map((session) => ({
              name: `${
                session.title || session.content_id
              } (${formatProviderLabel(session.content_type)}) [${session.created}]`,
              value: session.content_id,
            })).concat([{ name: `Search by meaning: ${term}`, value: `__find:${term}` }]);
        },
        pageSize: 12,
      });

      if (pick === "__new") {
        if (parseContentInput(lastTerm)) {
          data = await getOrCreateTranscript(database, lastTerm.trim());
        } else {
          const url = await input({ message: "Enter YouTube, Vimeo, X, or iSpot URL:" });
          data = await getOrCreateTranscript(database, url.trim());
        }
        printSummary(data, { clearBefore: true });
      } else if (pick.startsWith("__url:")) {
        data = await getOrCreateTranscript(database, pick.slice(6).trim());
        printSummary(data, { clearBefore: true });
      } else if (pick.startsWith("__find:")) {
        data = await restoreSession(database, pick.slice(7).trim());
        printSummary(data);
      } else {
        const row = db
          .query("SELECT * FROM content WHERE content_id = ?")
          .get(pick) as StoredContentRow | null;
        const loaded = toContentData(row);
        if (!loaded) throw new Error("Session not found in DB.");
        data = loaded;
        printSummary(data);
      }
    }

    if (!process.stdin.isTTY || !process.stdout.isTTY) return;

    let qaIndexPromise: Promise<RagIndex> | undefined;

    while (true) {
      const qaRows = db
        .query(
          "SELECT id, question, answer FROM qa WHERE content_id = ? ORDER BY created_at DESC"
        )
        .all(data.contentId) as QARow[];

      const selection = await expand({
        message: `Questions (${PROVIDERS.QA.model}):`,
        expanded: true,
        choices: [
          { key: "n", name: "New question", value: "__new" },
          { key: "a", name: "Audit a topic (all sections, checked quotes)", value: "__audit" },
          ...(qaRows.length > 0
            ? [{ key: "p" as const, name: "Previous questions", value: "__previous" }]
            : []),
          { key: "o", name: "Open formatted summary", value: "__open" },
          { key: "r", name: "Re-run this video", value: "__rerun" },
          { key: "e", name: "Export", value: "__export" },
          { key: "d", name: "Delete this session", value: "__delete" },
          { key: "x", name: "Exit", value: "__exit" },
        ],
      });

      if (selection === "__exit") break;

      if (selection === "__audit") {
        const topic = (await input({ message: "Topic to audit (e.g. Instinct):" })).trim();
        if (!topic) continue;
        try {
          const audit = await runTopicAudit(data.transcript, topic, { id: data.contentId, title: data.title, url: getContentUrl(data) });
          const directory = saveTopicAudit(audit, data.transcript);
          const text = renderTopicAudit(audit);
          console.log(`\n${text}\nAudit usage: ${formatRequestMetrics(audit.metrics)}\nSaved audit and source: ${directory}\n`);
          storeQA(database, data.contentId, `Topic audit: ${topic}`, { text, metrics: audit.metrics });
        } catch (error) {
          console.error(`Audit failed: ${error instanceof Error ? error.message : String(error)}`);
        }
        continue;
      }

      if (selection === "__open") {
        try {
          const filename = openSummaryInBrowser(getSummaryDocument(data));
          console.log(`\nOpened formatted summary: ${filename}\n`);
        } catch (error) {
          console.error(
            `\nOpen failed: ${error instanceof Error ? error.message : String(error)}\n`
          );
        }
        continue;
      }

      if (selection === "__previous") {
        const questionId = await select({
          message: "Previous questions:",
          choices: qaRows.map((row) => ({ name: row.question, value: String(row.id) })),
          pageSize: 12,
        });
        const qa = qaRows.find((row) => String(row.id) === questionId);
        if (qa) console.log(`\nAnswer: ${qa.answer}\n`);
        continue;
      }

      if (selection === "__delete") {
        const confirmed = await confirm({
          message: `Delete "${data.title}" and all its Q&A? This cannot be undone.`,
          default: false,
        });

        if (!confirmed) continue;

        const result = deleteSession(database, data.contentId);
        console.log(`\nDeleted "${data.title}"`);
        console.log(`  - Removed ${result.qaChanges} Q&A entries`);
        console.log(`  - Removed ${result.contentChanges} content entry\n`);
        break;
      }

      if (selection === "__rerun") {
        const confirmed = await confirm({
          message:
            "Re-run this video from source and replace the saved transcript/summary? Cached Q&A will be cleared.",
          default: false,
        });

        if (!confirmed) continue;

        data = await getOrCreateTranscript(
          database,
          getContentUrl(data),
          { forceRefresh: true }
        );
        qaIndexPromise = undefined;
        printSummary(data, { clearBefore: true });
        continue;
      }

      if (selection === "__export") {
        try {
          const format = await select({
            message: "Export format:",
            choices: [
              { name: "Formatted summary (.html)", value: "summary-html" as const },
              { name: "Raw transcript (.txt)", value: "transcript" as const },
              { name: "Q&A Markdown (.md)", value: "markdown" as const },
              { name: "Q&A JSON (.json)", value: "json" as const },
            ],
          });
          const filename =
            format === "summary-html"
              ? exportSummaryHtml(getSummaryDocument(data))
              : format === "transcript"
              ? exportRawTranscript(data)
              : await exportQA(db, data.contentId, data.title, format);
          console.log(`\nExported to: ${filename}\n`);
        } catch (error) {
          console.error(
            `Export failed: ${error instanceof Error ? error.message : String(error)}`
          );
        }
        continue;
      }

      if (selection === "__new") {
        const question = await input({ message: "Question:" });
        const trimmedQuestion = question.trim();
        if (!trimmedQuestion) continue;

        const answer = await answerQuestion(
          data.transcript,
          trimmedQuestion,
          {
            getIndex: () => {
              if (!qaIndexPromise) {
                console.log("Indexing transcript for Q&A...");
                qaIndexPromise = buildQaIndex(database, data.contentId, data.transcript)
                  .catch(error => { qaIndexPromise = undefined; throw error; });
              }
              return qaIndexPromise;
            },
            keywordChunks: () => {
              const query = keywordQuery(trimmedQuestion, "any");
              if (!query) return [];
              const hits = searchTranscripts(db, query, 20, { contentId: data.contentId, textOnly: true });
              return chunksForKeywordHits(chunkText(data.transcript, QA_CHUNK_CONFIG), hits);
            },
          }
        );
        console.log(`\nAnswer: ${answer.text}\n`);
        console.log(`Q&A usage: ${formatRequestMetrics(answer.metrics)}\n`);
        storeQA(database, data.contentId, trimmedQuestion, answer);
        continue;
      }

    }
  } catch (error) {
    console.error("Error:", error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  } finally {
    db.close(true);
  }
}

if (import.meta.main) {
  main();
}
