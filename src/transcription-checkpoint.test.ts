import { afterEach, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { transcribeResumably, type TranscriptionJob } from "./transcription-checkpoint.ts";

const roots: string[] = [];
afterEach(() => { for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true }); });
function job(): TranscriptionJob {
  const cacheRoot = fs.mkdtempSync(path.join(os.tmpdir(), "transcription-resume-test-")); roots.push(cacheRoot);
  return {
    cacheRoot,
    identity: { videoUrl: "https://example.com/synthetic-video", language: "en", modelHash: "a".repeat(64), toolVersion: "test", audioFormat: "test" },
    async prepare(_download, chunks) {
      for (let i = 0; i < 3; i++) fs.writeFileSync(path.join(chunks, `chunk_00${i}.wav`), `audio ${i}`);
      return ["chunk_000.wav", "chunk_001.wav", "chunk_002.wav"];
    },
    async transcribe(_chunk, _work, index) { return `text ${index}`; },
  };
}

test("late failure resumes only unfinished chunks without downloading again", async () => {
  const options = job(); const prepare = options.prepare; let preparations = 0;
  options.prepare = async (...args) => { preparations++; return prepare(...args); };
  const calls: number[] = []; let fail = true;
  options.transcribe = async (_chunk, _work, index) => { calls.push(index); if (index === 1 && fail) throw new Error("temporary failure"); return `text ${index}`; };
  await expect(transcribeResumably(options)).rejects.toThrow("temporary failure");
  fail = false;
  const result = await transcribeResumably(options);
  expect(result.text).toBe("text 0\n\ntext 1\n\ntext 2");
  expect(preparations).toBe(1);
  expect(calls).toEqual([0, 1, 1, 2]);
  const directory = path.join(options.cacheRoot, fs.readdirSync(options.cacheRoot)[0]!);
  expect(fs.statSync(path.join(directory, "checkpoint.json")).mode & 0o777).toBe(0o600);
  expect(fs.readdirSync(path.join(directory, "chunks"))).toHaveLength(0);
  // A summary/storage failure leaves the completed transcript reusable.
  expect((await transcribeResumably(options)).text).toBe(result.text);
  expect(calls).toEqual([0, 1, 1, 2]);
  result.acknowledge();
  expect(fs.existsSync(path.join(directory, "checkpoint.json"))).toBeFalse();
  await transcribeResumably(options);
  expect(preparations).toBe(2);
  // A delayed acknowledgement must not erase the next run.
  result.acknowledge();
  expect(fs.existsSync(path.join(directory, "checkpoint.json"))).toBeTrue();
});

test("changed language or model cannot reuse a different transcription", async () => {
  const options = job(); let calls = 0;
  options.transcribe = async () => `generation ${++calls}`;
  await transcribeResumably(options);
  await transcribeResumably({ ...options, identity: { ...options.identity, language: "fr" } });
  await transcribeResumably({ ...options, identity: { ...options.identity, modelHash: "b".repeat(64) } });
  expect(calls).toBe(9);
});

test("concurrent runs for the same video cannot share or erase partial output", async () => {
  const options = job(); let started!: () => void; let resume!: () => void;
  const entered = new Promise<void>((resolve) => { started = resolve; });
  const gate = new Promise<void>((resolve) => { resume = resolve; });
  options.transcribe = async (_chunk, _work, index) => { if (index === 0) { started(); await gate; } return `text ${index}`; };
  const first = transcribeResumably(options); await entered;
  try { await expect(transcribeResumably(options)).rejects.toThrow(/already running/); }
  finally { resume(); await first; }
});

test("corrupted unfinished audio fails without discarding completed text", async () => {
  const options = job();
  options.transcribe = async (_chunk, _work, index) => { if (index === 1) throw new Error("interrupted"); return "completed first chunk"; };
  await expect(transcribeResumably(options)).rejects.toThrow("interrupted");
  const directory = path.join(options.cacheRoot, fs.readdirSync(options.cacheRoot)[0]!);
  fs.writeFileSync(path.join(directory, "chunks", "chunk_001.wav"), "truncated");
  await expect(transcribeResumably(options)).rejects.toThrow(/Cached audio chunk changed/);
  expect(JSON.parse(fs.readFileSync(path.join(directory, "checkpoint.json"), "utf8")).chunks[0].text).toBe("completed first chunk");
});
