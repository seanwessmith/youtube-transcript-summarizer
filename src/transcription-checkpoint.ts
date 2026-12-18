import { Database } from "bun:sqlite";
import { createHash } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";

interface Chunk { name: string; sha256: string; text: string | null }
interface Checkpoint { version: 1; generation: string; key: string; chunks: Chunk[] }
export interface ResumableTranscript { text: string; acknowledge: () => void }
export interface TranscriptionJob {
  cacheRoot: string;
  identity: { videoUrl: string; language: string; modelHash: string; toolVersion: string; audioFormat: string };
  prepare: (downloadDirectory: string, chunkDirectory: string) => Promise<string[]>;
  transcribe: (chunkPath: string, workDirectory: string, index: number, total: number) => Promise<string>;
  progress?: (completed: number, total: number) => void;
}

export async function hashFile(file: string): Promise<string> {
  const hash = createHash("sha256");
  for await (const chunk of fs.createReadStream(file)) hash.update(chunk);
  return hash.digest("hex");
}

function privateDirectory(directory: string): void {
  fs.mkdirSync(directory, { recursive: true, mode: 0o700 });
  fs.chmodSync(directory, 0o700);
}

function lockJob(directory: string): Database {
  privateDirectory(directory);
  const lockPath = path.join(directory, "lock.sqlite");
  const db = new Database(lockPath);
  fs.chmodSync(lockPath, 0o600);
  try {
    // An OS-backed SQLite lock is released on crashes, without stale PID files.
    db.exec("PRAGMA busy_timeout = 0; BEGIN EXCLUSIVE;");
    return db;
  } catch (error) {
    db.close();
    if ((error as { code?: string }).code === "SQLITE_BUSY") throw new Error("This video transcription is already running in another process.");
    throw error;
  }
}

function readCheckpoint(filename: string, key: string): Checkpoint | null {
  if (!fs.existsSync(filename)) return null;
  const value = JSON.parse(fs.readFileSync(filename, "utf8")) as Checkpoint;
  if (value.version !== 1 || value.key !== key || typeof value.generation !== "string" || !Array.isArray(value.chunks) || !value.chunks.length
    || value.chunks.some((chunk) => !/^chunk_\d+\.[a-z0-9]+$/i.test(chunk.name) || !/^[a-f0-9]{64}$/.test(chunk.sha256) || (chunk.text !== null && typeof chunk.text !== "string"))
    || new Set(value.chunks.map((chunk) => chunk.name)).size !== value.chunks.length) {
    throw new Error(`Invalid transcription checkpoint: ${filename}`);
  }
  return value;
}

function saveCheckpoint(filename: string, checkpoint: Checkpoint): void {
  const temporary = `${filename}.${crypto.randomUUID()}.tmp`;
  const descriptor = fs.openSync(temporary, "wx", 0o600);
  try {
    fs.writeFileSync(descriptor, JSON.stringify(checkpoint));
    fs.fsyncSync(descriptor);
  } finally { fs.closeSync(descriptor); }
  fs.renameSync(temporary, filename);
}

export async function transcribeResumably(job: TranscriptionJob): Promise<ResumableTranscript> {
  const key = createHash("sha256").update(JSON.stringify({ version: 1, ...job.identity })).digest("hex");
  privateDirectory(job.cacheRoot);
  const directory = path.join(job.cacheRoot, key);
  const lock = lockJob(directory);
  const checkpointPath = path.join(directory, "checkpoint.json");
  const chunksDirectory = path.join(directory, "chunks");
  const downloadDirectory = path.join(directory, "download");
  const workDirectory = path.join(directory, "work");
  let checkpoint: Checkpoint;
  try {
    const existing = readCheckpoint(checkpointPath, key);
    if (existing) checkpoint = existing;
    else {
      privateDirectory(downloadDirectory);
      // No completed checkpoint exists yet, so interrupted segmentation can restart.
      fs.rmSync(chunksDirectory, { recursive: true, force: true });
      privateDirectory(chunksDirectory);
      const names = await job.prepare(downloadDirectory, chunksDirectory);
      if (!names.length || names.some((name) => !/^chunk_\d+\.[a-z0-9]+$/i.test(name)) || new Set(names).size !== names.length) throw new Error("Invalid transcription chunk list");
      checkpoint = { version: 1, generation: crypto.randomUUID(), key, chunks: [] };
      for (const name of names) checkpoint.chunks.push({ name, sha256: await hashFile(path.join(chunksDirectory, name)), text: null });
      saveCheckpoint(checkpointPath, checkpoint);
    }
    fs.rmSync(downloadDirectory, { recursive: true, force: true });
    job.progress?.(checkpoint.chunks.filter((chunk) => chunk.text !== null).length, checkpoint.chunks.length);
    for (let index = 0; index < checkpoint.chunks.length; index++) {
      const chunk = checkpoint.chunks[index]!;
      const chunkPath = path.join(chunksDirectory, chunk.name);
      if (chunk.text === null) {
        if (await hashFile(chunkPath) !== chunk.sha256) throw new Error(`Cached audio chunk changed: ${chunk.name}`);
        fs.rmSync(workDirectory, { recursive: true, force: true });
        privateDirectory(workDirectory);
        chunk.text = (await job.transcribe(chunkPath, workDirectory, index, checkpoint.chunks.length)).trim();
        saveCheckpoint(checkpointPath, checkpoint);
      }
      // Delete audio only after its text is durably checkpointed.
      fs.rmSync(chunkPath, { force: true });
    }
  } finally {
    try { fs.rmSync(workDirectory, { recursive: true, force: true }); }
    finally { lock.close(); }
  }
  const text = checkpoint.chunks.map((chunk) => chunk.text).filter(Boolean).join("\n\n").trim();
  if (!text) throw new Error("Whisper returned an empty transcript.");
  const generation = checkpoint.generation;
  return {
    text,
    acknowledge() {
      const lock = lockJob(directory);
      try {
        // A delayed caller must not delete a newer retry's checkpoint.
        if (readCheckpoint(checkpointPath, key)?.generation !== generation) return;
        fs.rmSync(checkpointPath, { force: true });
        for (const name of ["chunks", "download", "work"]) fs.rmSync(path.join(directory, name), { recursive: true, force: true });
      } finally { lock.close(); }
    },
  };
}
