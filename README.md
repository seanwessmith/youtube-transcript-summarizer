# YouTube Transcript Summarizer

This project stores YouTube, Vimeo, X, and supported iSpot ad-page transcripts in SQLite, generates summaries with OpenAI, and supports transcript Q&A. It prefers downloaded captions and falls back to local Whisper transcription only when captions are unavailable.

![Synthetic CLI output showing a saved video summary](assets/summary-demo.svg)

**Status:** maintained local-first CLI. Transcripts, summaries, Q&A, embeddings, and usage metrics stay in a local SQLite database unless a model request is explicitly made.

## Requirements

- Bun 1.4.0
- `yt-dlp`
- `ffmpeg`
- `whisper-cli` from `whisper.cpp`
- `OPENAI_API_KEY` for summarization, semantic search, and Q&A

## Install

```bash
git submodule update --init --recursive
bun install
```

Build `whisper-cli` and download a Whisper model before using the local
transcription fallback:

```bash
cmake -S whisper.cpp -B whisper.cpp/build
cmake --build whisper.cpp/build --config Release
./whisper.cpp/models/download-ggml-model.sh large-v3-turbo
```

## Environment

Create `.env` in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
WHISPER_CLI_BIN=./whisper.cpp/build/bin/whisper-cli
WHISPER_MODEL_PATH=./whisper.cpp/models/ggml-large-v3-turbo.bin
TRANSCRIPT_LANGUAGE=en
```

Optional overrides:

- `MODEL_PROFILE` (`cheap`, `balanced`, or `quality`; defaults to `cheap`)
- `SUMMARY_MODEL`
- `QA_MODEL`
- `EMBEDDING_MODEL`
- `YTDLP_BIN`
- `YTDLP_COOKIES_FROM_BROWSER` (opt-in browser session, e.g. `chrome` or `firefox`)
- `YTDLP_COOKIES_FILE` (existing Netscape cookie file; use instead of the browser setting)
- `FFMPEG_BIN`
- `TRANSCRIPTS_DB`
- `TRANSCRIPT_LANGUAGE` (caption and Whisper language; defaults to `en`)
- `SUMMARY_CHUNK_CONCURRENCY` (defaults to `3`, maximum `8`)
- `YTDLP_CONCURRENT_FRAGMENTS` (Whisper-fallback audio downloads; defaults to `8`, maximum `16`)
- `TRANSCRIPTION_CACHE_DIR` (defaults to `~/.cache/youtube-transcript-summarizer/transcriptions`)

Model profiles:

- `cheap`: `gpt-6-luna` at low reasoning for summaries and Q&A
- `balanced`: `gpt-6-sol` at low reasoning for summaries, `gpt-6-luna` for Q&A
- `quality`: `gpt-6-sol` at medium reasoning for summaries, `gpt-6-luna` for Q&A

The profiles also set task-appropriate reasoning effort and text verbosity.
Explicit `SUMMARY_MODEL` and `QA_MODEL` values override the model while retaining
the selected profile's reasoning and verbosity settings.

## Commands

```bash
bun run youtube
bun run video
bun run doctor
bun run typecheck
bun run test
```

`bun run test` is scoped to this app's `src` tests so it does not run unrelated
vendored tests inside `whisper.cpp`.

An opt-in paid comparison is available for an explicitly selected saved session:

```bash
bun run eval --content-id <CONTENT_ID> --profiles cheap,balanced,quality
```

The evaluator never chooses content automatically. It requires `OPENAI_API_KEY`,
makes paid requests, and writes ignored Markdown and JSON results under
`eval-results/`. Pass `--fixture checks.json` with optional `required` and
`forbidden` string arrays for deterministic content checks.

## Video Flow

```bash
bun run youtube
bun run video
```

The CLI can:

- start a new YouTube, Vimeo, X, or iSpot ad session from a URL (X posts and `/i/broadcasts/` replays)
- reopen saved sessions from SQLite
- open the current summary as a proportional-font HTML document with the `o` hotkey
- export a durable formatted HTML summary from the `e` menu
- find a saved session using semantic and keyword matches with `--find`
- search saved transcript passages locally with `--search` (no API key or model requests)
- export stored Q&A to Markdown or JSON
- reuse persisted embeddings for faster semantic find and transcript Q&A
- report and persist model, token usage, latency, and estimated API cost
- validate local dependencies, SQLite, and OpenAI access with `--doctor`

Non-interactive usage:

```bash
bun run youtube "https://x.com/<USER>/status/<POST_ID>"
bun run video "https://x.com/<USER>/status/<POST_ID>"
bun run video "https://x.com/i/broadcasts/<BROADCAST_ID>"
bun run youtube --url "https://www.youtube.com/watch?v=<VIDEO_ID>"
bun run youtube --url "https://vimeo.com/<VIDEO_ID>"
bun run youtube --url "https://x.com/<USER>/status/<POST_ID>"
bun run youtube --url "https://www.ispot.tv/ad/AZdR/comcast-business-stuck-on-hold"
bun run youtube --rerun "https://www.youtube.com/watch?v=<VIDEO_ID>"
bun run youtube --rerun "https://vimeo.com/<VIDEO_ID>"
bun run youtube --rerun "https://x.com/<USER>/status/<POST_ID>"
bun run youtube --find "video about vector databases"
bun run youtube --search '"vector database"'
bun run youtube --search 'moss AND substrate'
bun run youtube --delete "https://www.youtube.com/watch?v=<VIDEO_ID>"
bun run youtube --delete "https://vimeo.com/<VIDEO_ID>"
bun run youtube --delete "https://x.com/<USER>/status/<POST_ID>"
bun run youtube --doctor
```

The `youtube`, `video`, and `start` scripts run the same CLI entrypoint:
`src/youtube.ts`.

Transcripts up to 500,000 characters use one-pass long-context summarization and
full-transcript Q&A. Larger transcripts retain chunked summarization and use
semantic and keyword retrieval together for Q&A.
If OpenAI rejects a direct summary request for size, the CLI automatically falls
back to the chunked path.

## Topic audits and raw transcripts

### Local transcript search

`--search` uses [SQLite FTS5](https://www.sqlite.org/fts5.html) to search saved
transcript text, titles and authors. It returns up to ten ranked passages with
video links, highlighted terms and one-based source word ranges. It runs without
OpenAI or network requests. This command is optional: normal session suggestions,
`--find`, and long-transcript Q&A also use keyword search automatically.

The ordinary session picker searches titles and transcript text as you type,
entirely locally. Its **Search by meaning** choice submits the typed text to the
same combined retrieval as `--find`; no embedding requests are made per keystroke.
Submitted searches combine qualifying semantic matches with keyword matches using
reciprocal rank fusion, deduplicated by session. If embedding requests fail, local
matches can still open a session. Normal search accepts plain text; FTS operators
are only needed if you choose the optional `--search` command.

Long-transcript Q&A combines semantic excerpts with keyword excerpts from only
the active transcript, excluding title-only matches. It keeps the existing
four-excerpt budget and source word ranges. Either retrieval path can work if
the other fails; answering still requires the configured Q&A model. Short Q&A
continues to receive the full transcript without retrieval. Keywords are selected
using a simple stop-word filter, so hybrid retrieval does not guarantee exhaustive
coverage; topic audits still inspect every section.

Use keywords, quoted phrases (`'"vector database"'`), boolean expressions
(`'moss AND substrate'`, `'moss NOT aquatic'`), or prefixes (`'terrari*'`). This is
word search, not semantic search or substring matching. Boolean conditions apply
within a passage (or its title/author), not necessarily across the whole video.

On first search, the app decodes saved compressed/legacy transcripts and builds
an index of overlapping 400-word passages with 60 words of overlap. Later searches
index only new or changed sources. Transcript, title and author updates invalidate
their index; deleting a session removes its indexed text. Schema migration uses
the existing backup mechanism and does not change saved transcripts or summaries.
Overlapping passages may produce duplicate hits. Word ranges describe the full
source passage, not the shorter displayed snippet or a timestamp. Search results
are source text, not verified factual claims.

### Topic audits

Choose **Audit a topic** (`a`) in a saved session to inventory a product, person,
or topic across the entire transcript. Unlike ordinary Q&A retrieval, audits
review every overlapping 2,500-word section twice. The second pass rejects
irrelevant or unsupported first-pass findings and searches for omissions.
Each accepted finding includes quotations checked against its source section
and one-based word ranges (whitespace is normalized and standalone `>>` speaker
markers may be omitted). Rejected model candidates and literal mentions with
no nearby accepted evidence remain visible for manual review. Exact quotation
checks verify wording; they cannot prove interpretation, factual truth, or
exhaustive coverage. Indirect references and caption errors still need judgment.

Audits use the configured Q&A model and make two paid requests per section.
They save `audit.md`, `audit.json` (including coverage, source hash, and usage),
and `transcript.txt` in a unique directory under
`~/.codex/youtube-transcripts/<content-id>/audits/`. Interactive audits are also
saved in Q&A history and can be exported from there. Choose **Raw transcript
(.txt)** in the Export menu to inspect the source directly.

Non-interactive audit/export commands accept YouTube, Vimeo, X, and iSpot ad URLs
and reuse a saved transcript when available, otherwise retrieve captions or use
local Whisper. These commands do not generate
a general summary or change the session database. The raw source is saved before
any audit model calls, so it remains available if an audit fails.

```bash
bun run youtube "https://www.youtube.com/watch?v=<VIDEO_ID>" --audit "Instinct"
bun run youtube "https://www.youtube.com/watch?v=<VIDEO_ID>" --export-transcript
bun run youtube --export-transcript "https://www.ispot.tv/ad/AZdR/comcast-business-stuck-on-hold"
bun run youtube "https://www.youtube.com/watch?v=<VIDEO_ID>" --audit "Instinct" --transcript-file /absolute/path/transcript.txt
```

`--export-transcript` makes no model requests. `--transcript-file` allows a
browser-exported or otherwise retrieved UTF-8 transcript to be used directly;
the URL identifies the source, and the supplied file should match that video.
`--out-dir /absolute/path` selects an artifact directory. Raw captions can
contain incorrect names or omit content shown only on screen. Source word ranges
are not timestamps; the app does not invent timecodes for untimed transcripts.
iSpot ad pages are passed to `yt-dlp` for embedded-video extraction; availability
depends on the page's current player and whether captions or downloadable media
are exposed. If neither is extractable, the normal local Whisper fallback applies
when its tools and model are installed.

## Storage and reliability

The app stores transcripts, summaries, Q&A, and cached embeddings in SQLite.
Schema changes are tracked with SQLite's `user_version`. When opening an existing
database, the app writes a consistent SQLite snapshot to `db_backups/` before
migration or mutation and retains the ten newest backups. Snapshots include
committed WAL records even while another reader prevents checkpointing.
Summary and Q&A usage metrics are nullable for old rows. Dollar amounts are
estimates based on the pricing table dated 2026-09-22; arbitrary model overrides
still record tokens and latency but display cost as unavailable.

Git ignores SQLite databases, sidecars and `db_backups/`. Keep custom
`TRANSCRIPTS_DB` paths outside the checkout, especially for nonstandard
extensions. To enable the staged database check in a new clone, run
`git config --local core.hooksPath .githooks` if you have no existing hooks.
Run `sh .githooks/pre-commit` to check the index manually. CI repeats this
check after push. Ignore rules do not remove data from older commits.

The main application modules are:

- `src/youtube.ts`: provider retrieval, summarization, Q&A, and CLI interaction
- `src/database.ts`: SQLite paths, migrations, backups, and transcript encoding
- `src/transcript-search.ts` and `src/hybrid-retrieval.ts`: passage indexing and ranking
- `src/topic-audit.ts`: evidence checks and audit exports
- `src/captions.ts` and `src/transcription-checkpoint.ts`: caption selection and Whisper recovery
- `src/config.ts`: model profiles and environment-driven configuration
- `src/openai-metrics.ts`: dated token pricing, usage aggregation, and formatting

## License

The application code is available under the [MIT License](LICENSE). The `whisper.cpp` submodule is vendored and remains under its own upstream license.

## Troubleshooting

Run `bun run doctor` first. It reports missing executables or model files,
database errors, a missing API key, and OpenAI connectivity failures.

- Caption lookup prefers provided subtitles before automatic captions. A base
  language such as `en` includes regional tracks such as `en-US`; an explicit
  region such as `en-US` stays exact. Missing or rate-limited tracks try the next
  matching track before falling back to audio/Whisper.
- Caption-download HTTP 429 errors also try the audio/Whisper fallback once;
  webpage rate limits and sign-in challenges still stop with an error.
- Captions are requested using `TRANSCRIPT_LANGUAGE`. If none are available,
  Whisper uses the same language value. The fallback prefers audio at or below
  80 kbps, then any audio stream, then a combined audio/video stream when a site
  exposes no audio-only format. It downloads fragmented streams concurrently and
  segments the audio without a full-file MP3 transcode.
- Whisper saves each completed chunk in a private resume cache before deleting
  its audio. Run the same URL again after a failure to resume unfinished chunks;
  completed transcripts also survive a later summary or database failure. Cache
  entries are tied to the URL, language, model contents, and transcription tools.
  Concurrent runs for the same entry are rejected. The cache is cleared after
  the transcript and summary are stored; small lock files remain. Abandoned
  entries can be removed from `TRANSCRIPTION_CACHE_DIR` when no job is running.
- The default `large-v3-turbo` model supports multilingual transcription and
  runs with flash attention. A language-specific override such as `base.en`
  should only be used for that language.
- Override inaccessible models with `SUMMARY_MODEL` and `QA_MODEL`.
- Set `TRANSCRIPTS_DB` to use a specific database instead of automatic discovery.

If YouTube says “Sign in to confirm you’re not a bot,” open the video in your
browser and complete any verification, then run from this project directory:

```bash
YTDLP_COOKIES_FROM_BROWSER=chrome bun run youtube "https://www.youtube.com/watch?v=hY6S__xeCjg"
```

Use the browser where you verified the video. This opts yt-dlp into reading that
browser's session; the app does not export it to a cookie file. Both caption and
audio downloads use the setting. You can persist the setting in your local `.env`.
Alternatively, set `YTDLP_COOKIES_FILE` to an existing Netscape-format cookie file.
Set only one of these options. Authentication may still require refreshing the
session if YouTube continues to reject it.
