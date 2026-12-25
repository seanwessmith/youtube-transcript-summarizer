# YouTube Transcript Summarizer

This project stores YouTube, Vimeo, X, and supported iSpot ad-page transcripts in SQLite, generates summaries with OpenAI, and supports transcript Q&A. It prefers downloaded captions and falls back to local Whisper transcription only when captions are unavailable.

![Synthetic CLI output showing a saved video summary](assets/summary-demo.svg)

The default CLI is written in Go. It opens existing Bun databases in place.
The previous TypeScript implementation remains available for comparison and
rollback. All three clients use SQLite schema version 3. No import step is required.

Run `./transcripts` from this directory to build and launch. The launcher
rebuilds when source files change. Run `bin/transcripts` directly to skip
the source check. The Go binary does not need Bun or Node.js.

## Blood CLI

Run `./transcripts-blood` for the independent Blood implementation. The original
`./transcripts` remains the Go reference. Both can read and modify the same
sessions, including deletions and replacements. Set `TRANSCRIPTS_DB` to an
absolute path to try a separate library. The Blood launcher otherwise uses
`transcripts.sqlite` in the project root. A directly invoked binary defaults
to its working directory unless you set `TRANSCRIPTS_ROOT`.

The Blood build needs [Blood](https://blood-lang.org/) (tested with 0.0.22
on Apple Silicon macOS). It needs neither Go nor Bun. The launcher looks for
`blood` on PATH or in `~/.blood/bin` and rebuilds when its sources change.
Set `BLOOD_BIN` to an absolute compiler path to override it. Use
`BLOOD_REBUILD=1 ./transcripts-blood --help` after changing compilers.

Blood implements the picker, media workflow, gzip encoding, database queries
and migration logic, retrieval, model requests, audits, evaluation and exports.
The build uses the macOS C toolchain and links system SQLite with FTS5.
The C adapters in `blood/sqlite.c` and `blood/index.c` manage a persistent
connection, bind binary transcripts and insert overlapping passages with
prepared statements. Read-only exports open the database read-only.
The CLI uses macOS command-line tools including
`curl`, `shasum`, `shlock` and `open`, plus the media tools listed below.
Use exported environment variables or simple `NAME=value` lines in the
project's `.env`. Run the launcher from the project root for relative paths.

```bash
./transcripts-blood --doctor
./transcripts-blood --search "moss"
(cd blood && blood check && blood test && blood lint)
```

Go and Bun are needed only for the corresponding comparison and fixture
tests. Build both CLIs first with their `--help` commands.

```bash
TRANSCRIPT_TEST_BINARY=transcripts-blood python3 scripts/terminal_test.py
python3 -B scripts/blood_test.py
python3 scripts/benchmark.py --blood --rounds 20
```

The benchmark alternates fresh processes on separate temporary copies of a
100-session synthetic database. It checks result markers and export length.
It does not exercise live downloads, Whisper inference or paid APIs.

On an Apple M4 running macOS 27.4, the following medians include startup
and normal database backups. Go 1.27.1 and both Blood 0.0.22 builds ran 21
times each, rotating the execution order. To include the previous executable,
add `--baseline /path/to/previous-blood --rounds 21` to the benchmark above.
The new binary was 1,284,670 bytes and Go was 13,732,226 bytes.

| Operation (ms) | Go | Previous Blood (SQLite CLI) | Blood (linked SQLite) |
| --- | ---: | ---: | ---: |
| Help | 6.50 | 2.43 | 2.46 |
| First index and search | 72.80 | 260.58 | 48.40 |
| Indexed search | 32.48 | 68.35 | 27.03 |
| Saved session | 31.09 | 57.32 | 25.93 |
| Offline find | 32.85 | 90.10 | 26.86 |
| Raw export | 7.07 | 26.86 | 4.08 |

Blood uses separate Whisper resume files. Finish interrupted transcriptions
with the same client that started them. Summary chunks and missing embeddings
are requested sequentially, so `SUMMARY_CHUNK_CONCURRENCY` applies to Go only.
Blood measures the direct-context cutoff in UTF-8 bytes, so non-ASCII input
can switch to chunks earlier. Ranking, audit layout and HTML formatting can
differ between implementations. The Blood version targets macOS.

## Requirements

- Go 1.27.1 to build the CLI (see `go.mod`)
- `yt-dlp`
- `ffmpeg`
- `whisper-cli` from `whisper.cpp`
- `OPENAI_API_KEY` for summarization, semantic search, and Q&A

## Install

```bash
go mod download
./transcripts --help
```

Build `whisper-cli` and download a Whisper model before using the local
transcription fallback:

```bash
git submodule update --init --recursive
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
./transcripts
./transcripts --doctor
go build -ldflags="-s -w" -o bin/transcripts ./cmd/transcripts
go test ./...
go test -race ./...
go vet ./...
```

For the original CLI and interoperability tests, install Bun 1.4.0 and run
`bun install --frozen-lockfile`. Use `bun run legacy --help` for the old CLI
and `bun run legacy:eval --help` for its evaluator. The existing `bun run youtube`,
`video`, `start`, `doctor` and `eval` aliases now launch Go. Run `bun run typecheck`
and `bun run test` to verify the TypeScript reference. CI installs both runtimes.
The [benchmark and compatibility notes](docs/go-port.md) describe the offline
comparison and tests.

An opt-in paid comparison is available for an explicitly selected saved session:

```bash
./transcripts eval --content-id <CONTENT_ID> --profiles cheap,balanced,quality
```

The evaluator never chooses content automatically. It requires `OPENAI_API_KEY`,
makes paid requests, and writes ignored Markdown and JSON results under
`eval-results/`. Pass `--fixture checks.json` with optional `required` and
`forbidden` string arrays for deterministic content checks.

## Video Flow

```bash
./transcripts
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
./transcripts "https://x.com/<USER>/status/<POST_ID>"
./transcripts "https://x.com/i/broadcasts/<BROADCAST_ID>"
./transcripts --url "https://www.youtube.com/watch?v=<VIDEO_ID>"
./transcripts --url "https://vimeo.com/<VIDEO_ID>"
./transcripts --url "https://x.com/<USER>/status/<POST_ID>"
./transcripts --url "https://www.ispot.tv/ad/AZdR/comcast-business-stuck-on-hold"
./transcripts --rerun "https://www.youtube.com/watch?v=<VIDEO_ID>"
./transcripts --rerun "https://vimeo.com/<VIDEO_ID>"
./transcripts --rerun "https://x.com/<USER>/status/<POST_ID>"
./transcripts --find "video about vector databases"
./transcripts --search '"vector database"'
./transcripts --search 'moss AND substrate'
./transcripts --delete "https://www.youtube.com/watch?v=<VIDEO_ID>"
./transcripts --delete "https://vimeo.com/<VIDEO_ID>"
./transcripts --delete "https://x.com/<USER>/status/<POST_ID>"
./transcripts --doctor
```

Use the arrow keys and Enter in the picker. In a saved session, type a menu key and press Enter. Use `x` to quit.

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
./transcripts "https://www.youtube.com/watch?v=<VIDEO_ID>" --audit "Instinct"
./transcripts "https://www.youtube.com/watch?v=<VIDEO_ID>" --export-transcript
./transcripts --export-transcript "https://www.ispot.tv/ad/AZdR/comcast-business-stuck-on-hold"
./transcripts "https://www.youtube.com/watch?v=<VIDEO_ID>" --audit "Instinct" --transcript-file /absolute/path/transcript.txt
```

`--export-transcript` makes no model requests. `--transcript-file` allows a
browser-exported or otherwise retrieved UTF-8 transcript to be used directly without fetching remote metadata. In this case,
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

The Go entrypoint is `cmd/transcripts/main.go`. Packages under `internal/`
separate CLI routing and sessions (`cli`), provider and media tools (`media`),
SQLite (`storage`), hybrid search (`retrieval`), model calls and audits (`ai`),
and terminal and document rendering (`output`).

## License

The application code is available under the [MIT License](LICENSE). The `whisper.cpp` submodule is vendored and remains under its own upstream license.

## Troubleshooting

Run `./transcripts --doctor` first. It reports missing executables or model files,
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
YTDLP_COOKIES_FROM_BROWSER=chrome ./transcripts "https://www.youtube.com/watch?v=hY6S__xeCjg"
```

Use the browser where you verified the video. This opts yt-dlp into reading that
browser's session; the app does not export it to a cookie file. Both caption and
audio downloads use the setting. You can persist the setting in your local `.env`.
Alternatively, set `YTDLP_COOKIES_FILE` to an existing Netscape-format cookie file.
Set only one of these options. Authentication may still require refreshing the
session if YouTube continues to reject it.
