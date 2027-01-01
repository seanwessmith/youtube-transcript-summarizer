# YouTube Transcript Summarizer

A Blood command-line app that saves YouTube, Vimeo, X, and supported iSpot ad transcripts in SQLite. It generates summaries and answers questions using OpenAI. It prefers captions and falls back to local Whisper transcription when captions are unavailable.

![Synthetic CLI output showing a saved video summary](assets/summary-demo.svg)

## Setup

On macOS, install [Blood](https://blood-lang.org/) 0.0.22 and the Xcode command-line tools. The app links the system SQLite library with FTS5 through Blood's C FFI.

```bash
xcode-select --install
blood --version
./transcripts --help
```

The launcher builds `bin/transcripts` on first use and rebuilds when Blood source files change. It looks for `blood` on `PATH` or in `~/.blood/bin`. Set `BLOOD_BIN` to override the compiler path. To force a rebuild:

```bash
BLOOD_REBUILD=1 ./transcripts --help
```

Install `yt-dlp` for captions and media downloads. For the Whisper fallback, install FFmpeg, CMake and a C++ toolchain, then build Whisper and download its model:

```bash
git submodule update --init --recursive
cmake -S whisper.cpp -B whisper.cpp/build
cmake --build whisper.cpp/build --config Release
./whisper.cpp/models/download-ggml-model.sh large-v3-turbo
```

## Configuration

Export settings in your shell or put simple `NAME=value` lines in a project-root `.env` file. Shell values take precedence.

```env
OPENAI_API_KEY=your_openai_api_key_here
WHISPER_CLI_BIN=./whisper.cpp/build/bin/whisper-cli
WHISPER_MODEL_PATH=./whisper.cpp/models/ggml-large-v3-turbo.bin
TRANSCRIPT_LANGUAGE=en
```

OpenAI access is needed for new summaries, Q&A, topic audits, paid evaluations and semantic search. Saved sessions, local passage search and raw export work without an API key.

### Optional settings

- `MODEL_PROFILE` selects `cheap` (default), `balanced`, or `quality`.
- `SUMMARY_MODEL`, `QA_MODEL`, and `EMBEDDING_MODEL` override model IDs.
- `YTDLP_BIN` and `FFMPEG_BIN` override tool paths.
- `YTDLP_COOKIES_FROM_BROWSER` or `YTDLP_COOKIES_FILE` enables authenticated downloads. Set only one.
- `YTDLP_CONCURRENT_FRAGMENTS` controls audio download concurrency.
- `TRANSCRIPTS_DB` selects a SQLite file. The default is `transcripts.sqlite` in the project root.
- `TRANSCRIPTION_CACHE_DIR` overrides the local Whisper resume cache directory.

| Profile | Summary model | Summary reasoning | Q&A model |
| --- | --- | --- | --- |
| `cheap` | `gpt-6-luna` | Low | `gpt-6-luna` |
| `balanced` | `gpt-6-sol` | Low | `gpt-6-luna` |
| `quality` | `gpt-6-sol` | Medium | `gpt-6-luna` |

Explicit model overrides retain the selected profile's reasoning settings.

## Use

Run `./transcripts` to paste a URL or search saved sessions. Use the arrow keys and Enter to select a session. In a session, enter a menu key to ask a question, audit a topic, view previous questions, open the summary, export, re-run, delete, or exit.

```bash
./transcripts --doctor
./transcripts "https://www.youtube.com/watch?v=<VIDEO_ID>"
./transcripts --find "video about vector databases"
./transcripts --search '"vector database"'
./transcripts --search 'moss AND substrate'
```

`--find` combines keyword and semantic matches when available. The picker searches locally as you type and offers a separate meaning search. `--search` uses SQLite FTS5 on saved transcript passages and accepts phrases, boolean operators and prefixes such as `terrari*`. Results include source word ranges, which are not timestamps. Overlapping passages may produce duplicate hits.

**Re-running replaces the saved transcript, summary and Q&A. Deleting removes the session and its Q&A.**

```bash
./transcripts --rerun "https://www.youtube.com/watch?v=<VIDEO_ID>"
./transcripts --delete "https://www.youtube.com/watch?v=<VIDEO_ID>"
```

Transcripts up to 500,000 UTF-8 bytes are supplied in full for Q&A. Longer transcripts use retrieval for Q&A and chunked summarization. Answers and summaries should be checked against the source.

## Topic audits and exports

Use the session's audit option to review a topic across the transcript. Audits review overlapping sections twice and check quotations against the source. They make paid model requests and can miss indirect references or misinterpret captions. Review the findings and source passages before relying on them.

```bash
./transcripts "https://www.youtube.com/watch?v=<VIDEO_ID>" --audit "Instinct"
./transcripts "https://www.youtube.com/watch?v=<VIDEO_ID>" --export-transcript
./transcripts "https://www.youtube.com/watch?v=<VIDEO_ID>" --audit "Instinct" --transcript-file /absolute/path/transcript.txt
./transcripts --export-transcript "https://www.youtube.com/watch?v=<VIDEO_ID>" --out-dir /absolute/path/exports
```

The noninteractive audit and raw export commands reuse a saved transcript when available or retrieve one. A supplied transcript file bypasses remote retrieval. Check that it matches the URL. Raw export makes no model requests. Audit and export artifacts default to `~/.codex/youtube-transcripts/<content-id>/`. Interactive export also supports HTML summaries and Markdown or JSON Q&A.

## Storage and troubleshooting

The app tracks SQLite schema versions with `PRAGMA user_version`. It creates a consistent snapshot before migrating an existing library, deleting a session, or replacing a session with a re-run. Ordinary launches, searches, new sessions and Q&A do not create backups. Destructive changes and migrations stop if the snapshot fails. Snapshots live in `db_backups/` beside the database, with the ten newest matching snapshots retained. Keep databases and backups out of Git.

Run `./transcripts --doctor` to check dependencies, SQLite and OpenAI access. Caption lookup prefers provided subtitles, then automatic captions. If captions are unavailable, the app tries audio download and Whisper. Completed Whisper chunks are cached so an interrupted transcription can resume on the next attempt with the same URL and settings.

If YouTube requires browser verification, complete it in your browser, then opt in to that browser's session:

```bash
YTDLP_COOKIES_FROM_BROWSER=chrome ./transcripts "https://www.youtube.com/watch?v=<VIDEO_ID>"
```

Alternatively, set `YTDLP_COOKIES_FILE` to an existing Netscape-format cookie file. The browser option lets yt-dlp read the selected browser session.

## Development

CI uses Blood 0.0.22. On macOS, build the app before running the offline checks:

```bash
./transcripts --help
(cd blood && blood check && blood test && blood lint)
python3 scripts/terminal_test.py
python3 -B scripts/blood_test.py
python3 scripts/benchmark.py --rounds 5
git diff --check
```

The Python checks use the standard library and temporary synthetic data. The benchmark measures local operations and skips downloads, Whisper inference and paid API calls. CI runs the unit and integration tests on macOS.

### Paid model evaluation

Select a saved content ID explicitly. This command makes paid OpenAI requests and writes Markdown and JSON under `eval-results/`.

```bash
./transcripts eval --content-id CONTENT_ID --profiles cheap,balanced,quality
```

An optional `--fixture checks.json` supplies `required` and `forbidden` string arrays for content checks.

## License

Application code is available under the [MIT License](LICENSE). The `whisper.cpp` submodule retains its upstream license.
