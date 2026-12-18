# Go CLI compatibility and benchmarks

The compiled CLI and the Bun reference can open the same schema-v3 database.
No conversion or re-embedding job is required. Keep the database and
`db_backups/` local. To use the previous CLI, run `bun run legacy` with the
same arguments and `TRANSCRIPTS_DB`. Both implementations can modify the
database. Finish one session before using the other to edit the same video.

## Performance

Local macOS 27.3 arm64 run with Go 1.27.1 and Bun 1.4.0. The reference is
`src/youtube.ts` from commit `df522a2`. These are process wall times in
milliseconds, including startup. Lower is faster.

| Operation | Bun | Go | Bun time / Go time |
| --- | ---: | ---: | ---: |
| Help | 603.3 | 12.7 | 47.6× |
| Build initial passage index and search | 1667.6 | 178.7 | 9.3× |
| Search an indexed database | 622.3 | 68.1 | 9.1× |
| Open a saved session by URL | 549.8 | 61.4 | 9.0× |
| Find a session with the API key disabled | 907.1 | 70.4 | 12.9× |
| Export a saved transcript | 720.4 | 11.6 | 61.9× |

Run from the project root after installing the reference dependencies.

```sh
python3 scripts/benchmark.py --rounds 7 --cold
```

The script seeds 100 gzip-compressed sessions of 5,000 synthetic words each,
plus one unique search marker. It alternates execution order and reports the
median of seven fresh processes per case. Each implementation gets its own
temporary copy. First-index trials reset that copy. Both CLIs perform their
usual backup work. The script checks output markers and exported transcript
lengths. It calls the binary directly and runs the TypeScript entrypoint via
Bun, excluding the shell launchers. Tool probing during Bun startup contributes
to the gap. These numbers describe local commands, not transcription speed,
paid model latency, semantic search quality or performance on a personal library.

The stripped Go executable was 13,732,210 bytes. A build with an empty compiler
cache and downloaded modules took 20.44 seconds. With a warm cache, the median
unchanged build took 200 ms and changing the CLI help text via a Go build
overlay took 589 ms including linking. Bun bundled in 49 ms and typechecked in
198 ms. Bun can run the source directly. The Go launcher skips compilation on
unchanged runs. For a binary with debug symbols, omit the linker flags.

## Verification

| Area | Checks |
| --- | --- |
| SQLite | Bun creates a database, Go reads it and writes new records, then Bun verifies gzip, usage, embeddings, FTS and integrity. Separate tests exercise migration, future-version rejection, WAL snapshots and retention. |
| Retrieval | Local keyword search, rank fusion, embedding reuse, thresholding, active-session filtering and offline fallback. |
| Media | URL handling, caption retries, authentication options, simulated tool failures and resumption, cross-runtime cache locks. |
| Models | Local HTTP doubles exercise the Responses and embeddings protocols, retries, summaries, quote validation, Q&A, two-pass audits and evaluation. |
| CLI | A pseudo-terminal exercises the picker, saved summary, Q&A history, export, deletion cancellation and exit. |

```sh
./transcripts --help
go vet ./...
go test -race -count=1 ./...
python3 scripts/terminal_test.py
bun run typecheck
bun run test
```

Go-only tests skip Bun interoperability checks when Bun is missing. CI installs
both. The tests use temporary fixtures. They never require paid credentials.

## Behavioral differences

- The new picker accepts arrow keys and Enter. The session menu uses single-letter
  commands followed by Enter. Previous questions are selected by number.
- The Go parser rejects conflicting actions and unsupported hosts. Local file
  exports avoid remote metadata requests and use the saved title or content ID.
- Exact quote checks also cover unbulleted lines. Incomplete and empty responses
  fail before replacing a session. A concurrent insert cannot overwrite a session.
- Native builds and terminal tests target macOS and Linux. Windows terminal,
  shell launcher and browser integration have not been verified.
