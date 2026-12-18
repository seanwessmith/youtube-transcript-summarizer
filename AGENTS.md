# Video Transcript Summarizer Guidelines

## Source of truth

- This is a Go CLI using SQLite, the OpenAI Responses API, `yt-dlp`, FFmpeg, and local `whisper.cpp`.
- Preserve the three model-profile roles in `internal/ai/config.go`. Check current official OpenAI pricing and model guidance before changing model IDs, reasoning, verbosity, or pricing metadata.
- Preserve saved databases. Schema changes must use `PRAGMA user_version`, nullable additions where possible, and the existing pre-migration backup path.
- Do not run the paid evaluator unless the user explicitly authorizes a content ID and API spend.

## Commands

- Run: `./transcripts` (Go), `bun run legacy` (TypeScript reference)
- Preflight: `./transcripts --doctor`
- Go checks: `go vet ./...`, `go test -race ./...`, `python3 scripts/terminal_test.py` after building. Install Bun for interoperability tests.
- Reference typecheck: `bun run typecheck`
- Reference tests: `bun run test` (scoped to `src` so vendored `whisper.cpp` tests are excluded)
- Opt-in paid evaluation: `./transcripts eval --content-id <id> --profiles cheap,balanced,quality`

## Change expectations

- Keep transcript claims, quotations, references, recommendations, and chronology grounded in source text.
- Retain direct-context and chunk/RAG fallbacks unless a measured replacement covers both normal and oversized transcripts.
- Keep API tests mocked and deterministic; CI must never make paid OpenAI calls.
- For code changes, run the Go checks, `bun run typecheck`, `bun run test`, and `git diff --check`.
- For runtime changes, also run `./transcripts --doctor` and distinguish local preflight from a paid end-to-end model evaluation.
- Use conventional commit messages and do not push or publish unless explicitly requested.
