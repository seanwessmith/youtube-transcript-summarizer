# Transcript CLI guidelines

Read `AGENTS.md` and `README.md` first. The default entrypoint is
`cmd/transcripts/main.go`. Format Go changes with `gofmt` and keep the
cross-runtime SQLite compatibility tests passing. The code under `src/`
is the Bun reference used for benchmarks and rollback.

## TypeScript reference

- Imports: Clean imports at top, grouped by source
- Types: Use TypeScript interfaces for data structures
- Async: Use async/await consistently
- Error handling: Prefer specific, recoverable errors over broad failures
- Environment: Use dotenv for environment variables
- Database: Bun SQLite with consistent query patterns
- Functions: Prefer small, descriptive helpers
- Documentation: Keep README and scripts aligned with actual runtime behavior
