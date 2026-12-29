# YouTube Transcript Summarizer

- The macOS CLI is written in Blood 0.0.22. Start in `blood/main.blood` and use `./transcripts` to build and launch it.
- Keep the model profile roles in `blood/models.blood`. Check official OpenAI guidance before changing model IDs, reasoning, verbosity or pricing.
- Ground summaries, quotations, chronology and audits in source text. Preserve direct-context and chunked retrieval paths.
- Preserve saved libraries. Use SQLite `user_version`, nullable additions where possible and the pre-migration backup path. Test migrations on temporary fixtures.
- Keep CI and tests offline with mocked API calls. Never run paid evaluation without an explicitly authorized content ID and spend.
- Run `(cd blood && blood check && blood test && blood lint)`, `./transcripts --help`, `python3 -B scripts/terminal_test.py`, `python3 -B scripts/blood_test.py` and `git diff --check`.
- After runtime changes run `./transcripts --doctor`. Report preflight separately from live transcription and paid evaluation.
- Use conventional commits. Push or publish only when explicitly requested.
