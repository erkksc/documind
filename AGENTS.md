# Documind contributor instructions

- Use English for product text, code, identifiers, comments, and documentation. Multilingual attack signatures are intentional security fixtures.
- Package: `src/documind`; Python 3.12+. CLI: `documind-api`, `documind-ingest`, `documind-eval`.
- Install: `python -m pip install -e ".[dev]"`.
- Lint: `python -m ruff check .`.
- Unit/contract tests: `python -m pytest -m "not integration" --cov=documind --cov-report=xml`.
- Integration tests require `DOCUMIND_INTEGRATION=1`, `TEST_DATABASE_URL`, and `TEST_REDIS_URL` pointing to disposable services; run `python -m pytest -m integration`.
- Package: `python -m build`; container: `docker build -t documind:local .`.
- Live evaluation calls Gemini and incurs cost; use a dedicated corpus/database and a reviewed baseline. Never claim a live run succeeded without running it.
- Never read, print, commit, or place `.env` credentials in a build context. `.env.example` is the public template.
- Team authorization comes from validated identity, never model-generated tool arguments. MCP stdio is trusted local transport, not a public auth boundary.
- `main` is the release branch, `develop` is the integration branch, and feature PRs target `develop`.
- Document limitations accurately: no RLS, contextual conversation memory, real token streaming, global token budget, or production tracing yet.
