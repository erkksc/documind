# Documind

Documind turns internal technical documentation into access-aware, cited answers.
It combines a bounded agentic retrieval workflow, hybrid PostgreSQL search, and a local
MCP integration. The application is read-only: it does not modify documents or execute
operational actions.

**Status:** early development. The core retrieval and answering workflow is implemented;
production identity integration, database-enforced access policies, and telemetry remain
release prerequisites. See [Architecture](ARCHITECTURE.md) for boundaries and limitations.

## Capabilities

- Browser chat and a FastAPI JSON API.
- LangGraph intent routing, query rewriting, retrieval, synthesis, and verification.
- Markdown ingestion with heading-aware chunks, metadata, and team ACLs.
- Hybrid cosine/vector and English full-text retrieval, reciprocal rank fusion, optional LLM reranking.
- Gemini generation, structured output, and asymmetric retrieval embeddings.
- A custom `docs-search` MCP server with allowlisted tools over local stdio.
- Input injection checks, PII redaction, citation validation, and output secret redaction.
- Redis rate limiting, identity-scoped history storage, and ACL-scoped semantic caching.
- Automated tests and a separate, opt-in live evaluation harness.

## Requirements

- Python 3.12 or newer.
- PostgreSQL 16 with pgvector; the schema currently uses 768-dimensional embeddings.
- Redis for production; a process-local fallback is available only outside production.
- A Gemini API key and models available to your account.
- Docker Compose for the containerized setup (optional for host-based development).

## Quick start

Clone this repository into a directory named `documind`, then run commands from that directory.

```bash
python -m venv .venv
# POSIX: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Copy `.env.example` to `.env` (`cp` on POSIX, `Copy-Item` in PowerShell).
Set `GOOGLE_API_KEY` and a unique `JWT_SECRET` containing at least 32 bytes.
You can generate a secret locally with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Do not commit or share the output. Keep `ENVIRONMENT=development` only on a trusted local machine.
Model IDs are configurable; check availability for your account rather than assuming a model exists.

### Containerized application

```bash
docker compose up --build -d
docker compose exec api documind-ingest /app/documents --team platform --acl platform,eng
```

Open `http://localhost:8000` and choose **Local sign-in**. This option is disabled unless
`ENVIRONMENT=development`. In other environments, supply a token from your trusted issuer.
The OpenAPI UI is available at `/docs`.

Compose is a **local deployment configuration**, not an internet-facing production manifest.
Its database credentials are local defaults and service ports bind only to loopback.

### Host-based application

```bash
docker compose up -d postgres redis
documind-ingest docs/sample_documents --team platform --acl platform,eng
uvicorn documind.api.main:app --reload
```

Without Docker, provision PostgreSQL with pgvector, apply `scripts/init.sql` to an empty
Documind database, and configure `DATABASE_URL`. Configure Redis using `REDIS_URL`.

### Existing installations

The package, CLI commands, default database, Compose project, and sample document IDs have changed.
The new Compose project uses a separate `documind` volume; existing volumes are not removed or migrated.
Back up existing data before planning a migration. Do not run `docker compose down -v` to upgrade.

The schema now indexes English full-text content. `CREATE TABLE IF NOT EXISTS` does not migrate
an existing generated `tsv` column. Existing installations require a reviewed schema migration
and reingestion into a new index; do not mix old Spanish search vectors with English queries.
Cached answers must be invalidated when documents or permissions change. No automatic cache
invalidation or cross-version database migration is provided yet.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Browser client |
| `GET /health` | Process liveness, not dependency readiness |
| `POST /chat` | JSON answer, citations, warnings, status, and trace ID |
| `POST /chat/stream` | One SSE event containing the completed answer |
| `POST /feedback` | Persist rating (`-1` or `1`) and optional comment |
| `POST /dev-token` | Local-only token issuance, gated by environment |

Chat and feedback require `Authorization: Bearer <token>`. Valid tokens contain signed
`sub`, `teams`, `iat`, and `exp` claims. Never accept team scopes from the question or request body.
Example chat body:

```json
{"message": "How do I roll back the payments service?", "thread_id": "optional-client-generated-id"}
```

## Development and verification

```bash
python -m ruff check .
python -m pytest --cov=documind --cov-report=term-missing --cov-report=xml
python -m build
```

Tests isolate configuration and use mocked providers; they do not need a paid API key.
The CI integration job additionally exercises pgvector/ACL queries and Redis against real services.

### Live quality evaluation

Ingest `docs/sample_documents` into a dedicated evaluation database first.

```bash
documind-eval --dataset eval/datasets/golden.v1.jsonl --baseline eval/baseline.json --write-baseline
documind-eval --dataset eval/datasets/golden.v1.jsonl --baseline eval/baseline.json
```

The first command creates a baseline; review it before committing. The second fails if the baseline
is missing, faithfulness drops by more than 0.03, or recall@8 drops by more than 0.05.
Live runs use Gemini and incur cost. The supplied dataset is a small initial suite, not evidence
of a measured production quality level. The live workflow is manually dispatched and requires
`GOOGLE_API_KEY` as an Actions secret; it never runs untrusted PR code with that secret.

## Continuous integration

- **CI:** Ruff, unit tests with coverage artifacts, service-backed integration tests, wheel/sdist build,
  installed-wheel asset smoke test, and container build.
- **Security:** CodeQL Python analysis and dependency review on pull requests.
- **Live evaluation:** explicit manual run using a dedicated database and the selected versioned baseline.

GitHub-native CodeQL is the initial static analysis solution. SonarQube Cloud is not configured:
it would require an external organization/project and a token. CI does not claim to enforce branch
protection; repository maintainers must require the relevant checks on `develop` and `main`.

## Repository layout

```text
src/documind/
  api/             HTTP endpoints, authentication, schemas
  orchestrator/    Typed state, graph, and LLM-assisted nodes
  mcp_pkg/         Trusted local docs-search server and client
  rag/             Markdown ingestion, chunking, hybrid retrieval
  guardrails/      Input checks and output validation
  llm/             Gemini adapter
  data/            PostgreSQL and cache adapters
  eval/            Quality runner and metrics
  web/             Browser client included in the wheel
tests/             Unit, contract, and integration tests
eval/datasets/     Versioned evaluation cases
docs/sample_documents/  Sample corpus, not product operating procedures
scripts/init.sql   Initial schema for a new database
```

## Contribution workflow

Branch from `develop`, use a focused `feat/`, `fix/`, or `chore/` branch, and open a pull request
back to `develop`. Keep credentials and customer documents out of the repository. Changes to
retrieval, prompts, permissions, or model selection should include regression tests and, where
appropriate, live evaluation evidence. Promote reviewed releases from `develop` to `main`.
