# Documind Architecture

## 1. Product boundary

Documind is a read-only assistant for internal technical documentation. Its initial scope is
Markdown knowledge retrieval through a browser and HTTP API, with team-aware source selection
and answers referencing retrieved excerpts. Summarization and comparison requests use the same
retrieval workflow; there is no document-version comparison engine.

The application does not deploy software, create tickets, modify source documents, or train
models. Customer documents remain outside this repository. Retrieved content is sent to the
configured Gemini provider, so deployments must review provider data handling and organizational
requirements before indexing sensitive material.

## 2. Component topology

```mermaid
flowchart TB
    User[Browser] --> API[FastAPI: JWT, rate limits]
    API --> Input[Input guardrails]
    Input --> Cache[ACL-scoped semantic cache]
    Cache --> Graph[LangGraph bounded workflow]
    Graph --> Client[MCP client: allowlist and timeout]
    Client --> Server[Local docs-search MCP server: stdio]
    Server --> Retriever[Hybrid retrieval and reranking]
    Retriever --> DB[(PostgreSQL and pgvector)]
    API --> Redis[(Redis: cache, rate limits, stored history)]
    Graph <--> Gemini[Gemini generation and embeddings]
    Retriever <--> Gemini
    Graph --> Output[Citation checks and secret redaction]
    Output --> Answer[Cited answer or explicit no-answer]
    Eval[Offline live evaluation] -.-> Graph
```

The semantic cache is a shortcut only for matching ACL scopes. The database stores source
metadata and chunks, vector embeddings, and full-text search vectors. Redis is shared runtime
state; the development in-memory adapter is not a production substitute.

## 3. Request lifecycle

1. Validate the signed JWT and required identity/team claims.
2. Enforce a per-user fixed-window request limit.
3. Run length/injection heuristics, redact recognized PII, then run an LLM injection classifier.
4. If enabled, compute a query embedding and search the ACL-scoped semantic cache.
5. Classify intent: proceed, ask for clarification, or refuse out-of-domain requests.
6. Rewrite the question into a technical search query, including missing-evidence feedback on retries.
7. Call `search_docs` through MCP. The node injects teams from authenticated state, never from model output.
8. Retrieve eligible candidates with SQL ACL predicates in both vector and full-text branches.
9. Fuse rankings, optionally rerank with the fast model, and return up to eight chunks.
10. Synthesize an English answer from delimited, escaped excerpts with `[n]` citation markers.
11. Validate citation indices and redact recognized secrets. Citation failures are warnings, not a hard block.
12. Verify support using a structured LLM judgment. Retry retrieval within the configured limit or return no-answer.
13. Cache successful answers without warnings, and store identity-scoped history if a thread ID is provided.

The browser currently calls the JSON endpoint. `/chat/stream` emits the completed result as one
SSE event; it does not stream tokens. Stored history is not yet used in query rewriting or
synthesis, so multi-turn contextual reasoning is not implemented.

## 4. Bounded orchestration

```mermaid
flowchart TB
    Start([START]) --> Classify[classify_intent]
    Classify -->|question, summarize, compare| Rewrite[rewrite_query]
    Classify -->|ambiguous| Clarify[ask_clarification]
    Classify -->|out of domain| Refuse[refuse]
    Rewrite --> Retrieve[retrieve]
    Retrieve --> Synthesize[synthesize]
    Synthesize --> Verify[verify]
    Verify -->|supported| End([END])
    Verify -->|unsupported, retries remain| Rewrite
    Verify -->|retry limit| NoAnswer[no_answer]
    Clarify --> End
    Refuse --> End
    NoAnswer --> End
```

LangGraph executes typed state transitions; nodes return partial updates. Models decide intent,
search terms, answer text, and support judgments. Code controls allowed transitions and tool
arguments. This is an agentic workflow, not an unrestricted ReAct tool-selection loop.

Runtime controls include a LangGraph superstep/recursion limit (`MAX_STEPS`), a maximum number
of retrieval/verification passes, per-attempt LLM timeouts, per-tool MCP timeouts, and transient
provider retries with backoff. These do not constitute a global request deadline or a token/cost
budget. The client has a structured-generation fallback helper, but the standard graph does not
invoke it. Checkpointer injection is supported by the graph builder but not configured by the API.

## 5. Retrieval and ingestion

### Ingestion

- Read Markdown recursively; parse simple scalar frontmatter (`title`, `team`, comma-separated `acl`).
- Split at H1-H3 headings, then by character size. Prefix chunks with title/section context.
- Hash body and effective metadata, including ACL, so permission-only changes trigger updates.
- Embed using `RETRIEVAL_DOCUMENT`; the initial schema requires 768-dimensional vectors.
- Atomically update document metadata and replace its chunks in one transaction.
- Do not delete documents merely because they are missing from one ingestion root.

Concurrent ingestion of the same document is not supported. Document IDs are relative paths
within the ingestion root; use one stable corpus root and avoid colliding paths across sources.
PDF parsing and automatic stale-document deletion are not implemented.

### Query

Each search computes a `RETRIEVAL_QUERY` embedding and runs two SQL branches:
cosine similarity over pgvector and PostgreSQL English full-text search using `ts_rank`.
The latter is not BM25. Both branches contain `WHERE acl && $teams::text[]` before ranked
results are returned. Reciprocal rank fusion uses `sum(1 / (60 + rank))`.

The query considers up to 30 candidates per branch and returns up to `min(2 * top_k, 30)`
fused hits for optional LLM relevance scoring. Reranking failure falls back to RRF ordering.
There is no dedicated cross-encoder, token-budget context packer, or cross-document deduplication.

With approximate HNSW search, selective filters may reduce recall because index traversal and
SQL filtering interact. SQL predicate placement is an authorization boundary, not a guarantee
of filter-aware ANN traversal. Tune against representative corpora before selecting another store.

## 6. Trust and access control

### Identity boundary

The API accepts HS256 JWTs using a configured secret of at least 32 bytes. It requires `sub`,
`teams`, `iat`, and `exp`. The local token endpoint is disabled unless `ENVIRONMENT=development`.
Production uses the safe default environment and must provision a trusted issuer; corporate
OIDC/JWKS integration, issuer/audience validation, and token revocation are pending.

### Data boundary

Every document and chunk carries a team ACL. Overlap with any authenticated team grants read
access. An empty scope returns no content. Search filters are application-controlled, and both
metadata and chunk reads for document-by-ID access check ACLs. These are application SQL controls,
not PostgreSQL RLS. Database administrators and a compromised database credential remain privileged.

The MCP server is a trusted local subprocess, not an independent authentication service. A caller
with direct access can supply team scopes, including a resource URI's team segment. Do not expose
this transport to untrusted clients or let model-generated arguments establish permissions.
Moving to Streamable HTTP would require server-side authentication and principal-bound authorization.

### Cache and conversation boundary

Semantic keys use a canonicalized team set. Conversation keys include user identity, team scope,
and thread ID. Cache entries expire individually. ACL or corpus updates do not yet invalidate
existing cached answers: disable semantic caching during updates and clear the dedicated cache
before serving changed permissions. Strong immediate revocation is a production release blocker.

### Guardrails

- Injection checks combine English and Spanish attack signatures with an LLM classifier.
  Retained non-English signatures are intentional security test data, not product localization.
- Input PII detection is regex-based and incomplete; output redaction targets known secret patterns.
- Excerpts are escaped and delimited; prompts instruct the model to treat them as data.
- Citation checks validate references, not factual entailment. LLM verification is probabilistic.
- The browser renders citations as text, never trusted HTML.
- The container runs as a non-root user; the local Compose configuration binds ports to loopback.

No layer guarantees the absence of prompt injection, hallucinations, or data leakage. Production
approval requires adversarial tests, reviewed identity integration, and defense-in-depth policies.

## 7. MCP contract

| Interface | Inputs | Result |
|---|---|---|
| `search_docs` | query, top_k (1-20), filters.teams | Ranked excerpts with source metadata |
| `get_document` | doc_id, trusted teams | Authorized reconstructed Markdown or generic denial |
| `doc://{team}/{doc_id}` | Trusted host-selected team and document | Scoped document text |

The API creates one MCP subprocess per graph request, initializes it, discovers allowlisted tools,
and closes it afterward. This favors isolation over throughput; connection reuse is a future
optimization. Tool schemas can be converted into Gemini function declarations, but the current
graph calls tools from code rather than delegating arbitrary tool selection to the model.

## 8. Quality and delivery

Runtime controls constrain execution. Unit/contract tests validate deterministic behavior with
fake providers. Service-backed integration tests validate actual SQL authorization and Redis
behavior. The live evaluation harness measures the same graph with real provider calls.

The initial five-case dataset records expected documents, answer substrings, teams, and no-answer
cases. The report aggregates recall@8, LLM-judged faithfulness, substring checks, and no-answer
behavior. A versioned baseline is required for comparison. Judge scores are not ground truth;
human calibration and a larger representative corpus are needed. Synthesis retains its production
temperature, so live runs are not deterministic even when classification/judgment use temperature zero.

CI runs lint, coverage-producing tests, service integration, package checks, and container build.
CodeQL and dependency review provide initial security analysis. Live evaluation is manual to
control cost and keep provider secrets out of untrusted pull-request executions. Branch protection
must be configured by maintainers; workflows alone do not prevent merges.

## 9. Failure handling and operations

| Failure | Current behavior / operational response |
|---|---|
| Missing/invalid token | Reject authentication |
| Rate limit exceeded | HTTP 429 |
| Provider transient failure | Retry with bounded attempts; surface dependency failure |
| MCP timeout or tool failure | Dependency error; no unrestricted tool fallback |
| Unsupported answer | Retry within limit, then explicit no-answer |
| Graph execution limit | Return a bounded no-answer response |
| Redis unavailable at startup | Fail in production; local fallback outside production |
| PostgreSQL unavailable | Fail startup/request; investigate dependency health |
| Reranking failure | Keep RRF ordering |
| Invalid citation | Warning in response; not silently treated as validated |

`/health` is process liveness, not database readiness. Logging and trace IDs exist, but there is
no full tracing, token accounting, cost reporting, or production SLO evidence. Establish measured
latency, quality, and cost baselines before setting service objectives.

## 10. Release prerequisites and next steps

1. Corporate identity integration with issuer/audience validation and least-privilege roles.
2. Database RLS with transaction-local identity propagation and authorization integration tests.
3. Cache invalidation/versioning for corpus updates and permission revocation.
4. Real migrations, backup/restore validation, and safe source lifecycle management.
5. Explicit context/token budgets, end-to-end deadlines, and provider safety policy configuration.
6. OpenTelemetry instrumentation, redacted logs, readiness checks, and operational dashboards.
7. Larger curated quality/security datasets and calibrated independent judgments.
8. True token streaming with a documented verification/release policy.

These are roadmap items, not claims of currently implemented production guarantees.
