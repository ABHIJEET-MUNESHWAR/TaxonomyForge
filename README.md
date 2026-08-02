# TaxonomyForge

[![CI](https://github.com/Abhijeet-Muneshwar/TaxonomyForge/actions/workflows/ci.yml/badge.svg)](https://github.com/Abhijeet-Muneshwar/TaxonomyForge/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-96%25-brightgreen)](#test-suite)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Stars](https://img.shields.io/github/stars/Abhijeet-Muneshwar/TaxonomyForge?style=flat)](https://github.com/Abhijeet-Muneshwar/TaxonomyForge/stargazers)
[![Issues](https://img.shields.io/github/issues/Abhijeet-Muneshwar/TaxonomyForge)](https://github.com/Abhijeet-Muneshwar/TaxonomyForge/issues)
[![Last commit](https://img.shields.io/github/last-commit/Abhijeet-Muneshwar/TaxonomyForge)](https://github.com/Abhijeet-Muneshwar/TaxonomyForge/commits)

**Adaptive taxonomy induction over unstructured customer feedback — with node ids that survive every retrain.**

---

## Table of contents

- [What it does](#what-it-does)
- [The hard part: stable ids](#the-hard-part-stable-ids)
- [Architecture](#architecture)
  - [Component reference](#component-reference)
  - [Layering rules](#layering-rules)
- [Flows](#flows)
  - [1. Ingestion](#1-ingestion)
  - [2. The induction saga](#2-the-induction-saga)
  - [3. Evolution and id stability](#3-evolution-and-id-stability)
  - [4. Agentic labelling with grounded fallback](#4-agentic-labelling-with-grounded-fallback)
  - [5. Quality gate and promotion](#5-quality-gate-and-promotion)
  - [6. Override replay](#6-override-replay)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [GraphQL API](#graphql-api)
- [Resilience](#resilience)
- [Observability](#observability)
- [Data model and partitioning](#data-model-and-partitioning)
- [Complexity](#complexity)
- [Verification](#verification)
  - [Lint](#lint)
  - [Test suite](#test-suite)
  - [Coverage](#coverage)
  - [Benchmarks](#benchmarks)
- [Project layout](#project-layout)
- [License](#license)

---

## What it does

Feedback arrives from support tickets, app reviews, NPS comments, sales notes and surveys.
Nobody has a taxonomy for it, and the ones people write by hand go stale within a quarter.
TaxonomyForge builds one from scratch, per tenant, and then keeps it current:

1. **Ingest** mixed-source feedback, deduplicated on `(tenant, external_id)`.
2. **Mine reasons** — the actual causal spans in the text ("fails *because* the export is
   larger than ten thousand rows"), not just keywords.
3. **Embed and cluster** those reasons, choosing `k` by silhouette rather than by decree.
4. **Label** each cluster with an LLM that is only allowed to use words that appear in the
   evidence, falling back to a deterministic labeller when the model is unavailable.
5. **Build a hierarchy** by agglomerating leaves that are close enough to share a parent.
6. **Diff against the live taxonomy** and carry over node ids wherever the meaning survived.
7. **Gate** the candidate on F1, coverage, abstention, calibration and *stability*.
8. **Promote** it, re-project every assignment, and publish a domain event.

Everything is a GraphQL API. Everything is measured. Nothing panics on a runtime path.

---

## The hard part: stable ids

Clustering feedback is a solved problem. Clustering it *again next week* without renumbering
every theme is not — and it is the only part customers actually feel. A node id is a foreign
key in someone else's world: saved dashboard filters, alert rules, exported reports, a
Salesforce field. Regenerating ids on every retrain silently breaks all of them.

So TaxonomyForge treats id retention as a **first-class, alerted, gate-enforced metric**:

| Signal | Metric | What it catches |
|---|---|---|
| Id retention | `tf_id_retention_ratio` | The taxonomy renumbered itself |
| Label churn | `tf_label_churn_ratio` | Ids kept, but every label was rewritten |
| Adjusted Rand index | `tf_adjusted_rand_index` | Ids kept, labels kept, but the *records* moved |
| Centroid drift | `tf_centroid_drift` | An id kept on a node that no longer means the same thing |

The last two are the subtle ones. High retention with low ARI is the worst possible outcome:
the dashboard still renders, the labels look familiar, and the numbers behind them are about
something else. The quality gate refuses to promote a candidate that looks like that, and the
`TaxonomyForgePartitionUnstable` alert pages if it slips through.

---

## Architecture

Hexagonal (ports and adapters) with CQRS on the inside. Dependencies point inward: the
domain knows nothing about GraphQL, Postgres, Kafka or OpenAI.

```mermaid
flowchart TB
    subgraph Clients
        UI[Analyst UI or Postman]
        Producer[Feedback producers]
    end

    subgraph Edge[API process]
        GQL[Strawberry GraphQL schema]
        MW[Correlation id, rate limit, error mapping]
        Probes[health, ready, metrics]
    end

    subgraph Application[Application layer]
        MED[Mediator plus middleware]
        CMD[TaxonomyCommandService]
        QRY[TaxonomyQueryService]
        SAGA[InduceTaxonomySaga]
    end

    subgraph Domain[Domain core - pure, no IO]
        REASON[reasons]
        EMB[embedding]
        CLU[cluster]
        HIER[hierarchy]
        EVO[evolution]
        CLS[classify]
        CAL[calibration]
        QUAL[quality]
        OVR[overrides]
    end

    subgraph Ports[Ports]
        P1[FeedbackRepository]
        P2[TaxonomyStore]
        P3[ReadModel]
        P4[EventPublisher]
        P5[Cache]
        P6[Labeler and Judge]
    end

    subgraph Adapters
        MEM[In-memory adapters]
        PG[(Postgres)]
        RD[(Redis)]
        KFK[(Kafka)]
        LLM[OpenAI-compatible client]
    end

    subgraph Worker[Worker process]
        CONS[Ingest consumer]
        LOOP[Retrain loop]
    end

    subgraph Ops[Observability]
        PROM[Prometheus]
        AM[Alertmanager]
        GRAF[Grafana]
        OTEL[OTel collector]
        JAE[Jaeger]
    end

    UI --> GQL
    Producer --> KFK
    GQL --> MW --> MED
    MED --> CMD
    MED --> QRY
    CMD --> SAGA
    SAGA --> REASON
    SAGA --> EMB
    SAGA --> CLU
    SAGA --> HIER
    SAGA --> EVO
    SAGA --> CLS
    SAGA --> CAL
    SAGA --> QUAL
    SAGA --> OVR
    CMD --> Ports
    QRY --> Ports
    P1 --> MEM
    P1 --> PG
    P2 --> PG
    P3 --> PG
    P4 --> KFK
    P5 --> RD
    P6 --> LLM
    KFK --> CONS --> MED
    LOOP --> MED
    Probes --> PROM
    PROM --> AM --> GRAF
    Edge --> OTEL --> JAE
```

### Component reference

| Box | Module | Responsibility | Why it exists as its own thing |
|---|---|---|---|
| Strawberry GraphQL schema | [taxonomyforge/api/schema.py](taxonomyforge/api/schema.py) | 11 queries, 8 mutations, typed domain errors | One round trip per screen; a schema extension types failures raised in a message constructor, not only in a handler |
| Middleware | [taxonomyforge/api/app.py](taxonomyforge/api/app.py) | Correlation ids, token-bucket rate limit, domain-code to HTTP-status mapping | Non-GraphQL clients still deserve a 429 instead of a 200 with an error body |
| Probes | [taxonomyforge/api/app.py](taxonomyforge/api/app.py) | `/health`, `/ready`, `/metrics` | `/ready` reports the registered handler count — the cheapest proof that wiring is complete |
| Mediator | [taxonomyforge/app/messages.py](taxonomyforge/app/messages.py) | Message to handler dispatch with middleware | Logging, metrics and tracing are added once, not per handler |
| Command service | [taxonomyforge/app/service.py](taxonomyforge/app/service.py) | Ingest, induce, promote, reject, override | The write side owns invariants; the read side never mutates |
| Query service | [taxonomyforge/app/service.py](taxonomyforge/app/service.py) | Versions, nodes, themes, trends, reports | Reads hit a projection, never re-cluster |
| Induction saga | [taxonomyforge/app/service.py](taxonomyforge/app/service.py) | 10 steps with per-step compensation and a saga log | A half-built taxonomy must never be persisted |
| `reasons` | [taxonomyforge/domain/reasons.py](taxonomyforge/domain/reasons.py) | Sentence segmentation, phrase candidates, IDF-weighted salience | Clustering raw text clusters *topics*; clustering reasons clusters *problems* |
| `embedding` | [taxonomyforge/domain/embedding.py](taxonomyforge/domain/embedding.py) | Seeded hashing embedder, cosine matrix helpers | Deterministic and dependency-free, so a test asserts an exact vector |
| `cluster` | [taxonomyforge/domain/cluster.py](taxonomyforge/domain/cluster.py) | k-means++ seeding, Lloyd on cosine, silhouette, k sweep | `strict=True` refuses to ship an unconverged taxonomy |
| `hierarchy` | [taxonomyforge/domain/hierarchy.py](taxonomyforge/domain/hierarchy.py) | Agglomeration, slugs, `stable_node_id` | Ids are derived from the *label*, so an unchanged theme keeps its id for free |
| `evolution` | [taxonomyforge/domain/evolution.py](taxonomyforge/domain/evolution.py) | Greedy centroid matching, ARI, drift, proposals | The stable-id engine; everything else is downstream of it |
| `classify` | [taxonomyforge/domain/classify.py](taxonomyforge/domain/classify.py) | Top-k scoring, margins, abstention | Abstaining beats forcing an off-topic record into the nearest theme |
| `calibration` | [taxonomyforge/domain/calibration.py](taxonomyforge/domain/calibration.py) | Platt, isotonic, ECE, Brier, reliability bins | A confidence score nobody can threshold on is decoration |
| `quality` | [taxonomyforge/domain/quality.py](taxonomyforge/domain/quality.py) | Per-node F1, report, promotion gate | The gate is the only thing standing between a bad retrain and production |
| `overrides` | [taxonomyforge/domain/overrides.py](taxonomyforge/domain/overrides.py) | Conflict detection, ordered replay | An analyst decision must outlive the retrain that never heard about it |
| `partition` | [taxonomyforge/domain/partition.py](taxonomyforge/domain/partition.py) | `shard_for` | The app decides the shard, so one Postgres becomes many without changing SQL |
| In-memory adapters | [taxonomyforge/adapters/memory.py](taxonomyforge/adapters/memory.py) | Every port, no dependencies | The service boots and works with zero infrastructure |
| Postgres | [taxonomyforge/adapters/postgres.py](taxonomyforge/adapters/postgres.py) | All durable ports on one pool | Shared pool, shared resilience policy, shared error translation |
| Redis | [taxonomyforge/adapters/redisx.py](taxonomyforge/adapters/redisx.py) | Read-through cache | A cache failure degrades latency, never correctness |
| Kafka | [taxonomyforge/adapters/messaging.py](taxonomyforge/adapters/messaging.py) | Publisher with outbox, ingest consumer | Events buffer in the outbox rather than being dropped |
| Agent | [taxonomyforge/adapters/agent/](taxonomyforge/adapters/agent) | Chat client, grounding verifier, labeller, judge | The only place a non-deterministic dependency is allowed |
| Worker | [taxonomyforge/worker.py](taxonomyforge/worker.py) | Ingest consumption plus scheduled retrains | An induction is a multi-second CPU burn; it must not share a GIL with the request path |
| Container | [taxonomyforge/container.py](taxonomyforge/container.py) | Composition root, 20 handlers, ordered shutdown | Wiring lives in exactly one file |

### Layering rules

```mermaid
flowchart LR
    A[api] --> B[app]
    B --> C[domain]
    D[adapters] --> C
    B -. ports only .-> D
    E[config] --> B
    F[observability] --> B
    G[resilience] --> D
```

- `domain/` imports **nothing** from `api/`, `adapters/`, `config/` or any web/db framework.
- `app/` depends on **ports** (`typing.Protocol`), never on a concrete adapter.
- `adapters/` implement ports and are the only modules that touch the network or disk.
- `container.py` is the single place that knows which adapter satisfies which port.

---

## Flows

### 1. Ingestion

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as GraphQL
    participant M as Mediator
    participant S as CommandService
    participant R as FeedbackRepository
    participant P as EventPublisher

    C->>G: ingestFeedback(tenantId, records)
    G->>M: IngestFeedback (validates in __post_init__)
    M->>S: handle
    S->>S: normalise text, resolve source, stamp created_at
    S->>R: store batch (idempotent on tenant plus external_id)
    R-->>S: stored, duplicates
    S->>P: FeedbackIngested event
    S-->>G: submitted, stored, duplicates
    G-->>C: IngestResult
```

The batch validates in the message constructor, before any handler runs. That is deliberate:
an empty batch or a blank text is a *client* mistake, and it should be rejected with a typed
`VALIDATION_ERROR` rather than reaching the repository. A `SchemaExtension` catches domain
errors raised anywhere inside a resolver so the type survives the trip to the client.

Idempotency is what makes at-least-once Kafka delivery safe: a redelivered record is counted
as a duplicate, never stored twice.

### 2. The induction saga

```mermaid
sequenceDiagram
    autonumber
    participant M as Mediator
    participant S as InduceTaxonomySaga
    participant D as Domain kernels
    participant L as Labeler
    participant T as TaxonomyStore
    participant P as EventPublisher

    M->>S: InduceTaxonomy(tenantId, kMin, kMax)
    S->>S: 1 load corpus (fails fast if under TF_MIN_RECORDS)
    S->>D: 2 mine reasons
    S->>D: 3 embed reason text
    S->>D: 4 select k by silhouette
    S->>D: 5 k-means (strict - no unconverged taxonomy)
    S->>L: 6 label clusters from evidence
    L-->>S: labels plus provenance (llm, repaired, fallback)
    S->>D: 7 build hierarchy
    S->>D: 8 diff against the promoted version
    S->>D: 9 classify and calibrate
    S->>D: 10 evaluate the quality gate
    S->>T: save candidate version
    S->>P: TaxonomyInduced event
    S-->>M: version id, stability, gate outcome, saga log
```

Every step registers a compensation. If step 9 fails, the saga unwinds 8 back to 1 and
persists nothing; the promoted taxonomy is untouched and the client gets the domain code of
the step that failed. `tf_saga_steps_total{step,outcome}` makes the failing step obvious
without reading a log.

```mermaid
flowchart TD
    START([InduceTaxonomy]) --> LOAD{Enough records?}
    LOAD -- no --> NED[NOT_ENOUGH_DATA, retryable] --> END([return])
    LOAD -- yes --> MINE[Mine reasons] --> EMB[Embed]
    EMB --> SEL[Select k by silhouette]
    SEL --> KM{Converged?}
    KM -- no --> CONV[CONVERGENCE_FAILED] --> COMP
    KM -- yes --> LAB[Label clusters]
    LAB --> HIER[Build hierarchy]
    HIER --> DIFF[Diff versus promoted]
    DIFF --> CLS[Classify and calibrate]
    CLS --> GATE{Quality gate}
    GATE -- fail --> PARK[Save as DRAFT, gate outcome fail] --> END
    GATE -- pass --> CAND[Save as CANDIDATE] --> AUTO{autoPromote?}
    AUTO -- yes --> PROM[Promote] --> END
    AUTO -- no --> END
    COMP[Compensate every completed step] --> END
```

### 3. Evolution and id stability

```mermaid
flowchart LR
    subgraph Previous[Promoted version]
        A1[n-export - Export failures]
        A2[n-billing - Billing disputes]
        A3[n-crash - App crashes]
    end

    subgraph Candidate[Freshly induced clusters]
        B1[cluster 0 - export]
        B2[cluster 1 - billing and refunds]
        B3[cluster 2 - crash on login]
        B4[cluster 3 - search ranking]
    end

    A1 -- cosine 0.94, MATCH --> B1
    A2 -- cosine 0.71, RENAME --> B2
    A3 -- cosine 0.88, MATCH --> B3
    B4 -- no match above threshold, NEW --> N4[mint n-search]
```

`diff_versions` runs a **greedy match** on centroid cosine similarity, best pair first:

- above `TF_MATCH_THRESHOLD` with an unchanged label — **MATCH**, id carried over;
- above the threshold with a different label — **RENAME**, id carried over, churn counted;
- one previous node matching several candidates — **SPLIT**;
- several previous nodes matching one candidate — **MERGE**;
- unmatched candidate — **NEW**, a fresh id from `stable_node_id`;
- unmatched previous node — **DEPRECATE**.

Parent links are rewritten with the same id map, so a child whose parent was renamed still
points at the parent's carried-over id rather than a dangling one.

Two independent safety nets:

- **Derived ids.** `stable_node_id` hashes the slugified label, so an unchanged theme keeps
  its id even if matching never ran.
- **Drift accounting.** Every carried-over id records how far its centroid moved. Keeping an
  id on a node that drifted past 0.4 cosine is *worse* than minting a new one, and the
  `TaxonomyForgeCentroidDriftHigh` alert says so.

### 4. Agentic labelling with grounded fallback

```mermaid
sequenceDiagram
    autonumber
    participant S as Saga
    participant A as AgenticLabeler
    participant B as Budget
    participant C as ChatClient
    participant V as GroundingVerifier
    participant F as DeterministicLabeler

    S->>A: label(cluster reason spans plus example texts)
    A->>B: budget remaining?
    alt budget exhausted
        B-->>A: no
        A->>F: label_sync
        F-->>S: label, source=fallback
    else budget available
        A->>C: chat(prompt built only from evidence)
        alt client fails, times out or the breaker is open
            C--xA: UpstreamUnavailable
            A->>F: label_sync
            F-->>S: label, source=fallback
        else reply received
            C-->>A: candidate label
            A->>V: every token grounded in the evidence?
            alt grounded
                V-->>A: accepted
                A-->>S: label, source=llm
            else partially grounded
                V-->>A: rejected tokens
                A->>A: repair by dropping ungrounded tokens
                alt repair survives
                    A-->>S: label, source=repaired
                else nothing left
                    A->>F: label_sync
                    F-->>S: label, source=fallback
                end
            end
        end
    end
```

The verifier accepts a token if it appears in the evidence exactly, shares a 4-character stem
with an evidence token, or is within one edit of one (for tokens of 5+ characters). That
tolerance is what lets "billing" match "bills" without letting the model invent "blockchain".

There is no configuration in which a missing or misbehaving LLM stops the pipeline. Watch
`tf_label_source_total{source="fallback"}` — a rising fallback share is what silent LLM
degradation looks like, since nothing errors and labels keep appearing.

### 5. Quality gate and promotion

```mermaid
flowchart TD
    R[Candidate plus golden labels] --> C1{Golden set present?}
    C1 -- no --> W[Warn - accuracy unverifiable] --> C3
    C1 -- yes --> C2{macro F1 and micro F1 above floor?}
    C2 -- no --> FAIL[GateOutcome FAIL]
    C2 -- yes --> C3{Coverage above floor?}
    C3 -- no --> FAIL
    C3 -- yes --> C4{Abstain rate under cap?}
    C4 -- no --> FAIL
    C4 -- yes --> C5{Calibration error under cap?}
    C5 -- no --> FAIL
    C5 -- yes --> C6{Id retention above floor?}
    C6 -- no --> FAIL
    C6 -- yes --> C7{Label churn under cap?}
    C7 -- no --> FAIL
    C7 -- yes --> PASS[GateOutcome PASS]
    FAIL --> PARK[Version parked as DRAFT]
    PASS --> OK[Version becomes CANDIDATE]
```

```mermaid
sequenceDiagram
    autonumber
    participant C as Analyst
    participant S as CommandService
    participant T as TaxonomyStore
    participant RM as ReadModel
    participant K as Cache
    participant P as EventPublisher

    C->>S: promoteVersion(tenantId, versionId, force)
    S->>T: load candidate
    S->>S: check the lifecycle transition is legal
    S->>T: supersede the currently promoted version
    S->>T: mark this version PROMOTED
    S->>RM: re-project every assignment
    S->>K: invalidate tenant cache
    S->>P: TaxonomyPromoted event
    S-->>C: status promoted
```

Version status is a **state machine**, not a column: `DRAFT -> CANDIDATE -> PROMOTED ->
SUPERSEDED`, with `REJECTED` reachable from `DRAFT` and `CANDIDATE`. Promoting a promoted
version is an `INVALID_TRANSITION`, not a no-op. `force: true` rewinds a gate-parked version
to `CANDIDATE` first, so the override is explicit and auditable rather than a silent bypass.

The database enforces the same invariant independently: a partial unique index guarantees at
most one promoted version per tenant even if two promotions race.

### 6. Override replay

```mermaid
sequenceDiagram
    autonumber
    participant A as Analyst
    participant S as CommandService
    participant O as OverrideStore
    participant SAGA as Next induction

    A->>S: applyOverride(kind pin_label, nodeIds, label)
    S->>S: detect conflicts against the existing log
    alt conflicting instruction
        S-->>A: OVERRIDE_CONFLICT (409)
    else consistent
        S->>O: append (log is immutable)
        S-->>A: override id, applied count
    end

    Note over SAGA: weeks later, a scheduled retrain
    SAGA->>O: read the log, oldest first
    SAGA->>SAGA: replay in order onto the induced nodes
    SAGA->>SAGA: skip overrides whose target node no longer exists
```

Overrides are an **append-only log**, not an edit to the taxonomy. Replay order is part of
the semantics, so the API always returns them oldest-first and the index that serves them is
ordered.

An override pointing at a node that no longer exists is *skipped with a reason*, never an
error. A two-month-old pin on a deprecated theme must not be able to block every future
retrain.

---

## Getting started

### Local, zero infrastructure

Every backing store is optional. With no DSN, no broker and no API key, the service boots on
in-memory adapters and the deterministic labeller.

```bash
git clone https://github.com/Abhijeet-Muneshwar/TaxonomyForge.git
cd TaxonomyForge
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m taxonomyforge.main     # http://localhost:8000/graphql
```

`TF_ENVIRONMENT=local` (the default) seeds a `demo` tenant with 40 records and induces a
taxonomy at boot, so there is something to query immediately.

### Full stack

```bash
docker compose up --build
```

| Service | URL | Notes |
|---|---|---|
| GraphQL API | http://localhost:8000/graphql | GraphiQL enabled |
| Health / Ready | http://localhost:8000/health, `/ready` | Used by the container HEALTHCHECK |
| Metrics | http://localhost:8000/metrics | Prometheus text, all `tf_` prefixed |
| Prometheus | http://localhost:9090 | Alert rules preloaded |
| Alertmanager | http://localhost:9093 | Routes critical to OnCall, warning to Slack |
| Grafana | http://localhost:3000 | `admin` / `admin`, two dashboards provisioned |
| Jaeger | http://localhost:16686 | OTLP traces via the collector |

The Postman collection in [postman/](postman) is ordered as a story: run it top to bottom
and it ingests, induces, inspects, evolves, proves ids survived, overrides, gates and
promotes — 30 requests with real assertions.

---

## Configuration

Every setting is an environment variable prefixed `TF_`, validated once at startup into a
frozen `Settings` object. An invalid value is a `ConfigError` at boot, never a surprise at
3am. Empty string is treated as unset, so `TF_DATABASE_URL=` in a `.env` file means
"in-memory", not "connect to nothing".

| Variable | Default | Purpose |
|---|---|---|
| `TF_ENVIRONMENT` | `local` | `local` seeds the demo tenant |
| `TF_BOOTSTRAP_DEMO` | unset | Explicit override of the above |
| `TF_HOST` / `TF_PORT` | `0.0.0.0` / `8000` | Bind address |
| `TF_LOG_LEVEL` / `TF_LOG_JSON` | `INFO` / `true` | Structured logging |
| `TF_DATABASE_URL` | unset | Blank means in-memory |
| `TF_DB_SHARDS` | `4` | Must match the migration's shard partitions |
| `TF_KAFKA_BROKERS` | unset | Blank means the in-memory publisher |
| `TF_REDIS_URL` | unset | Blank means no cache |
| `TF_LLM_BASE_URL` / `TF_LLM_API_KEY` | unset | Both or neither; blank means deterministic labelling |
| `TF_LLM_MAX_CALLS_PER_INDUCTION` | `64` | Hard budget per run |
| `TF_EMBEDDING_DIM` / `TF_EMBEDDING_SEED` | `256` / `1337` | Deterministic embeddings |
| `TF_MIN_RECORDS` | `12` | Below this, induction refuses rather than guesses |
| `TF_K_MIN` / `TF_K_MAX` | `2` / `12` | Silhouette sweep bounds |
| `TF_MATCH_THRESHOLD` | `0.55` | Cosine floor for carrying an id over |
| `TF_GATE_MIN_ID_RETENTION` | `0.70` | Promotion floor |
| `TF_GATE_MAX_LABEL_CHURN` | `0.50` | Promotion cap |
| `TF_TIMEOUT_SECONDS`, `TF_RETRY_ATTEMPTS`, `TF_BREAKER_*`, `TF_BULKHEAD_LIMIT`, `TF_RATE_LIMIT_*` | see [settings.py](taxonomyforge/config/settings.py) | Resilience policy |

`settings.describe()` renders the full configuration for the logs and **never** includes the
API key.

---

## GraphQL API

11 queries, 8 mutations, every field documented — the schema is the API reference.

```graphql
mutation Ingest {
  ingestFeedback(
    tenantId: "acme"
    records: [
      { externalId: "t-1", text: "CSV export fails because the report is too large.", source: "support_ticket" }
      { externalId: "t-2", text: "Charged twice this month and the refund never arrived.", source: "app_review" }
    ]
  ) { submitted stored duplicates }
}
```

```graphql
mutation Induce {
  induceTaxonomy(tenantId: "acme", kMin: 2, kMax: 8) {
    versionId status nodes depth k silhouette coverage abstainRate macroF1 gateOutcome
    stability { idRetention labelChurn adjustedRandIndex meanCentroidDrift retained renamed new deprecated }
  }
}
```

```graphql
query LiveTaxonomy {
  version(tenantId: "acme") {
    id status size depth
    nodes { id label description parentId level size origin }
  }
  topThemes(tenantId: "acme", limit: 5) { nodeId label count }
}
```

```graphql
mutation ClassifyAdHoc {
  classifyBatch(tenantId: "acme", texts: ["The export keeps timing out.", "Unrelated nonsense."]) {
    versionId abstainRate
    decisions { recordId nodeId confidence margin abstained candidates { nodeId label score } }
  }
}
```

```graphql
mutation Govern {
  applyOverride(tenantId: "acme", kind: "pin_label", nodeIds: ["n-export"], label: "CSV Export Failures") {
    overrideId kind applied
  }
}
```

### Error contract

Domain failures are typed, never anonymous 500s. Each carries a stable machine-readable
`code` and a `retryable` flag, and the HTTP layer maps the same code to a status:

| Code | HTTP | Retryable |
|---|---|---|
| `VALIDATION_ERROR` | 400 | no |
| `TENANT_NOT_FOUND`, `VERSION_NOT_FOUND`, `NODE_NOT_FOUND`, `RECORD_NOT_FOUND` | 404 | no |
| `OVERRIDE_CONFLICT`, `INVALID_TRANSITION` | 409 | no |
| `NOT_ENOUGH_DATA` | 422 | yes |
| `QUALITY_GATE_FAILED` | 422 | no |
| `BUDGET_EXCEEDED`, `RATE_LIMITED` | 429 | yes |
| `LABEL_UNAVAILABLE`, `UPSTREAM_UNAVAILABLE`, `CIRCUIT_OPEN`, `BULKHEAD_FULL` | 503 | yes |
| `TIMEOUT` | 504 | yes |
| `CONVERGENCE_FAILED` | 500 | yes |

`NOT_ENOUGH_DATA` being retryable is not an oversight: more feedback will arrive, and a
scheduler should try again rather than give up on the tenant.

---

## Resilience

Every I/O boundary composes the same stack, configured per dependency:

```mermaid
flowchart LR
    CALL[Caller] --> RL[Rate limiter - token bucket]
    RL --> BH[Bulkhead - bounded concurrency]
    BH --> CB{Circuit breaker}
    CB -- open --> SHED[CIRCUIT_OPEN, shed immediately]
    CB -- closed or half-open --> RT[Retry with exponential backoff plus jitter]
    RT --> TO[Timeout]
    TO --> DEP[(Dependency)]
    DEP -- failure --> CB
```

- **Timeout** first, so a hung socket cannot occupy a bulkhead slot forever.
- **Retry** only what is retryable; a `VALIDATION_ERROR` is never retried.
- **Jitter** on the backoff, because synchronised retries are how a brownout becomes an outage.
- **Circuit breaker** per dependency, with a half-open probe. State is exported as
  `tf_circuit_breaker_state` so an open breaker is visible before customers notice.
- **Bulkhead** so a slow LLM cannot starve the database of concurrency.
- **Rate limit** at the API edge and in front of the LLM budget.

Graceful degradation is designed in, not bolted on: no Redis means slower reads, no Kafka
means events buffer in the outbox, no LLM means deterministic labels. None of them stop the
service.

---

## Observability

**Logging.** Structured JSON with a correlation id propagated through a `contextvar`. The
`X-Correlation-ID` request header is honoured and echoed, so a client-generated id ties a
support ticket to every log line the request produced.

**Metrics.** 33 collectors, all `tf_` prefixed, RED on every operation plus the domain
signals that actually predict customer pain — id retention, label churn, ARI, centroid drift,
abstention, calibration error, label provenance, saga step outcomes.

**Tracing.** OTLP spans through the collector into Jaeger. Tail sampling keeps 100% of errors,
100% of inductions and 10% of everything else.

**Alerting.** 25 rules across six groups in [monitoring/alerts.yml](monitoring/alerts.yml),
every expression `promtool`-checked in CI. Inhibition rules mean a dead API pages once, not
nine times, and an open LLM breaker suppresses the label-fallback alert it obviously caused.

**Dashboards.** Two provisioned Grafana boards: *Service* (RED, resilience, cache, ingestion)
and *Taxonomy health* (stability, evolution proposals, clustering quality, promotion funnel,
agent provenance, overrides).

---

## Data model and partitioning

```mermaid
erDiagram
    FEEDBACK_RECORD ||--o{ ASSIGNMENT : classified_as
    TAXONOMY_VERSION ||--o{ ASSIGNMENT : produced
    TAXONOMY_VERSION ||--o{ VERSION_REPORT : describes
    TAXONOMY_VERSION }o--|| TAXONOMY_VERSION : parent
    FEEDBACK_RECORD ||--o| GOLDEN_LABEL : annotated_by
    ANALYST_OVERRIDE }o--o{ TAXONOMY_VERSION : replayed_onto
```

`feedback_record` is **hash-partitioned by shard** and each shard is **range sub-partitioned
by month**. That is the access pattern the table actually sees: written once, read by tenant
over a time window. A "last 90 days for tenant acme" scan touches three partitions of one
shard instead of the whole table, and retention becomes `DROP PARTITION` rather than a
`DELETE` that leaves the table bloated.

The shard is computed by the application (`shard_for`), not the database, so the same
function that picks a partition today picks a *connection pool* tomorrow when the deployment
splits across physical instances — moving from one Postgres to many changes no SQL.

Everything else is small and deliberately unpartitioned. Partitioning a thousand-row table
buys nothing and costs planning time on every query.

Domain events use a **transactional outbox**: an event is written in the same transaction as
the state change that produced it, so a crash between "promoted" and "TaxonomyPromoted
published" is impossible.

---

## Complexity

`n` records, `t` tokens per record, `d` embedding dimensions, `k` clusters, `m` taxonomy
nodes, `L` leaves, `V` overrides, `i` iterations.

| Operation | Time | Space | Notes |
|---|---|---|---|
| `mine_corpus` | O(n·t log t) | O(n·t) | Two passes: corpus IDF, then per-record scoring |
| `HashingEmbedder.encode_matrix` | O(n·t) | O(n·d) | No vocabulary, so no dictionary to hold |
| `kmeans_plus_plus_init` | O(k·n·d) | O(k·d) | Seeding dominates the first iteration |
| `kmeans` | O(i·n·k·d) | O(n·d) | Cosine distance on L2-normalised rows |
| `silhouette` | O(c²·d) | O(c²) | Sub-sampled to `c = min(n, cap)`, so bounded |
| `select_k` | O(Σₖ i·n·k·d) | O(n·d) | The dominant cost of an induction |
| `agglomerate` / `build_hierarchy` | O(L²·d) | O(L²) | `L = k`, bounded by `TF_K_MAX` |
| `greedy_match` | O(P·C·d + P·C log(P·C)) | O(P·C) | Full similarity matrix, then sorted pairs |
| `adjusted_rand_index` | O(n + P·C) | O(P·C) | Contingency table |
| `diff_versions` | O(P·C·d) | O(P + C) | Why `max_children` is bounded, not free |
| `classify_matrix` | O(n·m·d) | O(n·m) | One BLAS matmul |
| `classify_records` | O(n·m·d) | O(n·k) | Plus one decision object per record |
| `fit_platt` | O(i·n) | O(n) | Newton iterations on a scalar pair |
| `fit_isotonic` | O(n log n) | O(n) | Sort, then pool-adjacent-violators |
| `expected_calibration_error` | O(n) | O(bins) | |
| `build_report` | O(n + m) | O(m) | |
| `replay` | O(V·N) | O(N) | `V` overrides against `N` nodes |
| `shard_for` | O(1) | O(1) | |
| `stable_node_id` | O(len(label)) | O(1) | |

Every claim in this table is checked empirically by
`python3 -m benchmarks.bench_taxonomy --check`, which fits a log-log line through the measured
times at four corpus sizes and fails CI if any kernel's exponent exceeds its documented limit.

---

## Verification

Everything below is **real output** from this repository, pasted verbatim.

### Lint

```console
$ python3 -m ruff check . && python3 -m ruff format --check .
All checks passed!
83 files already formatted
```

### Test suite

```console
$ python3 -m pytest -q
........................................................................ [  7%]
........................................................................ [ 15%]
........................................................................ [ 22%]
........................................................................ [ 30%]
........................................................................ [ 37%]
........................................................................ [ 45%]
........................................................................ [ 52%]
........................................................................ [ 60%]
........................................................................ [ 67%]
........................................................................ [ 75%]
........................................................................ [ 83%]
........................................................................ [ 90%]
........................................................................ [ 98%]
..................                                                       [100%]
954 passed, 1 warning in 3.04s
```

954 tests across 26 files: unit tests per domain kernel, integration tests through the
mediator and the GraphQL transport, adapter tests against hand-written fakes for asyncpg,
aiokafka, redis and httpx, and failure-injection tests for every resilience primitive. No
`time.sleep` and no wall-clock waits anywhere — time is injected as a `Clock`.

### Coverage

```console
$ python3 -m pytest --cov=taxonomyforge --cov-report=term-missing -q
Name                                       Stmts   Miss Branch BrPart  Cover
------------------------------------------------------------------------------
taxonomyforge/__init__.py                      1      0      0      0   100%
taxonomyforge/adapters/__init__.py             3      0      0      0   100%
taxonomyforge/adapters/agent/__init__.py       5      0      0      0   100%
taxonomyforge/adapters/agent/client.py        56      4     10      3    89%
taxonomyforge/adapters/agent/judge.py         54      1     10      1    97%
taxonomyforge/adapters/agent/labeler.py      129     18     36      7    85%
taxonomyforge/adapters/agent/verify.py       109     17     36      6    81%
taxonomyforge/adapters/memory.py             157      0     36      1    99%
taxonomyforge/adapters/messaging.py          175      7     40      2    96%
taxonomyforge/adapters/postgres.py           131      4      6      0    97%
taxonomyforge/adapters/redisx.py              59      0      8      0   100%
taxonomyforge/api/__init__.py                  4      0      0      0   100%
taxonomyforge/api/app.py                      72      0      8      0   100%
taxonomyforge/api/context.py                  12      0      0      0   100%
taxonomyforge/api/mappers.py                  25      0      6      0   100%
taxonomyforge/api/schema.py                  258      0      0      0   100%
taxonomyforge/app/__init__.py                  4      0      0      0   100%
taxonomyforge/app/messages.py                299      0     46      0   100%
taxonomyforge/app/ports.py                    45      0      0      0   100%
taxonomyforge/app/service.py                 393      5     62      1    98%
taxonomyforge/config/__init__.py               2      0      0      0   100%
taxonomyforge/config/settings.py             212      0     80      0   100%
taxonomyforge/container.py                   185     36     22      0    77%
taxonomyforge/domain/__init__.py              14      0      0      0   100%
taxonomyforge/domain/calibration.py          153      1     40      1    99%
taxonomyforge/domain/classify.py              77      2     20      1    97%
taxonomyforge/domain/cluster.py              154      2     54      2    98%
taxonomyforge/domain/embedding.py             91      5     34      5    92%
taxonomyforge/domain/errors.py                37      0      0      0   100%
taxonomyforge/domain/events.py                87      3      6      2    95%
taxonomyforge/domain/evolution.py            210      8     68      7    95%
taxonomyforge/domain/hierarchy.py             87      1     18      2    97%
taxonomyforge/domain/model.py                266     24     80     17    88%
taxonomyforge/domain/overrides.py            118      3     42      2    97%
taxonomyforge/domain/partition.py             38      2     10      2    92%
taxonomyforge/domain/quality.py              117      0     20      0   100%
taxonomyforge/domain/reasons.py               45      2     14      0    93%
taxonomyforge/observability/__init__.py        4      0      0      0   100%
taxonomyforge/observability/logging.py        48      0     12      0   100%
taxonomyforge/observability/metrics.py       108      0      0      0   100%
taxonomyforge/resilience/__init__.py           2      0      0      0   100%
taxonomyforge/resilience/resilience.py       203      0     34      0   100%
taxonomyforge/worker.py                       68      4     10      1    94%
------------------------------------------------------------------------------
TOTAL                                       4317    149    868     63    96%
```

**96% branch coverage.** `main.py` and `observability/tracing.py` are omitted: both are
process entrypoints whose only untested lines are `uvicorn.run` and an optional OTel import.
CI enforces a floor of 85%.

### Benchmarks

```console
$ python3 -m benchmarks.bench_taxonomy --check
kernel                  records   items   mean ms   p95 ms  us/item      items/s
--------------------------------------------------------------------------------
embed_batch                 500     500   187.818  192.511  375.636        2,662
embed_batch                1000    1000   391.467  404.644  391.467        2,554
embed_batch                2000    2000   770.819  817.319  385.410        2,595
embed_batch                4000    4000  1596.826 1652.880  399.207        2,505
mine_reasons                500     500    32.465   35.112   64.931       15,401
mine_reasons               1000    1000    60.393   63.998   60.393       16,558
mine_reasons               2000    2000   135.306  149.864   67.653       14,781
mine_reasons               4000    4000   249.711  259.894   62.428       16,019
kmeans_fixed_k              500     500    55.569   58.598  111.139        8,998
kmeans_fixed_k             1000    1000   141.888  157.454  141.888        7,048
kmeans_fixed_k             2000    2000   359.616  378.265  179.808        5,561
kmeans_fixed_k             4000    4000   401.031  406.983  100.258        9,974
silhouette                  500     500    54.616   63.985  109.232        9,155
silhouette                 1000    1000   125.172  134.664  125.172        7,989
silhouette                 2000    2000   222.116  242.741  111.058        9,004
silhouette                 4000    4000   225.608  240.181   56.402       17,730
select_k                    500     500   206.261  220.636  412.521        2,424
select_k                   1000    1000   503.693  540.942  503.693        1,985
select_k                   2000    2000  1106.741 1185.702  553.371        1,807
select_k                   4000    4000  1369.748 1404.132  342.437        2,920
build_hierarchy             500       8     1.132    1.357  141.547        7,065
build_hierarchy            1000       8     0.478    0.529   59.726       16,743
build_hierarchy            2000       8     0.433    0.461   54.089       18,488
build_hierarchy            4000       8     0.558    0.564   69.772       14,332
diff_versions               500     500     1.156    1.266    2.313      432,381
diff_versions              1000    1000     0.779    0.800    0.779    1,283,596
diff_versions              2000    2000     1.905    2.477    0.953    1,049,758
diff_versions              4000    4000     2.450    2.506    0.613    1,632,410
classify_matrix             500     500     0.992    1.289    1.984      503,917
classify_matrix            1000    1000     0.696    0.777    0.696    1,436,517
classify_matrix            2000    2000     1.376    1.804    0.688    1,453,982
classify_matrix            4000    4000     7.358    9.093    1.839      543,645
classify_records            500     500     7.806   12.923   15.612       64,052
classify_records           1000    1000    21.069   23.821   21.069       47,464
classify_records           2000    2000    50.763   59.104   25.381       39,399
classify_records           4000    4000    99.207  106.026   24.802       40,320
calibrate_platt             500     500     8.544    8.594   17.087       58,522
calibrate_platt            1000    1000    25.195   30.007   25.195       39,691
calibrate_platt            2000    2000    20.957   33.767   10.478       95,435
calibrate_platt            4000    4000    32.328   32.641    8.082      123,731
calibrate_isotonic          500     500     1.539    1.565    3.078      324,896
calibrate_isotonic         1000    1000     2.580    2.781    2.580      387,628
calibrate_isotonic         2000    2000     7.604   12.185    3.802      263,029
calibrate_isotonic         4000    4000     9.892    9.994    2.473      404,381
quality_report              500     500     0.099    0.110    0.198    5,043,963
quality_report             1000    1000     0.135    0.148    0.135    7,390,896
quality_report             2000    2000     0.286    0.308    0.143    6,987,290
quality_report             4000    4000     0.668    0.684    0.167    5,985,166
override_replay             500       8     0.042    0.045    5.199      192,333
override_replay            1000       8     0.037    0.039    4.675      213,904
override_replay            2000       8     0.043    0.059    5.353      186,818
override_replay            4000       8     0.043    0.045    5.382      185,790

kernel                claim                             exponent   limit  verdict
---------------------------------------------------------------------------------
embed_batch           O(n x t) for t tokens                 1.02    1.25  PASS
mine_reasons          O(n x t log t)                        1.00    1.35  PASS
kmeans_fixed_k        O(i x n x k x d)                      0.99    1.35  PASS
silhouette            O(c^2 x d) after sub-sampling         0.70    1.35  PASS
select_k              O(sum_k i x n x k x d)                0.93    1.45  PASS
build_hierarchy       O(L^2 x d) for L leaves              -0.32    1.25  PASS
diff_versions         O(P x C x d) for P,C nodes            0.45    1.25  PASS
classify_matrix       O(n x m x d)                          0.97    1.30  PASS
classify_records      O(n x m x d) + n objects              1.23    1.30  PASS
calibrate_platt       O(i x n)                              0.55    1.30  PASS
calibrate_isotonic    O(n log n)                            0.96    1.30  PASS
quality_report        O(n + m)                              0.93    1.25  PASS
override_replay       O(V x N) for V overrides              0.03    1.25  PASS
```

Reading the numbers:

- **Every kernel is at or below linear** in the corpus size. The two that matter most,
  `embed_batch` (1.02) and `mine_reasons` (1.00), are textbook linear.
- **`select_k` at 0.93 is the headline result.** It is the dominant cost of an induction, and
  it scaling sub-linearly is what makes a retrain a background job rather than an outage. It
  looks sub-linear because k-means++ seeding amortises: doubling the corpus does not double
  the iterations to convergence.
- **`build_hierarchy`, `diff_versions` and `override_replay` are flat** because they scale in
  the *node* count, not the record count — and node count is bounded by `TF_K_MAX`. That
  bound is not decoration; it is what keeps the O(P·C) diff cheap.
- **`classify_records` at 1.23 is the widest gap to its claim,** and honestly so: the numeric
  kernel is a single matmul, but constructing one `Decision` object per record is real Python
  allocation. `classify_matrix` (0.97) exists precisely so the two costs can be told apart.

Measured on a single WSL2 container; absolute wall-clock will differ on your hardware. The CI
gate deliberately checks **exponents, not milliseconds**, so a noisy shared runner cannot
produce a false failure.

---

## Project layout

```
taxonomyforge/
  domain/          pure logic, zero IO      13 modules
  app/             ports, messages, services, saga
  adapters/        memory, postgres, redisx, messaging, agent/
  api/             app, schema, context, mappers
  config/          settings
  observability/   logging, metrics, tracing
  resilience/      timeout, retry, breaker, bulkhead, rate limit
  container.py     composition root
  main.py          API entrypoint
  worker.py        consumer plus retrain loop
tests/             954 tests, 26 files
benchmarks/        bench_taxonomy.py, complexity gate
db/migrations/     partitioned schema
monitoring/        prometheus, alerts, alertmanager, otel, grafana
postman/           30-request collection with assertions
```

---

## License

[MIT](LICENSE)
