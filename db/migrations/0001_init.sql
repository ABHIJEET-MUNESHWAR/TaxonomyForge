-- TaxonomyForge initial schema.
--
-- Two scaling decisions are baked in here rather than bolted on later.
--
-- 1. `feedback_record` is HASH-partitioned by `shard` and each shard is RANGE
--    sub-partitioned by month. Feedback is written once and read by tenant over
--    a time window, which is exactly the access pattern composite partitioning
--    rewards: a "last 90 days for tenant acme" scan touches three partitions of
--    one shard instead of the whole table, and retention becomes a `DROP
--    PARTITION` rather than a `DELETE` that leaves the table bloated.
--
-- 2. The shard column is computed by the application (`shard_for`), not by the
--    database. The same function decides which pool a query goes to when the
--    deployment later splits into physically separate Postgres instances, so
--    moving from one machine to many changes no SQL.
--
-- Everything else is small (versions, overrides, golden labels, reports) and
-- deliberately left unpartitioned: partitioning a thousand-row table buys
-- nothing and costs planning time on every query.

BEGIN;

CREATE TABLE IF NOT EXISTS schema_migration (
    version     text PRIMARY KEY,
    applied_at  timestamptz NOT NULL DEFAULT now()
);


-- ----------------------------------------------------------------- feedback --

CREATE TABLE IF NOT EXISTS feedback_record (
    shard       smallint    NOT NULL,
    tenant_id   text        NOT NULL,
    record_id   text        NOT NULL,
    body        text        NOT NULL,
    source      text        NOT NULL,
    language    text        NOT NULL DEFAULT 'en',
    metadata    jsonb       NOT NULL DEFAULT '{}'::jsonb,
    created_at  timestamptz NOT NULL,
    -- created_at is in the key because it is the range partition column: a
    -- unique index on a partitioned table must include every partition column.
    PRIMARY KEY (shard, tenant_id, record_id, created_at)
) PARTITION BY LIST (shard);

-- Four shards matches the TF_DB_SHARDS default. Adding a fifth is a new
-- partition plus a config bump; nothing already written has to move, because
-- `shard_for` is only consulted at write time and old rows keep their shard.
CREATE TABLE IF NOT EXISTS feedback_record_s0 PARTITION OF feedback_record
    FOR VALUES IN (0) PARTITION BY RANGE (created_at);
CREATE TABLE IF NOT EXISTS feedback_record_s1 PARTITION OF feedback_record
    FOR VALUES IN (1) PARTITION BY RANGE (created_at);
CREATE TABLE IF NOT EXISTS feedback_record_s2 PARTITION OF feedback_record
    FOR VALUES IN (2) PARTITION BY RANGE (created_at);
CREATE TABLE IF NOT EXISTS feedback_record_s3 PARTITION OF feedback_record
    FOR VALUES IN (3) PARTITION BY RANGE (created_at);

-- A DEFAULT sub-partition per shard means a write can never fail merely because
-- nobody pre-created next month. The scheduled job below carves real monthly
-- partitions out ahead of time; the default is the safety net, not the plan.
CREATE TABLE IF NOT EXISTS feedback_record_s0_default PARTITION OF feedback_record_s0 DEFAULT;
CREATE TABLE IF NOT EXISTS feedback_record_s1_default PARTITION OF feedback_record_s1 DEFAULT;
CREATE TABLE IF NOT EXISTS feedback_record_s2_default PARTITION OF feedback_record_s2 DEFAULT;
CREATE TABLE IF NOT EXISTS feedback_record_s3_default PARTITION OF feedback_record_s3 DEFAULT;

-- Creates `feedback_record_s{shard}_{yyyymm}` for the month containing `at`.
-- Idempotent, so a cron that runs twice is harmless.
CREATE OR REPLACE FUNCTION ensure_feedback_partition(p_shard smallint, at timestamptz)
RETURNS void AS $$
DECLARE
    start_ts timestamptz := date_trunc('month', at);
    end_ts   timestamptz := start_ts + interval '1 month';
    name     text := format('feedback_record_s%s_%s', p_shard, to_char(start_ts, 'YYYYMM'));
BEGIN
    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS %I PARTITION OF feedback_record_s%s FOR VALUES FROM (%L) TO (%L)',
        name, p_shard, start_ts, end_ts
    );
END;
$$ LANGUAGE plpgsql;

-- The listing query filters on (shard, tenant_id) and orders by created_at.
-- This index serves both, so the plan is an index scan with no sort.
CREATE INDEX IF NOT EXISTS feedback_record_tenant_time_idx
    ON feedback_record (shard, tenant_id, created_at DESC);


-- ---------------------------------------------------------------- taxonomy --

CREATE TABLE IF NOT EXISTS taxonomy_version (
    tenant_id          text        NOT NULL,
    version_id         text        NOT NULL,
    status             text        NOT NULL,
    parent_version_id  text,
    -- The full node list, centroids included. Nodes are only ever read as a
    -- whole taxonomy, never queried individually, so one jsonb document beats
    -- a join to a nodes table on every single read.
    nodes              jsonb       NOT NULL,
    created_at         timestamptz NOT NULL,
    PRIMARY KEY (tenant_id, version_id),
    CONSTRAINT taxonomy_version_status_ck
        CHECK (status IN ('draft', 'candidate', 'promoted', 'rejected', 'superseded'))
);

-- At most one promoted version per tenant, enforced by the database rather than
-- by the application: a race between two promotions must not be able to leave
-- two live taxonomies behind.
CREATE UNIQUE INDEX IF NOT EXISTS taxonomy_version_one_promoted_idx
    ON taxonomy_version (tenant_id) WHERE status = 'promoted';

CREATE INDEX IF NOT EXISTS taxonomy_version_recent_idx
    ON taxonomy_version (tenant_id, created_at DESC);


-- ------------------------------------------------------------- assignments --

CREATE TABLE IF NOT EXISTS assignment (
    tenant_id   text    NOT NULL,
    version_id  text    NOT NULL,
    record_id   text    NOT NULL,
    node_id     text,
    raw_score   real    NOT NULL,
    confidence  real    NOT NULL,
    abstained   boolean NOT NULL DEFAULT false,
    PRIMARY KEY (tenant_id, version_id, record_id)
);

-- Serves the "top themes" aggregate, which filters abstentions out first.
CREATE INDEX IF NOT EXISTS assignment_node_idx
    ON assignment (tenant_id, node_id) WHERE NOT abstained;

CREATE INDEX IF NOT EXISTS assignment_record_idx ON assignment (tenant_id, record_id);


-- ---------------------------------------------------------------- analysts --

CREATE TABLE IF NOT EXISTS analyst_override (
    tenant_id    text        NOT NULL,
    override_id  text        NOT NULL,
    kind         text        NOT NULL,
    payload      jsonb       NOT NULL,
    created_at   timestamptz NOT NULL,
    PRIMARY KEY (tenant_id, override_id),
    CONSTRAINT analyst_override_kind_ck
        CHECK (kind IN ('pin_label', 'force_merge', 'force_split', 'block_node', 'relabel_record'))
);

-- Replay is order-sensitive: an override log applied in a different order is a
-- different taxonomy. This index makes the ordered read a scan, not a sort.
CREATE INDEX IF NOT EXISTS analyst_override_replay_idx
    ON analyst_override (tenant_id, created_at, override_id);

CREATE TABLE IF NOT EXISTS golden_label (
    tenant_id  text NOT NULL,
    record_id  text NOT NULL,
    node_id    text NOT NULL,
    PRIMARY KEY (tenant_id, record_id)
);

CREATE TABLE IF NOT EXISTS version_report (
    tenant_id   text  NOT NULL,
    version_id  text  NOT NULL,
    kind        text  NOT NULL,
    payload     jsonb NOT NULL,
    PRIMARY KEY (tenant_id, version_id, kind)
);


-- ------------------------------------------------------------------ outbox --

-- The transactional outbox. Events are written in the same transaction as the
-- state change that produced them, so a crash between "taxonomy promoted" and
-- "TaxonomyPromoted published" is impossible: either both are durable or
-- neither is.
CREATE TABLE IF NOT EXISTS event_outbox (
    id            bigserial   PRIMARY KEY,
    tenant_id     text        NOT NULL,
    event_type    text        NOT NULL,
    partition_key text        NOT NULL,
    payload       jsonb       NOT NULL,
    occurred_at   timestamptz NOT NULL,
    published_at  timestamptz
);

CREATE INDEX IF NOT EXISTS event_outbox_pending_idx
    ON event_outbox (id) WHERE published_at IS NULL;

INSERT INTO schema_migration (version) VALUES ('0001_init')
ON CONFLICT (version) DO NOTHING;

COMMIT;
