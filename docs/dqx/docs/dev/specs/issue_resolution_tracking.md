---
draft: true
---

# Spec: Row-Level Issue Resolution Tracking

| | |
|---|---|
| **Status** | Draft — open for discussion |
| **Area** | DQX Core (Studio surface is a follow-up) |
| **Related** | #1555 (remediation abstraction), summary metrics (`metrics_observer.py`), Lakeflow demos (`demos/dqx_ldp_demo*.py`) |

## 1. Problem

DQX already records, on every run, which rows fail which checks: each `_errors` / `_warnings` item carries the
check `name`, `rule_fingerprint`, `rule_set_fingerprint`, `run_id`, `run_time` and `skipped`. What it does not
record is **what happens to an issue afterwards**. Customers want to know, at row level:

- When did this row start failing this check, and when was it resolved?
- How long do issues stay open (time-to-resolve, age of open issues)?
- Do resolved issues come back (recurrence)?
- Was an issue resolved because the data was fixed, the row was deleted, or the rule changed?

Today this requires ad-hoc diffs over quarantine tables, each with its own notion of "the same issue".

## 2. Goals

1. A durable, queryable **issue history** per primary key and check, in SCD Type 2 form
   (`valid_from` / `valid_to` / `is_current`).
2. Correct regardless of how the user writes their sink: **append-only, SCD1 upsert, SCD2, or overwrite**.
3. Distinguish **why** an issue closed (`PASSED`, `ROW_DELETED`, `RULE_CHANGED`, `RULE_REMOVED`).
4. Trace an issue back to the **exact source record** that opened and resolved it, where the source allows it.
5. Minimal new code in DQX Core: lean on Databricks **AUTO CDC** for SCD2 maintenance instead of a custom `MERGE`.
6. Opt-in; no cost for runs that don't enable it.

## 3. Non-goals

- Manual triage (acknowledge / assign / mute).
- Fixing data — see #1555. Remediated rows simply show up as `PASSED` on the next run.
- Studio UI (follow-up, `DQX App`).

## 4. Why observe at check time

The obvious alternative is a view / materialized view over the user's sink. It does not work in general, because a
**pass is not observable after the fact**:

- Clean rows carry no run metadata — `run_time`, `run_id` and `rule_set_fingerprint` exist only inside result items,
  which are null for passing rows.
- `get_valid` drops the result columns, and warning-only rows land in **both** the valid and quarantine outputs.
- A removed rule is indistinguishable from a fix (later rows simply stop failing it).
- A row outside a check's `filter` looks identical to a passing row.
- SCD1 and overwrite sinks destroy the failing version altogether.

At check time DQX knows all of it: which keys were evaluated, the run metadata, the rule set, and which checks were
skipped. So DQX emits an **issue observation** for every evaluated row that fails or resolves something (§5.1), and history is built from observations. This makes
the design independent of the sink pattern.

## 5. Design

### 5.1 Issue observations

Produced by a pure function from the checked DataFrame (before any valid / quarantine split):

```python
build_issue_observations(
    checked_df,
    keys=["order_id"],
    checks=checks,                      # to separate row-level from dataset-level checks and detect skips
    open_issues=open_issues_df,         # last known failed set per open key (see open-key lookup below)
    apply_as_deletes="op = 'D'",        # optional
    sequence_by="updated_at",           # optional
    trace_source_rows=False,            # optional, see §5.6
) -> DataFrame
```

The observations table is kept **minimal**. Anything constant for a run, or already recorded elsewhere, is not
repeated:

| Column | Type | When | Notes |
|---|---|---|---|
| *key columns* | as source | always | Declared primary-key columns, copied as **flat top-level columns** (AUTO CDC `KEYS` takes column names only). Names that collide with observation columns are rejected at configuration time |
| `failed_fingerprints` | `ARRAY<STRING>` | always | Sorted, distinct `rule_fingerprint`s of failing row-level checks — the tracked attribute. Not taken from the user's sink: SCD1 / overwrite sinks lose it, and `get_valid` drops result columns |
| `run_id` | STRING | always | Join key to the summary metrics table and to the results |
| `run_time` | TIMESTAMP | always | `SEQUENCE BY` and episode `valid_from` / `valid_to` need it as a source column |
| `is_delete` | BOOLEAN | if `apply_as_deletes` is set | Required by AUTO CDC `APPLY AS DELETE WHEN` |
| *sequence_by column* | as source | if `sequence_by` is set | Orders several records for one key within a run |
| `source_row_id`, `source_row_commit_version` / `source_file_path`, `source_row_index` | BIGINT / STRING, BIGINT | if `trace_source_rows` | Opt-in traceability (§5.6) |

Deliberately **not** stored, because it is derivable:

| Not stored | Source |
|---|---|
| Dataset identity | One observations table and one history table **per dataset** (like quarantine); the metrics table also records `input_location` per `run_id` |
| `run_config_name`, `rule_set_fingerprint`, `checks_location` | Summary metrics table, joined on `run_id` |
| Skipped checks | Applied *before* writing (carried forward, see below); also visible in `check_metrics` as `checked_count = 0` |
| Check name, counts, `user_metadata` | `check_metrics` entries (`check_name`, `rule_fingerprint`, ...) in the summary metrics table |

**Requirement:** issue tracking therefore requires a `DQMetricsObserver` and a persisted summary metrics table
(`metrics_config`), in the same way that actions already require an observer. Configuration without them is rejected.

Without `sequence_by`, multiple records for one key in a run are collapsed to one: the key fails a check if any of
its records fails.

A streaming query keeps one `run_id` for all micro-batches, so ordering across micro-batches relies on `run_time`
(set per micro-batch). A fixed `run_time_overwrite` would make every micro-batch tie, so it is rejected for streaming
runs with issue tracking enabled.

**What gets written: changes only.** An observation is written only when a key's failed set **changes** relative to
its last known failed set (empty for keys with no open issues):

- **Effective failed set** = this run's failing fingerprints ∪ (last known set ∩ checks skipped in this run), so a
  skipped check carries its previous state forward instead of looking like a pass.
- Write when effective set ≠ last known set. This covers new failures, additional or fewer failing checks, full
  resolution (non-empty → empty), and `RULE_CHANGED` / `RULE_REMOVED` (the old fingerprint drops out of the set).
- Deletes (`apply_as_deletes`) are written only for keys with open issues.
- With several records for one key in a batch, they are ordered by `sequence_by` and compared consecutively; only
  records that change the set are written.

Rows that stay clean, and rows that keep failing the same checks, are not written. Volume scales with **transitions**,
not with input size or the number of open issues. The trade-off — accepted — is that there is no `last_seen_run_id`
or per-run occurrence count; the history records when an issue opened, changed and resolved.

**Open-key lookup.** The comparison needs each open key's last known failed set at check time. It is read (not
merged) and joined to the checked DataFrame on the key columns; the open set is usually small enough to broadcast:

- From the history table: current versions (`__END_AT IS NULL`) with non-empty `failed_fingerprints`.
- **Overlaid with** the latest observation per key not yet processed by the history table. The history refreshes
  asynchronously (`TRIGGER ON UPDATE AT MOST EVERY ...`), so a key that failed in the previous run may not be in the
  history yet; without this, its pass in the next run would be dropped and the issue would never close. Every
  processed observation sets `run_time` on its key's current version, so `max(run_time)` over the history is the
  processing watermark, and observations with `run_time` above it take precedence.

On the very first run (no history table yet) the open set is empty and only failures are written. The same lookup is used
for batch runs, streaming `foreachBatch` micro-batches and pipeline `foreach_batch_sink`s (§5.5).

### 5.2 Issue history via AUTO CDC (SCD Type 2)

Stored grain is **one record per primary key**, with history tracked on `failed_fingerprints` only. A new version
is created only when a key's set of failed checks changes, so rows that stay clean (or stay failing the same way)
cost nothing in the history table.

```sql
CREATE OR REFRESH STREAMING TABLE main.dq.orders_issue_history
  TRIGGER ON UPDATE AT MOST EVERY INTERVAL 5 MINUTES   -- refresh when observations change
FLOW AUTO CDC
  FROM stream(main.dq.orders_issue_observations)
  KEYS (order_id)
  APPLY AS DELETE WHEN is_delete                      -- only if apply_as_deletes is set
  SEQUENCE BY struct(run_time, updated_at)            -- just run_time without sequence_by
  COLUMNS * EXCEPT (is_delete)
  TRACK HISTORY ON (failed_fingerprints)
  STORED AS SCD TYPE 2;
```

Each dataset has its own observations and history tables, so `KEYS` is just the declared key columns. Confirmed behaviour
(Databricks docs): `TRACK HISTORY ON` is supported in the inline form; `SEQUENCE BY` accepts a struct, with later
fields breaking ties; untracked columns are updated in place on the current version. The inline
`CREATE OR REFRESH STREAMING TABLE ... FLOW AUTO CDC` form is currently **Beta** (DBR 17.3+, Preview pipelines
channel) — DQX's feature is tagged beta accordingly.

What AUTO CDC gives us for free: SCD2 bookkeeping (`__START_AT` / `__END_AT`), out-of-order and late data handling,
tie-breaking between records for the same key, delete handling, incremental streaming processing, and no custom
`MERGE` / concurrency code in DQX.

Keys absent from a run produce no observation and therefore no new version — **their issues stay open**. Absence is
not evidence of resolution.

### 5.3 Per-check episode view

Consumers mostly want one row per (key, check) episode. DQX ships a view (and an equivalent DataFrame function) over
the history table that explodes `failed_fingerprints` and diffs consecutive versions per key:

| Column | Notes |
|---|---|
| *key columns*, `rule_fingerprint`, `check_name` | Check name from `check_metrics` in the summary metrics table, joined on `run_id` + `rule_fingerprint` |
| `valid_from`, `valid_to`, `is_current` | Episode interval; `valid_to` null while open |
| `opened_run_id`, `resolved_run_id` | |
| `resolution_reason` | `PASSED` (key evaluated, check not skipped, not failing); `ROW_DELETED`; `RULE_CHANGED` (same check name, new fingerprint); `RULE_REMOVED` (check absent from the closing run's rule set). The closing run's rule set comes from the metrics table via `resolved_run_id` |

Skipped checks carry the previous state forward and never close an episode.

### 5.4 Dataset-level checks

Dataset-level checks (`DQDatasetRule`, e.g. aggregates) can mark every row in a group as failed; tracking them per key
would open an episode for every row from a single failure. They are tracked at **check grain** instead: a second
AUTO CDC flow keyed by `rule_fingerprint` (per dataset, like the row-level history), fed from the per-check counts already produced by
`DQMetricsObserver` (`check_metrics`). Row-level and dataset-level fingerprints are therefore never mixed in
`failed_fingerprints`.

### 5.5 Deployment modes

v1 has **one model everywhere**: DQX appends change-only observations (§5.1), and a standalone streaming table
with inline `FLOW AUTO CDC` builds the history. Only the place where observations are produced differs:

| Where DQX runs | How observations are written (v1) |
|---|---|
| Batch jobs, notebooks, DQX workflows | Appended at the end of `apply_checks*_and_save_in_table`, or via `build_issue_observations` + append |
| Structured Streaming | Same code per micro-batch via `foreachBatch` — each micro-batch is a plain batch, so no streaming state is involved |
| Lakeflow / SDP pipeline | Same code inside a `foreach_batch_sink` (the pattern in `demos/dqx_ldp_demo_foreach_batch.py`). What a sink writes is not a dataset in the pipeline graph, so reading the history table for the open-key lookup is not a cycle |

In every case observations go to the table configured by `RunConfig.issue_observations_config`, and the history is
a **standalone streaming table** backed by a system-managed serverless pipeline. Creating it is a single idempotent
SQL statement, so **no installer step is needed**: DQX runs `CREATE OR REFRESH STREAMING TABLE ...` itself (see
below).

**v2 — one central issue-tracking pipeline (cost reduction).** Each standalone streaming table launches its own
system-managed serverless pipeline, so v1 runs one extra pipeline per tracked dataset. v2 replaces them with a
**single pipeline that contains only the issue-tracking flows**: one AUTO CDC flow per dataset
(`dp.create_streaming_table` + `dp.create_auto_cdc_flow`), each streaming from that dataset's observations table
into its history table. The checks themselves are not moved. They keep running where they run today (batch jobs,
notebooks, DQX workflows, Structured Streaming, user pipelines) and keep appending observations exactly as in v1.

- **Nothing changes on the check side.** Observation building, change-only writes and the open-key lookup (§5.1)
  are unchanged. Check runs read the history tables from outside the central pipeline, so there is no cycle. The
  lookup's overlay of observations above the history watermark already covers history that lags behind.
- **Refresh** comes from the central pipeline's schedule (or continuous mode) instead of a per-table
  `TRIGGER ON UPDATE`. Compute is shared across datasets, and there is one pipeline to schedule, monitor and bill.
- **Generated from run configs:** DQX generates the pipeline source with one history flow per run config that has
  issue tracking enabled. The user (or the installer) deploys it once. Tracking a new dataset means adding its flow
  to the pipeline.
- **Observations tables must exist** (empty, with their schema) before the first pipeline update, so that each flow
  has a source to analyse. DQX creates them when issue tracking is configured.

The standalone streaming table stays the simplest option for a single dataset, or when the user doesn't want to
manage a pipeline.

**Creating and refreshing the standalone streaming table.** `CREATE OR REFRESH STREAMING TABLE` is idempotent, so
DQX simply runs it when the history table is first needed:

- **Refresh is event-driven, not DQX's job.** The DDL uses `TRIGGER ON UPDATE AT MOST EVERY ...`, so the streaming
  table refreshes itself when observations are appended (minimum interval one minute). Nothing is added to the
  check run's critical path. Users can override with `SCHEDULE EVERY ...`, or call `refresh()`, which issues
  `REFRESH STREAMING TABLE`. On a SQL warehouse it adds `ASYNC` to avoid blocking. Through `spark.sql` on serverless
  general compute, `ASYNC` is not supported and the refresh is synchronous.
- **Execution path:** `spark.sql` on serverless general compute (DBR 18.1+, serverless environment 5+), or the SQL
  Statement Execution API via the injected *WorkspaceClient* and a configured `warehouse_id`. Classic clusters
  cannot create or refresh standalone streaming tables. A table must be refreshed with the same compute type it was
  created with, so DQX records and reuses the creation path.
- **SQL, not the Python decorators:** standalone Python (`@dp.table`) exists, but `dp.create_auto_cdc_flow`,
  `dp.create_streaming_table` and other flow APIs raise an error outside a pipeline, and decorator-defined tables do
  not support `REFRESH`, `SCHEDULE` or `TRIGGER ON UPDATE`. The SQL `FLOW AUTO CDC` statement, submitted with
  `spark.sql()` or the Statement Execution API, is the documented way to create an AUTO CDC table outside a pipeline.
- **Cost:** refreshes run on a system-managed serverless pipeline (not warehouse compute); `AT MOST EVERY` bounds
  how often that pipeline runs. Usage is visible in `system.billing.usage`.
- **DIY:** `get_ddl()` returns the generated, validated statement so users can run it from Databricks SQL, a job
  task, or a bundle — DQX does not need to own it.
- The DQX installer / workflows simply go through the same path; nothing extra is deployed.

Public API sketch:

```python
from databricks.labs.dqx.issues import DQIssueHistory, IssueTrackingConfig

history = DQIssueHistory(
    ws,
    config=IssueTrackingConfig(
        keys=["order_id"],
        observations_location="main.dq.orders_issue_observations",
        history_location="main.dq.orders_issue_history",
        apply_as_deletes="op = 'D'",          # optional
        sequence_by="updated_at",             # optional
        trace_source_rows=False,              # optional
        observation_retention_days=90,
    ),
)
history.get_ddl()                     # generated, validated CREATE OR REFRESH STREAMING TABLE statement
history.create()                      # runs the DDL (spark.sql on serverless, else Statement Execution API)
history.refresh()                     # optional: REFRESH STREAMING TABLE (ASYNC on a SQL warehouse)

engine = DQEngine(ws, observer=observer, issue_history=history)   # observer + metrics_config required
# apply_checks*_and_save_in_table appends observations automatically when configured
```

Workflow config:

```yaml
run_configs:
  - name: orders
    metrics_config:                    # required for issue tracking
      location: main.dq.orders_metrics
    issue_tracking:
      keys: [order_id]
      apply_as_deletes: "op = 'D'"     # optional
      sequence_by: updated_at          # optional
      trace_source_rows: false         # optional
      observations_config:
        location: main.dq.orders_issue_observations
      history_location: main.dq.orders_issue_history
      observation_retention_days: 90
```

### 5.6 Traceability to source records

**Opt-in** (`trace_source_rows=True`, off by default). Observations then capture Delta row tracking metadata
(`_metadata.row_id`, `_metadata.row_commit_version`), falling back to `_metadata.file_path` / `_metadata.row_index`.
Nothing else in DQX records these, so they are the only columns added purely for tracing.

They are **not** relied on inside the SCD2 table: columns outside `TRACK HISTORY ON` are overwritten in place on the
current version, so the opening record would be lost. Instead, the episode view joins `__START_AT` / `__END_AT` back
to observations to return the exact source record that opened and resolved each episode.

Constraints: row tracking must be enabled on the source table, and `_metadata` must be selected before any
transformation; otherwise these columns are null and tracing is best-effort.

### 5.7 Retention

Observations hold one record per failed-set transition (§5.1). Retention is configurable (default 90 days), enforced by a
vacuum step; tracing via §5.6 works within the retention window. The history table is retained indefinitely.

## 6. Sink-pattern guidance

| User's sink | Wiring | Notes |
|---|---|---|
| Append-only | Default | A bad record is never fixed in place; an issue resolves when a later record for the same key passes. |
| SCD1 upsert | Default + `apply_as_deletes` if the feed carries deletes | Incremental batches only touch changed keys; untouched keys stay as they are. |
| SCD2 | Keys = **business key** (not key + version) | An issue resolves when a newer version of the key passes; late older versions are ordered correctly by `SEQUENCE BY`. |
| Overwrite / full snapshot | Default | Deleted rows stay open unless a delete signal is provided (snapshot mode is an open question). |

## 7. Alternatives considered

- **View / MV over the sink** — rejected; passes are not observable after the fact (§4).
- **Custom MERGE tracker in Core** — more code to own (ordering, deletes, concurrency) for what AUTO CDC provides.
- **Stored grain = key + check** — input becomes rows × checks per run, losing most of AUTO CDC's benefit. Episodes
  are derived instead (§5.3).
- **Append-only event log as source of truth** — still needs current state to emit transitions; CDF on the history
  table provides an event stream if needed.

## 8. Security and privacy

- Key values may be PII: stored only for declared key columns, never logged.
- Generated DDL uses validated, quoted identifiers; `apply_as_deletes` is validated with `is_sql_query_safe()` and
  rejected with `UnsafeSqlQueryError` when unsafe.
- No new dependencies; new code in `src/databricks/labs/dqx/issues/`, with pure observation / episode logic separate
  from DDL execution.

## 9. Open questions

1. Snapshot mode (absent key → `ROW_MISSING`) and its misconfiguration risk on incremental feeds.
2. Rows that fall outside a check's `filter`: stay open, or close as `OUT_OF_SCOPE`?
3. Track warnings by default, or errors only?
4. `rule_fingerprint` hashes *name*, *criticality*, *function*, *arguments*, *filter*, *for_each_column*: a criticality
   change or rename closes episodes as `RULE_CHANGED`. Acceptable for v1?
5. Spark Connect: keep schema analysis RPCs out of the observation path.
6. Dependence on a Beta feature: the inline `FLOW AUTO CDC` form of standalone streaming tables is Beta (DBR 17.3+,
   Preview channel). Acceptable for a beta DQX feature, or wait for GA?
7. v2 central pipeline: how does an existing v1 standalone history table move into it, by a rebuild from
   observations or by a change of table ownership? A rebuild (or any full refresh) only recovers history within the
   observation retention window (§5.7).

## 10. Test plan

- **Unit**: observation building (failures, skips, deletes, dataset-level separation, missing `_metadata`, change-only
  writes, skipped checks carried forward, open-key lookup including observations above the history watermark);
  episode derivation over synthetic version sequences (open, still open, pass, reopen, rule changed / removed,
  delete, skipped); DDL generation and identifier / predicate validation.
- **Integration**: multi-run end-to-end per sink pattern (append, SCD1, SCD2, overwrite) across
  batch, `foreachBatch` streaming and pipeline `foreach_batch_sink`, out-of-order data, traceability join.
  (v2: central pipeline with history flows for several datasets, history lagging behind observations, full refresh.)
- **Perf**: observation append cost and open-key semi-join vs input size and open-issue count; history refresh vs number of keys.

## 11. Rollout

1. Spec agreed (this PR).
2. Observations + standalone streaming table (created / refreshed by DQX via SQL) + episode view (v1).
3. Pipeline `foreach_batch_sink` example and docs for SDP users.
4. Docs guide under `docs/dqx/docs/guide/` tagged beta.
5. v2: one central pipeline that holds the AUTO CDC history flows for all tracked datasets, replacing the
   per-dataset standalone streaming tables. Studio issues view as a separate `DQX App` issue.
