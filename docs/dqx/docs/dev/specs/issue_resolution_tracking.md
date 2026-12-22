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
    config,                             # IssueTrackingConfig: keys, apply_as_deletes, sequence_by, track_warnings, ...
    checks,                             # to separate row-level from dataset-level checks
    open_issues_df,                     # last known failed set per open key, from read_open_issues (see open-key lookup below)
    run_id,
    run_time,                           # one value per run, from the Spark server clock
    skipped_fingerprints,               # from apply_checks_and_report_skipped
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

**Null keys.** Rows with a null in any key column are dropped from issue tracking. No warning is logged, because
counting the dropped rows would need an extra action on the DataFrame.

**Without `sequence_by`,** the records of a key in one run are collapsed to one record:
- the key fails a check if any of its records fails it;
- a check is carried forward only if none of the key's records evaluated it (the carry sets are intersected);
- the key is a delete only if all of its records are deletes.

A streaming query keeps one `run_id` for all micro-batches, so ordering across micro-batches relies on `run_time`
(set per micro-batch). A fixed `run_time_overwrite` would make every micro-batch tie, so it is rejected for streaming
runs with issue tracking enabled.

**What gets written: changes only.** An observation is written only when a key's failed set **changes** relative to
its last known failed set (empty for keys with no open issues):

- **Effective failed set** = this run's failing fingerprints ∪ (last known set ∩ carried checks). A check is carried
  for a row when it was skipped in this run, or when its `filter` excludes the row. A carried check keeps its previous
  state instead of looking like a pass, so a row outside a filter keeps its issue open (open question 2).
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
  processed observation sets `run_time` on its key's current version. The processing watermark is
  `greatest(max(run_time), max(__START_AT.run_time), max(__END_AT.run_time))` over the history. The `__END_AT` term is
  needed because a delete closes a version without updating `run_time`. Observations with `run_time` at or above the
  watermark take precedence over the history.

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
  FROM stream(main.dq.orders_issue_observations) WITH (skipChangeCommits = true)  -- retention deletes must not fail the flow
  KEYS (order_id)
  APPLY AS DELETE WHEN is_delete                      -- only if apply_as_deletes is set
  SEQUENCE BY struct(run_time, updated_at)            -- always a struct; struct(run_time) without sequence_by
  COLUMNS * EXCEPT (is_delete)                        -- only if apply_as_deletes is set
  TRACK HISTORY ON (failed_fingerprints)
  STORED AS SCD TYPE 2;
```

Each dataset has its own observations and history tables, so `KEYS` is just the declared key columns. Confirmed behaviour
(Databricks docs): `TRACK HISTORY ON` is supported in the inline form; `SEQUENCE BY` accepts a struct, with later
fields breaking ties; untracked columns are updated in place on the current version. The platform spike verified these
version behaviours:
- A late record creates a historical version; it is not dropped.
- An observation whose failed set equals the current version's updates that version's `run_id` / `run_time` in place,
  and creates no new version.
- A delete closes the current version and leaves no tombstone. The key has no current version until it fails again.

The inline `CREATE OR REFRESH STREAMING TABLE ... FLOW AUTO CDC` form is currently **Beta** (DBR 17.3+, Preview pipelines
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
| *key columns*, `rule_fingerprint`, `check_name` | Check name from `check_metrics` in the summary metrics table. The rule set of the opening run is joined on (`run_id`, `run_time`) of the version that opened the episode, with an as-of fallback: the last metrics row of that `run_id` at or before the version's `run_time`, else the earliest one. `run_id` is fixed per engine and per streaming query, so `run_id` alone cannot identify a run |
| `valid_from`, `valid_to`, `is_current` | Episode interval; `valid_to` null while open |
| `opened_run_id`, `resolved_run_id` | |
| `resolution_reason` | `PASSED` (key evaluated, check not skipped, not failing); `ROW_DELETED`; `RULE_CHANGED` (same check name, new fingerprint); `RULE_REMOVED` (check absent from the closing run's rule set). The closing run's rule set comes from the metrics table, joined on (`resolved_run_id`, `valid_to`) with the same as-of fallback |

Skipped checks carry the previous state forward and never close an episode.

### 5.4 Dataset-level checks

*Not implemented yet (planned).* Dataset-level checks (`DQDatasetRule`, e.g. aggregates) can mark every row in a group as failed; tracking them per key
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

In every case observations go to the table configured by `issue_tracking.observations_config` (see the workflow config
below), and the history is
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
  general compute, `ASYNC` is not supported and the refresh is synchronous. The measured trigger latency, from an
  append to the history version, is about 2.5 minutes.
- **Busy table.** A table that is already being refreshed fails fast. `create()` raises *IssueHistoryBusyError*. The
  engine's first save treats that as non-fatal and creates the table on a later run. `refresh()` logs the error and
  skips, because the running refresh applies the new observations.
- **Execution path:** `spark.sql` on serverless general compute (DBR 18.1+, serverless environment 5+), or the SQL
  Statement Execution API via the injected *WorkspaceClient* and a configured `warehouse_id`. Classic clusters
  cannot create or refresh standalone streaming tables. Either compute type can refresh the table. DQX takes the path
  from the configuration (`warehouse_id` if set, otherwise `spark.sql`) for both create and refresh.
- **SQL, not the Python decorators:** standalone Python (`@dp.table`) exists, but `dp.create_auto_cdc_flow`,
  `dp.create_streaming_table` and other flow APIs raise an error outside a pipeline, and decorator-defined tables do
  not support `REFRESH`, `SCHEDULE` or `TRIGGER ON UPDATE`. The SQL `FLOW AUTO CDC` statement, submitted with
  `spark.sql()` or the Statement Execution API, is the documented way to create an AUTO CDC table outside a pipeline.
- **Cost:** refreshes run on a system-managed serverless pipeline (not warehouse compute); `AT MOST EVERY` bounds
  how often that pipeline runs. Usage is visible in `system.billing.usage`.
- **Engine behaviour.** Batch saves are implemented; streaming input and `RunConfig.issue_tracking` are not yet.
  - One *DQIssueHistory* per dataset. An engine with an issue history rejects multi-dataset saves until the workflows
    work lands.
  - The observation `run_time` comes from the Spark server clock, once per run.
  - Without caching (serverless), the checks are evaluated twice. A nondeterministic source can then make the
    observations differ from the written output.
  - Concurrent saves of the same dataset are not supported.
  - A busy first-run create is deferred to the next run.
  - A public helper to wait for a refresh is not provided yet.
- **DIY:** `get_ddl()` returns the generated, validated statement so users can run it from Databricks SQL, a job
  task, or a bundle — DQX does not need to own it.
- The DQX installer / workflows simply go through the same path; nothing extra is deployed.

Public API sketch:

```python
from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.engine import DQEngine
from databricks.labs.dqx.issues import DQIssueHistory
from databricks.labs.dqx.metrics_observer import DQMetricsObserver

config = IssueTrackingConfig(
    keys=["order_id"],
    observations_config=OutputConfig(location="main.dq.orders_issue_observations"),  # always append mode
    history_location="main.dq.orders_issue_history",
    apply_as_deletes="op = 'D'",          # optional
    sequence_by="updated_at",             # optional
    track_warnings=True,                  # default: errors and warnings are tracked
    observation_retention_days=90,        # validated and stored; retention step not implemented yet
    refresh_interval="5 MINUTES",
    warehouse_id=None,                    # optional SQL warehouse; default is spark.sql on serverless
)
history = DQIssueHistory(ws, spark, config)
history.get_ddl()                     # generated, validated CREATE OR REFRESH STREAMING TABLE statement
history.create()                      # needs the observations table; the first save creates it
history.refresh()                     # optional: REFRESH STREAMING TABLE (ASYNC on a SQL warehouse)

engine = DQEngine(ws, spark=spark, observer=DQMetricsObserver(name="orders"), issue_history=history)
# observer + metrics_config required; apply_checks*_and_save_in_table appends observations automatically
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

**Opt-in** (`trace_source_rows=True`, off by default; *not implemented yet*, the setting raises
*InvalidParameterError*). Observations then capture Delta row tracking metadata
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
*Not implemented yet:* `observation_retention_days` is validated and stored, but no vacuum step exists. The history
flow reads observations with `skipChangeCommits` (§5.2), so deletes made by that step will not fail the flow.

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
   **Decided: stay open.** The check's previous state is carried forward for that row, as for a skipped check (§5.1).
3. Track warnings by default, or errors only?
   **Decided: errors and warnings are both tracked by default.** `track_warnings` (default `True`) restricts tracking
   to errors.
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
  Follow-up: each check run aggregates the whole history to get the watermark; bound this.

## 11. Rollout

1. Spec agreed (this PR).
2. Observations + standalone streaming table (created / refreshed by DQX via SQL) + episode view (v1).
3. Pipeline `foreach_batch_sink` example and docs for SDP users.
4. Docs guide under `docs/dqx/docs/guide/` tagged beta.
5. v2: one central pipeline that holds the AUTO CDC history flows for all tracked datasets, replacing the
   per-dataset standalone streaming tables. Studio issues view as a separate `DQX App` issue.
