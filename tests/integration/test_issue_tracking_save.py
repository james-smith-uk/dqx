"""
Integration tests for issue tracking on the batch save path (spec sections 5.1, 5.2 and 5.5).

Each test saves three runs of the same batch input through *DQEngine* with issue tracking enabled. The first save
creates the history streaming table through *spark.sql* on serverless compute. After each run the history is refreshed
until it shows the expected versions, because a refresh that finds the table busy is skipped and applied by the
running refresh.
"""

import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import NamedTuple

import pyspark.sql.functions as F
import pytest
from pyspark.sql import SparkSession

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import SchemaInfo

from databricks.labs.dqx.check_funcs import is_in_range, is_not_null
from databricks.labs.dqx.checks_serializer import deserialize_checks
from databricks.labs.dqx.config import ExtraParams, InputConfig, IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.engine import DQEngine
from databricks.labs.dqx.errors import InvalidParameterError
from databricks.labs.dqx.issues import DQIssueHistory, latest_observed_run_time
from databricks.labs.dqx.metrics_observer import DQMetricsObserver
from databricks.labs.dqx.rule import DQRowRule, DQRule
from databricks.labs.dqx.sql_utils import quote_table_name

from tests.constants import TEST_CATALOG


INPUT_SCHEMA = "order_id int, name string, amount int"
CHECKS: list[DQRule] = [
    DQRowRule(name="name_not_null", check_func=is_not_null, column="name"),
    DQRowRule(
        name="amount_in_range",
        check_func=is_in_range,
        column="amount",
        check_func_kwargs={"min_limit": 0, "max_limit": 100},
    ),
]
# The same two checks as metadata, for the metadata save methods.
METADATA_CHECKS = [
    {
        "criticality": "error",
        "name": "name_not_null",
        "check": {"function": "is_not_null", "arguments": {"column": "name"}},
    },
    {
        "criticality": "error",
        "name": "amount_in_range",
        "check": {"function": "is_in_range", "arguments": {"column": "amount", "min_limit": 0, "max_limit": 100}},
    },
]

RUN_TIMES = [
    datetime(2025, 1, 1, 8, 0, 0, tzinfo=timezone.utc),
    datetime(2025, 1, 1, 9, 0, 0, tzinfo=timezone.utc),
    datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
]
_REFRESH_TIMEOUT_SECONDS = 360
_REFRESH_INTERVAL_SECONDS = 10

# Input of each run. Run 1 has failing rows, run 2 fixes row 2 and breaks row 1, run 3 is all clean.
BATCHES = [
    [(1, "a", 10), (2, None, 10), (3, "c", 500), (4, None, 500)],
    [(1, None, 10), (2, "b", 10), (3, "c", 500), (4, None, 500)],
    [(1, "a", 10), (2, "b", 10), (3, "c", 50), (4, "d", 20)],
]


def _epoch(run_time: datetime) -> int:
    return int(run_time.timestamp())


_T0, _T1, _T2 = (_epoch(run_time) for run_time in RUN_TIMES)


class _Variant(NamedTuple):
    """One way of saving the batch: the output sink mode, whether invalid rows are quarantined, and the API used."""

    output_mode: str
    quarantine: bool
    by_metadata: bool


class _Tables(NamedTuple):
    input: str
    output: str
    quarantine: str
    observations: str
    metrics: str
    history: str


class _Expected(NamedTuple):
    # Change-only observations per run: (order_id, failed fingerprints).
    observations: list[list[tuple]]
    # History after each run: (order_id, failed fingerprints, __START_AT epoch seconds, __END_AT epoch or None).
    history: list[list[tuple]]


def _expected(by_metadata: bool) -> _Expected:
    """Expected observations and history, keyed by the rule fingerprints of the checks used for the variant."""
    rules: list[DQRule] = deserialize_checks(METADATA_CHECKS) if by_metadata else CHECKS
    name_rule, amount_rule = rules[0], rules[1]
    name_only = [name_rule.rule_fingerprint]
    amount_only = [amount_rule.rule_fingerprint]
    both = sorted(name_only + amount_only)
    observations: list[list[tuple[int, list[str]]]] = [
        [(2, name_only), (3, amount_only), (4, both)],
        [(1, name_only), (2, [])],
        [(1, []), (3, []), (4, [])],
    ]
    # After run 2, keys 3 and 4 keep their run 1 versions: their failed sets did not change, so nothing was written.
    history: list[list[tuple[int, list[str], int, int | None]]] = [
        [(2, name_only, _T0, None), (3, amount_only, _T0, None), (4, both, _T0, None)],
        [
            (1, name_only, _T1, None),
            (2, name_only, _T0, _T1),
            (2, [], _T1, None),
            (3, amount_only, _T0, None),
            (4, both, _T0, None),
        ],
        [
            (1, name_only, _T1, _T2),
            (1, [], _T2, None),
            (2, name_only, _T0, _T1),
            (2, [], _T1, None),
            (3, amount_only, _T0, _T2),
            (3, [], _T2, None),
            (4, both, _T0, _T2),
            (4, [], _T2, None),
        ],
    ]
    return _Expected(observations, history)


@pytest.fixture
def issue_save_tables(
    make_schema: Callable[..., SchemaInfo],
    make_random: Callable[[int], str],
    reserve_issue_history_table: Callable[..., str],
) -> _Tables:
    """Reserves a fresh schema and registers issue tables for cleanup."""
    schema = make_schema(catalog_name=TEST_CATALOG)
    base = f"{TEST_CATALOG}.{schema.name}"
    suffix = make_random(8).lower()
    return _Tables(
        input=f"{base}.input_{suffix}",
        output=f"{base}.output_{suffix}",
        quarantine=f"{base}.quarantine_{suffix}",
        observations=reserve_issue_history_table(location=f"{base}.observations_{suffix}"),
        metrics=f"{base}.metrics_{suffix}",
        history=reserve_issue_history_table(location=f"{base}.history_{suffix}"),
    )


def _issue_rows(spark: SparkSession, observations: str, run_id: str) -> list[tuple[int, list[str]]]:
    rows = (
        spark.table(observations).where(F.col("run_id") == run_id).select("order_id", "failed_fingerprints").collect()
    )
    return sorted((row["order_id"], list(row["failed_fingerprints"])) for row in rows)


def _assert_summary_metrics(spark: SparkSession, tables: _Tables, run: int) -> None:
    """
    Asserts that the summary metrics of the run are written, with check metrics, at the run time of its observations.

    The metrics row and the observations of a run join on (*run_id*, *run_time*), so both must carry the run time.
    """
    run_id = f"run-{run}"
    expected_run_time = _epoch(RUN_TIMES[run - 1])
    metrics = spark.table(tables.metrics).where(F.col("run_id") == run_id)
    metric_names = {row["metric_name"] for row in metrics.select("metric_name").collect()}
    assert "check_metrics" in metric_names, f"No summary metrics written for {run_id}; metric names {metric_names}"
    metric_run_times = {
        row["epoch"] for row in metrics.select(F.col("run_time").cast("long").alias("epoch")).distinct().collect()
    }
    observation_run_times = {
        row["epoch"]
        for row in spark.table(tables.observations)
        .where(F.col("run_id") == run_id)
        .select(F.col("run_time").cast("long").alias("epoch"))
        .distinct()
        .collect()
    }
    assert metric_run_times == {expected_run_time}
    assert observation_run_times == {expected_run_time}


def _versions(spark: SparkSession, history: str) -> list[tuple[int, list[str], int, int | None]]:
    rows = (
        spark.table(history)
        .select(
            "order_id",
            "failed_fingerprints",
            F.col("__START_AT.run_time").cast("long").alias("start_epoch"),
            F.col("__END_AT.run_time").cast("long").alias("end_epoch"),
        )
        .collect()
    )
    versions = [
        (row["order_id"], list(row["failed_fingerprints"]), row["start_epoch"], row["end_epoch"]) for row in rows
    ]
    return sorted(versions, key=lambda version: (version[0], version[2]))


def _refresh_until(issue_history: DQIssueHistory, spark: SparkSession, history: str, expected: list[tuple]) -> None:
    """
    Refreshes the history until it holds the expected versions, repeating refreshes that were skipped as busy.

    Fails with the last versions seen when the expected versions do not show up before the deadline.
    """
    deadline = time.monotonic() + _REFRESH_TIMEOUT_SECONDS
    while True:
        issue_history.refresh()
        versions = _versions(spark, history)
        if versions == expected:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"Issue history did not reach the expected versions within {_REFRESH_TIMEOUT_SECONDS} seconds. "
                f"Expected {expected}; last versions seen {versions}."
            )
        time.sleep(_REFRESH_INTERVAL_SECONDS)


def _save_run(
    ws: WorkspaceClient,
    spark: SparkSession,
    issue_history: DQIssueHistory,
    tables: _Tables,
    variant: _Variant,
    run: int,
) -> None:
    engine = DQEngine(
        ws,
        spark=spark,
        extra_params=ExtraParams(
            run_id_overwrite=f"run-{run}",
            run_time_overwrite=RUN_TIMES[run - 1].isoformat(),
        ),
        observer=DQMetricsObserver(name="orders"),
        issue_history=issue_history,
    )
    input_config = InputConfig(location=tables.input)
    output_config = OutputConfig(location=tables.output, mode=variant.output_mode)
    metrics_config = OutputConfig(location=tables.metrics)
    quarantine_config = OutputConfig(location=tables.quarantine) if variant.quarantine else None
    if variant.by_metadata:
        engine.apply_checks_by_metadata_and_save_in_table(
            input_config=input_config,
            output_config=output_config,
            quarantine_config=quarantine_config,
            metrics_config=metrics_config,
            checks=METADATA_CHECKS,
        )
    else:
        engine.apply_checks_and_save_in_table(
            input_config=input_config,
            output_config=output_config,
            quarantine_config=quarantine_config,
            metrics_config=metrics_config,
            checks=CHECKS,
        )


@pytest.mark.parametrize(
    "variant",
    [
        _Variant(output_mode="append", quarantine=False, by_metadata=False),
        _Variant(output_mode="overwrite", quarantine=False, by_metadata=True),
        _Variant(output_mode="append", quarantine=True, by_metadata=True),
        _Variant(output_mode="overwrite", quarantine=True, by_metadata=False),
    ],
    ids=["append-key-api", "overwrite-metadata-api", "quarantine-append-metadata-api", "quarantine-overwrite-key-api"],
)
def test_issue_tracking_multi_run_batch_save(
    ws: WorkspaceClient, spark: SparkSession, issue_save_tables: _Tables, variant: _Variant
) -> None:
    tables = issue_save_tables
    config = IssueTrackingConfig(
        keys=["order_id"],
        observations_config=OutputConfig(location=tables.observations),
        history_location=tables.history,
    )
    issue_history = DQIssueHistory(ws, spark, config)
    expected = _expected(variant.by_metadata)

    for run, batch in enumerate(BATCHES, start=1):
        spark.createDataFrame(batch, INPUT_SCHEMA).write.format("delta").mode("overwrite").saveAsTable(tables.input)

        _save_run(ws, spark, issue_history, tables, variant, run)

        assert _issue_rows(spark, tables.observations, f"run-{run}") == expected.observations[run - 1]
        _assert_summary_metrics(spark, tables, run)
        _refresh_until(issue_history, spark, tables.history, expected.history[run - 1])

    # Valid rows over the three runs: 12 when appended, and the last run's 4 when overwritten. With quarantine the
    # output holds only valid rows: 1 + 1 + 4 when appended. The quarantine table is always appended: 3 + 3 + 0 rows.
    if variant.output_mode == "overwrite":
        expected_output_rows = 4
    else:
        expected_output_rows = 6 if variant.quarantine else 12
    assert spark.table(tables.output).count() == expected_output_rows
    if variant.quarantine:
        assert spark.table(tables.quarantine).count() == 6


def test_issue_tracking_metrics_only_save(ws: WorkspaceClient, spark: SparkSession, issue_save_tables: _Tables) -> None:
    tables = issue_save_tables
    history = DQIssueHistory(
        ws,
        spark,
        IssueTrackingConfig(
            keys=["order_id"],
            observations_config=OutputConfig(location=tables.observations),
            history_location=tables.history,
        ),
    )
    engine = DQEngine(
        ws,
        spark=spark,
        extra_params=ExtraParams(run_id_overwrite="run-1", run_time_overwrite=RUN_TIMES[0].isoformat()),
        observer=DQMetricsObserver(name="orders"),
        issue_history=history,
    )
    spark.createDataFrame(BATCHES[0], INPUT_SCHEMA).write.format("delta").mode("overwrite").saveAsTable(tables.input)

    engine.apply_checks_and_save_in_table(
        input_config=InputConfig(location=tables.input),
        metrics_config=OutputConfig(location=tables.metrics),
        checks=CHECKS,
    )

    assert _issue_rows(spark, tables.observations, "run-1") == _expected(by_metadata=False).observations[0]
    _assert_summary_metrics(spark, tables, 1)
    assert not spark.catalog.tableExists(tables.output)
    assert not spark.catalog.tableExists(tables.quarantine)


def test_issue_tracking_batch_save_rejects_duplicate_run_time(
    ws: WorkspaceClient, spark: SparkSession, issue_save_tables: _Tables
) -> None:
    tables = issue_save_tables
    config = IssueTrackingConfig(
        keys=["order_id"],
        observations_config=OutputConfig(location=tables.observations),
        history_location=tables.history,
    )
    history = DQIssueHistory(ws, spark, config)
    variant = _Variant(output_mode="append", quarantine=False, by_metadata=False)
    spark.createDataFrame([(1, None, 10)], INPUT_SCHEMA).write.format("delta").mode("overwrite").saveAsTable(
        tables.input
    )
    _save_run(ws, spark, history, tables, variant, 1)
    original_metrics = spark.table(tables.metrics).count()

    spark.createDataFrame([(1, "valid", 10)], INPUT_SCHEMA).write.format("delta").mode("overwrite").saveAsTable(
        tables.input
    )
    with pytest.raises(InvalidParameterError, match="must be later than"):
        _save_run(ws, spark, history, tables, variant, 1)

    assert _issue_rows(spark, tables.observations, "run-1") == [(1, [CHECKS[0].rule_fingerprint])]
    assert spark.table(tables.output).count() == 1
    assert spark.table(tables.metrics).count() == original_metrics


def test_latest_observed_run_time_uses_history_after_delete_observation_is_removed(
    ws: WorkspaceClient, spark: SparkSession, issue_save_tables: _Tables
) -> None:
    tables = issue_save_tables
    config = IssueTrackingConfig(
        keys=["order_id"],
        observations_config=OutputConfig(location=tables.observations),
        history_location=tables.history,
        apply_as_deletes="op = 'D'",
    )
    history = DQIssueHistory(ws, spark, config)
    variant = _Variant(output_mode="append", quarantine=False, by_metadata=False)
    schema = f"{INPUT_SCHEMA}, op string"
    expected = [(1, [CHECKS[0].rule_fingerprint], _T0, None)]
    assert latest_observed_run_time(spark, config) is None
    spark.createDataFrame([(1, None, 10, "I")], schema).write.format("delta").mode("overwrite").saveAsTable(
        tables.input
    )
    _save_run(ws, spark, history, tables, variant, 1)
    _refresh_until(history, spark, tables.history, expected)

    spark.createDataFrame([(1, None, 10, "D")], schema).write.format("delta").mode("overwrite").saveAsTable(
        tables.input
    )
    _save_run(ws, spark, history, tables, variant, 2)
    assert latest_observed_run_time(spark, config) == RUN_TIMES[1]
    _refresh_until(history, spark, tables.history, [(1, [CHECKS[0].rule_fingerprint], _T0, _T1)])

    spark.sql(f"DELETE FROM {quote_table_name(tables.observations)} WHERE run_id = 'run-2'").collect()
    [remaining_run] = spark.table(tables.observations).select("run_id").distinct().collect()
    assert remaining_run.run_id == "run-1"
    assert latest_observed_run_time(spark, config) == RUN_TIMES[1]
