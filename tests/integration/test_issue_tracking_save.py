"""
Integration tests for issue tracking on the batch save path (spec sections 5.1, 5.2 and 5.5).

Each test saves three runs of the same batch input through *DQEngine* with issue tracking enabled. The first save
creates the history streaming table through *spark.sql* on serverless compute. After each run the history is refreshed
until it shows the expected versions, because a refresh that finds the table busy is skipped and applied by the
running refresh.
"""

import time
from datetime import datetime, timezone
from typing import NamedTuple

import pyspark.sql.functions as F
import pytest
from pyspark.sql import SparkSession

from databricks.sdk import WorkspaceClient
from databricks.labs.pytester.fixtures.baseline import factory

from databricks.labs.dqx.check_funcs import is_in_range, is_not_null
from databricks.labs.dqx.config import ExtraParams, InputConfig, IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.engine import DQEngine
from databricks.labs.dqx.issues import DQIssueHistory
from databricks.labs.dqx.metrics_observer import DQMetricsObserver
from databricks.labs.dqx.rule import DQRowRule

from tests.constants import TEST_CATALOG


INPUT_SCHEMA = "order_id int, name string, amount int"
NAME_RULE = DQRowRule(name="name_not_null", check_func=is_not_null, column="name")
AMOUNT_RULE = DQRowRule(
    name="amount_in_range",
    check_func=is_in_range,
    column="amount",
    check_func_kwargs={"min_limit": 0, "max_limit": 100},
)
CHECKS = [NAME_RULE, AMOUNT_RULE]
NAME_ONLY = [NAME_RULE.rule_fingerprint]
AMOUNT_ONLY = [AMOUNT_RULE.rule_fingerprint]
BOTH = sorted([NAME_RULE.rule_fingerprint, AMOUNT_RULE.rule_fingerprint])

RUN_TIMES = [
    datetime(2025, 1, 1, 8, 0, 0, tzinfo=timezone.utc),
    datetime(2025, 1, 1, 9, 0, 0, tzinfo=timezone.utc),
    datetime(2025, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
]

# Input of each run. Run 1 has failing rows, run 2 fixes row 2 and breaks row 1, run 3 is all clean.
BATCHES = [
    [(1, "a", 10), (2, None, 10), (3, "c", 500), (4, None, 500)],
    [(1, None, 10), (2, "b", 10), (3, "c", 500), (4, None, 500)],
    [(1, "a", 10), (2, "b", 10), (3, "c", 50), (4, "d", 20)],
]

# Change-only observations per run: (order_id, failed fingerprints). Clean keys and unchanged keys are not written.
EXPECTED_OBSERVATIONS = [
    [(2, NAME_ONLY), (3, AMOUNT_ONLY), (4, BOTH)],
    [(1, NAME_ONLY), (2, [])],
    [(1, []), (3, []), (4, [])],
]


_REFRESH_ATTEMPTS = 40
_REFRESH_WAIT_SECONDS = 15


def _epoch(run_time: datetime) -> int:
    return int(run_time.timestamp())


_T0, _T1, _T2 = (_epoch(run_time) for run_time in RUN_TIMES)

# History after each run: (order_id, failed fingerprints, __START_AT epoch seconds, __END_AT epoch seconds or None).
# After run 2, keys 3 and 4 keep their run 1 versions: their failed sets did not change, so nothing new was written.
EXPECTED_HISTORY_BY_RUN = [
    [
        (2, NAME_ONLY, _T0, None),
        (3, AMOUNT_ONLY, _T0, None),
        (4, BOTH, _T0, None),
    ],
    [
        (1, NAME_ONLY, _T1, None),
        (2, NAME_ONLY, _T0, _T1),
        (2, [], _T1, None),
        (3, AMOUNT_ONLY, _T0, None),
        (4, BOTH, _T0, None),
    ],
    [
        (1, NAME_ONLY, _T1, _T2),
        (1, [], _T2, None),
        (2, NAME_ONLY, _T0, _T1),
        (2, [], _T1, None),
        (3, AMOUNT_ONLY, _T0, _T2),
        (3, [], _T2, None),
        (4, BOTH, _T0, _T2),
        (4, [], _T2, None),
    ],
]


class _Tables(NamedTuple):
    input: str
    output: str
    observations: str
    metrics: str
    history: str


@pytest.fixture
def make_history_table(spark: SparkSession):
    """Factory for the name of an issue history streaming table. The table is dropped even when the test fails."""

    def create(*, location: str) -> str:
        return location

    def delete(location: str) -> None:
        spark.sql(f"DROP TABLE IF EXISTS {location}")

    yield from factory("issue history table", create, delete)


def _issue_rows(spark: SparkSession, observations: str, run_id: str) -> list[tuple[int, list[str]]]:
    rows = (
        spark.table(observations).where(F.col("run_id") == run_id).select("order_id", "failed_fingerprints").collect()
    )
    return sorted((row["order_id"], list(row["failed_fingerprints"])) for row in rows)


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
    """Refreshes the history until it holds the expected versions, repeating refreshes that were skipped as busy."""
    for _ in range(_REFRESH_ATTEMPTS):
        if _versions(spark, history) == expected:
            return
        issue_history.refresh()
        time.sleep(_REFRESH_WAIT_SECONDS)
    assert _versions(spark, history) == expected


def _save_run(
    ws: WorkspaceClient, spark: SparkSession, issue_history: DQIssueHistory, tables: _Tables, output_mode: str, run: int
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
    engine.apply_checks_and_save_in_table(
        input_config=InputConfig(location=tables.input),
        output_config=OutputConfig(location=tables.output, mode=output_mode),
        metrics_config=OutputConfig(location=tables.metrics),
        checks=CHECKS,
    )


@pytest.mark.parametrize("output_mode", ["append", "overwrite"])
def test_issue_tracking_multi_run_batch_save(ws, spark, make_schema, make_random, make_history_table, output_mode):
    schema = make_schema(catalog_name=TEST_CATALOG)
    base = f"{TEST_CATALOG}.{schema.name}"
    suffix = make_random(8).lower()
    tables = _Tables(
        input=f"{base}.input_{suffix}",
        output=f"{base}.output_{suffix}",
        observations=f"{base}.observations_{suffix}",
        metrics=f"{base}.metrics_{suffix}",
        history=make_history_table(location=f"{base}.history_{suffix}"),
    )
    config = IssueTrackingConfig(
        keys=["order_id"],
        observations_config=OutputConfig(location=tables.observations),
        history_location=tables.history,
    )
    issue_history = DQIssueHistory(ws, spark, config)

    runs = zip(BATCHES, EXPECTED_OBSERVATIONS, EXPECTED_HISTORY_BY_RUN, strict=True)
    for run, (batch, expected_observations, expected_history) in enumerate(runs, start=1):
        spark.createDataFrame(batch, INPUT_SCHEMA).write.format("delta").mode("overwrite").saveAsTable(tables.input)

        _save_run(ws, spark, issue_history, tables, output_mode, run)

        assert _issue_rows(spark, tables.observations, f"run-{run}") == expected_observations
        _refresh_until(issue_history, spark, tables.history, expected_history)

    expected_output_rows = 4 if output_mode == "overwrite" else 12
    assert spark.table(tables.output).count() == expected_output_rows
