"""
Integration tests: the episode view created from *build_episode_view_ddl* returns the same rows as
*build_issue_episodes* on the same history and metrics tables (spec section 5.3).
"""

import json
from datetime import datetime

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)
from databricks.labs.pytester.fixtures.baseline import factory

from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.issues.episodes import build_episode_view_ddl, build_issue_episodes

from tests.constants import TEST_CATALOG
from tests.integration.conftest import ISSUE_HISTORY_SCHEMA


T1 = datetime(2025, 1, 1, 9, 0, 0)
T2 = datetime(2025, 1, 1, 10, 0, 0)
T3 = datetime(2025, 1, 1, 11, 0, 0)

FP_NAME = "fp_name_not_null_v1"
FP_NAME_CHANGED = "fp_name_not_null_v2"
FP_AMOUNT = "fp_amount_in_range"
NAME_CHECK = "name_not_null"
AMOUNT_CHECK = "amount_in_range"

# Tied run_time: one run writes several versions of a key, so run_time alone does not order them.
SEQUENCED_HISTORY_SCHEMA = StructType(
    [
        StructField("order_id", IntegerType(), nullable=True),
        StructField("failed_fingerprints", ArrayType(StringType(), containsNull=False), nullable=False),
        StructField("run_id", StringType(), nullable=False),
        StructField("run_time", TimestampType(), nullable=False),
        StructField(
            "__START_AT",
            StructType([StructField("run_time", TimestampType(), nullable=False), StructField("seq", IntegerType())]),
            nullable=True,
        ),
        StructField(
            "__END_AT",
            StructType([StructField("run_time", TimestampType(), nullable=False), StructField("seq", IntegerType())]),
            nullable=True,
        ),
    ]
)


def _version(order_id: int, fingerprints: list[str], run_id: str, start: datetime, end: datetime | None) -> tuple:
    """A history version as AUTO CDC writes it with SEQUENCE BY struct(run_time)."""
    end_struct = None if end is None else (end,)
    return order_id, sorted(fingerprints), run_id, start, (start,), end_struct


_CHECK_COUNTS = {"error_count": 0, "warning_count": 0, "checked_count": 10}


def _entry(check_name: str, fingerprint: str) -> dict:
    return {"check_name": check_name, "rule_fingerprint": fingerprint, **_CHECK_COUNTS}


def _metrics_rows(spark: SparkSession, check_metrics_by_run: dict[str, list[dict]]) -> DataFrame:
    """Summary metrics: one *check_metrics* row per run, with the other metrics columns left empty."""
    summary = spark.createDataFrame(
        [(run_id, json.dumps(entries)) for run_id, entries in check_metrics_by_run.items()],
        "run_id string, metric_value string",
    )
    return summary.select(
        "run_id",
        F.lit(None).cast("timestamp").alias("run_time"),
        F.lit("check_metrics").alias("metric_name"),
        "metric_value",
    )


@pytest.fixture
def make_episode_view(spark, make_schema, make_random):
    """Factory creating the episode view for a config and metrics table; the view is dropped even on failure."""

    def create(*, config: IssueTrackingConfig, metrics_location: str) -> str:
        schema = make_schema(catalog_name=TEST_CATALOG)
        view_location = f"{TEST_CATALOG}.{schema.name}.episodes_{make_random(8).lower()}"
        spark.sql(build_episode_view_ddl(config, metrics_location, view_location))
        return view_location

    def delete(view_location: str) -> None:
        spark.sql(f"DROP VIEW IF EXISTS {view_location}")

    yield from factory("episode_view", create, delete)


def _collect(df) -> list[dict]:
    """Collects rows as dicts in a deterministic order."""
    return sorted((row.asDict(recursive=True) for row in df.collect()), key=lambda row: json.dumps(row, default=str))


def _reasons_by_valid_from(rows: list[dict]) -> list[str | None]:
    return [row["resolution_reason"] for row in sorted(rows, key=lambda row: row["valid_from"])]


def _assert_view_matches_episodes(
    spark: SparkSession, create_view, history_location: str, metrics_location: str
) -> list[dict]:
    """Asserts the view and the DataFrame function return the same rows, and returns them."""
    config = IssueTrackingConfig(
        keys=["order_id"],
        observations_config=OutputConfig(location=f"{TEST_CATALOG}.issues.observations"),
        history_location=history_location,
    )
    episodes = build_issue_episodes(spark.table(history_location), spark.table(metrics_location), config)
    view_location = create_view(config=config, metrics_location=metrics_location)

    expected = _collect(episodes)
    actual = _collect(spark.table(view_location))

    assert actual == expected
    return expected


def test_late_historical_version_matches_view(spark, make_issue_table, make_episode_view):
    """
    A late record splits an existing version, so the history holds a version that starts before the newest one.

    The rows are written newest first, so the result must not depend on the order of rows in the table.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], "run-3", T3, None),
                _version(1, [], "run-2", T2, T3),
                _version(1, [FP_NAME], "run-1", T1, T2),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_rows(
            spark,
            {
                "run-1": [_entry(NAME_CHECK, FP_NAME)],
                "run-2": [_entry(NAME_CHECK, FP_NAME)],
                "run-3": [_entry(NAME_CHECK, FP_NAME)],
            },
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert _reasons_by_valid_from(rows) == ["PASSED", None]


def test_delete_then_reinsert_matches_view(spark, make_issue_table, make_episode_view):
    """A delete closes the episode with no successor (ROW_DELETED); the re-insert opens a new one."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], "run-1", T1, T2),
                _version(1, [FP_NAME], "run-3", T3, None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_rows(
            spark,
            {
                "run-1": [_entry(NAME_CHECK, FP_NAME)],
                "run-3": [_entry(NAME_CHECK, FP_NAME)],
            },
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert _reasons_by_valid_from(rows) == ["ROW_DELETED", None]


def test_tied_run_time_matches_view(spark, make_issue_table, make_episode_view):
    """
    Two versions of one key share run_time within run-1, and sequence_by orders them through __START_AT.

    The first version (seq 1) fails the check and the second (seq 2) clears it. Run-2 fails it again.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                (1, [FP_NAME], "run-1", T1, (T1, 1), (T1, 2)),
                (1, [], "run-1", T1, (T1, 2), (T2, 1)),
                (1, [FP_NAME], "run-2", T2, (T2, 1), None),
            ],
            SEQUENCED_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_rows(
            spark,
            {
                "run-1": [_entry(NAME_CHECK, FP_NAME)],
                "run-2": [_entry(NAME_CHECK, FP_NAME)],
            },
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert _reasons_by_valid_from(rows) == ["PASSED", None]


def test_rule_changed_matches_view(spark, make_issue_table, make_episode_view):
    """The closing run has the same check name under a new fingerprint: RULE_CHANGED."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], "run-1", T1, T2),
                _version(1, [], "run-2", T2, None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_rows(
            spark,
            {
                "run-1": [_entry(NAME_CHECK, FP_NAME)],
                "run-2": [_entry(NAME_CHECK, FP_NAME_CHANGED)],
            },
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert _reasons_by_valid_from(rows) == ["RULE_CHANGED"]


def test_rule_removed_matches_view(spark, make_issue_table, make_episode_view):
    """The closing run's rule set has neither the fingerprint nor its check name: RULE_REMOVED."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], "run-1", T1, T2),
                _version(1, [], "run-2", T2, None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_rows(
            spark,
            {
                "run-1": [_entry(NAME_CHECK, FP_NAME)],
                "run-2": [_entry(AMOUNT_CHECK, FP_AMOUNT)],
            },
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert _reasons_by_valid_from(rows) == ["RULE_REMOVED"]
