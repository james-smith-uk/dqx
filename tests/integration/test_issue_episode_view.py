"""
Integration tests: the episode view created from *build_episode_view_ddl* returns the same rows as
*build_issue_episodes* on the same history and metrics tables (spec section 5.3).
"""

import json
from collections.abc import Callable, Generator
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
from databricks.sdk.service.catalog import SchemaInfo

from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.issues.episodes import build_episode_view_ddl, build_issue_episodes
from databricks.labs.dqx.sql_utils import quote_column_name, quote_table_name

from tests.constants import TEST_CATALOG
from tests.integration.conftest import ISSUE_HISTORY_SCHEMA


T1 = datetime(2025, 1, 1, 9, 0, 0)
T2 = datetime(2025, 1, 1, 10, 0, 0)
T3 = datetime(2025, 1, 1, 11, 0, 0)
T4 = datetime(2025, 1, 1, 12, 0, 0)
# The run time of each run's observations and of its summary metrics row, for the runs of the tests below.
RUN_TIMES = {"run-1": T1, "run-2": T2, "run-3": T3}
# Metrics run times that match no history run time, for the fallback cases.
BEFORE_T1 = datetime(2025, 1, 1, 8, 0, 0)
BETWEEN_T1_T2 = datetime(2025, 1, 1, 9, 30, 0)
AFTER_T1 = datetime(2025, 1, 1, 9, 0, 30)
AFTER_T2 = datetime(2025, 1, 1, 10, 0, 30)
SHARED_RUN_ID = "run-shared"
STREAM_RUN_ID = "run-stream"
NULL_TIME_RUN_ID = "run-null-time"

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
    """Summary metrics: one *check_metrics* row per run, at the run time of the run's observations."""
    return _metrics_at(
        spark, [(run_id, RUN_TIMES[run_id], entries) for run_id, entries in check_metrics_by_run.items()]
    )


def _metrics_at(spark: SparkSession, rows: list[tuple[str, datetime | None, list[dict]]]) -> DataFrame:
    """Summary metrics: one *check_metrics* row per (run_id, run_time), with the other metrics columns left empty."""
    summary = spark.createDataFrame(
        [(run_id, run_time, json.dumps(entries)) for run_id, run_time, entries in rows],
        "run_id string, run_time timestamp, metric_value string",
    )
    return summary.select(
        "run_id",
        "run_time",
        F.lit("check_metrics").alias("metric_name"),
        "metric_value",
    )


@pytest.fixture
def make_episode_view(
    spark: SparkSession, make_schema: Callable[..., SchemaInfo], make_random: Callable[[int], str]
) -> Generator[Callable[..., str], None, None]:
    """Factory creating the episode view for a config and metrics table; the view is dropped even on failure."""

    def create(*, config: IssueTrackingConfig, metrics_location: str) -> str:
        schema = make_schema(catalog_name=TEST_CATALOG)
        view_location = f"{TEST_CATALOG}.{schema.name}.episodes_{make_random(8).lower()}"
        spark.sql(build_episode_view_ddl(config, metrics_location, view_location))
        return view_location

    def delete(view_location: str) -> None:
        spark.sql(f"DROP VIEW IF EXISTS {quote_table_name(view_location)}")

    yield from factory("episode_view", create, delete)


def _collect(df) -> list[dict]:
    """Collects rows as dicts in a deterministic order."""
    return sorted((row.asDict(recursive=True) for row in df.collect()), key=lambda row: json.dumps(row, default=str))


def _reasons_by_valid_from(rows: list[dict]) -> list[str | None]:
    return [row["resolution_reason"] for row in sorted(rows, key=lambda row: row["valid_from"])]


def _assert_view_matches_episodes(
    spark: SparkSession,
    create_view: Callable[..., str],
    history_location: str,
    metrics_location: str,
    keys: list[str] | None = None,
) -> list[dict]:
    """Asserts the view and the DataFrame function return the same rows, and returns them."""
    config = IssueTrackingConfig(
        keys=["order_id"] if keys is None else keys,
        observations_config=OutputConfig(location=f"{TEST_CATALOG}.issues.observations"),
        history_location=history_location,
    )
    episodes = build_issue_episodes(spark.table(history_location), spark.table(metrics_location), config)
    view_location = create_view(config=config, metrics_location=metrics_location)

    expected = _collect(episodes)
    view = spark.table(view_location)
    actual = _collect(view)

    assert view.columns == episodes.columns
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


@pytest.mark.parametrize(
    "closing_entries, expected_reason",
    [
        pytest.param([_entry(AMOUNT_CHECK, FP_AMOUNT)], "RULE_REMOVED", id="closing_run_removes_check"),
        pytest.param([_entry(NAME_CHECK, FP_NAME_CHANGED)], "RULE_CHANGED", id="closing_run_renames_rule"),
    ],
)
def test_shared_run_id_judges_the_closing_run_by_its_run_time(
    spark, make_issue_table, make_episode_view, closing_entries, expected_reason
):
    """
    Three runs share one run_id at run times T1, T2 and T3. The closing run at T3 removes or renames the check.

    Resolving the closing run by run_id alone would use the rule sets of all three runs, which still hold the check,
    and report PASSED.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], SHARED_RUN_ID, T1, T3),
                _version(1, [], SHARED_RUN_ID, T3, None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_at(
            spark,
            [
                (SHARED_RUN_ID, T1, [_entry(NAME_CHECK, FP_NAME)]),
                (SHARED_RUN_ID, T2, [_entry(NAME_CHECK, FP_NAME)]),
                (SHARED_RUN_ID, T3, closing_entries),
            ],
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert [(row["check_name"], row["resolution_reason"]) for row in rows] == [(NAME_CHECK, expected_reason)]


def test_fallback_takes_the_latest_metrics_row_at_or_before_the_run_time(spark, make_issue_table, make_episode_view):
    """
    No metrics row has the run time of the closing run, so the greatest earlier row of the run_id is used: the row at
    09:30, whose rule set no longer has the check. The earliest row (08:00) still has it and would report PASSED.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], SHARED_RUN_ID, T1, T2),
                _version(1, [], SHARED_RUN_ID, T2, None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_at(
            spark,
            [
                (SHARED_RUN_ID, BEFORE_T1, [_entry(NAME_CHECK, FP_NAME)]),
                (SHARED_RUN_ID, BETWEEN_T1_T2, [_entry(AMOUNT_CHECK, FP_AMOUNT)]),
            ],
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert [(row["check_name"], row["resolution_reason"]) for row in rows] == [(NAME_CHECK, "RULE_REMOVED")]


def test_fallback_takes_the_earliest_metrics_row_when_none_is_at_or_before_the_run_time(
    spark, make_issue_table, make_episode_view
):
    """
    Streaming-like: the metrics rows of the run_id come after the run times of its observations, so no row is at or
    before the opening run time and the earliest row is used. The rule set is the same for every row of a streaming
    run, so the check keeps its name and the closing run still has it: PASSED.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], STREAM_RUN_ID, T1, T2),
                _version(1, [], STREAM_RUN_ID, T2, None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_at(
            spark,
            [
                (STREAM_RUN_ID, AFTER_T1, [_entry(NAME_CHECK, FP_NAME)]),
                (STREAM_RUN_ID, AFTER_T2, [_entry(NAME_CHECK, FP_NAME)]),
            ],
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert [(row["check_name"], row["resolution_reason"]) for row in rows] == [(NAME_CHECK, "PASSED")]


def test_null_metrics_run_time_resolves_through_the_fallback(spark, make_issue_table, make_episode_view):
    """
    Metrics written before run times were shared can have a null run_time. Such a row is never at or before a
    version, so it is the earliest row of its run_id. The null-safe match still resolves the check name and the closing
    rule set, so the episode is PASSED with its check name.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], NULL_TIME_RUN_ID, T1, T2),
                _version(1, [], NULL_TIME_RUN_ID, T2, None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(df=_metrics_at(spark, [(NULL_TIME_RUN_ID, None, [_entry(NAME_CHECK, FP_NAME)])]))

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert [(row["check_name"], row["resolution_reason"]) for row in rows] == [(NAME_CHECK, "PASSED")]


@pytest.mark.parametrize(
    "keys", [["order.id", "a`b"], ["order id", "_dqx_version_idx"], ["_dqx_start_at", "_dqx_next_run_id"]]
)
def test_literal_composite_keys_match_view(
    spark: SparkSession, make_issue_table: Callable[..., str], make_episode_view: Callable[..., str], keys: list[str]
) -> None:
    """Literal composite keys and working-column names retain their names and order in both results."""
    stored_keys = ["first_key", "second_key"]
    schema = StructType([*(StructField(key, IntegerType()) for key in stored_keys), *ISSUE_HISTORY_SCHEMA.fields[1:]])
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                (1, 10, [FP_NAME], "run-1", T1, (T1,), (T2,)),
                (1, 10, [], "run-2", T2, (T2,), None),
                (1, 20, [FP_NAME], "run-1", T1, (T1,), None),
            ],
            schema,
        )
    )
    # Delta column mapping permits spaces in declared key names; the factory already owns cleanup of this table.
    spark.sql(f"ALTER TABLE {quote_table_name(history)} SET TBLPROPERTIES ('delta.columnMapping.mode' = 'name')")
    for stored, declared in zip(stored_keys, keys):
        spark.sql(
            f"ALTER TABLE {quote_table_name(history)} "
            f"RENAME COLUMN {quote_column_name(stored)} TO {quote_column_name(declared)}"
        )
    metrics = make_issue_table(
        df=_metrics_rows(spark, {"run-1": [_entry(NAME_CHECK, FP_NAME)], "run-2": [_entry(NAME_CHECK, FP_NAME)]})
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics, keys=keys)

    assert sorted((row[keys[0]], row[keys[1]], row["resolution_reason"]) for row in rows) == [
        (1, 10, "PASSED"),
        (1, 20, None),
    ]


def test_updated_version_run_references_match_view(
    spark: SparkSession, make_issue_table: Callable[..., str], make_episode_view: Callable[..., str]
) -> None:
    """The view uses boundary times even when later same-state writes update version run metadata."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                (1, [FP_NAME], "run-1", T2, (T1,), (T3,)),
                (1, [], "run-2", T4, (T3,), None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_at(
            spark,
            [
                ("run-1", T1, [_entry("old_name", FP_NAME)]),
                ("run-1", T2, [_entry(NAME_CHECK, FP_NAME)]),
                ("run-2", T3, [_entry(NAME_CHECK, FP_NAME)]),
                ("run-2", T4, [_entry(NAME_CHECK, FP_NAME_CHANGED)]),
            ],
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert [(row["check_name"], row["valid_from"], row["valid_to"], row["resolution_reason"]) for row in rows] == [
        ("old_name", T1, T3, "PASSED")
    ]


def test_updated_successor_run_uses_earliest_metrics_when_boundary_is_earlier(
    spark: SparkSession, make_issue_table: Callable[..., str], make_episode_view: Callable[..., str]
) -> None:
    """A later run updates the passing successor; its earliest metrics supply the rule set at the earlier boundary."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], "run-1", T1, T2),
                (1, [], "run-later", T4, (T2,), None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_at(
            spark,
            [
                ("run-1", T1, [_entry(NAME_CHECK, FP_NAME)]),
                ("run-2", T2, [_entry(NAME_CHECK, FP_NAME_CHANGED)]),
                ("run-later", T3, [_entry(NAME_CHECK, FP_NAME)]),
                ("run-later", T4, [_entry(NAME_CHECK, FP_NAME_CHANGED)]),
            ],
        )
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert [(row["resolved_run_id"], row["valid_to"], row["resolution_reason"]) for row in rows] == [
        ("run-later", T2, "PASSED")
    ]


def test_missing_closing_metrics_matches_view(
    spark: SparkSession, make_issue_table: Callable[..., str], make_episode_view: Callable[..., str]
) -> None:
    """A closing run without any metrics is RULE_REMOVED in both interfaces."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [FP_NAME], "run-1", T1, T2),
                _version(1, [], "run-2", T2, None),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(df=_metrics_rows(spark, {"run-1": [_entry(NAME_CHECK, FP_NAME)]}))

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert _reasons_by_valid_from(rows) == ["RULE_REMOVED"]


def test_equal_starts_order_by_end_matches_view(
    spark: SparkSession, make_issue_table: Callable[..., str], make_episode_view: Callable[..., str]
) -> None:
    """A tied start orders the closed version before its current successor, regardless of input order."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _version(1, [], "run-2", T1, None),
                _version(1, [FP_NAME], "run-1", T1, T1),
            ],
            ISSUE_HISTORY_SCHEMA,
        )
    )
    metrics = make_issue_table(
        df=_metrics_rows(spark, {"run-1": [_entry(NAME_CHECK, FP_NAME)], "run-2": [_entry(NAME_CHECK, FP_NAME)]})
    )

    rows = _assert_view_matches_episodes(spark, make_episode_view, history, metrics)

    assert [(row["valid_from"], row["valid_to"], row["resolved_run_id"], row["resolution_reason"]) for row in rows] == [
        (T1, T1, "run-2", "PASSED")
    ]
