"""
Integration tests for per-check issue episodes derived from the SCD Type 2 issue history (spec section 5.3).

The history is a synthetic SCD Type 2 table: __START_AT / __END_AT are structs over run_time, as AUTO CDC writes them
(__END_AT is the successor's sequence value, or the delete's, and null while current). The summary metrics table is synthetic too, in the OBSERVATION_TABLE_SCHEMA shape with
check_metrics JSON per run.
"""

import json
from dataclasses import replace
from datetime import datetime

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import IntegerType, StructField, StructType

from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.issues.episodes import build_issue_episodes
from databricks.labs.dqx.metrics_observer import OBSERVATION_TABLE_SCHEMA

from tests.constants import TEST_CATALOG
from tests.integration.conftest import ISSUE_HISTORY_SCHEMA


T1 = datetime(2025, 1, 1, 9, 0, 0)
T2 = datetime(2025, 1, 1, 10, 0, 0)
T3 = datetime(2025, 1, 1, 11, 0, 0)
T4 = datetime(2025, 1, 1, 12, 0, 0)
# The run time of each run's observations and of its summary metrics row, the same for every history version it wrote.
RUN_TIMES = {"run-1": T1, "run-2": T2, "run-3": T3}

# Opaque rule fingerprints. FP_NAME_CHANGED is the same check name after a rule change (new fingerprint).
FP_NAME = "fp_name_not_null_v1"
FP_NAME_CHANGED = "fp_name_not_null_v2"
FP_AMOUNT = "fp_amount_in_range"

NAME_CHECK = "name_not_null"
AMOUNT_CHECK = "amount_in_range"

CONFIG = IssueTrackingConfig(
    keys=["order_id"],
    observations_config=OutputConfig(location=f"{TEST_CATALOG}.issues.observations"),
    history_location=f"{TEST_CATALOG}.issues.history",
)


def _version(order_id: int, fingerprints: list[str], run_id: str, run_time: datetime, end_at: datetime | None):
    """
    A history version written by *run_id*. AUTO CDC sequences by struct(run_time), so __START_AT and __END_AT are
    structs; __END_AT is null while the version is current.
    """
    end_struct = None if end_at is None else (end_at,)
    return order_id, sorted(fingerprints), run_id, run_time, (run_time,), end_struct


def _history(spark: SparkSession, versions: list[tuple]) -> DataFrame:
    return spark.createDataFrame(versions, ISSUE_HISTORY_SCHEMA)


def _entry(check_name: str, fingerprint: str) -> dict:
    return {
        "check_name": check_name,
        "rule_fingerprint": fingerprint,
        "error_count": 0,
        "warning_count": 0,
        "checked_count": 10,
    }


def _metrics(spark: SparkSession, check_metrics_by_run: dict[str, list[dict]]) -> DataFrame:
    """Summary metrics rows: one *check_metrics* row per run, in the long format of the metrics table."""
    rows = [
        [
            run_id,
            "issue_tracking_tests",
            None,
            None,
            None,
            None,
            None,
            "check_metrics",
            json.dumps(entries),
            RUN_TIMES[run_id],
            "_errors",
            "_warnings",
            None,
        ]
        for run_id, entries in check_metrics_by_run.items()
    ]
    return spark.createDataFrame(rows, OBSERVATION_TABLE_SCHEMA)


def _episode(
    order_id: int,
    fingerprint: str,
    check_name: str,
    valid_from: datetime,
    valid_to: datetime | None,
    is_current: bool,
    opened_run_id: str,
    resolved_run_id: str | None,
    resolution_reason: str | None,
) -> dict:
    return {
        "order_id": order_id,
        "rule_fingerprint": fingerprint,
        "check_name": check_name,
        "valid_from": valid_from,
        "valid_to": valid_to,
        "is_current": is_current,
        "opened_run_id": opened_run_id,
        "resolved_run_id": resolved_run_id,
        "resolution_reason": resolution_reason,
    }


def _rows(df: DataFrame) -> list[dict]:
    """Collects rows as dicts (exact column set) in a deterministic order."""
    return sorted((row.asDict(recursive=True) for row in df.collect()), key=lambda row: json.dumps(row, default=str))


def _sorted_expected(episodes: list[dict]) -> list[dict]:
    return sorted(episodes, key=lambda row: json.dumps(row, default=str))


def test_open_episode(spark):
    """A version that is still current gives an open episode: no valid_to, is_current and no resolution."""
    history = _history(spark, [_version(1, [FP_NAME], "run-1", T1, end_at=None)])
    metrics = _metrics(spark, {"run-1": [_entry(NAME_CHECK, FP_NAME)]})

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == [
        _episode(1, FP_NAME, NAME_CHECK, T1, None, True, "run-1", None, None),
    ]


def test_still_open_across_versions_where_other_checks_change(spark):
    """
    An issue that stays in the failed set across versions is one episode, even as other checks open and close.

    Amount opens at run 2 and passes at run 3, while name stays open throughout.
    """
    history = _history(
        spark,
        [
            _version(1, [FP_NAME], "run-1", T1, end_at=T2),
            _version(1, [FP_NAME, FP_AMOUNT], "run-2", T2, end_at=T3),
            _version(1, [FP_NAME], "run-3", T3, end_at=None),
        ],
    )
    metrics = _metrics(
        spark,
        {
            "run-1": [_entry(NAME_CHECK, FP_NAME)],
            "run-2": [_entry(NAME_CHECK, FP_NAME), _entry(AMOUNT_CHECK, FP_AMOUNT)],
            "run-3": [_entry(NAME_CHECK, FP_NAME), _entry(AMOUNT_CHECK, FP_AMOUNT)],
        },
    )

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == _sorted_expected(
        [
            _episode(1, FP_NAME, NAME_CHECK, T1, None, True, "run-1", None, None),
            _episode(1, FP_AMOUNT, AMOUNT_CHECK, T2, T3, False, "run-2", "run-3", "PASSED"),
        ]
    )


def test_resolved_episode_is_passed(spark):
    """The key is evaluated again in a closing run that still has the check, and the check does not fail: PASSED."""
    history = _history(
        spark,
        [
            _version(1, [FP_NAME], "run-1", T1, end_at=T2),
            _version(1, [], "run-2", T2, end_at=None),
        ],
    )
    metrics = _metrics(
        spark,
        {
            "run-1": [_entry(NAME_CHECK, FP_NAME)],
            "run-2": [_entry(NAME_CHECK, FP_NAME)],
        },
    )

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == [
        _episode(1, FP_NAME, NAME_CHECK, T1, T2, False, "run-1", "run-2", "PASSED"),
    ]


def test_reopened_issue_gives_two_episodes(spark):
    """An issue that resolves and then fails again is two episodes for the same key and check."""
    history = _history(
        spark,
        [
            _version(1, [FP_NAME], "run-1", T1, end_at=T2),
            _version(1, [], "run-2", T2, end_at=T3),
            _version(1, [FP_NAME], "run-3", T3, end_at=None),
        ],
    )
    metrics = _metrics(
        spark,
        {
            "run-1": [_entry(NAME_CHECK, FP_NAME)],
            "run-2": [_entry(NAME_CHECK, FP_NAME)],
            "run-3": [_entry(NAME_CHECK, FP_NAME)],
        },
    )

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == _sorted_expected(
        [
            _episode(1, FP_NAME, NAME_CHECK, T1, T2, False, "run-1", "run-2", "PASSED"),
            _episode(1, FP_NAME, NAME_CHECK, T3, None, True, "run-3", None, None),
        ]
    )


def test_rule_changed_closes_episode_with_same_check_name(spark):
    """
    The closing run has the same check name under a new fingerprint, and not the old one: RULE_CHANGED.

    The check name is taken from the run that opened the episode.
    """
    history = _history(
        spark,
        [
            _version(1, [FP_NAME], "run-1", T1, end_at=T2),
            _version(1, [], "run-2", T2, end_at=None),
        ],
    )
    metrics = _metrics(
        spark,
        {
            "run-1": [_entry(NAME_CHECK, FP_NAME)],
            "run-2": [_entry(NAME_CHECK, FP_NAME_CHANGED)],
        },
    )

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == [
        _episode(1, FP_NAME, NAME_CHECK, T1, T2, False, "run-1", "run-2", "RULE_CHANGED"),
    ]


def test_rule_removed_closes_episode_when_check_absent_from_closing_run(spark):
    """The closing run's rule set does not contain the fingerprint or its check name: RULE_REMOVED."""
    history = _history(
        spark,
        [
            _version(1, [FP_NAME], "run-1", T1, end_at=T2),
            _version(1, [], "run-2", T2, end_at=None),
        ],
    )
    metrics = _metrics(
        spark,
        {
            "run-1": [_entry(NAME_CHECK, FP_NAME)],
            "run-2": [_entry(AMOUNT_CHECK, FP_AMOUNT)],
        },
    )

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == [
        _episode(1, FP_NAME, NAME_CHECK, T1, T2, False, "run-1", "run-2", "RULE_REMOVED"),
    ]


def test_deleted_row_closes_episode_without_successor(spark):
    """
    A version closed with no successor means the row was deleted: ROW_DELETED, closed at the delete time.

    A delete closes the current version without writing a tombstone row, so the resolving run is not in the history
    and resolved_run_id is null (the delete time is only in __END_AT).
    """
    history = _history(spark, [_version(1, [FP_NAME], "run-1", T1, end_at=T3)])
    metrics = _metrics(spark, {"run-1": [_entry(NAME_CHECK, FP_NAME)]})

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == [
        _episode(1, FP_NAME, NAME_CHECK, T1, T3, False, "run-1", None, "ROW_DELETED"),
    ]


def test_episodes_are_tracked_per_key(spark):
    """Each key has its own episodes: one key's open issue does not affect another key's resolved issue."""
    history = _history(
        spark,
        [
            _version(1, [FP_NAME], "run-1", T1, end_at=None),
            _version(2, [FP_NAME], "run-1", T1, end_at=T2),
            _version(2, [], "run-2", T2, end_at=None),
        ],
    )
    metrics = _metrics(
        spark,
        {
            "run-1": [_entry(NAME_CHECK, FP_NAME)],
            "run-2": [_entry(NAME_CHECK, FP_NAME)],
        },
    )

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == _sorted_expected(
        [
            _episode(1, FP_NAME, NAME_CHECK, T1, None, True, "run-1", None, None),
            _episode(2, FP_NAME, NAME_CHECK, T1, T2, False, "run-1", "run-2", "PASSED"),
        ]
    )


@pytest.mark.parametrize(
    "keys", [["order.id", "a`b"], ["order id", "_dqx_version_idx"], ["_dqx_start_at", "_dqx_next_run_id"]]
)
def test_literal_composite_keys_and_working_column_names(spark: SparkSession, keys: list[str]) -> None:
    """Literal composite keys stay independent and retain their declared names, including working-column names."""
    schema = StructType([*(StructField(key, IntegerType()) for key in keys), *ISSUE_HISTORY_SCHEMA.fields[1:]])
    history = spark.createDataFrame(
        [
            (1, 10, [FP_NAME], "run-1", T1, (T1,), (T2,)),
            (1, 10, [], "run-2", T2, (T2,), None),
            (1, 20, [FP_NAME], "run-1", T1, (T1,), None),
        ],
        schema,
    )
    metrics = _metrics(spark, {"run-1": [_entry(NAME_CHECK, FP_NAME)], "run-2": [_entry(NAME_CHECK, FP_NAME)]})

    episodes = build_issue_episodes(history, metrics, replace(CONFIG, keys=keys))

    assert episodes.columns[:2] == keys
    assert sorted((row[keys[0]], row[keys[1]], row["resolution_reason"]) for row in _rows(episodes)) == [
        (1, 10, "PASSED"),
        (1, 20, None),
    ]


def test_updated_version_uses_last_writer_run_times(spark: SparkSession) -> None:
    """Updated run references choose last-writer metrics without moving validity boundaries."""
    history = _history(
        spark,
        [
            (1, [FP_NAME], "run-1", T2, (T1,), (T3,)),
            (1, [], "run-2", T4, (T3,), None),
        ],
    )
    metrics = spark.createDataFrame(
        [
            ("run-1", T1, "check_metrics", json.dumps([_entry("old_name", FP_NAME)])),
            ("run-1", T2, "check_metrics", json.dumps([_entry(NAME_CHECK, FP_NAME)])),
            ("run-2", T3, "check_metrics", json.dumps([_entry(NAME_CHECK, FP_NAME)])),
            ("run-2", T4, "check_metrics", json.dumps([_entry(NAME_CHECK, FP_NAME_CHANGED)])),
        ],
        "run_id string, run_time timestamp, metric_name string, metric_value string",
    )

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == [_episode(1, FP_NAME, NAME_CHECK, T1, T3, False, "run-1", "run-2", "RULE_CHANGED")]


def test_missing_closing_metrics_is_rule_removed(spark: SparkSession) -> None:
    """A successor without any metrics resolves the episode as RULE_REMOVED."""
    history = _history(spark, [_version(1, [FP_NAME], "run-1", T1, T2), _version(1, [], "run-2", T2, None)])
    metrics = _metrics(spark, {"run-1": [_entry(NAME_CHECK, FP_NAME)]})

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == [_episode(1, FP_NAME, NAME_CHECK, T1, T2, False, "run-1", "run-2", "RULE_REMOVED")]


def test_equal_starts_order_by_end_with_nulls_last(spark: SparkSession) -> None:
    """A zero-length failed version precedes its current passing successor at the same start time."""
    history = _history(spark, [_version(1, [], "run-2", T1, None), _version(1, [FP_NAME], "run-1", T1, T1)])
    metrics = _metrics(spark, {"run-1": [_entry(NAME_CHECK, FP_NAME)], "run-2": [_entry(NAME_CHECK, FP_NAME)]})

    episodes = build_issue_episodes(history, metrics, CONFIG)

    assert _rows(episodes) == [_episode(1, FP_NAME, NAME_CHECK, T1, T1, False, "run-1", "run-2", "PASSED")]
