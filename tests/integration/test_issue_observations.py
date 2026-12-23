"""
Integration tests for row-level issue observations and the open-key lookup (spec sections 5.1 and 9.1).

Checked DataFrames are produced by running real checks through DQEngine, so the observations are built from the
same result columns a user's run produces. Expected outputs are written against the spec, not the implementation.
"""

import json
from collections.abc import Callable, Sequence
from datetime import datetime

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import IntegerType, StructField

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import SchemaInfo

from databricks.labs.dqx.check_funcs import is_in_range, is_not_null, is_unique
from databricks.labs.dqx.config import ExtraParams, IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.engine import DQEngine
from databricks.labs.dqx.errors import InvalidParameterError
from databricks.labs.dqx.issues.observations import build_issue_observations
from databricks.labs.dqx.issues.open_issues import read_open_issues
from databricks.labs.dqx.metrics_observer import DQMetricsObserver
from databricks.labs.dqx.rule import DQDatasetRule, DQRowRule, DQRule
from databricks.labs.dqx.schema.issue_tracking_schema import build_observation_schema

from tests.constants import TEST_CATALOG
from tests.integration.conftest import ISSUE_HISTORY_SCHEMA


INPUT_SCHEMA = "order_id int, name string, amount int, op string, updated_at int"
MakeIssueTable = Callable[..., str]
OPEN_ISSUES_SCHEMA = "order_id int, failed_fingerprints array<string>"
KEY_FIELD = StructField("order_id", IntegerType(), nullable=True)

# Naive timestamps: they round-trip through Spark unchanged, so collected rows compare equal to the expectations.
T0 = datetime(2025, 1, 1, 8, 0, 0)
T1 = datetime(2025, 1, 1, 9, 0, 0)
T2 = datetime(2025, 1, 1, 10, 0, 0)
T3 = datetime(2025, 1, 1, 11, 0, 0)
RUN_ID = "run-1"

NAME_NOT_NULL: DQRule = DQRowRule(name="name_not_null", check_func=is_not_null, column="name")
AMOUNT_IN_RANGE: DQRule = DQRowRule(
    name="amount_in_range",
    check_func=is_in_range,
    column="amount",
    check_func_kwargs={"min_limit": 0, "max_limit": 100},
)
AMOUNT_WARN: DQRule = DQRowRule(
    name="amount_warn",
    criticality="warn",
    check_func=is_in_range,
    column="amount",
    check_func_kwargs={"min_limit": 0, "max_limit": 50},
)
NAME_WHEN_LARGE: DQRule = DQRowRule(name="name_when_large", check_func=is_not_null, column="name", filter="amount > 50")
ORDER_ID_UNIQUE: DQRule = DQDatasetRule(name="order_id_unique", check_func=is_unique, columns=["order_id"])
# Its column does not exist, so the engine skips it and marks its result as skipped on every row.
MISSING_COLUMN_CHECK: DQRule = DQRowRule(name="missing_column_check", check_func=is_not_null, column="no_such_column")
# Its filter does not resolve, so the engine skips it.
# Its column does not exist, so the engine skips it; its filter resolves but is an integer, not a Boolean predicate.
NON_BOOLEAN_FILTER_CHECK: DQRule = DQRowRule(
    name="non_boolean_filter_check", check_func=is_not_null, column="no_such_column", filter="amount"
)
# Its column does not exist, so the engine skips it; its filter is a valid predicate that raises at run time (ANSI).
RAISING_FILTER_CHECK: DQRule = DQRowRule(
    name="raising_filter_check", check_func=is_not_null, column="no_such_column", filter="1 / (amount - amount) > 0"
)
# A valid check whose filter is a string literal; the engine evaluates it as a Boolean predicate.
STRING_FILTER_CHECK: DQRule = DQRowRule(
    name="name_not_null_string_filter", check_func=is_not_null, column="name", filter="'true'"
)
# A valid check whose filter is always null, so no row is in scope and every row carries the check forward.
NULL_FILTER_CHECK: DQRule = DQRowRule(
    name="name_not_null_null_filter", check_func=is_not_null, column="name", filter="null"
)
# Its filter is unsafe SQL, so the engine skips it.
UNSAFE_FILTER_CHECK: DQRule = DQRowRule(
    name="unsafe_filter_check", check_func=is_not_null, column="name", filter="amount > 0 -- drop table orders"
)
MISSING_FILTER_COLUMN_CHECK: DQRule = DQRowRule(
    name="missing_filter_column_check", check_func=is_not_null, column="name", filter="no_such_column > 0"
)


def _fps(*rules: DQRule) -> list[str]:
    return sorted(rule.rule_fingerprint for rule in rules)


InputRow = tuple[int | None, str | None, int, str | None, int | None]


def _row(
    order_id: int | None, name: str | None, amount: int, operation: str | None = None, updated_at: int | None = None
) -> InputRow:
    return order_id, name, amount, operation, updated_at


def _config(
    *,
    keys: list[str] | None = None,
    observations_config: OutputConfig | None = None,
    history_location: str = f"{TEST_CATALOG}.issues.history",
    apply_as_deletes: str | None = None,
    sequence_by: str | None = None,
    trace_source_rows: bool = False,
    track_warnings: bool = True,
) -> IssueTrackingConfig:
    return IssueTrackingConfig(
        keys=["order_id"] if keys is None else keys,
        observations_config=(
            OutputConfig(location=f"{TEST_CATALOG}.issues.observations")
            if observations_config is None
            else observations_config
        ),
        history_location=history_location,
        apply_as_deletes=apply_as_deletes,
        sequence_by=sequence_by,
        trace_source_rows=trace_source_rows,
        track_warnings=track_warnings,
    )


def _engine(
    ws: WorkspaceClient, spark: SparkSession, extra_params: ExtraParams | None = None, observe: bool = True
) -> DQEngine:
    return DQEngine(
        workspace_client=ws,
        spark=spark,
        observer=DQMetricsObserver(name="issue_tracking_tests") if observe else None,
        extra_params=extra_params,
    )


def _check(engine: DQEngine, spark: SparkSession, rows: list[InputRow], checks: list[DQRule]) -> DataFrame:
    result = engine.apply_checks(spark.createDataFrame(rows, INPUT_SCHEMA), checks)
    # The engine returns the checked DataFrame and its observation when it has an observer, otherwise the DataFrame.
    return result[0] if isinstance(result, tuple) else result


def _open_issues(spark: SparkSession, rows: Sequence[tuple[int, Sequence[str | None]]]) -> DataFrame:
    return spark.createDataFrame(rows, OPEN_ISSUES_SCHEMA)


def _observe(
    checked_df: DataFrame,
    config: IssueTrackingConfig,
    checks: list[DQRule],
    open_issues_df: DataFrame | None = None,
    skipped: frozenset[str] = frozenset(),
    run_id: str = RUN_ID,
    run_time: datetime = T2,
) -> DataFrame:
    return build_issue_observations(
        checked_df,
        config,
        checks,
        open_issues_df,
        run_id,
        run_time,
        skipped_fingerprints=skipped,
    )


def _observation(
    order_id: int, fingerprints: list[str], run_id: str = RUN_ID, run_time: datetime = T2, **extra: object
) -> dict[str, object]:
    return {
        "order_id": order_id,
        "failed_fingerprints": sorted(fingerprints),
        "run_id": run_id,
        "run_time": run_time,
        **extra,
    }


def _sort_key(row: dict[str, object]) -> str:
    return json.dumps(row, sort_keys=True, default=str)


def _rows(df: DataFrame) -> list[dict[str, object]]:
    """Collects rows as dicts (exact column set) in a deterministic order."""
    return sorted((row.asDict(recursive=True) for row in df.collect()), key=_sort_key)


def _sorted_expected(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return sorted(rows, key=_sort_key)


# ---------------------------------------------------------------------------
# build_issue_observations: change-only writes
# ---------------------------------------------------------------------------


def test_first_run_writes_only_failing_keys(ws: WorkspaceClient, spark: SparkSession) -> None:
    """On the first run every failing key is written and clean keys are not."""
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, "alice", 10), _row(2, None, 10), _row(3, "carol", 500), _row(4, None, 500)],
        checks,
    )

    observations = _observe(checked_df, _config(), checks)

    assert _rows(observations) == _sorted_expected(
        [
            _observation(2, _fps(NAME_NOT_NULL)),
            _observation(3, _fps(AMOUNT_IN_RANGE)),
            _observation(4, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)),
        ]
    )


def test_unchanged_failing_keys_are_not_rewritten(ws: WorkspaceClient, spark: SparkSession) -> None:
    """Keys that keep failing the same checks produce no observation."""
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, "alice", 10), _row(2, None, 10), _row(3, "carol", 500), _row(4, None, 500)],
        checks,
    )
    open_issues = _open_issues(
        spark,
        [
            (2, _fps(NAME_NOT_NULL)),
            (3, _fps(AMOUNT_IN_RANGE)),
            (4, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)),
        ],
    )

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == []


def test_additional_and_fewer_failing_checks_are_written(ws: WorkspaceClient, spark: SparkSession) -> None:
    """A key that fails an extra check, or fails fewer checks, is written with its new failed set."""
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(2, None, 500), _row(4, "dan", 500), _row(5, None, 10)],
        checks,
    )
    open_issues = _open_issues(
        spark,
        [
            (2, _fps(NAME_NOT_NULL)),
            (4, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)),
            (5, _fps(NAME_NOT_NULL)),
        ],
    )

    observations = _observe(checked_df, _config(), checks, open_issues)

    # Key 5 is unchanged, so only keys 2 (additional failure) and 4 (fewer failures) are written.
    assert _rows(observations) == _sorted_expected(
        [
            _observation(2, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)),
            _observation(4, _fps(AMOUNT_IN_RANGE)),
        ]
    )


def test_full_resolution_writes_empty_failed_set(ws: WorkspaceClient, spark: SparkSession) -> None:
    """A key that passes every check after failing is written with an empty failed set; clean keys are not."""
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    checked_df = _check(_engine(ws, spark), spark, [_row(1, "alice", 10), _row(2, "bob", 10)], checks)
    open_issues = _open_issues(spark, [(2, _fps(NAME_NOT_NULL))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == [_observation(2, [])]


def test_errors_and_warnings_are_tracked_by_default(ws: WorkspaceClient, spark: SparkSession) -> None:
    """Warning-only failures are tracked alongside error failures."""
    checks = [NAME_NOT_NULL, AMOUNT_WARN]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, "alice", 60), _row(2, None, 10), _row(3, None, 60)],
        checks,
    )

    observations = _observe(checked_df, _config(), checks)

    assert _rows(observations) == _sorted_expected(
        [
            _observation(1, _fps(AMOUNT_WARN)),
            _observation(2, _fps(NAME_NOT_NULL)),
            _observation(3, _fps(NAME_NOT_NULL, AMOUNT_WARN)),
        ]
    )


def test_track_warnings_false_tracks_errors_only(ws: WorkspaceClient, spark: SparkSession) -> None:
    """With track_warnings=False a warning-only failure is not written; error failures still are."""
    checks = [NAME_NOT_NULL, AMOUNT_WARN]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, "alice", 60), _row(2, None, 10), _row(3, None, 60)],
        checks,
    )

    observations = _observe(checked_df, _config(track_warnings=False), checks)

    assert _rows(observations) == _sorted_expected(
        [
            _observation(2, _fps(NAME_NOT_NULL)),
            _observation(3, _fps(NAME_NOT_NULL)),
        ]
    )


def test_dataset_level_checks_are_never_tracked(ws: WorkspaceClient, spark: SparkSession) -> None:
    """A dataset-level failure marks every duplicate, but only row-level fingerprints are ever written."""
    checks = [NAME_NOT_NULL, ORDER_ID_UNIQUE]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, "alice", 10), _row(1, "bob", 10), _row(2, None, 10)],
        checks,
    )

    observations = _observe(checked_df, _config(), checks)

    # Key 1 is duplicated (dataset-level failure) but passes every row-level check, so it is not written.
    assert _rows(observations) == [_observation(2, _fps(NAME_NOT_NULL))]


def test_skipped_check_carries_previous_state_forward(ws: WorkspaceClient, spark: SparkSession) -> None:
    """
    A check the caller reports as skipped keeps its last known state: it neither opens nor closes an issue.

    The check is not applied, so it has no results in checked_df, as when the engine suppresses skipped results.
    """
    checks = [NAME_NOT_NULL, MISSING_COLUMN_CHECK]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, "alice", 10), _row(2, None, 10), _row(3, "carol", 10)],
        [NAME_NOT_NULL],
    )
    open_issues = _open_issues(spark, [(1, _fps(MISSING_COLUMN_CHECK)), (2, _fps(MISSING_COLUMN_CHECK))])

    observations = _observe(checked_df, _config(), checks, open_issues, skipped=frozenset(_fps(MISSING_COLUMN_CHECK)))

    # Key 1 keeps the skipped issue open (no write). Key 2 gains a new failure and keeps the skipped one.
    assert _rows(observations) == [_observation(2, _fps(NAME_NOT_NULL, MISSING_COLUMN_CHECK))]


def test_row_outside_filter_carries_previous_state_forward(ws: WorkspaceClient, spark: SparkSession) -> None:
    """
    A row outside a check's *filter* keeps that check's last known state.

    Key 1 is outside the filter of a check it had open, so the issue stays open and nothing is written.
    Key 2 is inside the filter and now passes, so it is resolved.
    """
    checks = [NAME_NOT_NULL, NAME_WHEN_LARGE]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, "alice", 10), _row(2, "bob", 60), _row(3, None, 60)],
        checks,
    )
    open_issues = _open_issues(spark, [(1, _fps(NAME_WHEN_LARGE)), (2, _fps(NAME_WHEN_LARGE))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == _sorted_expected(
        [
            _observation(2, []),
            _observation(3, _fps(NAME_NOT_NULL, NAME_WHEN_LARGE)),
        ]
    )


def test_engine_skipped_check_carries_previous_state_forward(ws: WorkspaceClient, spark: SparkSession) -> None:
    """
    A check the engine skips (its column is missing) keeps its last known state, without being reported by the caller.

    The engine marks the check's result as skipped on every row; that marker must not look like a pass.
    """
    checks = [NAME_NOT_NULL, MISSING_COLUMN_CHECK]
    checked_df = _check(
        _engine(ws, spark), spark, [_row(1, "alice", 10), _row(2, None, 10), _row(3, "carol", 10)], checks
    )
    open_issues = _open_issues(spark, [(1, _fps(MISSING_COLUMN_CHECK)), (2, _fps(MISSING_COLUMN_CHECK))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    # Key 1 keeps the skipped issue open (no write). Key 2 gains a new failure and keeps the skipped one.
    assert _rows(observations) == [_observation(2, _fps(NAME_NOT_NULL, MISSING_COLUMN_CHECK))]


@pytest.mark.parametrize("suppress_skipped", [False, True])
def test_engine_skipped_check_with_unresolvable_filter_does_not_break_the_run(
    ws: WorkspaceClient, spark: SparkSession, suppress_skipped: bool
) -> None:
    """
    The filter of a skipped check is not compiled, so a filter over a missing column cannot fail the run.

    The check keeps its last known state, also when the engine suppresses skipped results and the caller does not
    report the check as skipped.
    """
    checks = [NAME_NOT_NULL, MISSING_FILTER_COLUMN_CHECK]
    engine = _engine(ws, spark, ExtraParams(suppress_skipped=suppress_skipped))
    checked_df = _check(engine, spark, [_row(1, "alice", 10), _row(2, None, 10)], checks)
    open_issues = _open_issues(spark, [(1, _fps(MISSING_FILTER_COLUMN_CHECK))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == [_observation(2, _fps(NAME_NOT_NULL))]


@pytest.mark.parametrize("suppress_skipped", [False, True])
@pytest.mark.parametrize(
    "skipped_check",
    [NON_BOOLEAN_FILTER_CHECK, UNSAFE_FILTER_CHECK],
    ids=["non_boolean_filter", "unsafe_filter"],
)
def test_engine_skipped_check_with_invalid_filter_is_carried_without_compiling_it(
    ws: WorkspaceClient, spark: SparkSession, skipped_check: DQRule, suppress_skipped: bool
) -> None:
    """
    A check the engine skips, whose filter is not a safe Boolean predicate, keeps its last known state.

    The filter is never compiled: a non-Boolean filter would fail the analysis of the observations, and an unsafe
    one would be rejected. No fingerprints are passed by hand; the decision is taken from the applied checks.
    """
    checks = [NAME_NOT_NULL, skipped_check]
    engine = _engine(ws, spark, ExtraParams(suppress_skipped=suppress_skipped))
    checked_df = _check(engine, spark, [_row(1, "alice", 10), _row(2, None, 10)], checks)
    open_issues = _open_issues(spark, [(1, _fps(skipped_check))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == [_observation(2, _fps(NAME_NOT_NULL))]


@pytest.mark.usefixtures("ansi_mode")
def test_engine_skipped_check_filter_is_not_evaluated_on_skipped_rows(ws: WorkspaceClient, spark: SparkSession) -> None:
    """
    The filter of a check the engine skipped is not evaluated.

    The filter divides by zero, which raises under ANSI mode (enabled here) if it is evaluated; the check is carried
    instead.
    """
    checks = [NAME_NOT_NULL, RAISING_FILTER_CHECK]
    checked_df = _check(_engine(ws, spark), spark, [_row(1, "alice", 10), _row(2, None, 10)], checks)
    open_issues = _open_issues(spark, [(1, _fps(RAISING_FILTER_CHECK))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == [_observation(2, _fps(NAME_NOT_NULL))]


@pytest.mark.usefixtures("ansi_mode")
def test_suppressed_skipped_check_reported_by_the_caller_is_not_evaluated(
    ws: WorkspaceClient, spark: SparkSession
) -> None:
    """With skipped results suppressed, a check the caller reports as skipped is carried and its filter not evaluated."""
    checks = [NAME_NOT_NULL, RAISING_FILTER_CHECK]
    engine = _engine(ws, spark, ExtraParams(suppress_skipped=True))
    checked_df = _check(engine, spark, [_row(1, "alice", 10), _row(2, None, 10)], checks)
    open_issues = _open_issues(spark, [(1, _fps(RAISING_FILTER_CHECK))])

    observations = _observe(checked_df, _config(), checks, open_issues, skipped=frozenset(_fps(RAISING_FILTER_CHECK)))

    assert _rows(observations) == [_observation(2, _fps(NAME_NOT_NULL))]


def test_engine_skipped_check_with_python_udf_filter_is_not_evaluated(
    ws: WorkspaceClient, spark: SparkSession, raising_filter_udf: str
) -> None:
    """
    The filter of a check the engine skipped is not evaluated, even when it calls a Python UDF.

    Spark evaluates Python UDFs outside conditional expressions, so the filter must not be in the plan at all. The
    UDF raises whenever it runs.
    """
    raising_udf_check = DQRowRule(
        name="raising_udf_filter_check",
        check_func=is_not_null,
        column="no_such_column",
        filter=f"{raising_filter_udf}(amount)",
    )
    checks = [NAME_NOT_NULL, raising_udf_check]
    checked_df = _check(_engine(ws, spark), spark, [_row(1, "alice", 10), _row(2, None, 10)], checks)
    open_issues = _open_issues(spark, [(1, _fps(raising_udf_check))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == [_observation(2, _fps(NAME_NOT_NULL))]


@pytest.mark.usefixtures("ansi_mode")
def test_string_filter_is_evaluated_as_a_boolean_predicate_like_the_engine(
    ws: WorkspaceClient, spark: SparkSession
) -> None:
    """
    A string-typed filter that the engine evaluates as a Boolean predicate is evaluated the same way.

    Key 1 failed before and now passes inside the filter, so its issue resolves. Key 2 now fails. The metrics
    observer does not accept a string filter, so the checks are applied without one.
    """
    checks = [STRING_FILTER_CHECK]
    checked_df = _check(_engine(ws, spark, observe=False), spark, [_row(1, "alice", 10), _row(2, None, 10)], checks)
    open_issues = _open_issues(spark, [(1, _fps(STRING_FILTER_CHECK))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == _sorted_expected([_observation(1, []), _observation(2, _fps(STRING_FILTER_CHECK))])


def test_null_filter_carries_previous_state_forward(ws: WorkspaceClient, spark: SparkSession) -> None:
    """
    A filter that is always null excludes every row, so the check keeps its last known state and never fails.

    The metrics observer does not accept a null filter, so the checks are applied without one.
    """
    checks = [NULL_FILTER_CHECK]
    checked_df = _check(_engine(ws, spark, observe=False), spark, [_row(1, "alice", 10), _row(2, None, 10)], checks)
    open_issues = _open_issues(spark, [(1, _fps(NULL_FILTER_CHECK))])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == []


def test_previous_failed_set_in_another_order_with_duplicates_and_nulls_is_not_a_change(
    ws: WorkspaceClient, spark: SparkSession
) -> None:
    """
    The last known set is compared as a set: the same fingerprints unsorted, repeated or with null elements are not
    a change.
    """
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    checked_df = _check(_engine(ws, spark), spark, [_row(1, None, 500)], checks)
    failed = _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)
    open_issues = _open_issues(spark, [(1, [failed[-1], None, *failed, None])])

    observations = _observe(checked_df, _config(), checks, open_issues)

    assert _rows(observations) == []


def test_rows_with_one_null_part_of_a_composite_key_are_dropped(ws: WorkspaceClient, spark: SparkSession) -> None:
    """A row is dropped when any part of a composite key is null, even if the other parts are set."""
    checks = [NAME_NOT_NULL]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, None, 10, operation="A"), _row(2, None, 10, operation=None), _row(None, None, 10, operation="B")],
        checks,
    )

    observations = _observe(checked_df, _config(keys=["order_id", "op"]), checks)

    assert _rows(observations) == [_observation(1, _fps(NAME_NOT_NULL), op="A")]


# ---------------------------------------------------------------------------
# build_issue_observations: deletes, sequencing and collapsing
# ---------------------------------------------------------------------------


def test_delete_written_only_for_open_keys(ws: WorkspaceClient, spark: SparkSession) -> None:
    """A delete record is written for a key with open issues and not for a clean key without any."""
    config = _config(apply_as_deletes="op = 'D'")
    checks = [NAME_NOT_NULL]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [
            _row(1, "alice", 10, operation="D"),
            _row(2, "bob", 10, operation="D"),
            _row(3, None, 10, operation=None),
        ],
        checks,
    )
    open_issues = _open_issues(spark, [(1, _fps(NAME_NOT_NULL))])

    observations = _observe(checked_df, config, checks, open_issues)

    # Key 1's delete record is clean, so its failed set is empty. Key 2 has no open issues, so nothing is written.
    assert _rows(observations) == _sorted_expected(
        [
            _observation(1, [], is_delete=True),
            _observation(3, _fps(NAME_NOT_NULL), is_delete=False),
        ]
    )


def test_is_delete_column_absent_without_apply_as_deletes(ws: WorkspaceClient, spark: SparkSession) -> None:
    """The is_delete column is only part of the observations when apply_as_deletes is configured."""
    checks = [NAME_NOT_NULL]
    checked_df = _check(_engine(ws, spark), spark, [_row(1, None, 10)], checks)

    observations = _observe(checked_df, _config(), checks)

    assert "is_delete" not in observations.columns
    assert _rows(observations) == [_observation(1, _fps(NAME_NOT_NULL))]


def test_sequence_by_compares_records_consecutively_and_writes_only_changes(
    ws: WorkspaceClient, spark: SparkSession
) -> None:
    """
    With sequence_by, records of one key in a batch are ordered by the sequence column and compared consecutively.

    Key 1 fails only at its latest record, so one observation is written. Key 2 alternates fail / pass / fail, so
    every change is written. The sequence column of each written record is kept.
    """
    config = _config(sequence_by="updated_at")
    checks = [NAME_NOT_NULL]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [
            _row(1, None, 10, updated_at=3),
            _row(1, "alice", 10, updated_at=1),
            _row(1, "bob", 10, updated_at=2),
            _row(2, None, 10, updated_at=1),
            _row(2, "carol", 10, updated_at=2),
            _row(2, None, 10, updated_at=3),
        ],
        checks,
    )

    observations = _observe(checked_df, config, checks)

    assert _rows(observations) == _sorted_expected(
        [
            _observation(1, _fps(NAME_NOT_NULL), updated_at=3),
            _observation(2, _fps(NAME_NOT_NULL), updated_at=1),
            _observation(2, [], updated_at=2),
            _observation(2, _fps(NAME_NOT_NULL), updated_at=3),
        ]
    )


def test_sequence_by_out_of_filter_record_after_failing_record_keeps_issue_open(
    ws: WorkspaceClient, spark: SparkSession
) -> None:
    """
    A record outside a check's filter carries the state of the record before it in the same batch.

    Key 1 fails both checks at sequence 1. At sequence 2 it is outside the filter of NAME_WHEN_LARGE and still fails
    NAME_NOT_NULL, so its effective set is unchanged and only the first record is written.
    """
    config = _config(sequence_by="updated_at")
    checks = [NAME_NOT_NULL, NAME_WHEN_LARGE]
    checked_df = _check(
        _engine(ws, spark), spark, [_row(1, None, 60, updated_at=1), _row(1, None, 10, updated_at=2)], checks
    )

    observations = _observe(checked_df, config, checks)

    assert _rows(observations) == [_observation(1, _fps(NAME_NOT_NULL, NAME_WHEN_LARGE), updated_at=1)]


def test_sequence_by_records_with_the_same_sequence_are_collapsed(ws: WorkspaceClient, spark: SparkSession) -> None:
    """
    Records of one key with the same sequence value cannot be ordered, so they are collapsed into one record.

    One observation is written per key and sequence value, failing every check any of the tied records fails.
    """
    config = _config(sequence_by="updated_at")
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, None, 10, updated_at=1), _row(1, "alice", 500, updated_at=1), _row(1, "alice", 10, updated_at=2)],
        checks,
    )

    observations = _observe(checked_df, config, checks)

    assert _rows(observations) == _sorted_expected(
        [
            _observation(1, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE), updated_at=1),
            _observation(1, [], updated_at=2),
        ]
    )


def test_sequence_by_ties_with_mixed_deletes_and_null_sequence_are_collapsed(
    ws: WorkspaceClient, spark: SparkSession
) -> None:
    """
    Tied records are collapsed also when some are deletes, or when the sequence value is null.

    Key 1 has a delete and a failing record at sequence 1: not all are deletes, so one non-delete observation is
    written. Key 2 has only deletes at sequence 1 and open issues, so one delete is written. Key 3 has two records
    with a null sequence, collapsed into one observation failing both checks.
    """
    config = _config(sequence_by="updated_at", apply_as_deletes="op = 'D'")
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [
            _row(1, "alice", 10, operation="D", updated_at=1),
            _row(1, "alice", 500, operation=None, updated_at=1),
            _row(2, "bob", 10, operation="D", updated_at=1),
            _row(2, None, 10, operation="D", updated_at=1),
            _row(3, None, 10, updated_at=None),
            _row(3, "carol", 500, updated_at=None),
        ],
        checks,
    )
    open_issues = _open_issues(spark, [(2, _fps(NAME_NOT_NULL))])

    observations = _observe(checked_df, config, checks, open_issues)

    assert _rows(observations) == _sorted_expected(
        [
            _observation(1, _fps(AMOUNT_IN_RANGE), is_delete=False, updated_at=1),
            _observation(2, [], is_delete=True, updated_at=1),
            _observation(3, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE), is_delete=False, updated_at=None),
        ]
    )


def test_without_sequence_by_any_failing_record_fails_the_key(ws: WorkspaceClient, spark: SparkSession) -> None:
    """Without sequence_by, several records of one key collapse to one: the key fails every check any record fails."""
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    checked_df = _check(
        _engine(ws, spark),
        spark,
        [_row(1, "x", 500), _row(1, None, 50), _row(2, "b", 50), _row(2, "c", 10)],
        checks,
    )

    observations = _observe(checked_df, _config(), checks)

    assert _rows(observations) == [_observation(1, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE))]


def test_trace_source_rows_is_rejected(ws: WorkspaceClient, spark: SparkSession) -> None:
    """trace_source_rows=True is not supported yet and is rejected rather than silently ignored."""
    checks = [NAME_NOT_NULL]
    checked_df = _check(_engine(ws, spark), spark, [_row(1, None, 10)], checks)

    with pytest.raises(InvalidParameterError):
        _observe(checked_df, _config(trace_source_rows=True), checks)


def test_chained_runs_feed_previous_observations_into_next_open_set(ws: WorkspaceClient, spark: SparkSession) -> None:
    """Each run's observations become the open set of the next run; the key opens, grows, then shrinks."""
    checks = [NAME_NOT_NULL, AMOUNT_IN_RANGE]
    engine = _engine(ws, spark)
    config = _config()

    run_1 = _observe(
        _check(engine, spark, [_row(1, None, 10)], checks),
        config,
        checks,
        run_id="run-1",
        run_time=T1,
    )
    run_2 = _observe(
        _check(engine, spark, [_row(1, None, 500)], checks),
        config,
        checks,
        open_issues_df=run_1.select("order_id", "failed_fingerprints"),
        run_id="run-2",
        run_time=T2,
    )
    run_3 = _observe(
        _check(engine, spark, [_row(1, "x", 500)], checks),
        config,
        checks,
        open_issues_df=run_2.select("order_id", "failed_fingerprints"),
        run_id="run-3",
        run_time=T3,
    )

    assert _rows(run_1) == [_observation(1, _fps(NAME_NOT_NULL), run_id="run-1", run_time=T1)]
    assert _rows(run_2) == [
        _observation(1, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE), run_id="run-2", run_time=T2),
    ]
    assert _rows(run_3) == [_observation(1, _fps(AMOUNT_IN_RANGE), run_id="run-3", run_time=T3)]


# ---------------------------------------------------------------------------
# read_open_issues: open-key lookup
# ---------------------------------------------------------------------------


HistoryRow = tuple[int, list[str], str, datetime, tuple[datetime], tuple[datetime] | None]


def _history_row(
    order_id: int, fingerprints: list[str], run_id: str, run_time: datetime, end_at: datetime | None
) -> HistoryRow:
    """
    A history version written by *run_id*. AUTO CDC sequences by struct(run_time), so __START_AT and __END_AT are
    structs; __END_AT is null while the version is current.
    """
    end_struct = None if end_at is None else (end_at,)
    return order_id, sorted(fingerprints), run_id, run_time, (run_time,), end_struct


def _open_row(order_id: int, failed_fingerprints: list[str]) -> dict[str, object]:
    return {"order_id": order_id, "failed_fingerprints": sorted(failed_fingerprints)}


def test_read_open_issues_returns_none_when_no_table_exists(
    make_schema: Callable[..., SchemaInfo], spark: SparkSession
) -> None:
    """Without an observations table or a history table there is no open set."""
    schema = make_schema(catalog_name=TEST_CATALOG)
    config = _config(
        observations_config=OutputConfig(location=f"{TEST_CATALOG}.{schema.name}.missing_observations"),
        history_location=f"{TEST_CATALOG}.{schema.name}.missing_history",
    )

    assert read_open_issues(spark, config) is None


def test_read_open_issues_from_observations_only(
    make_issue_table: MakeIssueTable, missing_table_name: str, spark: SparkSession
) -> None:
    """Without a history table the latest observation per key is the open set; resolved keys are excluded."""
    observations_schema = build_observation_schema(key_fields=[KEY_FIELD])
    observations = make_issue_table(
        df=spark.createDataFrame(
            [
                (1, sorted(_fps(NAME_NOT_NULL)), "run-1", T1),
                (1, [], "run-2", T2),
                (2, sorted(_fps(AMOUNT_IN_RANGE)), "run-1", T1),
                (3, sorted(_fps(NAME_NOT_NULL)), "run-1", T1),
                (3, sorted(_fps(AMOUNT_IN_RANGE)), "run-2", T2),
            ],
            schema=observations_schema,
        )
    )
    config = _config(observations_config=OutputConfig(location=observations), history_location=missing_table_name)

    open_issues = read_open_issues(spark, config)

    assert open_issues is not None
    assert _rows(open_issues) == _sorted_expected(
        [
            _open_row(2, _fps(AMOUNT_IN_RANGE)),
            _open_row(3, _fps(AMOUNT_IN_RANGE)),
        ]
    )


def test_read_open_issues_from_history_only(
    make_issue_table: MakeIssueTable, missing_table_name: str, spark: SparkSession
) -> None:
    """Only current versions with a non-empty failed set are open; closed versions and empty sets are excluded."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _history_row(1, _fps(NAME_NOT_NULL), "run-1", T1, end_at=T2),
                _history_row(1, [], "run-2", T2, end_at=None),
                _history_row(2, _fps(AMOUNT_IN_RANGE), "run-1", T1, end_at=T3),
                _history_row(2, _fps(AMOUNT_IN_RANGE, NAME_NOT_NULL), "run-3", T3, end_at=None),
                _history_row(3, _fps(NAME_NOT_NULL), "run-1", T1, end_at=None),
                _history_row(4, [], "run-1", T1, end_at=None),
            ],
            schema=ISSUE_HISTORY_SCHEMA,
        )
    )
    config = _config(observations_config=OutputConfig(location=missing_table_name), history_location=history)

    open_issues = read_open_issues(spark, config)

    assert open_issues is not None
    assert _rows(open_issues) == _sorted_expected(
        [
            _open_row(2, _fps(AMOUNT_IN_RANGE, NAME_NOT_NULL)),
            _open_row(3, _fps(NAME_NOT_NULL)),
        ]
    )


def test_read_open_issues_overlays_observations_above_history_watermark(
    make_issue_table: MakeIssueTable, spark: SparkSession
) -> None:
    """
    Observations newer than the history watermark (max run_time) take precedence over the history.

    Key 1 fails a different set (overlay wins). Key 2 resolves (empty set) and key 4 is deleted, so both are
    excluded. Key 3 has an observation older than the watermark, which was already processed, so history wins.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _history_row(1, _fps(NAME_NOT_NULL), "run-1", T1, end_at=None),
                _history_row(2, _fps(AMOUNT_IN_RANGE), "run-1", T1, end_at=None),
                _history_row(3, _fps(NAME_NOT_NULL), "run-1", T1, end_at=None),
                _history_row(4, _fps(NAME_NOT_NULL), "run-1", T1, end_at=None),
            ],
            schema=ISSUE_HISTORY_SCHEMA,
        )
    )
    observations = make_issue_table(
        df=spark.createDataFrame(
            [
                (1, sorted(_fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)), "run-2", T2, False),
                (2, [], "run-2", T2, False),
                (3, [], "run-0", T0, False),
                (4, [], "run-2", T2, True),
            ],
            schema=build_observation_schema(key_fields=[KEY_FIELD], include_delete=True),
        )
    )
    config = _config(
        observations_config=OutputConfig(location=observations),
        history_location=history,
        apply_as_deletes="op = 'D'",
    )

    open_issues = read_open_issues(spark, config)

    assert open_issues is not None
    assert _rows(open_issues) == _sorted_expected(
        [
            _open_row(1, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)),
            _open_row(3, _fps(NAME_NOT_NULL)),
        ]
    )


def test_read_open_issues_overlays_observations_exactly_at_the_watermark(
    make_issue_table: MakeIssueTable, spark: SparkSession
) -> None:
    """
    An observation whose run_time equals the history watermark still takes precedence over the history.

    The watermark is T1. Key 1's resolving observation at T1 overlays the history, so key 1 is no longer open.
    Key 2's observation at T0 is below the watermark and is ignored, so key 2 stays open.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _history_row(1, _fps(NAME_NOT_NULL), "run-1", T1, end_at=None),
                _history_row(2, _fps(AMOUNT_IN_RANGE), "run-1", T1, end_at=None),
            ],
            schema=ISSUE_HISTORY_SCHEMA,
        )
    )
    observations = make_issue_table(
        df=spark.createDataFrame(
            [(1, [], "run-2", T1), (2, [], "run-0", T0)],
            schema=build_observation_schema(key_fields=[KEY_FIELD]),
        )
    )
    config = _config(observations_config=OutputConfig(location=observations), history_location=history)

    open_issues = read_open_issues(spark, config)

    assert open_issues is not None
    assert _rows(open_issues) == [_open_row(2, _fps(AMOUNT_IN_RANGE))]


def test_read_open_issues_watermark_includes_processed_deletes(
    make_issue_table: MakeIssueTable, missing_table_name: str, spark: SparkSession
) -> None:
    """
    The processing watermark is the greatest run_time in the history, including __END_AT of closed versions.

    Key 1 was deleted at T2 and has no successor, which advances the watermark to T2. Key 2's observation at 09:30 is
    below that watermark, so it counts as processed and is ignored. Without the delete in the watermark (T1), it would
    overlay the history and resolve key 2. Key 4 is observed above the watermark and is taken from the observations.
    """
    history = make_issue_table(
        df=spark.createDataFrame(
            [
                _history_row(1, _fps(NAME_NOT_NULL), "run-1", T1, end_at=T2),
                _history_row(2, _fps(AMOUNT_IN_RANGE), "run-1", T1, end_at=None),
            ],
            schema=ISSUE_HISTORY_SCHEMA,
        )
    )
    observations = make_issue_table(
        df=spark.createDataFrame(
            [
                (2, [], "run-3", datetime(2025, 1, 1, 9, 30, 0)),
                (4, sorted(_fps(NAME_NOT_NULL)), "run-3", T3),
            ],
            schema=build_observation_schema(key_fields=[KEY_FIELD]),
        )
    )
    config = _config(observations_config=OutputConfig(location=observations), history_location=history)

    open_issues = read_open_issues(spark, config)

    assert open_issues is not None
    assert _rows(open_issues) == _sorted_expected(
        [
            _open_row(2, _fps(AMOUNT_IN_RANGE)),
            _open_row(4, _fps(NAME_NOT_NULL)),
        ]
    )


@pytest.mark.parametrize("key", ["_observation_rank", "_history_watermark"])
def test_read_open_issues_accepts_keys_named_like_its_temporary_columns(
    make_issue_table: MakeIssueTable, spark: SparkSession, key: str
) -> None:
    """A key column named like one of the lookup's temporary columns is read like any other key."""
    history = make_issue_table(
        df=spark.createDataFrame(
            [_history_row(1, _fps(NAME_NOT_NULL), "run-1", T1, end_at=None)], schema=ISSUE_HISTORY_SCHEMA
        ).withColumnRenamed("order_id", key)
    )
    observations = make_issue_table(
        df=spark.createDataFrame(
            [
                (1, sorted(_fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)), "run-2", T2),
                (2, sorted(_fps(AMOUNT_IN_RANGE)), "run-2", T2),
            ],
            schema=build_observation_schema(key_fields=[KEY_FIELD]),
        ).withColumnRenamed("order_id", key)
    )
    config = _config(keys=[key], observations_config=OutputConfig(location=observations), history_location=history)

    open_issues = read_open_issues(spark, config)

    assert open_issues is not None
    assert _rows(open_issues) == _sorted_expected(
        [
            {key: 1, "failed_fingerprints": _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)},
            {key: 2, "failed_fingerprints": _fps(AMOUNT_IN_RANGE)},
        ]
    )


def test_read_open_issues_combines_observations_tied_on_run_time_and_sequence(
    make_issue_table: MakeIssueTable, missing_table_name: str, spark: SparkSession
) -> None:
    """
    Latest observations of a key that tie on run_time and sequence are combined, not picked arbitrarily.

    Key 1 has two observations at (T2, 5) from different runs, so its open set is the union of both. The older
    observation at (T2, 4) is superseded.
    """
    observations = make_issue_table(
        df=spark.createDataFrame(
            [
                (1, sorted(_fps(AMOUNT_WARN)), "run-1", T2, 4),
                (1, sorted(_fps(NAME_NOT_NULL)), "run-2", T2, 5),
                (1, sorted(_fps(AMOUNT_IN_RANGE)), "run-3", T2, 5),
            ],
            schema=build_observation_schema(
                key_fields=[KEY_FIELD], sequence_field=StructField("updated_at", IntegerType())
            ),
        )
    )
    config = _config(
        observations_config=OutputConfig(location=observations),
        history_location=missing_table_name,
        sequence_by="updated_at",
    )

    open_issues = read_open_issues(spark, config)

    assert open_issues is not None
    assert _rows(open_issues) == [_open_row(1, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE))]


def test_read_open_issues_combines_ties_with_mixed_deletes_and_null_sequence(
    make_issue_table: MakeIssueTable, missing_table_name: str, spark: SparkSession
) -> None:
    """
    Tied latest observations are combined also when some are deletes, or when the sequence value is null.

    Key 1 ties a failing observation with a delete: not all are deletes, so it stays open. Key 2 ties two deletes, so
    it is not open. Key 3's null sequence sorts before sequence 3, so the observation at 3 is the latest. Key 4 ties
    two observations with a null sequence, so its open set is their union.
    """
    observations = make_issue_table(
        df=spark.createDataFrame(
            [
                (1, sorted(_fps(NAME_NOT_NULL)), "run-1", T2, False, 5),
                (1, [], "run-2", T2, True, 5),
                (2, [], "run-1", T2, True, 5),
                (2, [], "run-2", T2, True, 5),
                (3, sorted(_fps(NAME_NOT_NULL)), "run-1", T2, False, None),
                (3, sorted(_fps(AMOUNT_IN_RANGE)), "run-2", T2, False, 3),
                (4, sorted(_fps(NAME_NOT_NULL)), "run-1", T2, False, None),
                (4, sorted(_fps(AMOUNT_IN_RANGE)), "run-2", T2, False, None),
            ],
            schema=build_observation_schema(
                key_fields=[KEY_FIELD],
                sequence_field=StructField("updated_at", IntegerType()),
                include_delete=True,
            ),
        )
    )
    config = _config(
        observations_config=OutputConfig(location=observations),
        history_location=missing_table_name,
        sequence_by="updated_at",
        apply_as_deletes="op = 'D'",
    )

    open_issues = read_open_issues(spark, config)

    assert open_issues is not None
    assert _rows(open_issues) == _sorted_expected(
        [
            _open_row(1, _fps(NAME_NOT_NULL)),
            _open_row(3, _fps(AMOUNT_IN_RANGE)),
            _open_row(4, _fps(NAME_NOT_NULL, AMOUNT_IN_RANGE)),
        ]
    )
