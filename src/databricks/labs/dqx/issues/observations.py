"""Pure functions that build change-only issue observations from a checked DataFrame (spec section 5.1)."""

from datetime import datetime
from functools import reduce

import pyspark.sql.functions as F
from pyspark.errors import AnalysisException
from pyspark.sql import Column, DataFrame
from pyspark.sql.types import BooleanType, DataType, NullType, StructType

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.errors import InvalidParameterError
from databricks.labs.dqx.reporting_columns import DefaultColumnNames
from databricks.labs.dqx.rule import DQRowRule, DQRule
from databricks.labs.dqx.schema.issue_tracking_schema import (
    FAILED_FINGERPRINTS_COLUMN,
    IS_DELETE_COLUMN,
    RUN_ID_COLUMN,
    RUN_TIME_COLUMN,
)
from databricks.labs.dqx.sql_utils import is_sql_query_safe, quote_column_name
from databricks.labs.dqx.utils import safe_filter_expr

_STRING_ARRAY_TYPE = "array<string>"
_KEY_PREFIX = "_key_"
_FAILED_COLUMN = "_failed"
_CARRY_COLUMN = "_carry"
_CARRIES_COLUMN = "_carries"
_IS_DELETE_COLUMN = "_is_delete"
_SEQUENCE_COLUMN = "_sequence"
_LAST_COLUMN = "_last_failed"
_EFFECTIVE_COLUMN = "_effective"
_RECORDS_COLUMN = "_records"
_STATES_COLUMN = "_states"
_CHANGES_COLUMN = "_changes"


def build_issue_observations(
    checked_df: DataFrame,
    config: IssueTrackingConfig,
    checks: list[DQRule],
    open_issues_df: DataFrame | None,
    run_id: str,
    run_time: datetime,
    skipped_fingerprints: frozenset[str] = frozenset(),
    errors_column: str = DefaultColumnNames.ERRORS.value,
    warnings_column: str = DefaultColumnNames.WARNINGS.value,
) -> DataFrame:
    """
    Builds the issue observations to append for one run (or one micro-batch).

    An observation is produced only for a key whose effective failed set differs from its last known failed set.
    The effective failed set is this run's failing row-level fingerprints, plus the last known fingerprints of
    checks that were skipped in this run or whose *filter* excludes the row (those carry their previous state
    forward). Deletes are produced only for keys with open issues.

    A check counts as skipped when it is in *skipped_fingerprints*, when the engine marked its result as skipped
    in the row's result columns, or when its *filter* is unsafe or does not analyse as a Boolean predicate over
    *checked_df*. A filter is compiled only if it is safe and analyses as a Boolean predicate, and it is never
    evaluated for a row whose results carry the engine's skip marker for that check. So the filter of a skipped
    check cannot fail the analysis of the observations, and cannot raise at run time on a row the engine skipped.
    When the engine suppresses skipped results (no markers), pass the skipped checks in *skipped_fingerprints* so
    their filters are not compiled at all.

    Checking the filters costs one schema analysis (an RPC on Spark Connect) when a check has a filter, and one
    more per safe filter when they do not all analyse together.

    With *sequence_by*, records of one key with the same sequence value cannot be ordered, so they are collapsed
    the same way as all records of a key without *sequence_by* (see below).

    Rows whose key columns contain a null are dropped, because a null key cannot identify a row. No warning is
    logged for them, since counting the dropped rows would need an action on the DataFrame.

    Without *sequence_by*, all records of a key in the batch are collected together, so the memory needed for a very
    hot key within a single batch is bounded by executor memory.

    Args:
        checked_df: DataFrame returned by *apply_checks* (before any valid / quarantine split).
        config: Issue tracking configuration.
        checks: The checks applied to produce *checked_df*. Dataset-level checks are ignored.
        open_issues_df: Last known failed set per open key, as returned by *read_open_issues*: the key columns
            and *failed_fingerprints*. None when nothing is open yet.
        run_id: Run identifier, the same as in the summary metrics table.
        run_time: Run timestamp used for every observation of this run.
        skipped_fingerprints: Rule fingerprints of checks skipped in this run, in addition to those the engine
            marked as skipped in the result columns. Their filters are never compiled. Needed when the engine
            suppresses skipped results.
        errors_column: Name of the errors result column.
        warnings_column: Name of the warnings result column.

    Returns:
        The observations, with the columns of *build_observation_schema*.

    Raises:
        InvalidConfigError: If *config* is no longer valid, e.g. its keys were emptied after construction.
        InvalidParameterError: If *trace_source_rows* is set, which is not supported yet.
        UnsafeSqlQueryError: If *apply_as_deletes* is unsafe.
    """
    config.validate()
    if config.trace_source_rows:
        raise InvalidParameterError("Source-row tracing (trace_source_rows) is not supported yet for issue tracking.")

    row_checks = [check for check in checks if isinstance(check, DQRowRule)]
    tracked = frozenset(check.rule_fingerprint for check in row_checks)
    candidate_filters = [
        (check.rule_fingerprint, check.effective_filter)
        for check in row_checks
        if check.effective_filter and check.rule_fingerprint not in skipped_fingerprints
    ]
    invalid = _invalid_filters(checked_df, candidate_filters)
    tracked_skipped = frozenset(fingerprint for fingerprint in skipped_fingerprints if fingerprint in tracked)
    tracked_skipped |= invalid
    filtered_checks = [
        (fingerprint, filter_expr) for fingerprint, filter_expr in candidate_filters if fingerprint not in invalid
    ]

    keys_not_null = reduce(
        lambda left, right: left & right, [F.col(quote_column_name(k)).isNotNull() for k in config.keys]
    )
    prepared = checked_df.where(keys_not_null).select(
        *key_columns(config.keys),
        *_row_expressions(
            errors_column=errors_column,
            warnings_column=warnings_column,
            track_warnings=config.track_warnings,
            tracked=tracked,
            skipped=tracked_skipped,
            filtered_checks=filtered_checks,
            apply_as_deletes=config.apply_as_deletes,
            sequence_by=config.sequence_by,
        ),
    )

    if config.sequence_by is None:
        changes = _changes_without_sequence(prepared, config.keys, open_issues_df)
    else:
        changes = _changes_with_sequence(prepared, config.keys, open_issues_df)

    return _project_observations(changes, config, run_id, run_time)


def key_columns(keys: list[str]) -> list[Column]:
    """Selects the declared key columns under internal names, so that any column name is safe to resolve."""
    return [F.col(quote_column_name(key)).alias(internal_key_name(index)) for index, key in enumerate(keys)]


def internal_key_name(index: int) -> str:
    """Internal name of the key column at *index*."""
    return f"{_KEY_PREFIX}{index}"


def internal_key_names(keys: list[str]) -> list[str]:
    """Internal names of the key columns, in declaration order."""
    return [internal_key_name(index) for index in range(len(keys))]


def original_key_columns(keys: list[str]) -> list[Column]:
    """Restores the declared names of the key columns, from their internal names."""
    return [F.col(internal_key_name(index)).alias(key) for index, key in enumerate(keys)]


def _empty_fingerprints() -> Column:
    return F.array().cast(_STRING_ARRAY_TYPE)


def _string_array(values: list[str]) -> Column:
    if not values:
        return _empty_fingerprints()
    return F.array(*[F.lit(value) for value in values])


def _row_expressions(
    errors_column: str,
    warnings_column: str,
    track_warnings: bool,
    tracked: frozenset[str],
    skipped: frozenset[str],
    filtered_checks: list[tuple[str, str]],
    apply_as_deletes: str | None,
    sequence_by: str | None,
) -> list[Column]:
    """Per-row columns: failing fingerprints, carried fingerprints, the delete flag and the sequence value.

    The carried fingerprints are the *skipped* checks, the checks the engine marked as skipped in the row's results,
    and the *filtered_checks* whose filter excludes the row.
    """
    result_columns = [F.col(errors_column)]
    if track_warnings:
        result_columns.append(F.col(warnings_column))
    failed = F.array_sort(
        F.array_distinct(F.concat(*[_result_fingerprints_of(results, tracked, False) for results in result_columns]))
    )
    engine_skipped = F.concat(*[_result_fingerprints_of(results, tracked, True) for results in result_columns])
    carry = _carry_fingerprints(skipped, filtered_checks, engine_skipped)
    carried = F.array_sort(F.array_distinct(F.concat(carry, engine_skipped)))

    expressions = [failed.alias(_FAILED_COLUMN), carried.alias(_CARRY_COLUMN)]
    if apply_as_deletes is None:
        expressions.append(F.lit(False).alias(_IS_DELETE_COLUMN))
    else:
        expressions.append(F.coalesce(safe_filter_expr(apply_as_deletes), F.lit(False)).alias(_IS_DELETE_COLUMN))
    if sequence_by is not None:
        expressions.append(F.col(quote_column_name(sequence_by)).alias(_SEQUENCE_COLUMN))
    return expressions


def _result_fingerprints_of(results: Column, tracked: frozenset[str], skipped: bool) -> Column:
    """Fingerprints of the result items of tracked row-level checks, either the skipped or the non-skipped ones."""
    tracked_array = _string_array(sorted(tracked))
    matching = F.filter(results, lambda item: F.coalesce(item["skipped"], F.lit(False)) == F.lit(skipped))
    fingerprints = F.transform(matching, lambda item: item["rule_fingerprint"])
    tracked_only = F.filter(fingerprints, lambda fingerprint: F.array_contains(tracked_array, fingerprint))
    return F.coalesce(tracked_only, _empty_fingerprints())


def _invalid_filters(df: DataFrame, filtered_checks: list[tuple[str, str]]) -> frozenset[str]:
    """Fingerprints of the checks whose filter is unsafe, or does not analyse as a Boolean predicate over *df*.

    The engine skips a check with an unsafe or unresolvable filter, and compiling a filter that is not a Boolean
    predicate would fail the analysis of the observations. The safe filters are analysed together first, so the
    common case costs one schema analysis (an RPC on Spark Connect). If that fails, each safe filter is analysed
    on its own, one more analysis per safe filter.
    """
    unsafe = frozenset(
        fingerprint for fingerprint, filter_expr in filtered_checks if not is_sql_query_safe(filter_expr)
    )
    safe = [(fingerprint, filter_expr) for fingerprint, filter_expr in filtered_checks if fingerprint not in unsafe]
    if not safe:
        return unsafe
    types = _analysed_types(df, [filter_expr for _, filter_expr in safe])
    if types is None:
        per_filter = [_analysed_types(df, [filter_expr]) for _, filter_expr in safe]
        types = [None if analysed is None else analysed[0] for analysed in per_filter]
    return unsafe | frozenset(
        fingerprint
        for (fingerprint, _), data_type in zip(safe, types)
        if not isinstance(data_type, (BooleanType, NullType))
    )


def _analysed_types(df: DataFrame, expressions: list[str]) -> list[DataType | None] | None:
    """Returns the data types of *expressions* analysed over *df*, or None if they do not all analyse.

    No Spark action is run. The expressions are wrapped in one struct so that one cannot resolve against the alias
    of another.
    """
    try:
        schema = df.select(
            F.struct(*[F.expr(expression).alias(f"_{index}") for index, expression in enumerate(expressions)])
        ).schema
    except AnalysisException:
        return None
    analysed = schema.fields[0].dataType
    if not isinstance(analysed, StructType):
        return None
    return [field.dataType for field in analysed.fields]


def _carry_fingerprints(
    skipped: frozenset[str], filtered_checks: list[tuple[str, str]], engine_skipped: Column
) -> Column:
    """Fingerprints whose previous state is carried forward for a row: skipped checks and filtered-out checks.

    A filter is evaluated only when the row's results do not carry the engine's skip marker for its check, so the
    filter of a check the engine skipped is never evaluated, e.g. cannot raise an ANSI error.
    """
    terms = [F.lit(fingerprint) for fingerprint in sorted(skipped)]
    terms.extend(
        F.when(F.array_contains(engine_skipped, F.lit(fingerprint)), F.lit(fingerprint)).when(
            ~F.coalesce(safe_filter_expr(filter_expr), F.lit(False)), F.lit(fingerprint)
        )
        for fingerprint, filter_expr in filtered_checks
    )
    if not terms:
        return _empty_fingerprints()
    return F.array_compact(F.array(*terms))


def _next_state(previous: Column, failed: Column, carry: Column, is_delete: Column) -> Column:
    """Effective failed set after a record: failing fingerprints plus carried ones still open; empty after a delete."""
    open_set = F.array_sort(F.array_distinct(F.concat(failed, F.array_intersect(previous, carry))))
    return F.when(is_delete, _empty_fingerprints()).otherwise(open_set)


def _intersect_all(carries: Column) -> Column:
    """Intersection of the carry arrays of a key's records: a check is carried only if no record evaluated it."""
    return F.aggregate(
        F.slice(carries, 2, F.size(carries) - 1),
        F.element_at(carries, 1),
        F.array_intersect,
    )


def _with_last_state(df: DataFrame, keys: list[str], open_issues_df: DataFrame | None) -> DataFrame:
    """Adds the last known failed set of each key, sorted and distinct; empty when the key has no open issues.

    The last known set is normalised like the effective set, so that the same fingerprints in another order or
    with duplicates do not count as a change.
    """
    if open_issues_df is None:
        return df.withColumn(_LAST_COLUMN, _empty_fingerprints())
    last = open_issues_df.select(*key_columns(keys), F.col(FAILED_FINGERPRINTS_COLUMN).alias(_LAST_COLUMN))
    joined = df.join(last, on=internal_key_names(keys), how="left")
    normalised = F.array_sort(F.array_distinct(F.array_compact(F.coalesce(F.col(_LAST_COLUMN), _empty_fingerprints()))))
    return joined.withColumn(_LAST_COLUMN, normalised)


def _collapse(prepared: DataFrame, group_columns: list[str]) -> DataFrame:
    """Collapses the records of each group to one record.

    The group fails a check if any of its records fails it. A check is carried forward only if every record carries
    it. The group is a delete only if all of its records are deletes.
    """
    collapsed = prepared.groupBy(*group_columns).agg(
        F.array_sort(F.array_distinct(F.flatten(F.collect_list(_FAILED_COLUMN)))).alias(_FAILED_COLUMN),
        F.collect_list(_CARRY_COLUMN).alias(_CARRIES_COLUMN),
        F.min(_IS_DELETE_COLUMN).alias(_IS_DELETE_COLUMN),
    )
    return collapsed.withColumn(_CARRY_COLUMN, _intersect_all(F.col(_CARRIES_COLUMN))).drop(_CARRIES_COLUMN)


def _changes_without_sequence(prepared: DataFrame, keys: list[str], open_issues_df: DataFrame | None) -> DataFrame:
    """Collapses the records of each key (see *_collapse*), then keeps the keys whose effective set changed."""
    carried = _collapse(prepared, internal_key_names(keys))
    with_last = _with_last_state(carried, keys, open_issues_df)
    effective = with_last.withColumn(
        _EFFECTIVE_COLUMN,
        _next_state(F.col(_LAST_COLUMN), F.col(_FAILED_COLUMN), F.col(_CARRY_COLUMN), F.col(_IS_DELETE_COLUMN)),
    )
    return effective.where(F.col(_EFFECTIVE_COLUMN) != F.col(_LAST_COLUMN))


def _changes_with_sequence(prepared: DataFrame, keys: list[str], open_issues_df: DataFrame | None) -> DataFrame:
    """Orders the records of each key by sequence and keeps the ones that change the failed set.

    Each record is compared with the effective set of the record before it (the first one with the last known set),
    so a skipped or filtered-out check carries the state produced by the preceding record. Records of a key with the
    same sequence value are collapsed first (see *_collapse*), so the order of the records is fully determined and
    at most one observation is written per key and sequence value.
    """
    prepared = _collapse(prepared, [*internal_key_names(keys), _SEQUENCE_COLUMN])
    record = F.struct(
        F.col(_SEQUENCE_COLUMN).alias("sequence"),
        F.col(_FAILED_COLUMN).alias("failed"),
        F.col(_CARRY_COLUMN).alias("carry"),
        F.col(_IS_DELETE_COLUMN).alias("is_delete"),
    )
    grouped = prepared.groupBy(*internal_key_names(keys)).agg(
        F.sort_array(F.collect_list(record)).alias(_RECORDS_COLUMN)
    )
    with_last = _with_last_state(grouped, keys, open_issues_df)

    # Fold over the ordered records. The accumulator starts with the last known set and gains one state per record,
    # so element i of the states is the set after record i (and element i - 1 the set before it).
    states = with_last.withColumn(
        _STATES_COLUMN,
        F.aggregate(
            F.col(_RECORDS_COLUMN),
            F.array(F.col(_LAST_COLUMN)),
            lambda acc, rec: F.concat(
                acc,
                F.array(_next_state(F.element_at(acc, -1), rec["failed"], rec["carry"], rec["is_delete"])),
            ),
        ),
    )
    paired = states.withColumn(
        _CHANGES_COLUMN,
        F.transform(
            F.sequence(F.lit(1), F.size(F.col(_RECORDS_COLUMN))),
            lambda index: F.struct(
                F.element_at(F.col(_RECORDS_COLUMN), index).alias("record"),
                F.element_at(F.col(_STATES_COLUMN), index).alias("previous"),
                F.element_at(F.col(_STATES_COLUMN), index + 1).alias("current"),
            ),
        ),
    )
    changed = paired.withColumn(
        _CHANGES_COLUMN,
        F.filter(F.col(_CHANGES_COLUMN), lambda change: change["previous"] != change["current"]),
    )
    exploded = changed.select(*internal_key_names(keys), F.explode(F.col(_CHANGES_COLUMN)).alias("change"))
    return exploded.select(
        *internal_key_names(keys),
        F.col("change").getField("current").alias(_EFFECTIVE_COLUMN),
        F.col("change").getField("record").getField("is_delete").alias(_IS_DELETE_COLUMN),
        F.col("change").getField("record").getField("sequence").alias(_SEQUENCE_COLUMN),
    )


def _project_observations(
    changes: DataFrame, config: IssueTrackingConfig, run_id: str, run_time: datetime
) -> DataFrame:
    """Selects the observation columns in *build_observation_schema* order, with the declared names."""
    columns: list[Column] = [
        *original_key_columns(config.keys),
        F.col(_EFFECTIVE_COLUMN).alias(FAILED_FINGERPRINTS_COLUMN),
        F.lit(run_id).alias(RUN_ID_COLUMN),
        F.lit(run_time).alias(RUN_TIME_COLUMN),
    ]
    if config.apply_as_deletes is not None:
        columns.append(F.col(_IS_DELETE_COLUMN).alias(IS_DELETE_COLUMN))
    if config.sequence_by is not None:
        columns.append(F.col(_SEQUENCE_COLUMN).alias(config.sequence_by))
    return changes.select(*columns)
