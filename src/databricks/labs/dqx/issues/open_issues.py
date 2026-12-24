"""Open-key lookup: the last known failed set of every key with open issues (spec section 5.1)."""

from datetime import datetime, timedelta, timezone

import pyspark.sql.functions as F
from pyspark.sql import Column, DataFrame, SparkSession, Window

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.issues.observations import internal_key_names, key_columns, original_key_columns
from databricks.labs.dqx.schema.issue_tracking_schema import (
    FAILED_FINGERPRINTS_COLUMN,
    HISTORY_END_AT_COLUMN,
    HISTORY_START_AT_COLUMN,
    IS_DELETE_COLUMN,
    RUN_TIME_COLUMN,
)
from databricks.labs.dqx.sql_utils import quote_column_name
from databricks.labs.dqx.utils import table_exists

_WATERMARK_COLUMN = "_history_watermark"
_RANK_COLUMN = "_observation_rank"
_SEQUENCE_COLUMN = "_sequence"


def latest_observed_run_time(spark: SparkSession, config: IssueTrackingConfig) -> datetime | None:
    """Returns the latest run time across the observations and history, including processed deletes.

    Args:
        spark: Spark session.
        config: Issue tracking configuration.

    Returns:
        The latest run time in UTC, or None when neither table has any recorded run time.
    """
    config.validate()
    history_name = config.history_location
    observations_name = config.observations_config.location
    watermark = _history_watermark(spark.table(history_name)) if table_exists(spark, history_name) else None
    if table_exists(spark, observations_name):
        observed = spark.table(observations_name).agg(F.max(F.col(RUN_TIME_COLUMN)).alias(RUN_TIME_COLUMN))
        if watermark is not None:
            watermark = observed.crossJoin(watermark).select(
                F.greatest(F.col(RUN_TIME_COLUMN), F.col(_WATERMARK_COLUMN)).alias(_WATERMARK_COLUMN)
            )
        else:
            watermark = observed.withColumnRenamed(RUN_TIME_COLUMN, _WATERMARK_COLUMN)
    if watermark is None:
        return None
    row = watermark.select(F.unix_micros(F.col(_WATERMARK_COLUMN))).first()
    if row is None or row[0] is None:
        return None
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=row[0])


def read_open_issues(spark: SparkSession, config: IssueTrackingConfig) -> DataFrame | None:
    """
    Reads the last known failed set of every key with open issues.

    Takes the current history versions with a non-empty *failed_fingerprints*, overlaid with the latest observation per
    key whose *run_time* is at or above the history's processing watermark, so that observations not yet processed by
    the asynchronously refreshed history take precedence. The watermark is the greatest run time over the history
    versions, including the *__START_AT* and *__END_AT* run times, so processed deletes advance it.

    The latest observation per key is ordered by *run_time*, then by *sequence_by* when configured. Observations
    that tie on both are combined as the writer combines records it cannot order: the union of their failed sets,
    and a delete only if all of them are deletes. The result is therefore the same however the tie is stored.

    Key columns are renamed to internal names while the lookup runs, so a key with any name, including the names of
    the lookup's temporary columns, is safe.

    Args:
        spark: Spark session.
        config: Issue tracking configuration.

    Returns:
        The key columns and *failed_fingerprints* of every open key, or None when neither the history table nor the
        observations table exists yet.

    Raises:
        InvalidConfigError: If *config* is no longer valid, e.g. its keys were emptied after construction.
        UnsafeSqlQueryError: If *apply_as_deletes* is unsafe.
    """
    config.validate()
    history_name = config.history_location
    observations_name = config.observations_config.location
    has_history = table_exists(spark, history_name)
    has_observations = table_exists(spark, observations_name)
    if not has_history and not has_observations:
        return None

    keys = internal_key_names(config.keys)
    open_state: DataFrame | None = None
    if has_history:
        history = spark.table(history_name)
        open_state = history.where(
            F.col(HISTORY_END_AT_COLUMN).isNull() & (F.size(F.col(FAILED_FINGERPRINTS_COLUMN)) > 0)
        ).select(*key_columns(config.keys), F.col(FAILED_FINGERPRINTS_COLUMN))

    if has_observations:
        observations = _internal_observations(spark.table(observations_name), config)
        if has_history:
            observations = _at_or_above_watermark(observations, spark.table(history_name))
        latest = _latest_per_key(observations, config)
        observed_open = latest.where(_is_open_observation(config)).select(*keys, F.col(FAILED_FINGERPRINTS_COLUMN))
        if open_state is None:
            open_state = observed_open
        else:
            # Observations at or above the watermark take precedence over the history version of the same key.
            overridden = open_state.join(latest.select(*keys), on=keys, how="left_anti")
            open_state = overridden.unionByName(observed_open)

    if open_state is None:
        return None
    return open_state.select(*original_key_columns(config.keys), F.col(FAILED_FINGERPRINTS_COLUMN))


def _internal_observations(observations: DataFrame, config: IssueTrackingConfig) -> DataFrame:
    """Selects the observation columns the lookup needs, with the key and sequence columns under internal names."""
    columns: list[Column] = [
        *key_columns(config.keys),
        F.col(FAILED_FINGERPRINTS_COLUMN),
        F.col(RUN_TIME_COLUMN),
    ]
    if config.apply_as_deletes is not None:
        columns.append(F.col(IS_DELETE_COLUMN))
    if config.sequence_by is not None:
        columns.append(F.col(quote_column_name(config.sequence_by)).alias(_SEQUENCE_COLUMN))
    return observations.select(*columns)


def _history_watermark(history: DataFrame) -> DataFrame:
    """One-row frame with the processing watermark of the history.

    The watermark is the greatest run time over the record *run_time* and the *run_time* fields of the AUTO CDC
    *__START_AT* and *__END_AT* structs. Deletes close a version without changing its *run_time*, so *__END_AT*
    is what advances the watermark on delete-only runs. Nulls are ignored; the result is null for an empty history.
    """
    start_run_time = F.col(HISTORY_START_AT_COLUMN).getField(RUN_TIME_COLUMN)
    end_run_time = F.col(HISTORY_END_AT_COLUMN).getField(RUN_TIME_COLUMN)
    return history.agg(
        F.greatest(
            F.max(F.col(RUN_TIME_COLUMN)),
            F.max(start_run_time),
            F.max(end_run_time),
        ).alias(_WATERMARK_COLUMN)
    )


def _at_or_above_watermark(observations: DataFrame, history: DataFrame) -> DataFrame:
    """Keeps the observations with *run_time* at or above the history watermark, or all when history is empty.

    Keep equality because independent writers can append observations tied at the watermark, and not all of them
    may have been processed yet. Overlaying an already processed observation is harmless.
    """
    watermark = _history_watermark(history)
    at_or_above = F.col(_WATERMARK_COLUMN).isNull() | (F.col(RUN_TIME_COLUMN) >= F.col(_WATERMARK_COLUMN))
    return observations.crossJoin(watermark).where(at_or_above).drop(_WATERMARK_COLUMN)


def _latest_per_key(observations: DataFrame, config: IssueTrackingConfig) -> DataFrame:
    """Combines the latest observations per key, ordered by *run_time* and then by *sequence_by* when configured.

    Observations that tie on the ordering are combined deterministically, as described in *read_open_issues*.
    """
    order: list[Column] = [F.col(RUN_TIME_COLUMN).desc()]
    if config.sequence_by is not None:
        order.append(F.col(_SEQUENCE_COLUMN).desc())
    keys = internal_key_names(config.keys)
    window = Window.partitionBy(*keys).orderBy(*order)
    latest = observations.withColumn(_RANK_COLUMN, F.rank().over(window)).where(F.col(_RANK_COLUMN) == 1)
    aggregates = [
        F.array_sort(F.array_distinct(F.flatten(F.collect_list(FAILED_FINGERPRINTS_COLUMN)))).alias(
            FAILED_FINGERPRINTS_COLUMN
        )
    ]
    if config.apply_as_deletes is not None:
        aggregates.append(F.min(IS_DELETE_COLUMN).alias(IS_DELETE_COLUMN))
    return latest.groupBy(*keys).agg(*aggregates)


def _is_open_observation(config: IssueTrackingConfig) -> Column:
    """An observation keeps its key open unless it is a delete or leaves an empty failed set."""
    is_open = F.size(F.col(FAILED_FINGERPRINTS_COLUMN)) > 0
    if config.apply_as_deletes is not None:
        is_open = is_open & ~F.col(IS_DELETE_COLUMN)
    return is_open
