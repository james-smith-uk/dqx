"""Open-key lookup: the last known failed set of every key with open issues (spec section 5.1)."""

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


def read_open_issues(spark: SparkSession, config: IssueTrackingConfig) -> DataFrame | None:
    """
    Reads the last known failed set of every key with open issues.

    Takes the current history versions with a non-empty *failed_fingerprints*, overlaid with the latest observation per
    key whose *run_time* is at or above the history's processing watermark, so that observations not yet processed by
    the asynchronously refreshed history take precedence. The watermark is the greatest run time over the history
    versions, including the *__START_AT* and *__END_AT* run times, so processed deletes advance it.

    Args:
        spark: Spark session.
        config: Issue tracking configuration.

    Returns:
        The key columns and *failed_fingerprints* of every open key, or None when neither the history table nor the
        observations table exists yet.
    """
    history_name = config.history_location
    observations_name = config.observations_config.location
    has_history = table_exists(spark, history_name)
    has_observations = table_exists(spark, observations_name)
    if not has_history and not has_observations:
        return None

    open_state: DataFrame | None = None
    if has_history:
        history = spark.table(history_name)
        open_state = history.where(
            F.col(HISTORY_END_AT_COLUMN).isNull() & (F.size(F.col(FAILED_FINGERPRINTS_COLUMN)) > 0)
        ).select(*key_columns(config.keys), F.col(FAILED_FINGERPRINTS_COLUMN))

    if has_observations:
        observations = spark.table(observations_name)
        if has_history:
            observations = _at_or_above_watermark(observations, spark.table(history_name))
        latest = _latest_per_key(observations, config)
        observed_open = latest.where(_is_open_observation(config)).select(
            *key_columns(config.keys), F.col(FAILED_FINGERPRINTS_COLUMN)
        )
        if open_state is None:
            open_state = observed_open
        else:
            # Observations at or above the watermark take precedence over the history version of the same key.
            overridden = open_state.join(
                latest.select(*key_columns(config.keys)), on=internal_key_names(config.keys), how="left_anti"
            )
            open_state = overridden.unionByName(observed_open)

    if open_state is None:
        return None
    return open_state.select(*original_key_columns(config.keys), F.col(FAILED_FINGERPRINTS_COLUMN))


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
    """Keeps the observations with *run_time* at or above the history watermark, or all when history is empty."""
    watermark = _history_watermark(history)
    at_or_above = F.col(_WATERMARK_COLUMN).isNull() | (F.col(RUN_TIME_COLUMN) >= F.col(_WATERMARK_COLUMN))
    return observations.crossJoin(watermark).where(at_or_above).drop(_WATERMARK_COLUMN)


def _latest_per_key(observations: DataFrame, config: IssueTrackingConfig) -> DataFrame:
    """Keeps the latest observation per key, ordered by *run_time* and then by *sequence_by* when configured."""
    order: list[Column] = [F.col(RUN_TIME_COLUMN).desc()]
    if config.sequence_by is not None:
        order.append(F.col(quote_column_name(config.sequence_by)).desc())
    keys = [F.col(quote_column_name(key)) for key in config.keys]
    window = Window.partitionBy(*keys).orderBy(*order)
    ranked = observations.withColumn(_RANK_COLUMN, F.row_number().over(window))
    return ranked.where(F.col(_RANK_COLUMN) == 1).drop(_RANK_COLUMN)


def _is_open_observation(config: IssueTrackingConfig) -> Column:
    """An observation keeps its key open unless it is a delete or leaves an empty failed set."""
    is_open = F.size(F.col(FAILED_FINGERPRINTS_COLUMN)) > 0
    if config.apply_as_deletes is not None:
        is_open = is_open & ~F.col(IS_DELETE_COLUMN)
    return is_open
