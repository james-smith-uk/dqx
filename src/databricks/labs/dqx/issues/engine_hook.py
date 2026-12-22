"""Save hooks that append issue observations and create the history table on first use (spec section 5.5).

*save_issue_observations* serves batch saves and has a workspace client through the issue history.
*save_issue_observations_micro_batch* serves streaming saves. Spark Connect serializes the *foreachBatch* function,
so it can hold no workspace client or engine, and works from picklable arguments and the Spark session of the batch.
"""

import logging
from datetime import datetime, timedelta, timezone

import pyspark.sql.functions as F
from pyspark.errors import PySparkException
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructField

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.errors import ComputationError
from databricks.labs.dqx.io import save_dataframe_as_table
from databricks.labs.dqx.issues.ddl import build_history_ddl
from databricks.labs.dqx.issues.history import DQIssueHistory, IssueHistoryBusyError, is_busy_message
from databricks.labs.dqx.issues.observations import build_issue_observations
from databricks.labs.dqx.issues.open_issues import read_open_issues
from databricks.labs.dqx.rule import DQRule
from databricks.labs.dqx.schema.issue_tracking_schema import build_observation_schema
from databricks.labs.dqx.sql_utils import quote_column_name
from databricks.labs.dqx.telemetry import log_telemetry
from databricks.labs.dqx.utils import table_exists

logger = logging.getLogger(__name__)


def save_issue_observations(
    checked_df: DataFrame,
    issue_history: DQIssueHistory,
    checks: list[DQRule],
    skipped_fingerprints: frozenset[str],
    run_id: str,
    run_time: datetime,
    errors_column: str,
    warnings_column: str,
) -> None:
    """
    Appends the change-only issue observations of one batch run and creates the history table if it is missing.

    The order is: make sure the observations table exists, read the open issues, build and append the observations,
    then create the history table when it does not exist yet. The open issues are read before the append, so they
    never include this run's observations. A create that finds the table busy is logged and skipped: the observations
    are already appended, and the next run creates the table.

    Args:
        checked_df: DataFrame returned by the checks, with the result columns, before any valid / quarantine split.
        issue_history: Issue history of the dataset. Its configuration and Spark session are used.
        checks: The checks applied to produce *checked_df*.
        skipped_fingerprints: Rule fingerprints of the checks skipped in this run.
        run_id: Run identifier, the same as in the summary metrics table.
        run_time: Run timestamp used for every observation of this run.
        errors_column: Name of the errors result column.
        warnings_column: Name of the warnings result column.
    """
    log_telemetry(issue_history.ws, "issue_tracking", "batch_save")
    config = issue_history.config
    if not table_exists(issue_history.spark, config.observations_config.location):
        key_fields, sequence_field = _key_and_sequence_fields(checked_df, config)
        issue_history.ensure_observations_table(key_fields, sequence_field)

    open_issues_df = issue_history.read_open_issues()
    observations = build_issue_observations(
        checked_df,
        config,
        checks,
        open_issues_df,
        run_id,
        run_time,
        skipped_fingerprints,
        errors_column=errors_column,
        warnings_column=warnings_column,
    )
    save_dataframe_as_table(observations, config.observations_config)

    if not issue_history.history_exists():
        try:
            issue_history.create()
        except IssueHistoryBusyError:
            logger.warning("Issue history table is busy; a later run creates it.")


def _key_and_sequence_fields(
    checked_df: DataFrame, config: IssueTrackingConfig
) -> tuple[list[StructField], StructField | None]:
    """Reads the fields of the key columns and the *sequence_by* column with one schema lookup."""
    names = [*config.keys, *([config.sequence_by] if config.sequence_by is not None else [])]
    schema = checked_df.select(*[F.col(quote_column_name(name)) for name in names]).schema
    key_fields = list(schema.fields[: len(config.keys)])
    sequence_field = schema.fields[len(config.keys)] if config.sequence_by is not None else None
    return key_fields, sequence_field


def server_run_time(spark: SparkSession) -> datetime:
    """Returns the current time of the Spark server, as a timezone-aware UTC datetime.

    Args:
        spark: Spark session whose server clock is read.

    Returns:
        The server time, as the run time of the observations written for a batch or micro-batch.

    Raises:
        ComputationError: If the server time cannot be read.
    """
    server_time = spark.range(1).select(F.unix_micros(F.current_timestamp())).first()
    if server_time is None:
        raise ComputationError("Could not read the current time of the Spark server.")
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=server_time[0])


def save_issue_observations_micro_batch(
    batch_df: DataFrame,
    _batch_id: int,
    *,
    config: IssueTrackingConfig,
    checks: list[DQRule],
    skipped_fingerprints: frozenset[str],
    run_id: str,
    errors_column: str,
    warnings_column: str,
) -> None:
    """
    Appends the issue observations of one streaming micro-batch and creates the history table when it is missing.

    This is the *foreachBatch* function of a streaming save, so it takes only picklable arguments: no workspace client,
    engine or issue history. Its steps match *save_issue_observations*: the observations table is ensured, the open
    issues are read, the observations are built and appended, and then the history table is created on first use.
    The run time is the Spark server time of the micro-batch. It is not the run time of the summary metrics row that
    the streaming listener writes for the same micro-batch, which carries the query progress timestamp. Episodes
    therefore resolve a version's rule set as of its run time: the last metrics row of the *run_id* at or before that
    time, or the earliest row when there is none. Every micro-batch of the query has the same checks, so the rule set
    is the same for every metrics row of the run. The history is created through *spark.sql*, which is
    the path for issue tracking without a SQL warehouse. A history table that is busy is logged and skipped, because
    a later micro-batch creates it.

    Args:
        batch_df: The checked micro-batch, with the result columns of the applied checks.
        config: Issue tracking configuration of the dataset.
        checks: The checks applied to produce *batch_df*.
        skipped_fingerprints: Rule fingerprints of the checks skipped in this run.
        run_id: Run identifier of the streaming run, the same for every micro-batch.
        errors_column: Name of the errors result column.
        warnings_column: Name of the warnings result column.
    """
    spark = batch_df.sparkSession
    run_time = server_run_time(spark)
    if not table_exists(spark, config.observations_config.location):
        key_fields, sequence_field = _key_and_sequence_fields(batch_df, config)
        _ensure_observations_table(spark, config, key_fields, sequence_field)

    observations = build_issue_observations(
        batch_df,
        config,
        checks,
        read_open_issues(spark, config),
        run_id,
        run_time,
        skipped_fingerprints,
        errors_column=errors_column,
        warnings_column=warnings_column,
    )
    save_dataframe_as_table(observations, config.observations_config)

    if not table_exists(spark, config.history_location):
        _create_history_on_spark(spark, config)


def _ensure_observations_table(
    spark: SparkSession,
    config: IssueTrackingConfig,
    key_fields: list[StructField],
    sequence_field: StructField | None,
) -> None:
    """Creates the empty observations table, the same way *DQIssueHistory.ensure_observations_table* does."""
    schema = build_observation_schema(
        key_fields,
        sequence_field,
        include_delete=config.apply_as_deletes is not None,
        trace_source_rows=config.trace_source_rows,
    )
    save_dataframe_as_table(spark.createDataFrame([], schema), config.observations_config)


def _create_history_on_spark(spark: SparkSession, config: IssueTrackingConfig) -> None:
    """Creates the history streaming table through *spark.sql*, logging rather than raising when it is busy."""
    try:
        spark.sql(build_history_ddl(config))
    except PySparkException as error:
        if not is_busy_message(str(error)):
            raise
        logger.warning("Issue history table is busy; a later micro-batch creates it.")
