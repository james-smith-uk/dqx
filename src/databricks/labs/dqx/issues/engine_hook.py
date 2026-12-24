"""Batch save hook that appends issue observations and creates the history table on first use (spec section 5.5)."""

import logging
from collections.abc import Set
from datetime import datetime, timedelta, timezone

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructField

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.errors import ComputationError, IssueHistoryBusyError
from databricks.labs.dqx.io import save_dataframe_as_table
from databricks.labs.dqx.issues.history import DQIssueHistory
from databricks.labs.dqx.issues.observations import build_issue_observations
from databricks.labs.dqx.rule import DQRule
from databricks.labs.dqx.sql_utils import quote_column_name
from databricks.labs.dqx.telemetry import log_telemetry
from databricks.labs.dqx.utils import table_exists

logger = logging.getLogger(__name__)


def save_issue_observations(
    checked_df: DataFrame,
    issue_history: DQIssueHistory,
    checks: list[DQRule],
    skipped_fingerprints: Set[str],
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
        skipped_fingerprints=skipped_fingerprints,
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
        The server time, as the run time of the observations written for a batch run.

    Raises:
        ComputationError: If the server time cannot be read.
    """
    server_time = spark.range(1).select(F.unix_micros(F.current_timestamp())).first()
    if server_time is None:
        raise ComputationError("Could not read the current time of the Spark server.")
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=server_time[0])
