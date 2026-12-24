"""*DQIssueHistory*: creates and refreshes the issue history table and its observations table."""

import logging
import os
import time
from collections.abc import Mapping
from datetime import datetime

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructField

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import ExecuteStatementRequestOnWaitTimeout, StatementResponse, StatementState

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.errors import ComputationError, InvalidConfigError, IssueHistoryBusyError, MissingResourceError
from databricks.labs.dqx.io import save_dataframe_as_table
from databricks.labs.dqx.issues import open_issues
from databricks.labs.dqx.issues.ddl import build_history_ddl, build_refresh_sql
from databricks.labs.dqx.schema.issue_tracking_schema import build_observation_schema
from databricks.labs.dqx.telemetry import telemetry_logger
from databricks.labs.dqx.utils import table_exists

logger = logging.getLogger(__name__)

# How long the warehouse holds a request before returning a statement id to poll.
_STATEMENT_WAIT_TIMEOUT = "50s"
STATEMENT_POLL_SECONDS = 1.0
STATEMENT_MAX_POLLS = 1800
_TERMINAL_STATES = frozenset(
    {StatementState.SUCCEEDED, StatementState.FAILED, StatementState.CANCELED, StatementState.CLOSED}
)
# Messages returned by a SQL warehouse or spark.sql when the streaming table is already being refreshed.
_BUSY_MESSAGE_MARKERS = ("A refresh is already running in the background", "ACTIVE_UPDATE_EXISTS_FOR_PIPELINE")


def is_busy_message(message: str) -> bool:
    """Returns whether an error message reports that the streaming table is already being refreshed.

    Args:
        message: Error message of a history statement, from *spark.sql* or the Statement Execution API.

    Returns:
        True if the message reports a busy history table, False otherwise.
    """
    return any(marker in message for marker in _BUSY_MESSAGE_MARKERS)


def is_classic_compute(environ: Mapping[str, str]) -> bool:
    """
    Returns whether the environment is a classic cluster, where standalone streaming tables cannot be created.

    Databricks sets *DATABRICKS_RUNTIME_VERSION* on every runtime and *IS_SERVERLESS* on serverless compute only.
    Outside Databricks neither is set, and the check is not applied.

    Args:
        environ: The process environment.

    Returns:
        True if the environment is a classic Databricks cluster, False otherwise.
    """
    return "DATABRICKS_RUNTIME_VERSION" in environ and "IS_SERVERLESS" not in environ


class DQIssueHistory:
    """
    Owns the issue observations table and the AUTO CDC issue history table of one dataset (beta).

    Statements run through the SQL Statement Execution API when *config.warehouse_id* is set, and through
    *spark.sql* on serverless compute otherwise. Classic compute cannot create standalone streaming tables.

    A refresh that finds the table already being refreshed is logged and skipped. New observations may be picked
    up by the next refresh. A create that finds the table busy raises *IssueHistoryBusyError*, so the
    caller can retry once the running refresh has finished.

    The classic-compute check reads only the local process environment. A Spark Connect client (for example
    Databricks Connect from a laptop) attached to a classic cluster gets the server's error instead. Set
    *warehouse_id* to avoid it.

    Args:
        workspace_client: Workspace client, used for the Statement Execution API and telemetry.
        spark: Spark session.
        config: Issue tracking configuration.
        environ: Process environment used to detect classic compute. Defaults to *os.environ*.
    """

    def __init__(
        self,
        workspace_client: WorkspaceClient,
        spark: SparkSession,
        config: IssueTrackingConfig,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.ws = workspace_client
        self.spark = spark
        self.config = config
        self.environ: Mapping[str, str] = os.environ if environ is None else environ

    def get_ddl(self) -> str:
        """Returns the generated, validated *CREATE OR REFRESH STREAMING TABLE* statement."""
        return build_history_ddl(self.config)

    def validate_execution_environment(self) -> None:
        """
        Checks that the history table can be created and refreshed from this environment, before any write.

        Statements run through *spark.sql* only when no *warehouse_id* is configured, and classic clusters cannot run
        them. With a *warehouse_id* the check passes, because the statements run on the warehouse.

        Raises:
            InvalidConfigError: If no *warehouse_id* is configured and the environment is a classic cluster.
        """
        if self.config.warehouse_id is not None:
            return
        if is_classic_compute(self.environ):
            raise InvalidConfigError(
                "Issue tracking requires serverless compute or a SQL warehouse: set issue_tracking warehouse_id, "
                "or run on serverless compute. Classic clusters cannot create or refresh streaming tables."
            )

    @telemetry_logger("issues", "history_create")
    def create(self) -> None:
        """
        Creates the history table, or updates its definition if it already exists.

        The observations table must exist first, so that the history table has a source to read from.

        Raises:
            InvalidConfigError: If the configuration is invalid, the observations output is not append-mode Delta,
                or the execution environment is unsupported.
            MissingResourceError: If the observations table does not exist yet. Call *ensure_observations_table*
                first.
            IssueHistoryBusyError: If the table is already being refreshed. The definition is not changed, and the
                call can be retried once the running refresh has finished.
        """
        self.config.validate()
        if self.config.observations_config.format.lower() != "delta":
            raise InvalidConfigError("Issue tracking observations output must use append-mode Delta.")
        self.validate_execution_environment()
        location = self.config.observations_config.location
        if not table_exists(self.spark, location):
            raise MissingResourceError(
                "Issue tracking observations table does not exist. "
                "Call ensure_observations_table before creating the history table."
            )
        self._execute(build_history_ddl(self.config))

    @telemetry_logger("issues", "history_refresh")
    def refresh(self) -> None:
        """
        Refreshes the history table (*ASYNC* on a SQL warehouse, synchronous through *spark.sql*).

        A refresh that finds the table already being refreshed is logged and skipped, not raised. New observations
        may be picked up by the next refresh.
        """
        try:
            self._execute(build_refresh_sql(self.config, run_async=self.config.warehouse_id is not None))
        except IssueHistoryBusyError:
            logger.warning(
                "Issue history table is already being refreshed; new rows may be picked up by the next refresh."
            )

    def history_exists(self) -> bool:
        """Returns whether the history table exists."""
        return table_exists(self.spark, self.config.history_location)

    @telemetry_logger("issues", "ensure_observations_table")
    def ensure_observations_table(self, key_fields: list[StructField], sequence_field: StructField | None) -> None:
        """
        Creates the empty observations table if it does not exist.

        The table is created by appending an empty DataFrame, so an existing table is never overwritten.

        Args:
            key_fields: Fields of the key columns, as in the checked data.
            sequence_field: Field of the *sequence_by* column, if configured.

        Raises:
            InvalidConfigError: If the configuration is invalid, the observations output is not append-mode Delta,
                or the execution environment is unsupported.
        """
        self.config.validate()
        if self.config.observations_config.format.lower() != "delta":
            raise InvalidConfigError("Issue tracking observations output must use append-mode Delta.")
        self.validate_execution_environment()
        location = self.config.observations_config.location
        if table_exists(self.spark, location):
            return
        schema = build_observation_schema(
            key_fields,
            sequence_field,
            include_delete=self.config.apply_as_deletes is not None,
            trace_source_rows=self.config.trace_source_rows,
        )
        save_dataframe_as_table(self.spark.createDataFrame([], schema), self.config.observations_config)

    @telemetry_logger("issues", "read_open_issues")
    def read_open_issues(self) -> DataFrame | None:
        """Returns the open-key lookup; see *read_open_issues* in *databricks.labs.dqx.issues.open_issues*."""
        return open_issues.read_open_issues(self.spark, self.config)

    def latest_observed_run_time(self) -> datetime | None:
        """Returns the latest run time recorded in issue observations or history, in UTC."""
        return open_issues.latest_observed_run_time(self.spark, self.config)

    def _execute(self, statement: str) -> None:
        """Runs a statement on the configured SQL warehouse, or on serverless compute through *spark.sql*."""
        if self.config.warehouse_id is not None:
            self._execute_on_warehouse(statement, self.config.warehouse_id)
        else:
            self._execute_on_spark(statement)

    def _execute_on_spark(self, statement: str) -> None:
        """
        Runs a statement through *spark.sql*, which is only supported on serverless compute.

        Raises:
            InvalidConfigError: If the environment is a classic cluster.
            IssueHistoryBusyError: If the table is already being refreshed.
            ComputationError: For any other error raised by *spark.sql*, without statement text.
        """
        self.validate_execution_environment()
        try:
            self.spark.sql(statement)
        except Exception as error:
            if is_busy_message(str(error)):
                raise IssueHistoryBusyError("Issue history table is already being refreshed.") from error
            raise ComputationError("Issue tracking statement failed on Spark.") from error

    def _execute_on_warehouse(self, statement: str, warehouse_id: str) -> None:
        """
        Runs a statement through the Statement Execution API and waits until it reaches a terminal state.

        If the statement is still running after *STATEMENT_MAX_POLLS* polls, a cancellation is requested on a
        best-effort basis.

        Raises:
            IssueHistoryBusyError: If the table is already being refreshed.
            ComputationError: If the statement fails, is cancelled, cannot be polled, or does not finish in time. The
                message carries no statement text and says whether the cancellation was requested or failed.
        """
        response = self.ws.statement_execution.execute_statement(
            statement=statement,
            warehouse_id=warehouse_id,
            wait_timeout=_STATEMENT_WAIT_TIMEOUT,
            on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CONTINUE,
        )
        statement_id = response.statement_id
        polls = 0
        while not self._is_terminal(response):
            if statement_id is None:
                raise ComputationError("Issue tracking statement has no id to poll on the SQL warehouse.")
            if polls >= STATEMENT_MAX_POLLS:
                cancel_requested = self._cancel_best_effort(statement_id)
                outcome = "cancellation was requested" if cancel_requested else "the cancel request failed"
                raise ComputationError(f"Issue tracking statement did not finish in time; {outcome}.")
            time.sleep(STATEMENT_POLL_SECONDS)
            polls += 1
            try:
                response = self.ws.statement_execution.get_statement(statement_id)
            except Exception as error:
                cancel_requested = self._cancel_best_effort(statement_id)
                outcome = "cancellation was requested" if cancel_requested else "the cancel request failed"
                raise ComputationError(f"Issue tracking statement could not be polled; {outcome}.") from error
        self._raise_on_failure(response)

    def _cancel_best_effort(self, statement_id: str) -> bool:
        """
        Requests cancellation of a warehouse statement. A failed request is logged, not raised.

        Returns:
            True if the cancellation request succeeded, False if it raised.
        """
        try:
            self.ws.statement_execution.cancel_execution(statement_id)
        except Exception as error:
            logger.warning(
                f"Could not request cancellation of issue tracking statement {statement_id}: {type(error).__name__}."
            )
            return False
        return True

    @staticmethod
    def _is_terminal(response: StatementResponse) -> bool:
        """Returns whether the statement has reached a terminal state."""
        return response.status is not None and response.status.state in _TERMINAL_STATES

    @staticmethod
    def _raise_on_failure(response: StatementResponse) -> None:
        """
        Raises unless the statement succeeded.

        Raises:
            IssueHistoryBusyError: If the failure reports that the table is already being refreshed.
            ComputationError: For any other failure, with a message that carries no statement text.
        """
        status = response.status
        # CLOSED means execution succeeded and the result is no longer available.
        if status is not None and status.state in {StatementState.SUCCEEDED, StatementState.CLOSED}:
            return
        error = status.error if status is not None else None
        if error is not None and error.message is not None and is_busy_message(error.message):
            raise IssueHistoryBusyError("Issue history table is already being refreshed.")
        state = status.state.value if status is not None and status.state is not None else "UNKNOWN"
        error_code = error.error_code.value if error is not None and error.error_code is not None else "NONE"
        raise ComputationError(f"Issue tracking statement ended in state {state} (error code: {error_code}).")
