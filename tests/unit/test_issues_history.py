from unittest.mock import create_autospec

import pytest
from pyspark.errors import PySparkException
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.catalog import Catalog
from pyspark.sql.types import LongType, StringType, StructField

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError
from databricks.sdk.service.sql import (
    ExecuteStatementRequestOnWaitTimeout,
    ServiceError,
    ServiceErrorCode,
    StatementResponse,
    StatementState,
    StatementStatus,
)

from databricks.labs.dqx.errors import ComputationError, InvalidConfigError
from databricks.labs.dqx.issues.ddl import build_history_ddl
from databricks.labs.dqx.issues import history
from databricks.labs.dqx.issues.history import DQIssueHistory, IssueHistoryBusyError

OBSERVATIONS = "main.dq.orders_observations"
HISTORY = "main.dq.orders_history"
WAREHOUSE_ID = "wh-123"
REFRESH_SYNC = "REFRESH STREAMING TABLE `main`.`dq`.`orders_history`"
REFRESH_ASYNC = f"{REFRESH_SYNC} ASYNC"

CLASSIC_ENV = {"DATABRICKS_RUNTIME_VERSION": "16.4"}
SERVERLESS_ENV = {"DATABRICKS_RUNTIME_VERSION": "client.4", "IS_SERVERLESS": "1"}


BUSY_WAREHOUSE_MESSAGE = "A refresh is already running in the background for this table."
BUSY_SPARK_MESSAGE = "[ACTIVE_UPDATE_EXISTS_FOR_PIPELINE] An update is already active."


def statement_response(
    state: StatementState,
    statement_id: str | None = "stmt-1",
    error_code: str | None = None,
    error_message: str | None = None,
) -> StatementResponse:
    error = None
    if error_code is not None or error_message is not None:
        code = ServiceErrorCode(error_code) if error_code is not None else None
        error = ServiceError(error_code=code, message=error_message)
    return StatementResponse(statement_id=statement_id, status=StatementStatus(state=state, error=error))


@pytest.fixture
def ws() -> WorkspaceClient:
    client = create_autospec(WorkspaceClient, instance=True)
    client.statement_execution.execute_statement.return_value = statement_response(StatementState.SUCCEEDED)
    return client


@pytest.fixture
def spark() -> SparkSession:
    session = create_autospec(SparkSession, instance=True)
    # SparkSession.catalog is a cached property, which autospec does not expose as a Catalog.
    session.catalog = create_autospec(Catalog, instance=True)
    return session


@pytest.fixture
def serverless_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DATABRICKS_RUNTIME_VERSION", "IS_SERVERLESS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def classic_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IS_SERVERLESS", raising=False)
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "16.4")


def test_get_ddl_returns_generated_statement(ws, spark, make_issue_tracking_config):
    config = make_issue_tracking_config(apply_as_deletes="op = 'D'")

    assert DQIssueHistory(ws, spark, config).get_ddl() == build_history_ddl(config)


def test_create_on_warehouse_submits_ddl_and_waits_for_success(ws, spark, make_issue_tracking_config):
    config = make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)

    DQIssueHistory(ws, spark, config).create()

    execute = ws.statement_execution.execute_statement
    execute.assert_called_once()
    kwargs = execute.call_args.kwargs
    assert kwargs["statement"] == build_history_ddl(config)
    assert kwargs["warehouse_id"] == WAREHOUSE_ID
    assert kwargs["on_wait_timeout"] == ExecuteStatementRequestOnWaitTimeout.CONTINUE
    spark.sql.assert_not_called()


def test_refresh_on_warehouse_uses_async(ws, spark, make_issue_tracking_config):
    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    assert ws.statement_execution.execute_statement.call_args.kwargs["statement"] == REFRESH_ASYNC
    spark.sql.assert_not_called()


def test_refresh_on_serverless_runs_synchronously_through_spark(ws, spark, serverless_env, make_issue_tracking_config):
    DQIssueHistory(ws, spark, make_issue_tracking_config()).refresh()

    spark.sql.assert_called_once_with(REFRESH_SYNC)
    ws.statement_execution.execute_statement.assert_not_called()


def test_create_on_serverless_runs_ddl_through_spark(ws, spark, serverless_env, make_issue_tracking_config):
    config = make_issue_tracking_config()

    DQIssueHistory(ws, spark, config).create()

    spark.sql.assert_called_once_with(build_history_ddl(config))
    ws.statement_execution.execute_statement.assert_not_called()


def test_serverless_marker_overrides_runtime_version(ws, spark, monkeypatch, make_issue_tracking_config):
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "client.4")
    monkeypatch.setenv("IS_SERVERLESS", "1")

    DQIssueHistory(ws, spark, make_issue_tracking_config()).refresh()

    spark.sql.assert_called_once_with(REFRESH_SYNC)


def test_create_on_classic_compute_without_warehouse_raises(ws, spark, classic_env, make_issue_tracking_config):
    with pytest.raises(InvalidConfigError, match="warehouse_id"):
        DQIssueHistory(ws, spark, make_issue_tracking_config()).create()

    spark.sql.assert_not_called()
    ws.statement_execution.execute_statement.assert_not_called()


def test_refresh_on_classic_compute_without_warehouse_raises(ws, spark, classic_env, make_issue_tracking_config):
    with pytest.raises(InvalidConfigError, match="serverless"):
        DQIssueHistory(ws, spark, make_issue_tracking_config()).refresh()

    spark.sql.assert_not_called()


def test_classic_compute_with_warehouse_uses_statement_api(ws, spark, classic_env, make_issue_tracking_config):
    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    assert ws.statement_execution.execute_statement.call_args.kwargs["statement"] == REFRESH_ASYNC
    spark.sql.assert_not_called()


def test_failed_warehouse_statement_raises_without_statement_text(ws, spark, make_issue_tracking_config):
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.FAILED, error_code="BAD_REQUEST"
    )

    with pytest.raises(ComputationError) as error:
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()

    assert "FAILED" in str(error.value)
    assert "BAD_REQUEST" in str(error.value)
    assert "CREATE OR REFRESH" not in str(error.value)
    assert "order_id" not in str(error.value)


def test_cancelled_warehouse_statement_raises(ws, spark, make_issue_tracking_config):
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.CANCELED)

    with pytest.raises(ComputationError, match="CANCELED"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()


def test_warehouse_statement_is_polled_until_terminal(ws, spark, make_issue_tracking_config, monkeypatch):
    monkeypatch.setattr(history, "STATEMENT_POLL_SECONDS", 0)
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.PENDING)
    ws.statement_execution.get_statement.side_effect = [
        statement_response(StatementState.RUNNING),
        statement_response(StatementState.SUCCEEDED),
    ]

    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    ws.statement_execution.get_statement.assert_called_with("stmt-1")
    assert ws.statement_execution.get_statement.call_count == 2


def test_history_exists_checks_history_table(ws, spark, make_issue_tracking_config):
    spark.catalog.tableExists.return_value = True

    assert DQIssueHistory(ws, spark, make_issue_tracking_config()).history_exists() is True
    spark.catalog.tableExists.assert_called_once_with(HISTORY)


def test_ensure_observations_table_creates_empty_table_when_missing(ws, spark, make_issue_tracking_config):
    spark.catalog.tableExists.return_value = False
    created = create_autospec(DataFrame, instance=True)
    created.isStreaming = False
    spark.createDataFrame.return_value = created
    key_fields = [StructField("order_id", StringType(), nullable=False)]
    sequence_field = StructField("updated_at", LongType())

    DQIssueHistory(ws, spark, make_issue_tracking_config(sequence_by="updated_at")).ensure_observations_table(
        key_fields, sequence_field
    )

    args, _ = spark.createDataFrame.call_args
    assert args[0] == []
    assert [field.name for field in args[1].fields] == [
        "order_id",
        "failed_fingerprints",
        "run_id",
        "run_time",
        "updated_at",
    ]
    created.write.format.return_value.mode.return_value.options.return_value.saveAsTable.assert_called_once_with(
        OBSERVATIONS
    )


def test_ensure_observations_table_leaves_existing_table_untouched(ws, spark, make_issue_tracking_config):
    spark.catalog.tableExists.return_value = True

    DQIssueHistory(ws, spark, make_issue_tracking_config()).ensure_observations_table(
        [StructField("order_id", StringType())], None
    )

    spark.createDataFrame.assert_not_called()


def test_refresh_on_warehouse_is_skipped_when_table_is_busy(ws, spark, make_issue_tracking_config):
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.FAILED, error_code="BAD_REQUEST", error_message=BUSY_WAREHOUSE_MESSAGE
    )

    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    ws.statement_execution.execute_statement.assert_called_once()


def test_refresh_on_serverless_is_skipped_when_table_is_busy(ws, spark, serverless_env, make_issue_tracking_config):
    spark.sql.side_effect = PySparkException(message=BUSY_SPARK_MESSAGE)

    DQIssueHistory(ws, spark, make_issue_tracking_config()).refresh()

    spark.sql.assert_called_once_with(REFRESH_SYNC)


def test_refresh_on_serverless_raises_other_spark_errors(ws, spark, serverless_env, make_issue_tracking_config):
    spark.sql.side_effect = PySparkException(message="[PARSE_SYNTAX_ERROR] Syntax error.")

    with pytest.raises(PySparkException, match="PARSE_SYNTAX_ERROR"):
        DQIssueHistory(ws, spark, make_issue_tracking_config()).refresh()


def test_create_on_warehouse_raises_when_busy_even_if_table_exists(ws, spark, make_issue_tracking_config):
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.FAILED, error_message=BUSY_WAREHOUSE_MESSAGE
    )
    spark.catalog.tableExists.return_value = True

    with pytest.raises(IssueHistoryBusyError):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()


def test_create_on_warehouse_raises_when_busy_and_history_table_is_missing(ws, spark, make_issue_tracking_config):
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.FAILED, error_message=BUSY_WAREHOUSE_MESSAGE
    )
    spark.catalog.tableExists.return_value = False

    with pytest.raises(IssueHistoryBusyError):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()


def test_create_on_serverless_raises_when_busy_even_if_table_exists(
    ws, spark, serverless_env, make_issue_tracking_config
):
    spark.sql.side_effect = PySparkException(message=BUSY_SPARK_MESSAGE)
    spark.catalog.tableExists.return_value = True

    with pytest.raises(IssueHistoryBusyError):
        DQIssueHistory(ws, spark, make_issue_tracking_config()).create()


def test_create_on_serverless_raises_when_busy_and_history_table_is_missing(
    ws, spark, serverless_env, make_issue_tracking_config
):
    spark.sql.side_effect = PySparkException(message=BUSY_SPARK_MESSAGE)
    spark.catalog.tableExists.return_value = False

    with pytest.raises(IssueHistoryBusyError):
        DQIssueHistory(ws, spark, make_issue_tracking_config()).create()


def test_warehouse_statement_that_never_finishes_is_cancelled(ws, spark, make_issue_tracking_config, monkeypatch):
    monkeypatch.setattr(history, "STATEMENT_POLL_SECONDS", 0)
    monkeypatch.setattr(history, "STATEMENT_MAX_POLLS", 2)
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.PENDING)
    ws.statement_execution.get_statement.return_value = statement_response(StatementState.RUNNING)

    with pytest.raises(ComputationError, match="cancelled"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    ws.statement_execution.cancel_execution.assert_called_once_with("stmt-1")
    assert ws.statement_execution.get_statement.call_count == 2


def test_timed_out_statement_still_raises_when_cancel_fails(ws, spark, make_issue_tracking_config, monkeypatch):
    monkeypatch.setattr(history, "STATEMENT_POLL_SECONDS", 0)
    monkeypatch.setattr(history, "STATEMENT_MAX_POLLS", 0)
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.RUNNING)
    ws.statement_execution.cancel_execution.side_effect = DatabricksError("cancel refused")

    with pytest.raises(ComputationError, match="cancelled"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()

    ws.statement_execution.cancel_execution.assert_called_once_with("stmt-1")


def test_warehouse_statement_without_id_is_not_polled_or_cancelled(ws, spark, make_issue_tracking_config):
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.RUNNING, statement_id=None
    )

    with pytest.raises(ComputationError, match="no id"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()

    ws.statement_execution.get_statement.assert_not_called()
    ws.statement_execution.cancel_execution.assert_not_called()
