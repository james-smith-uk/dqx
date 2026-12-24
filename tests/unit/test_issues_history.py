from collections.abc import Callable
from datetime import datetime, timezone
from unittest.mock import MagicMock, create_autospec

import pytest
from pyspark.errors import PySparkException
from pyspark.sql import DataFrame, Row, SparkSession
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

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.errors import ComputationError, InvalidConfigError, MissingResourceError
from databricks.labs.dqx.errors import IssueHistoryBusyError as CanonicalBusyError
from databricks.labs.dqx.issues import IssueHistoryBusyError as ExportedBusyError
from databricks.labs.dqx.issues import history, latest_observed_run_time
from databricks.labs.dqx.issues.ddl import build_history_ddl
from databricks.labs.dqx.issues.history import DQIssueHistory, IssueHistoryBusyError

MakeConfig = Callable[..., IssueTrackingConfig]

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
    # The observations table exists unless a test says otherwise.
    session.catalog.tableExists.return_value = True
    return session


def test_get_ddl_returns_generated_statement(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    config = make_issue_tracking_config(apply_as_deletes="op = 'D'")

    assert DQIssueHistory(ws, spark, config).get_ddl() == build_history_ddl(config)


def test_create_on_warehouse_submits_ddl_and_waits_for_success(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    config = make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)

    DQIssueHistory(ws, spark, config).create()

    execute = ws.statement_execution.execute_statement
    execute.assert_called_once()
    kwargs = execute.call_args.kwargs
    assert kwargs["statement"] == build_history_ddl(config)
    assert kwargs["warehouse_id"] == WAREHOUSE_ID
    assert kwargs["on_wait_timeout"] == ExecuteStatementRequestOnWaitTimeout.CONTINUE
    spark.sql.assert_not_called()


def test_create_fails_when_observations_table_is_missing(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    spark.catalog.tableExists.return_value = False

    with pytest.raises(MissingResourceError, match="ensure_observations_table") as error:
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()

    assert OBSERVATIONS not in str(error.value)
    spark.catalog.tableExists.assert_called_once_with(OBSERVATIONS)
    ws.statement_execution.execute_statement.assert_not_called()
    spark.sql.assert_not_called()


def test_refresh_on_warehouse_uses_async(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    assert ws.statement_execution.execute_statement.call_args.kwargs["statement"] == REFRESH_ASYNC
    spark.sql.assert_not_called()


def test_refresh_on_serverless_runs_synchronously_through_spark(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=SERVERLESS_ENV).refresh()

    spark.sql.assert_called_once_with(REFRESH_SYNC)
    ws.statement_execution.execute_statement.assert_not_called()


def test_create_on_serverless_runs_ddl_through_spark(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    config = make_issue_tracking_config()

    DQIssueHistory(ws, spark, config, environ=SERVERLESS_ENV).create()

    spark.sql.assert_called_once_with(build_history_ddl(config))
    ws.statement_execution.execute_statement.assert_not_called()


def test_serverless_marker_overrides_runtime_version(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    environ = {**CLASSIC_ENV, "IS_SERVERLESS": "1"}

    DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=environ).refresh()

    spark.sql.assert_called_once_with(REFRESH_SYNC)


def test_create_on_classic_compute_without_warehouse_raises(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    with pytest.raises(InvalidConfigError, match="warehouse_id"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=CLASSIC_ENV).create()

    spark.catalog.tableExists.assert_not_called()
    spark.sql.assert_not_called()
    ws.statement_execution.execute_statement.assert_not_called()


def test_ensure_observations_table_on_classic_compute_without_warehouse_raises(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    issue_history = DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=CLASSIC_ENV)

    with pytest.raises(InvalidConfigError, match="warehouse_id"):
        issue_history.ensure_observations_table([StructField("order_id", StringType())], None)

    spark.catalog.tableExists.assert_not_called()
    spark.createDataFrame.assert_not_called()


def test_refresh_on_classic_compute_without_warehouse_raises(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    with pytest.raises(InvalidConfigError, match="serverless"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=CLASSIC_ENV).refresh()

    spark.sql.assert_not_called()


def test_validate_execution_environment_rejects_classic_compute_without_warehouse(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    with pytest.raises(InvalidConfigError, match="warehouse_id"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=CLASSIC_ENV).validate_execution_environment()

    spark.sql.assert_not_called()
    ws.statement_execution.execute_statement.assert_not_called()


def test_validate_execution_environment_accepts_serverless_without_warehouse(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=SERVERLESS_ENV).validate_execution_environment()


def test_validate_execution_environment_accepts_classic_compute_with_warehouse(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    DQIssueHistory(
        ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID), environ=CLASSIC_ENV
    ).validate_execution_environment()


def test_classic_compute_with_warehouse_uses_statement_api(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID), environ=CLASSIC_ENV).refresh()

    assert ws.statement_execution.execute_statement.call_args.kwargs["statement"] == REFRESH_ASYNC
    spark.sql.assert_not_called()


def test_failed_warehouse_statement_raises_without_statement_text(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.FAILED, error_code="BAD_REQUEST"
    )

    with pytest.raises(ComputationError) as error:
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()

    assert "FAILED" in str(error.value)
    assert "BAD_REQUEST" in str(error.value)
    assert "CREATE OR REFRESH" not in str(error.value)
    assert "order_id" not in str(error.value)


def test_cancelled_warehouse_statement_raises(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.CANCELED)

    with pytest.raises(ComputationError, match="CANCELED"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()


def test_warehouse_statement_is_polled_until_terminal(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history, "STATEMENT_POLL_SECONDS", 0)
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.PENDING)
    ws.statement_execution.get_statement.side_effect = [
        statement_response(StatementState.RUNNING),
        statement_response(StatementState.SUCCEEDED),
    ]

    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    ws.statement_execution.get_statement.assert_called_with("stmt-1")
    assert ws.statement_execution.get_statement.call_count == 2


def test_history_exists_checks_history_table(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    spark.catalog.tableExists.return_value = True

    assert DQIssueHistory(ws, spark, make_issue_tracking_config()).history_exists() is True
    spark.catalog.tableExists.assert_called_once_with(HISTORY)


@pytest.mark.parametrize(
    ("has_history", "has_observations", "result_micros", "expected"),
    [
        pytest.param(True, False, 1_000_025, datetime(1970, 1, 1, 0, 0, 1, 25, timezone.utc), id="history-only"),
        pytest.param(
            False, True, 2_000_000, datetime(1970, 1, 1, 0, 0, 2, tzinfo=timezone.utc), id="observations-only"
        ),
        pytest.param(True, True, 3_000_000, datetime(1970, 1, 1, 0, 0, 3, tzinfo=timezone.utc), id="both"),
        pytest.param(True, True, None, None, id="empty-tables"),
        pytest.param(False, False, None, None, id="no-tables"),
    ],
)
def test_latest_observed_run_time(
    spark: MagicMock,
    make_issue_tracking_config: MakeConfig,
    has_history: bool,
    has_observations: bool,
    result_micros: int | None,
    expected: datetime | None,
) -> None:
    config = make_issue_tracking_config()
    history_table = create_autospec(DataFrame, instance=True)
    observations_table = create_autospec(DataFrame, instance=True)
    tables = {config.history_location: history_table, config.observations_config.location: observations_table}
    existing = {config.history_location: has_history, config.observations_config.location: has_observations}
    spark.table.side_effect = tables.__getitem__
    spark.catalog.tableExists.side_effect = existing.__getitem__
    history_aggregate = history_table.agg.return_value
    observations_aggregate = observations_table.agg.return_value
    history_aggregate.select.return_value.first.return_value = Row(micros=result_micros)
    observations_aggregate.withColumnRenamed.return_value.select.return_value.first.return_value = Row(
        micros=result_micros
    )
    combined = observations_aggregate.crossJoin.return_value
    combined.select.return_value.select.return_value.first.return_value = Row(micros=result_micros)

    assert latest_observed_run_time(spark, config) == expected

    assert [call.args[0] for call in spark.table.call_args_list] == [
        name for name, exists in existing.items() if exists
    ]
    if has_history:
        history_expr = str(history_table.agg.call_args.args[0])
        assert "__START_AT" in history_expr and "__END_AT" in history_expr
    if has_observations:
        assert "max(run_time)" in str(observations_table.agg.call_args.args[0]).lower()
    if has_history and has_observations:
        observations_aggregate.crossJoin.assert_called_once_with(history_aggregate)
        assert "greatest" in str(combined.select.call_args.args[0]).lower()


@pytest.mark.parametrize("apply_as_deletes", [None, "op = 'D'"])
def test_ensure_observations_table_creates_empty_table_when_missing(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig, apply_as_deletes: str | None
) -> None:
    spark.catalog.tableExists.return_value = False
    created = create_autospec(DataFrame, instance=True)
    created.isStreaming = False
    spark.createDataFrame.return_value = created
    key_fields = [StructField("order_id", StringType(), nullable=False)]
    sequence_field = StructField("updated_at", LongType())

    DQIssueHistory(
        ws, spark, make_issue_tracking_config(sequence_by="updated_at", apply_as_deletes=apply_as_deletes)
    ).ensure_observations_table(key_fields, sequence_field)

    rows, schema = spark.createDataFrame.call_args.args
    assert rows == []
    assert [field.name for field in schema.fields] == [
        "order_id",
        "failed_fingerprints",
        "run_id",
        "run_time",
        *(["is_delete"] if apply_as_deletes is not None else []),
        "updated_at",
    ]
    saves = [recorded for recorded in created.mock_calls if recorded[0].endswith("saveAsTable")]
    assert [recorded.args for recorded in saves] == [(OBSERVATIONS,)]


def test_ensure_observations_table_leaves_existing_table_untouched(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    spark.catalog.tableExists.return_value = True

    DQIssueHistory(ws, spark, make_issue_tracking_config()).ensure_observations_table(
        [StructField("order_id", StringType())], None
    )

    spark.createDataFrame.assert_not_called()


def test_refresh_on_warehouse_is_skipped_when_table_is_busy(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.FAILED, error_code="BAD_REQUEST", error_message=BUSY_WAREHOUSE_MESSAGE
    )

    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    ws.statement_execution.execute_statement.assert_called_once()


def test_refresh_on_serverless_is_skipped_when_table_is_busy(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    spark.sql.side_effect = PySparkException(message=BUSY_SPARK_MESSAGE)

    DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=SERVERLESS_ENV).refresh()

    spark.sql.assert_called_once_with(REFRESH_SYNC)


@pytest.mark.parametrize(
    "original",
    [PySparkException(message=f"[PARSE_SYNTAX_ERROR] {REFRESH_SYNC}"), RuntimeError(REFRESH_SYNC)],
)
def test_refresh_on_serverless_raises_other_spark_errors(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig, original: Exception
) -> None:
    spark.sql.side_effect = original

    with pytest.raises(ComputationError, match="failed on Spark") as error:
        DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=SERVERLESS_ENV).refresh()

    assert str(error.value) == "Issue tracking statement failed on Spark."
    assert error.value.__cause__ is original


def test_create_on_warehouse_raises_when_table_is_busy(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.FAILED, error_message=BUSY_WAREHOUSE_MESSAGE
    )

    with pytest.raises(IssueHistoryBusyError):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()


def test_create_on_serverless_raises_when_table_is_busy(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    spark.sql.side_effect = PySparkException(message=BUSY_SPARK_MESSAGE)

    with pytest.raises(IssueHistoryBusyError):
        DQIssueHistory(ws, spark, make_issue_tracking_config(), environ=SERVERLESS_ENV).create()


def test_warehouse_statement_that_never_finishes_requests_cancellation(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history, "STATEMENT_POLL_SECONDS", 0)
    monkeypatch.setattr(history, "STATEMENT_MAX_POLLS", 2)
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.PENDING)
    ws.statement_execution.get_statement.return_value = statement_response(StatementState.RUNNING)

    with pytest.raises(ComputationError, match="cancellation was requested") as error:
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    assert "cancel request failed" not in str(error.value)
    ws.statement_execution.cancel_execution.assert_called_once_with("stmt-1")
    assert ws.statement_execution.get_statement.call_count == 2


def test_timed_out_statement_reports_when_cancel_request_fails(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history, "STATEMENT_POLL_SECONDS", 0)
    monkeypatch.setattr(history, "STATEMENT_MAX_POLLS", 0)
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.RUNNING)
    ws.statement_execution.cancel_execution.side_effect = DatabricksError("cancel refused")

    with pytest.raises(ComputationError, match="the cancel request failed"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()

    ws.statement_execution.cancel_execution.assert_called_once_with("stmt-1")


def test_warehouse_statement_without_id_is_not_polled_or_cancelled(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    ws.statement_execution.execute_statement.return_value = statement_response(
        StatementState.RUNNING, statement_id=None
    )

    with pytest.raises(ComputationError, match="no id"):
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()

    ws.statement_execution.get_statement.assert_not_called()
    ws.statement_execution.cancel_execution.assert_not_called()


@pytest.mark.parametrize("operation", ["create", "ensure"])
@pytest.mark.parametrize("table_exists", [False, True])
@pytest.mark.parametrize("invalid_field", ["keys", "mode", "format", "location"])
def test_creation_revalidates_before_catalog_access(
    ws: MagicMock,
    spark: MagicMock,
    make_issue_tracking_config: MakeConfig,
    operation: str,
    table_exists: bool,
    invalid_field: str,
) -> None:
    config = make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)
    if invalid_field == "keys":
        config.keys.clear()
    elif invalid_field == "mode":
        config.observations_config.mode = "overwrite"
    elif invalid_field == "format":
        config.observations_config.format = "parquet"
    else:
        config.observations_config.location = "not_a_three_part_name"
    spark.catalog.tableExists.return_value = table_exists
    issue_history = DQIssueHistory(ws, spark, config)

    with pytest.raises(InvalidConfigError):
        if operation == "create":
            issue_history.create()
        else:
            issue_history.ensure_observations_table([StructField("order_id", StringType())], None)

    spark.catalog.tableExists.assert_not_called()
    spark.createDataFrame.assert_not_called()
    spark.sql.assert_not_called()
    ws.statement_execution.execute_statement.assert_not_called()


def test_closed_warehouse_statement_succeeded(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.CLOSED)

    DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).create()

    ws.statement_execution.execute_statement.assert_called_once()
    ws.statement_execution.get_statement.assert_not_called()
    ws.statement_execution.cancel_execution.assert_not_called()


@pytest.mark.parametrize("cancel_error", [None, DatabricksError, TimeoutError])
def test_polling_failure_is_sanitized_and_requests_cancellation(
    ws: MagicMock,
    spark: MagicMock,
    make_issue_tracking_config: MakeConfig,
    monkeypatch: pytest.MonkeyPatch,
    cancel_error: type[Exception] | None,
) -> None:
    monkeypatch.setattr(history, "STATEMENT_POLL_SECONDS", 0)
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.PENDING)
    original = DatabricksError(f"Polling failed for {REFRESH_ASYNC}")
    ws.statement_execution.get_statement.side_effect = original
    if cancel_error is not None:
        ws.statement_execution.cancel_execution.side_effect = cancel_error("cancel refused")

    with pytest.raises(ComputationError) as error:
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    outcome = "the cancel request failed" if cancel_error is not None else "cancellation was requested"
    assert str(error.value) == f"Issue tracking statement could not be polled; {outcome}."
    assert error.value.__cause__ is original
    ws.statement_execution.get_statement.assert_called_once_with("stmt-1")
    ws.statement_execution.cancel_execution.assert_called_once_with("stmt-1")


def test_empty_environment_uses_spark(ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig) -> None:
    DQIssueHistory(ws, spark, make_issue_tracking_config(), environ={}).refresh()

    spark.sql.assert_called_once_with(REFRESH_SYNC)
    ws.statement_execution.execute_statement.assert_not_called()


def test_failed_warehouse_statement_without_error_reports_none(
    ws: MagicMock, spark: MagicMock, make_issue_tracking_config: MakeConfig
) -> None:
    ws.statement_execution.execute_statement.return_value = statement_response(StatementState.FAILED)

    with pytest.raises(ComputationError) as error:
        DQIssueHistory(ws, spark, make_issue_tracking_config(warehouse_id=WAREHOUSE_ID)).refresh()

    assert str(error.value) == "Issue tracking statement ended in state FAILED (error code: NONE)."


def test_busy_error_reexports_preserve_identity() -> None:
    assert IssueHistoryBusyError is CanonicalBusyError
    assert ExportedBusyError is CanonicalBusyError
