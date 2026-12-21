import logging
from datetime import datetime, timezone
from unittest.mock import Mock, create_autospec

import pytest
from pyspark.errors import PySparkException
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.catalog import Catalog
from pyspark.sql.types import IntegerType, LongType, StringType, StructField, StructType

from databricks.sdk import WorkspaceClient

from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.issues import DQIssueHistory, IssueHistoryBusyError
from databricks.labs.dqx.issues import engine_hook
from databricks.labs.dqx.issues.engine_hook import save_issue_observations, save_issue_observations_micro_batch

RUN_TIME = datetime(2025, 1, 1, 8, 0, 0, tzinfo=timezone.utc)
CHECKED_SCHEMA = StructType(
    [
        StructField("order_id", IntegerType(), nullable=True),
        StructField("updated_at", LongType(), nullable=True),
        StructField("name", StringType(), nullable=True),
    ]
)


def _config(sequence_by: str | None = None) -> IssueTrackingConfig:
    return IssueTrackingConfig(
        keys=["order_id"],
        observations_config=OutputConfig(location="catalog.schema.observations"),
        history_location="catalog.schema.history",
        sequence_by=sequence_by,
    )


def _issue_history(config: IssueTrackingConfig, observations_exist: bool, history_exists: bool) -> Mock:
    catalog = create_autospec(Catalog, instance=True)
    catalog.tableExists.side_effect = lambda table: {
        config.observations_config.location: observations_exist,
        config.history_location: history_exists,
    }.get(table, False)
    spark = create_autospec(SparkSession, instance=True)
    spark.catalog = catalog
    issue_history = create_autospec(DQIssueHistory, instance=True)
    issue_history.config = config
    issue_history.spark = spark
    issue_history.ws = create_autospec(WorkspaceClient, instance=True)
    issue_history.history_exists.return_value = history_exists
    issue_history.read_open_issues.return_value = None
    return issue_history


def _checked_df() -> Mock:
    checked_df = create_autospec(DataFrame, instance=True)
    checked_df.select.return_value.schema = CHECKED_SCHEMA
    return checked_df


@pytest.fixture
def hook_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records the observation build and append steps of the hook, without running Spark."""
    calls: list[str] = []
    monkeypatch.setattr(engine_hook, "log_telemetry", Mock())
    monkeypatch.setattr(engine_hook, "build_issue_observations", Mock(return_value=Mock()))
    monkeypatch.setattr(engine_hook, "save_dataframe_as_table", Mock(side_effect=lambda *_: calls.append("append")))
    return calls


def _save(checked_df: DataFrame, issue_history: DQIssueHistory) -> None:
    save_issue_observations(
        checked_df,
        issue_history,
        checks=[],
        skipped_fingerprints=frozenset(),
        run_id="run-1",
        run_time=RUN_TIME,
        errors_column="_errors",
        warnings_column="_warnings",
    )


def test_missing_observations_table_is_created_before_observations_are_appended_and_history_created(hook_calls):
    config = _config()
    issue_history = _issue_history(config, observations_exist=False, history_exists=False)
    issue_history.ensure_observations_table.side_effect = lambda *args: hook_calls.append("ensure")
    issue_history.create.side_effect = lambda: hook_calls.append("create")

    _save(_checked_df(), issue_history)

    assert hook_calls == ["ensure", "append", "create"]


def test_existing_observations_table_costs_no_schema_lookup(hook_calls):
    config = _config()
    issue_history = _issue_history(config, observations_exist=True, history_exists=True)
    checked_df = _checked_df()

    _save(checked_df, issue_history)

    checked_df.select.assert_not_called()
    issue_history.ensure_observations_table.assert_not_called()
    assert hook_calls == ["append"]


def test_missing_observations_table_is_created_with_key_and_sequence_fields(hook_calls):
    config = _config(sequence_by="updated_at")
    issue_history = _issue_history(config, observations_exist=False, history_exists=True)
    checked_df = _checked_df()

    _save(checked_df, issue_history)

    checked_df.select.assert_called_once()
    key_fields, sequence_field = issue_history.ensure_observations_table.call_args.args
    assert key_fields == [CHECKED_SCHEMA.fields[0]]
    assert sequence_field == CHECKED_SCHEMA.fields[1]


def test_history_is_not_created_when_it_exists(hook_calls):
    issue_history = _issue_history(_config(), observations_exist=True, history_exists=True)

    _save(_checked_df(), issue_history)

    issue_history.create.assert_not_called()


def test_busy_history_create_is_logged_and_the_run_completes(hook_calls, caplog):
    issue_history = _issue_history(_config(), observations_exist=True, history_exists=False)
    issue_history.create.side_effect = IssueHistoryBusyError("Issue history table is already being refreshed.")

    with caplog.at_level(logging.WARNING, logger=engine_hook.__name__):
        _save(_checked_df(), issue_history)

    assert hook_calls == ["append"]
    assert "busy" in caplog.text


def _micro_batch_spark(*, observations_exist: bool, history_exists: bool, config: IssueTrackingConfig) -> Mock:
    """A Spark session for one micro-batch: the table lookups, the server clock and the history statements."""
    spark = create_autospec(SparkSession, instance=True)
    spark.catalog = create_autospec(Catalog, instance=True)
    spark.catalog.tableExists.side_effect = lambda table: {
        config.observations_config.location: observations_exist,
        config.history_location: history_exists,
    }.get(table, False)
    spark.range.return_value.select.return_value.first.return_value = [1735718400_000_000]  # 2025-01-01T08:00:00Z
    return spark


def _micro_batch(spark: Mock) -> DataFrame:
    batch_df = create_autospec(DataFrame, instance=True)
    batch_df.sparkSession = spark
    batch_df.select.return_value.schema = CHECKED_SCHEMA
    return batch_df


def _save_micro_batch(batch_df: DataFrame, config: IssueTrackingConfig) -> None:
    save_issue_observations_micro_batch(
        batch_df,
        0,
        config=config,
        checks=[],
        skipped_fingerprints=frozenset({"skipped-fp"}),
        run_id="run-7",
        errors_column="_errors",
        warnings_column="_warnings",
    )


@pytest.fixture
def micro_batch_append(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stands in for the observation build, the open-issue lookup and the append, without running Spark."""
    monkeypatch.setattr(engine_hook, "build_issue_observations", Mock(return_value=Mock(name="observations")))
    monkeypatch.setattr(engine_hook, "read_open_issues", Mock(return_value=None))
    append = Mock()
    monkeypatch.setattr(engine_hook, "save_dataframe_as_table", append)
    return append


def test_micro_batch_builds_observations_with_the_server_time_and_the_run_id(micro_batch_append, monkeypatch):
    config = _config()
    spark = _micro_batch_spark(observations_exist=True, history_exists=True, config=config)
    build = Mock(return_value=Mock(name="observations"))
    monkeypatch.setattr(engine_hook, "build_issue_observations", build)

    _save_micro_batch(_micro_batch(spark), config)

    args, kwargs = build.call_args
    assert args[4] == "run-7"
    assert args[5] == RUN_TIME
    assert args[6] == frozenset({"skipped-fp"})
    assert kwargs["errors_column"] == "_errors"
    assert kwargs["warnings_column"] == "_warnings"
    micro_batch_append.assert_called_once()
    assert micro_batch_append.call_args.args[1] == config.observations_config


def test_micro_batch_creates_the_observations_table_on_first_use(micro_batch_append):
    config = _config(sequence_by="updated_at")
    spark = _micro_batch_spark(observations_exist=False, history_exists=True, config=config)
    batch_df = _micro_batch(spark)

    _save_micro_batch(batch_df, config)

    batch_df.select.assert_called_once()
    # The empty observations table is appended first, then the observations of the micro-batch.
    assert micro_batch_append.call_count == 2
    assert micro_batch_append.call_args_list[0].args[0] is spark.createDataFrame.return_value


def test_micro_batch_creates_the_history_through_spark_sql_when_missing(micro_batch_append):
    config = _config()
    spark = _micro_batch_spark(observations_exist=True, history_exists=False, config=config)

    _save_micro_batch(_micro_batch(spark), config)

    spark.sql.assert_called_once()
    assert "CREATE OR REFRESH STREAMING TABLE" in spark.sql.call_args.args[0]


def test_micro_batch_does_not_create_an_existing_history(micro_batch_append):
    config = _config()
    spark = _micro_batch_spark(observations_exist=True, history_exists=True, config=config)

    _save_micro_batch(_micro_batch(spark), config)

    spark.sql.assert_not_called()


def test_micro_batch_logs_a_busy_history_and_completes(micro_batch_append, caplog):
    config = _config()
    spark = _micro_batch_spark(observations_exist=True, history_exists=False, config=config)
    spark.sql.side_effect = PySparkException(message="A refresh is already running in the background")

    with caplog.at_level(logging.WARNING, logger=engine_hook.__name__):
        _save_micro_batch(_micro_batch(spark), config)

    micro_batch_append.assert_called_once()
    assert "busy" in caplog.text


def test_micro_batch_raises_other_history_errors(micro_batch_append):
    config = _config()
    spark = _micro_batch_spark(observations_exist=True, history_exists=False, config=config)
    spark.sql.side_effect = PySparkException(message="Table is not a streaming table")

    with pytest.raises(PySparkException, match="not a streaming table"):
        _save_micro_batch(_micro_batch(spark), config)


def test_server_run_time_reads_the_spark_server_clock():
    spark = _micro_batch_spark(observations_exist=True, history_exists=True, config=_config())

    assert engine_hook.server_run_time(spark) == RUN_TIME
