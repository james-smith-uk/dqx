import logging
from datetime import datetime, timezone
from collections.abc import Callable
from unittest.mock import Mock, create_autospec

import pytest
import pyspark.sql.functions as F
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
OBSERVATIONS_LOCATION = "catalog.schema.observations"


def _config(sequence_by: str | None = None) -> IssueTrackingConfig:
    return IssueTrackingConfig(
        keys=["order_id"],
        observations_config=OutputConfig(location=OBSERVATIONS_LOCATION),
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


@pytest.fixture
def make_checked_df(make_dataframe_mock) -> Callable[[], Mock]:
    """Builds batch checked DataFrames whose key and sequence columns have the fields of *CHECKED_SCHEMA*."""

    def create() -> Mock:
        checked_df = make_dataframe_mock()
        checked_df.select.return_value.schema = CHECKED_SCHEMA
        return checked_df

    return create


def _hook_steps(checked_df: Mock, issue_history: Mock) -> Mock:
    """Records the calls of the hook on the checked data and the issue history in one ordered list."""
    steps = Mock()
    steps.attach_mock(checked_df, "checked_df")
    steps.attach_mock(issue_history, "issue_history")
    return steps


def _step_names(steps: Mock) -> list[str]:
    """Names the hook's steps in call order: *ensure*, *append* (a write to the observations table) and *create*."""
    names = []
    for name, args, _ in steps.mock_calls:
        if name == "issue_history.ensure_observations_table":
            names.append("ensure")
        elif name == "issue_history.create":
            names.append("create")
        elif name.endswith(".saveAsTable") and args == (OBSERVATIONS_LOCATION,):
            names.append("append")
    return names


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


def test_missing_observations_table_is_created_before_observations_are_appended_and_history_created(make_checked_df):
    checked_df = make_checked_df()
    issue_history = _issue_history(_config(), observations_exist=False, history_exists=False)
    steps = _hook_steps(checked_df, issue_history)

    _save(checked_df, issue_history)

    assert _step_names(steps) == ["ensure", "append", "create"]


def test_observations_carry_the_run_id_and_run_time(make_checked_df, observation_columns):
    checked_df = make_checked_df()
    issue_history = _issue_history(_config(), observations_exist=True, history_exists=True)

    _save(checked_df, issue_history)

    columns = observation_columns(checked_df)
    assert str(F.lit("run-1").alias("run_id")) in columns
    assert str(F.lit(RUN_TIME).alias("run_time")) in columns


def test_existing_observations_table_costs_no_schema_lookup(make_checked_df):
    checked_df = make_checked_df()
    issue_history = _issue_history(_config(), observations_exist=True, history_exists=True)
    steps = _hook_steps(checked_df, issue_history)

    _save(checked_df, issue_history)

    checked_df.select.assert_not_called()
    issue_history.ensure_observations_table.assert_not_called()
    assert _step_names(steps) == ["append"]


def test_missing_observations_table_is_created_with_key_and_sequence_fields(make_checked_df):
    issue_history = _issue_history(_config(sequence_by="updated_at"), observations_exist=False, history_exists=True)
    checked_df = make_checked_df()

    _save(checked_df, issue_history)

    checked_df.select.assert_called_once()
    key_fields, sequence_field = issue_history.ensure_observations_table.call_args.args
    assert key_fields == [CHECKED_SCHEMA.fields[0]]
    assert sequence_field == CHECKED_SCHEMA.fields[1]


def test_history_is_not_created_when_it_exists(make_checked_df):
    issue_history = _issue_history(_config(), observations_exist=True, history_exists=True)

    _save(make_checked_df(), issue_history)

    issue_history.create.assert_not_called()


def test_busy_history_create_is_logged_and_the_run_completes(make_checked_df, caplog):
    checked_df = make_checked_df()
    issue_history = _issue_history(_config(), observations_exist=True, history_exists=False)
    issue_history.create.side_effect = IssueHistoryBusyError("Issue history table is already being refreshed.")
    steps = _hook_steps(checked_df, issue_history)

    with caplog.at_level(logging.WARNING, logger=engine_hook.__name__):
        _save(checked_df, issue_history)

    assert _step_names(steps) == ["append", "create"]
    assert "busy" in caplog.text


def test_server_run_time_reads_the_spark_server_clock():
    spark = create_autospec(SparkSession, instance=True)
    spark.range.return_value.select.return_value.first.return_value = [1735718400_000_000]  # 2025-01-01T08:00:00Z

    assert engine_hook.server_run_time(spark) == RUN_TIME


def _micro_batch_spark(
    make_dataframe_mock: Callable[..., Mock],
    *,
    observations_exist: bool,
    history_exists: bool,
    config: IssueTrackingConfig,
) -> Mock:
    """A Spark session for one micro-batch: the table lookups, the server clock and the history statements."""
    spark = create_autospec(SparkSession, instance=True)
    spark.catalog = create_autospec(Catalog, instance=True)
    spark.catalog.tableExists.side_effect = lambda table: {
        config.observations_config.location: observations_exist,
        config.history_location: history_exists,
    }.get(table, False)
    spark.range.return_value.select.return_value.first.return_value = [1735718400_000_000]  # 2025-01-01T08:00:00Z
    spark.createDataFrame.return_value = make_dataframe_mock()
    return spark


@pytest.fixture
def make_micro_batch(make_dataframe_mock) -> Callable[..., tuple[Mock, Mock]]:
    """Builds a checked micro-batch and its Spark session.

    The session is reached through the micro-batch, so the writes of both are recorded on the micro-batch in order.
    """

    def create(*, config: IssueTrackingConfig, observations_exist: bool, history_exists: bool) -> tuple[Mock, Mock]:
        spark = _micro_batch_spark(
            make_dataframe_mock, observations_exist=observations_exist, history_exists=history_exists, config=config
        )
        batch_df = make_dataframe_mock()
        batch_df.sparkSession = spark
        batch_df.select.return_value.schema = CHECKED_SCHEMA
        return batch_df, spark

    return create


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


def test_micro_batch_appends_observations_with_the_server_time_and_the_run_id(
    make_micro_batch, observation_columns, written_locations
):
    config = _config()
    batch_df, _ = make_micro_batch(config=config, observations_exist=True, history_exists=True)

    _save_micro_batch(batch_df, config)

    columns = observation_columns(batch_df)
    assert str(F.lit("run-7").alias("run_id")) in columns
    assert str(F.lit(RUN_TIME).alias("run_time")) in columns
    assert written_locations(batch_df) == [OBSERVATIONS_LOCATION]


def test_micro_batch_creates_the_observations_table_on_first_use(make_micro_batch, written_locations):
    config = _config(sequence_by="updated_at")
    batch_df, spark = make_micro_batch(config=config, observations_exist=False, history_exists=True)

    _save_micro_batch(batch_df, config)

    batch_df.select.assert_called_once()
    schema = spark.createDataFrame.call_args.args[1]
    assert schema["order_id"] == CHECKED_SCHEMA["order_id"]
    # The empty observations table is written first, then the observations of the micro-batch.
    assert written_locations(spark) == [OBSERVATIONS_LOCATION]
    assert written_locations(batch_df) == [OBSERVATIONS_LOCATION, OBSERVATIONS_LOCATION]


def test_micro_batch_creates_the_history_through_spark_sql_when_missing(make_micro_batch):
    config = _config()
    batch_df, spark = make_micro_batch(config=config, observations_exist=True, history_exists=False)

    _save_micro_batch(batch_df, config)

    spark.sql.assert_called_once()
    assert "CREATE OR REFRESH STREAMING TABLE" in spark.sql.call_args.args[0]


def test_micro_batch_does_not_create_an_existing_history(make_micro_batch):
    config = _config()
    batch_df, spark = make_micro_batch(config=config, observations_exist=True, history_exists=True)

    _save_micro_batch(batch_df, config)

    spark.sql.assert_not_called()


def test_micro_batch_logs_a_busy_history_and_completes(make_micro_batch, written_locations, caplog):
    config = _config()
    batch_df, spark = make_micro_batch(config=config, observations_exist=True, history_exists=False)
    spark.sql.side_effect = PySparkException(message="A refresh is already running in the background")

    with caplog.at_level(logging.WARNING, logger=engine_hook.__name__):
        _save_micro_batch(batch_df, config)

    assert written_locations(batch_df) == [OBSERVATIONS_LOCATION]
    assert "busy" in caplog.text


def test_micro_batch_raises_other_history_errors(make_micro_batch):
    config = _config()
    batch_df, spark = make_micro_batch(config=config, observations_exist=True, history_exists=False)
    spark.sql.side_effect = PySparkException(message="Table is not a streaming table")

    with pytest.raises(PySparkException, match="not a streaming table"):
        _save_micro_batch(batch_df, config)
