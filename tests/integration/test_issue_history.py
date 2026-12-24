"""Live AUTO CDC history creation, SCD Type 2 transitions, and nested sequence fields."""

import logging
from collections.abc import Callable, Generator
from datetime import datetime, timedelta

import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import IntegerType, StructField, StructType, TimestampType

from databricks.labs.lsql.backends import StatementExecutionBackend
from databricks.labs.pytester.fixtures.baseline import factory
from databricks.sdk import WorkspaceClient
from databricks.sdk.retries import retried
from databricks.sdk.service.catalog import SchemaInfo

from databricks.labs.dqx.check_funcs import is_not_null
from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.engine import DQEngineCore
from databricks.labs.dqx.issues import DQIssueHistory, build_issue_observations, build_refresh_sql
from databricks.labs.dqx.issues.history import is_busy_message
from databricks.labs.dqx.rule import DQRowRule, DQRule
from databricks.labs.dqx.sql_utils import quote_table_name

from tests.constants import TEST_CATALOG

logger = logging.getLogger(__name__)
MakeHistory = Callable[..., DQIssueHistory]
INPUT_SCHEMA = "order_id int, name string, op string, updated_at int"
T0 = datetime(2025, 1, 1, 8)
T1 = datetime(2025, 1, 1, 9)


@pytest.fixture
def reserve_issue_history_table(
    sql_backend: StatementExecutionBackend,
) -> Generator[Callable[..., str], None, None]:
    """Register each table separately so a failed drop cannot prevent cleanup of another table."""

    def create(*, location: str) -> str:
        return location

    def delete(location: str) -> None:
        sql_backend.execute(f"DROP TABLE IF EXISTS {quote_table_name(location)}")
        logger.info("Cleaned up issue history test table.")

    yield from factory("issue_history_table", create, delete)


@pytest.fixture
def make_issue_history(
    ws: WorkspaceClient,
    spark: SparkSession,
    make_schema: Callable[..., SchemaInfo],
    make_random: Callable[[int], str],
    env_or_skip: Callable[[str], str],
    reserve_issue_history_table: Callable[..., str],
) -> MakeHistory:
    """Register table names before creation so even a failed CREATE is cleaned up by the factory."""

    def create(*, warehouse: bool = True, sequence_by: str | None = None) -> DQIssueHistory:
        schema = make_schema(catalog_name=TEST_CATALOG)
        assert schema.full_name is not None
        prefix = f"{schema.full_name}.history_{make_random(8).lower()}"
        config = IssueTrackingConfig(
            keys=["order_id"],
            history_location=reserve_issue_history_table(location=f"{prefix}_history"),
            observations_config=OutputConfig(location=reserve_issue_history_table(location=f"{prefix}_observations")),
            warehouse_id=env_or_skip("DATABRICKS_WAREHOUSE_ID") if warehouse else None,
            apply_as_deletes="op = 'D'",
            sequence_by=sequence_by,
        )
        return DQIssueHistory(ws, spark, config)

    return create


@pytest.mark.parametrize(
    ("warehouse", "sequence_by"),
    [
        pytest.param(True, None, id="warehouse"),
        pytest.param(True, "updated_at", id="warehouse_sequence"),
        pytest.param(False, None, id="serverless_spark"),
    ],
)
def test_history_tracks_resolution_and_delete(
    ws: WorkspaceClient,
    spark: SparkSession,
    sql_backend: StatementExecutionBackend,
    make_issue_history: MakeHistory,
    env_or_skip: Callable[[str], str],
    warehouse: bool,
    sequence_by: str | None,
) -> None:
    """Failing keys become SCD2 versions, a passing run resolves one, and a delete closes another."""
    if not warehouse:
        env_or_skip("DATABRICKS_SERVERLESS_COMPUTE_ID")
    history = make_issue_history(warehouse=warehouse, sequence_by=sequence_by)
    config = history.config
    history.ensure_observations_table(
        [StructField("order_id", IntegerType())],
        StructField("updated_at", IntegerType()) if sequence_by else None,
    )
    checks: list[DQRule] = [DQRowRule(name="name_not_null", check_func=is_not_null, column="name")]
    fingerprint = checks[0].rule_fingerprint
    engine = DQEngineCore(workspace_client=ws, spark=spark)
    failing = spark.createDataFrame([(1, None, "I", 1), (2, None, "I", 1), (3, None, "I", 1)], INPUT_SCHEMA)
    checked = engine.apply_checks_unobserved(failing, checks)
    build_issue_observations(checked.df, config, checks, None, "failing", T0, skipped_fingerprints=set()).write.format(
        "delta"
    ).mode("append").saveAsTable(config.observations_config.location)

    history.create()
    open_issues = history.read_open_issues()
    assert open_issues is not None
    open_rows = open_issues.orderBy("order_id").collect()
    assert [(row.order_id, row.failed_fingerprints) for row in open_rows] == [
        (1, [fingerprint]),
        (2, [fingerprint]),
        (3, [fingerprint]),
    ]
    # Freeze the previous lookup before appending; later queries must read the newly refreshed history.
    previous = spark.createDataFrame(open_rows, open_issues.schema)
    passing = spark.createDataFrame([(1, "valid", "I", 2), (2, None, "I", 2), (3, None, "D", 2)], INPUT_SCHEMA)
    checked = engine.apply_checks_unobserved(passing, checks)
    build_issue_observations(
        checked.df, config, checks, previous, "passing", T1, skipped_fingerprints=set()
    ).write.format("delta").mode("append").saveAsTable(config.observations_config.location)

    history.refresh()

    @retried(
        timeout=timedelta(minutes=5),
        is_retryable=lambda error: "An automatic refresh is already active" if is_busy_message(str(error)) else None,
    )
    def wait_for_refresh() -> None:
        # ASYNC returns before ingestion completes. A synchronous refresh is a completion barrier; retry only if
        # the asynchronous or event-triggered refresh is still active.
        sql_backend.execute(build_refresh_sql(config))

    if warehouse:
        wait_for_refresh()
    versions = spark.table(config.history_location)
    expected_fields = [StructField("run_time", TimestampType())]
    if sequence_by:
        expected_fields.append(StructField("updated_at", IntegerType()))
    for column in ("__START_AT", "__END_AT"):
        observed_type = versions.schema[column].dataType.simpleString()
        logger.info(f"Observed {column} type: {observed_type}")
        assert observed_type == StructType(expected_fields).simpleString()
    assert "is_delete" not in versions.columns
    rows = (
        versions.selectExpr(
            "order_id",
            "failed_fingerprints",
            "run_id",
            "__START_AT.run_time AS start_time",
            "__END_AT.run_time AS end_time",
        )
        .orderBy("order_id", "start_time")
        .collect()
    )
    assert [(row.order_id, row.failed_fingerprints, row.run_id, row.start_time, row.end_time) for row in rows] == [
        (1, [fingerprint], "failing", T0, T1),
        (1, [], "passing", T1, None),
        (2, [fingerprint], "failing", T0, None),
        (3, [fingerprint], "failing", T0, T1),
    ]
    open_issues = history.read_open_issues()
    assert open_issues is not None
    assert [(row.order_id, row.failed_fingerprints) for row in open_issues.collect()] == [(2, [fingerprint])]
