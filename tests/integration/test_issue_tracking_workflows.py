"""
Integration tests for issue tracking on run configs: the multi-dataset batch path (spec 5.5).
Streaming end-to-end coverage lives in e2e tests.

No test creates a streaming history table here. The history location of each test holds an empty table with the
columns of an issue history, so the save hook sees the history as existing and does not create the streaming table.
The open-issue lookup then reads the observations, which is the same path it takes while the history lags behind.
Creating the streaming history table is covered by *test_issue_tracking_save.py*.
"""

import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import ArrayType, IntegerType, StringType, StructField, StructType, TimestampType

from databricks.labs.pytester.fixtures.baseline import factory

from databricks.labs.dqx.checks_serializer import deserialize_checks
from databricks.labs.dqx.config import (
    InputConfig,
    IssueTrackingConfig,
    OutputConfig,
    RunConfig,
    WorkspaceFileChecksStorageConfig,
)
from databricks.labs.dqx.engine import DQEngine

from tests.constants import TEST_CATALOG

INPUT_SCHEMA = "order_id int, name string, amount int"
CHECKS = [
    {
        "name": "name_not_null",
        "criticality": "error",
        "check": {"function": "is_not_null", "arguments": {"column": "name"}},
    },
    {
        "name": "amount_in_range",
        "criticality": "error",
        "check": {"function": "is_in_range", "arguments": {"column": "amount", "min_limit": 0, "max_limit": 100}},
    },
]
FINGERPRINTS = {check.name: check.rule_fingerprint for check in deserialize_checks(CHECKS)}
FP_NAME = FINGERPRINTS["name_not_null"]
FP_AMOUNT = FINGERPRINTS["amount_in_range"]

# Columns of an issue history table, as the open-issue lookup reads them: the keys, run_time, failed_fingerprints
# and the AUTO CDC __START_AT and __END_AT structs.
_RUN_TIME_STRUCT = StructType([StructField("run_time", TimestampType(), nullable=True)])
HISTORY_PLACEHOLDER_SCHEMA = StructType(
    [
        StructField("order_id", IntegerType(), nullable=True),
        StructField("run_time", TimestampType(), nullable=True),
        StructField("failed_fingerprints", ArrayType(StringType()), nullable=True),
        StructField("__START_AT", _RUN_TIME_STRUCT, nullable=True),
        StructField("__END_AT", _RUN_TIME_STRUCT, nullable=True),
    ]
)


@pytest.fixture
def make_history_placeholder(spark: SparkSession):
    """Factory for an empty table with the columns of an issue history, at the history location.

    The table is dropped even when the test fails.
    """

    def create(*, location: str) -> str:
        spark.createDataFrame([], HISTORY_PLACEHOLDER_SCHEMA).write.format("delta").mode("overwrite").saveAsTable(
            location
        )
        return location

    def delete(location: str) -> None:
        spark.sql(f"DROP TABLE IF EXISTS {location}")

    yield from factory("issue history placeholder", create, delete)


def _save_checks(ws, spark: SparkSession, make_directory) -> str:
    """Saves the checks to a workspace file and returns its location."""
    checks_location = f"{make_directory().absolute()}/checks.yml"
    DQEngine(ws, spark=spark).save_checks(CHECKS, config=WorkspaceFileChecksStorageConfig(location=checks_location))
    return checks_location


def _observations(spark: SparkSession, table: str) -> list[tuple[int, list[str]]]:
    rows = spark.table(table).select("order_id", "failed_fingerprints").collect()
    return sorted((row["order_id"], sorted(row["failed_fingerprints"])) for row in rows)


def test_two_run_configs_write_observations_per_dataset_without_cross_contamination(
    ws, spark, make_schema, make_random, make_directory, make_history_placeholder
):
    schema = make_schema(catalog_name=TEST_CATALOG)
    base = f"{TEST_CATALOG}.{schema.name}"
    suffix = make_random(8).lower()
    input_a, input_b = f"{base}.input_a_{suffix}", f"{base}.input_b_{suffix}"
    output_a, output_b = f"{base}.output_a_{suffix}", f"{base}.output_b_{suffix}"
    observations_a, observations_b = f"{base}.observations_a_{suffix}", f"{base}.observations_b_{suffix}"
    metrics_a, metrics_b = f"{base}.metrics_a_{suffix}", f"{base}.metrics_b_{suffix}"
    history_a = make_history_placeholder(location=f"{base}.history_a_{suffix}")
    history_b = make_history_placeholder(location=f"{base}.history_b_{suffix}")

    # Both datasets have order 1 with an issue, but a different one: the observations must not mix them up.
    spark.createDataFrame([(1, None, 10), (2, "x", 20), (3, "x", 30)], INPUT_SCHEMA).write.format("delta").mode(
        "overwrite"
    ).saveAsTable(input_a)
    spark.createDataFrame([(1, "x", 500), (2, "x", 20), (3, None, 30)], INPUT_SCHEMA).write.format("delta").mode(
        "overwrite"
    ).saveAsTable(input_b)
    checks_location = _save_checks(ws, spark, make_directory)

    run_configs = [
        RunConfig(
            name=f"orders_{name}",
            input_config=InputConfig(location=input_table),
            output_config=OutputConfig(location=output),
            metrics_config=OutputConfig(location=metrics),
            checks_location=checks_location,
            issue_tracking=IssueTrackingConfig(
                keys=["order_id"],
                observations_config=OutputConfig(location=observations),
                history_location=history,
            ),
        )
        for name, input_table, output, observations, metrics, history in (
            ("a", input_a, output_a, observations_a, metrics_a, history_a),
            ("b", input_b, output_b, observations_b, metrics_b, history_b),
        )
    ]

    DQEngine(ws, spark=spark).apply_checks_and_save_in_tables(run_configs=run_configs)

    assert spark.table(output_a).count() == 3
    assert spark.table(output_b).count() == 3
    assert _observations(spark, observations_a) == [(1, [FP_NAME])]
    assert _observations(spark, observations_b) == [(1, [FP_AMOUNT]), (3, [FP_NAME])]
