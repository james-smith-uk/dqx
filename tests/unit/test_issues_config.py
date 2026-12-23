from collections.abc import Callable
from datetime import datetime
from unittest.mock import create_autospec

import pytest
from pyspark.sql import DataFrame, SparkSession

from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.errors import InvalidConfigError, UnsafeSqlQueryError
from databricks.labs.dqx.issues import build_issue_observations, read_open_issues

MakeConfig = Callable[..., IssueTrackingConfig]

OBSERVATIONS = "main.dq.orders_observations"
HISTORY = "main.dq.orders_history"


def test_valid_defaults_are_accepted(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config()

    assert config.refresh_interval == "5 MINUTES"
    assert config.observation_retention_days == 90
    assert config.track_warnings is True


@pytest.mark.parametrize("keys", [[], [" "], ["order_id", "ORDER_ID"], "order_id", ["order_id", 1], [None]])
def test_rejects_invalid_keys(keys: object, make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError):
        make_issue_tracking_config(keys=keys)


def test_bare_string_key_is_rejected_not_split_into_characters(make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="list of column names"):
        make_issue_tracking_config(keys="order_id")


@pytest.mark.parametrize("reserved", ["failed_fingerprints", "RUN_ID", "run_time", "is_delete", "__START_AT"])
def test_rejects_reserved_key_names(reserved: str, make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="reserved"):
        make_issue_tracking_config(keys=["order_id", reserved])


def test_rejects_reserved_sequence_by(make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="reserved"):
        make_issue_tracking_config(sequence_by="Run_Time")


def test_rejects_sequence_by_that_is_a_key(make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="key column"):
        make_issue_tracking_config(sequence_by="Order_Id")


def test_accepts_sequence_by_that_is_not_a_key(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config(sequence_by="updated_at")

    assert config.sequence_by == "updated_at"


@pytest.mark.parametrize("sequence_by", ["", "   "])
def test_rejects_blank_sequence_by(sequence_by: str, make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="sequence_by"):
        make_issue_tracking_config(sequence_by=sequence_by)


@pytest.mark.parametrize("warehouse_id", ["", "  "])
def test_rejects_blank_warehouse_id(warehouse_id: str, make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="warehouse_id"):
        make_issue_tracking_config(warehouse_id=warehouse_id)


def test_accepts_unset_warehouse_id(make_issue_tracking_config: MakeConfig) -> None:
    assert make_issue_tracking_config(warehouse_id=None).warehouse_id is None


@pytest.mark.parametrize("mode", ["overwrite", "merge", "APPEND"])
def test_rejects_observations_mode_other_than_append(mode: str, make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="mode"):
        make_issue_tracking_config(observations_config=OutputConfig(location=OBSERVATIONS, mode=mode))


@pytest.mark.parametrize("location", ["orders_observations", "main.orders", "/Volumes/main/dq/obs", "main.dq.`a b"])
def test_rejects_observations_location_that_is_not_three_part_table(
    location: str, make_issue_tracking_config: MakeConfig
) -> None:
    with pytest.raises(InvalidConfigError, match="observations_config.location"):
        make_issue_tracking_config(observations_config=OutputConfig(location=location))


@pytest.mark.parametrize("location", ["orders_history", "main.dq.history; DROP TABLE x"])
def test_rejects_history_location_that_is_not_three_part_table(
    location: str, make_issue_tracking_config: MakeConfig
) -> None:
    with pytest.raises(InvalidConfigError, match="history_location"):
        make_issue_tracking_config(history_location=location)


def test_rejects_same_observations_and_history_table(make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="different tables"):
        make_issue_tracking_config(history_location=OBSERVATIONS)


@pytest.mark.parametrize("history", ["main.dq.orders_obs", "main.dq.`orders_obs`", "MAIN.DQ.Orders_Obs"])
def test_rejects_same_table_regardless_of_case_or_backtick_quoting(
    make_issue_tracking_config: MakeConfig, history: str
) -> None:
    with pytest.raises(InvalidConfigError, match="different tables"):
        make_issue_tracking_config(
            observations_config=OutputConfig(location="main.dq.Orders_Obs"), history_location=history
        )


def test_accepts_quoted_three_part_history_location(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config(history_location="main.dq.`orders history`")

    assert config.history_location == "main.dq.`orders history`"


def test_accepts_safe_apply_as_deletes(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config(apply_as_deletes="op = 'D'")

    assert config.apply_as_deletes == "op = 'D'"


def test_rejects_unsafe_apply_as_deletes(make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(UnsafeSqlQueryError):
        make_issue_tracking_config(apply_as_deletes="op = 'D'; DROP TABLE main.dq.orders")


@pytest.mark.parametrize("predicate", ["", "   "])
def test_rejects_blank_apply_as_deletes(predicate: str, make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="apply_as_deletes"):
        make_issue_tracking_config(apply_as_deletes=predicate)


@pytest.mark.parametrize("interval", ["5 MINUTES", "1 MINUTE", "2 HOURS", "1 HOUR"])
def test_accepts_supported_refresh_intervals(interval: str, make_issue_tracking_config: MakeConfig) -> None:
    assert make_issue_tracking_config(refresh_interval=interval).refresh_interval == interval


@pytest.mark.parametrize(
    "interval",
    [
        "5 SECONDS",
        "0 MINUTES",
        "5MINUTES",
        "five MINUTES",
        "5 MINUTES\n",
        " 5 MINUTES",
        "5 DAYS",
        "-1 HOURS",
        "1234567 MINUTES",
        "99999999999999999999 HOURS",
    ],
)
def test_rejects_invalid_refresh_intervals(interval: str, make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="refresh_interval"):
        make_issue_tracking_config(refresh_interval=interval)


def test_validate_rejects_refresh_interval_changed_after_construction(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config()

    config.refresh_interval = "5 MINUTES; DROP TABLE x"

    with pytest.raises(InvalidConfigError, match="refresh_interval"):
        config.validate()


@pytest.mark.parametrize("days", [0, -1])
def test_rejects_non_positive_retention(days: int, make_issue_tracking_config: MakeConfig) -> None:
    with pytest.raises(InvalidConfigError, match="observation_retention_days"):
        make_issue_tracking_config(observation_retention_days=days)


def test_build_issue_observations_revalidates_config(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config()
    config.keys = []
    checked_df = create_autospec(DataFrame)

    with pytest.raises(InvalidConfigError, match="at least one key"):
        build_issue_observations(
            checked_df, config, [], None, run_id="run-1", run_time=datetime(2025, 1, 1), skipped_fingerprints=set()
        )


def test_read_open_issues_revalidates_config(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config()
    config.keys = []
    spark = create_autospec(SparkSession)

    with pytest.raises(InvalidConfigError, match="at least one key"):
        read_open_issues(spark, config)


def test_read_open_issues_rejects_unsafe_apply_as_deletes_set_after_construction(
    make_issue_tracking_config: MakeConfig,
) -> None:
    config = make_issue_tracking_config(apply_as_deletes="op = 'D'")
    config.apply_as_deletes = "op = 'D'; DROP TABLE main.dq.orders"
    spark = create_autospec(SparkSession)

    with pytest.raises(UnsafeSqlQueryError):
        read_open_issues(spark, config)


def test_build_issue_observations_rejects_unsafe_apply_as_deletes_set_after_construction(
    make_issue_tracking_config: MakeConfig,
) -> None:
    config = make_issue_tracking_config(apply_as_deletes="op = 'D'")
    config.apply_as_deletes = "op = 'D'; DROP TABLE main.dq.orders"
    checked_df = create_autospec(DataFrame)

    with pytest.raises(UnsafeSqlQueryError):
        build_issue_observations(
            checked_df, config, [], None, run_id="run-1", run_time=datetime(2025, 1, 1), skipped_fingerprints=set()
        )
