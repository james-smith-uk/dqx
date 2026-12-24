from collections.abc import Callable

import pytest

from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.errors import InvalidConfigError
from databricks.labs.dqx.issues.ddl import build_history_ddl, build_refresh_sql

MakeConfig = Callable[..., IssueTrackingConfig]

OBSERVATIONS = "main.dq.orders_observations"
HISTORY = "main.dq.orders_history"


def test_history_ddl_without_deletes_or_sequence(make_issue_tracking_config: MakeConfig) -> None:
    ddl = build_history_ddl(make_issue_tracking_config())

    assert ddl == (
        "CREATE OR REFRESH STREAMING TABLE `main`.`dq`.`orders_history`\n"
        "  TRIGGER ON UPDATE AT MOST EVERY INTERVAL 5 MINUTES\n"
        "FLOW AUTO CDC\n"
        "  FROM stream(`main`.`dq`.`orders_observations`) WITH (skipChangeCommits = true)\n"
        "  KEYS (`order_id`)\n"
        "  SEQUENCE BY struct(`run_time`)\n"
        "  STORED AS SCD TYPE 2\n"
        "  TRACK HISTORY ON (`failed_fingerprints`)"
    )


def test_history_ddl_with_deletes_and_sequence_by(make_issue_tracking_config: MakeConfig) -> None:
    ddl = build_history_ddl(
        make_issue_tracking_config(keys=["order_id", "line_no"], apply_as_deletes="op = 'D'", sequence_by="updated_at")
    )

    assert ddl == (
        "CREATE OR REFRESH STREAMING TABLE `main`.`dq`.`orders_history`\n"
        "  TRIGGER ON UPDATE AT MOST EVERY INTERVAL 5 MINUTES\n"
        "FLOW AUTO CDC\n"
        "  FROM stream(`main`.`dq`.`orders_observations`) WITH (skipChangeCommits = true)\n"
        "  KEYS (`order_id`, `line_no`)\n"
        "  APPLY AS DELETE WHEN `is_delete`\n"
        "  SEQUENCE BY struct(`run_time`, `updated_at`)\n"
        "  COLUMNS * EXCEPT (`is_delete`)\n"
        "  STORED AS SCD TYPE 2\n"
        "  TRACK HISTORY ON (`failed_fingerprints`)"
    )


def test_history_ddl_quotes_keys_and_sequence_with_spaces_and_backticks(make_issue_tracking_config: MakeConfig) -> None:
    ddl = build_history_ddl(make_issue_tracking_config(keys=["order id", "a`b"], sequence_by="updated at"))

    assert "  KEYS (`order id`, `a``b`)\n" in ddl
    assert "  SEQUENCE BY struct(`run_time`, `updated at`)\n" in ddl


def test_history_ddl_keeps_quoted_history_location_parts_once(make_issue_tracking_config: MakeConfig) -> None:
    ddl = build_history_ddl(make_issue_tracking_config(history_location="main.dq.`orders history`"))

    assert ddl.startswith("CREATE OR REFRESH STREAMING TABLE `main`.`dq`.`orders history`\n")


def test_history_ddl_uses_configured_interval(make_issue_tracking_config: MakeConfig) -> None:
    ddl = build_history_ddl(make_issue_tracking_config(refresh_interval="1 HOUR"))

    assert "TRIGGER ON UPDATE AT MOST EVERY INTERVAL 1 HOUR\n" in ddl


def test_history_ddl_quotes_observations_location_from_config(make_issue_tracking_config: MakeConfig) -> None:
    ddl = build_history_ddl(
        make_issue_tracking_config(observations_config=OutputConfig(location="main.dq.`obs-table`"))
    )

    assert "  FROM stream(`main`.`dq`.`obs-table`) WITH (skipChangeCommits = true)\n" in ddl


def test_refresh_sql_without_async(make_issue_tracking_config: MakeConfig) -> None:
    assert build_refresh_sql(make_issue_tracking_config()) == "REFRESH STREAMING TABLE `main`.`dq`.`orders_history`"


def test_refresh_sql_with_async(make_issue_tracking_config: MakeConfig) -> None:
    assert build_refresh_sql(make_issue_tracking_config(), run_async=True) == (
        "REFRESH STREAMING TABLE `main`.`dq`.`orders_history` ASYNC"
    )


def test_history_ddl_rejects_config_changed_after_construction(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config()
    config.refresh_interval = "5 MINUTES; DROP TABLE x"

    with pytest.raises(InvalidConfigError):
        build_history_ddl(config)


def test_refresh_sql_rejects_config_changed_after_construction(make_issue_tracking_config: MakeConfig) -> None:
    config = make_issue_tracking_config()
    config.refresh_interval = "5 MINUTES; DROP TABLE x"

    with pytest.raises(InvalidConfigError):
        build_refresh_sql(config)
