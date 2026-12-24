from unittest.mock import create_autospec

import pytest
from pyspark.sql import DataFrame

from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.errors import InvalidConfigError, InvalidParameterError
from databricks.labs.dqx.issues.episodes import build_episode_view_ddl, build_issue_episodes

EXPECTED_VIEW_DDL = """CREATE OR REPLACE VIEW `main`.`dq`.`orders_issue_episodes` AS
WITH versions AS (
  SELECT `order_id`, `failed_fingerprints`, `run_id`, `run_time`, `__START_AT` AS `_dqx_start_at`, `__END_AT` AS `_dqx_end_at`,
    `__START_AT`.`run_time` AS `_dqx_start_time`, `__END_AT`.`run_time` AS `_dqx_end_time`
  FROM `main`.`dq`.`orders_issue_history`
),
ordered AS (
  SELECT *,
    row_number() OVER (PARTITION BY `order_id` ORDER BY `_dqx_start_at`, `_dqx_end_at` NULLS LAST) AS `_dqx_version_idx`,
    CASE WHEN `_dqx_end_at` = lead(`_dqx_start_at`) OVER (PARTITION BY `order_id` ORDER BY `_dqx_start_at`, `_dqx_end_at` NULLS LAST)
      THEN lead(`run_id`) OVER (PARTITION BY `order_id` ORDER BY `_dqx_start_at`, `_dqx_end_at` NULLS LAST) END AS `_dqx_next_run_id`,
    CASE WHEN `_dqx_end_at` = lead(`_dqx_start_at`) OVER (PARTITION BY `order_id` ORDER BY `_dqx_start_at`, `_dqx_end_at` NULLS LAST)
      THEN lead(`run_time`) OVER (PARTITION BY `order_id` ORDER BY `_dqx_start_at`, `_dqx_end_at` NULLS LAST) END AS `_dqx_next_run_time`
  FROM versions
),
present AS (
  SELECT `order_id`, `_dqx_version_idx`, `_dqx_start_time`, `_dqx_end_time`, `run_id`, `run_time`, `_dqx_next_run_id`, `_dqx_next_run_time`,
    explode(`failed_fingerprints`) AS `rule_fingerprint`
  FROM ordered
),
with_previous AS (
  SELECT *,
    lag(`_dqx_version_idx`) OVER (PARTITION BY `order_id`, `rule_fingerprint` ORDER BY `_dqx_version_idx`) AS `_dqx_prev_idx`,
    lag(`_dqx_next_run_id`) OVER (PARTITION BY `order_id`, `rule_fingerprint` ORDER BY `_dqx_version_idx`) AS `_dqx_prev_next_run_id`
  FROM present
),
with_gaps AS (
  SELECT *,
    CASE WHEN `_dqx_prev_idx` <=> `_dqx_version_idx` - 1 AND `_dqx_prev_next_run_id` IS NOT NULL THEN 0 ELSE 1 END
      AS `_dqx_new_episode`
  FROM with_previous
),
islands AS (
  SELECT *,
    sum(`_dqx_new_episode`) OVER (PARTITION BY `order_id`, `rule_fingerprint` ORDER BY `_dqx_version_idx`
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS `_dqx_episode_no`
  FROM with_gaps
),
episodes AS (
  SELECT `order_id`, `rule_fingerprint`, `_dqx_episode_no`,
    min_by(`_dqx_start_time`, `_dqx_version_idx`) AS `valid_from`,
    min_by(`run_id`, `_dqx_version_idx`) AS `opened_run_id`,
    min_by(`run_time`, `_dqx_version_idx`) AS `_dqx_opened_run_time`,
    max_by(`_dqx_end_time`, `_dqx_version_idx`) AS `valid_to`,
    max_by(`_dqx_next_run_id`, `_dqx_version_idx`) AS `resolved_run_id`,
    max_by(`_dqx_next_run_time`, `_dqx_version_idx`) AS `_dqx_resolved_run_time`
  FROM islands
  GROUP BY `order_id`, `rule_fingerprint`, `_dqx_episode_no`
),
entries AS (
  SELECT `run_id`, `run_time`, `entry`.`check_name` AS `check_name`, `entry`.`rule_fingerprint` AS `rule_fingerprint`
  FROM `main`.`dq`.`dq_metrics`
  LATERAL VIEW explode(from_json(`metric_value`, 'ARRAY<STRUCT<check_name: STRING, rule_fingerprint: STRING>>')) AS `entry`
  WHERE `metric_name` = 'check_metrics'
),
check_entries AS (
  SELECT `run_id`, `run_time`, `rule_fingerprint`, min(`check_name`) AS `check_name`
  FROM entries
  GROUP BY `run_id`, `run_time`, `rule_fingerprint`
),
latest_names AS (
  SELECT `rule_fingerprint`, max_by(`check_name`, struct(`run_time`, `run_id`)) AS `_dqx_latest_check_name`
  FROM check_entries
  GROUP BY `rule_fingerprint`
),
run_refs AS (
  SELECT `opened_run_id` AS `_dqx_ref_run_id`, `_dqx_opened_run_time` AS `_dqx_ref_time` FROM episodes
  UNION
  SELECT `resolved_run_id` AS `_dqx_ref_run_id`, `_dqx_resolved_run_time` AS `_dqx_ref_time` FROM episodes
  WHERE `resolved_run_id` IS NOT NULL
),
resolution_points AS (
  SELECT DISTINCT `run_id` AS `_dqx_ref_run_id`, `run_time` AS `_dqx_point_time`, 0 AS `_dqx_point_kind`,
    `run_time` AS `_dqx_metrics_time`
  FROM check_entries
  UNION ALL
  SELECT `_dqx_ref_run_id`, `_dqx_ref_time` AS `_dqx_point_time`, 1 AS `_dqx_point_kind`,
    CAST(NULL AS TIMESTAMP) AS `_dqx_metrics_time`
  FROM run_refs
),
as_of AS (
  SELECT `_dqx_ref_run_id`, `_dqx_point_time`, `_dqx_point_kind`,
    last(`_dqx_metrics_time`, true) OVER (PARTITION BY `_dqx_ref_run_id` ORDER BY `_dqx_point_time`, `_dqx_point_kind`
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS `_dqx_as_of_time`,
    first(`_dqx_metrics_time`) OVER (PARTITION BY `_dqx_ref_run_id` ORDER BY `_dqx_point_kind`, `_dqx_metrics_time`
      ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS `_dqx_earliest_time`
  FROM resolution_points
),
resolved_times AS (
  SELECT `_dqx_ref_run_id`, `_dqx_point_time` AS `_dqx_ref_time`,
    coalesce(`_dqx_as_of_time`, `_dqx_earliest_time`) AS `_dqx_resolved_time`
  FROM as_of
  WHERE `_dqx_point_kind` = 1
),
rule_sets AS (
  SELECT t.`_dqx_ref_run_id`, t.`_dqx_ref_time`, c.`rule_fingerprint`, c.`check_name`
  FROM resolved_times t
  JOIN check_entries c ON c.`run_id` = t.`_dqx_ref_run_id` AND c.`run_time` <=> t.`_dqx_resolved_time`
),
named AS (
  SELECT e.`order_id`, e.`rule_fingerprint`, e.`_dqx_episode_no`, e.`valid_from`, e.`valid_to`,
    e.`opened_run_id`, e.`resolved_run_id`, e.`_dqx_resolved_run_time`,
    coalesce(o.`check_name`, l.`_dqx_latest_check_name`) AS `check_name`
  FROM episodes e
  LEFT JOIN rule_sets o
    ON o.`_dqx_ref_run_id` = e.`opened_run_id` AND o.`_dqx_ref_time` = e.`_dqx_opened_run_time` AND o.`rule_fingerprint` = e.`rule_fingerprint`
  LEFT JOIN latest_names l ON l.`rule_fingerprint` = e.`rule_fingerprint`
),
judged AS (
  SELECT n.`order_id`, n.`rule_fingerprint`, n.`valid_from`, n.`valid_to`, n.`opened_run_id`, n.`resolved_run_id`,
    n.`check_name`,
    max(CASE WHEN c.`rule_fingerprint` = n.`rule_fingerprint` THEN 1 ELSE 0 END) AS `_dqx_fp_in_closing_run`,
    max(CASE WHEN c.`check_name` = n.`check_name` THEN 1 ELSE 0 END) AS `_dqx_name_in_closing_run`
  FROM named n
  LEFT JOIN rule_sets c
    ON c.`_dqx_ref_run_id` = n.`resolved_run_id` AND c.`_dqx_ref_time` = n.`_dqx_resolved_run_time`
    AND (c.`rule_fingerprint` = n.`rule_fingerprint` OR c.`check_name` = n.`check_name`)
  GROUP BY n.`order_id`, n.`rule_fingerprint`, n.`_dqx_episode_no`, n.`valid_from`, n.`valid_to`, n.`opened_run_id`,
    n.`resolved_run_id`, n.`check_name`
)
SELECT `order_id`, `rule_fingerprint`, `check_name`, `valid_from`, `valid_to`, `valid_to` IS NULL AS `is_current`,
  `opened_run_id`, `resolved_run_id`,
  CASE
    WHEN `valid_to` IS NULL THEN NULL
    WHEN `resolved_run_id` IS NULL THEN 'ROW_DELETED'
    WHEN `_dqx_fp_in_closing_run` = 1 THEN 'PASSED'
    WHEN `_dqx_name_in_closing_run` = 1 THEN 'RULE_CHANGED'
    ELSE 'RULE_REMOVED'
  END AS `resolution_reason`
FROM judged"""


def _config(keys: list[str], history_location: str = "main.dq.orders_issue_history") -> IssueTrackingConfig:
    return IssueTrackingConfig(
        keys=keys,
        observations_config=OutputConfig(location="main.dq.orders_issue_observations"),
        history_location=history_location,
    )


def test_episode_view_ddl_text():
    ddl = build_episode_view_ddl(_config(["order_id"]), "main.dq.dq_metrics", "main.dq.orders_issue_episodes")

    assert ddl == EXPECTED_VIEW_DDL


def test_episode_view_ddl_quotes_every_key_column_and_escapes_backticks():
    ddl = build_episode_view_ddl(_config(["order id", "a`b"]), "main.dq.dq_metrics", "main.dq.episodes")

    assert "e.`order id`, e.`a``b`" in ddl
    assert "PARTITION BY `order id`, `a``b`, `rule_fingerprint`" in ddl
    assert "GROUP BY `order id`, `a``b`, `rule_fingerprint`" in ddl


def test_episode_view_ddl_quotes_multi_part_locations_as_separate_identifiers():
    ddl = build_episode_view_ddl(
        _config(["order_id"], history_location="`my-catalog`.`my schema`.orders_history"),
        "dq_catalog.dq_schema.metrics",
        "dq_catalog.dq_schema.episodes",
    )

    assert ddl.startswith("CREATE OR REPLACE VIEW `dq_catalog`.`dq_schema`.`episodes` AS\n")
    assert "FROM `my-catalog`.`my schema`.`orders_history`" in ddl
    assert "FROM `dq_catalog`.`dq_schema`.`metrics`" in ddl


@pytest.mark.parametrize(
    "history_location",
    ["main.dq.orders; DROP TABLE main.dq.x", "main.dq.`orders", "main.dq.orders'--"],
)
def test_unsafe_history_location_is_rejected_before_building_the_view(history_location: str):
    # The configuration rejects an unsafe history location, so no view statement can be built from it.
    with pytest.raises(InvalidConfigError):
        build_episode_view_ddl(_config(["order_id"], history_location), "main.dq.metrics", "main.dq.episodes")


@pytest.mark.parametrize(
    "metrics_location, view_location",
    [
        ("main.dq.metrics; DROP TABLE main.dq.x", "main.dq.episodes"),
        ("main.dq.metrics", "main.dq.episodes; DROP VIEW main.dq.x"),
        ("main.dq.metrics", "main.dq.epi'sodes"),
    ],
)
def test_episode_view_ddl_rejects_unsafe_metrics_or_view_location(metrics_location: str, view_location: str):
    with pytest.raises(InvalidParameterError):
        build_episode_view_ddl(_config(["order_id"]), metrics_location, view_location)


def test_episode_view_ddl_revalidates_a_config_changed_after_construction():
    config = _config(["order_id"], "main.dq.orders_history")
    config.history_location = "main.dq.orders; DROP TABLE main.dq.x"
    with pytest.raises(InvalidConfigError):
        build_episode_view_ddl(config, "main.dq.metrics", "main.dq.episodes")


def test_issue_episodes_revalidates_config_before_accessing_dataframes() -> None:
    """Invalid configuration fails without touching Spark or either input DataFrame."""
    config = _config(["order_id"])
    config.keys = []
    history = create_autospec(DataFrame)
    metrics = create_autospec(DataFrame)

    with pytest.raises(InvalidConfigError):
        build_issue_episodes(history, metrics, config)

    assert not history.mock_calls
    assert not metrics.mock_calls
