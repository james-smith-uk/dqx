import pytest

from databricks.labs.dqx.config import IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.errors import InvalidParameterError
from databricks.labs.dqx.issues.episodes import build_episode_view_ddl

EXPECTED_VIEW_DDL = """CREATE OR REPLACE VIEW `main`.`dq`.`orders_issue_episodes` AS
WITH versions AS (
  SELECT `order_id`, `failed_fingerprints`, `run_id`, `__START_AT`.`run_time` AS `_dqx_start_time`, `__END_AT`.`run_time` AS `_dqx_end_time`
  FROM `main`.`dq`.`orders_issue_history`
),
ordered AS (
  SELECT *,
    row_number() OVER (PARTITION BY `order_id` ORDER BY `_dqx_start_time`) AS `_dqx_version_idx`,
    CASE WHEN `_dqx_end_time` = lead(`_dqx_start_time`) OVER (PARTITION BY `order_id` ORDER BY `_dqx_start_time`)
      THEN lead(`run_id`) OVER (PARTITION BY `order_id` ORDER BY `_dqx_start_time`) END AS `_dqx_next_run_id`
  FROM versions
),
present AS (
  SELECT `order_id`, `_dqx_version_idx`, `_dqx_start_time`, `_dqx_end_time`, `run_id`, `_dqx_next_run_id`,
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
  SELECT `order_id`, `rule_fingerprint`,
    min_by(`_dqx_start_time`, `_dqx_version_idx`) AS `valid_from`,
    min_by(`run_id`, `_dqx_version_idx`) AS `opened_run_id`,
    max_by(`_dqx_end_time`, `_dqx_version_idx`) AS `valid_to`,
    max_by(`_dqx_next_run_id`, `_dqx_version_idx`) AS `resolved_run_id`
  FROM islands
  GROUP BY `order_id`, `rule_fingerprint`, `_dqx_episode_no`
),
entries AS (
  SELECT `run_id`, `entry`.`check_name` AS `check_name`, `entry`.`rule_fingerprint` AS `rule_fingerprint`
  FROM `main`.`dq`.`dq_metrics`
  LATERAL VIEW explode(from_json(`metric_value`, 'ARRAY<STRUCT<check_name: STRING, rule_fingerprint: STRING>>')) AS `entry`
  WHERE `metric_name` = 'check_metrics'
),
check_entries AS (
  SELECT `run_id`, `rule_fingerprint`, min(`check_name`) AS `check_name`
  FROM entries
  GROUP BY `run_id`, `rule_fingerprint`
)
SELECT e.`order_id`, e.`rule_fingerprint`, o.`check_name` AS `check_name`,
  e.`valid_from`, e.`valid_to`, e.`valid_to` IS NULL AS `is_current`,
  e.`opened_run_id`, e.`resolved_run_id`,
  CASE
    WHEN e.`valid_to` IS NULL THEN NULL
    WHEN e.`resolved_run_id` IS NULL THEN 'ROW_DELETED'
    WHEN EXISTS (SELECT 1 FROM check_entries c WHERE c.`run_id` = e.`resolved_run_id`
      AND c.`rule_fingerprint` = e.`rule_fingerprint`) THEN 'PASSED'
    WHEN EXISTS (SELECT 1 FROM check_entries c WHERE c.`run_id` = e.`resolved_run_id`
      AND c.`check_name` = o.`check_name`) THEN 'RULE_CHANGED'
    ELSE 'RULE_REMOVED'
  END AS `resolution_reason`
FROM episodes e
LEFT JOIN check_entries o ON o.`run_id` = e.`opened_run_id` AND o.`rule_fingerprint` = e.`rule_fingerprint`"""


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
def test_episode_view_ddl_rejects_unsafe_history_location(history_location: str):
    with pytest.raises(InvalidParameterError):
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
