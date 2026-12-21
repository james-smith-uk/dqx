"""Per-check episode derivation over the issue history table (spec section 5.3)."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.schema.issue_tracking_schema import (
    EPISODE_CHECK_NAME_COLUMN,
    EPISODE_IS_CURRENT_COLUMN,
    EPISODE_OPENED_RUN_ID_COLUMN,
    EPISODE_RESOLUTION_REASON_COLUMN,
    EPISODE_RESOLVED_RUN_ID_COLUMN,
    EPISODE_RULE_FINGERPRINT_COLUMN,
    EPISODE_VALID_FROM_COLUMN,
    EPISODE_VALID_TO_COLUMN,
    FAILED_FINGERPRINTS_COLUMN,
    HISTORY_END_AT_COLUMN,
    HISTORY_START_AT_COLUMN,
    RESOLUTION_PASSED,
    RESOLUTION_ROW_DELETED,
    RESOLUTION_RULE_CHANGED,
    RESOLUTION_RULE_REMOVED,
    RUN_ID_COLUMN,
)
from databricks.labs.dqx.sql_utils import quote_column_name, quote_table_name
from databricks.labs.dqx.utils import escape_sql_string_literal

# Summary metrics table: the *check_metrics* row of a run carries a JSON array with one entry per check.
_METRICS_RUN_ID_COLUMN = "run_id"
_METRICS_NAME_COLUMN = "metric_name"
_METRICS_VALUE_COLUMN = "metric_value"
_CHECK_METRICS_METRIC_NAME = "check_metrics"
_CHECK_METRICS_JSON_SCHEMA = "ARRAY<STRUCT<check_name: STRING, rule_fingerprint: STRING>>"

# Internal columns. The *_dqx_* prefix keeps them apart from user key columns.
_VERSION_START_TIME = "_dqx_start_time"
_VERSION_END_TIME = "_dqx_end_time"
_VERSION_INDEX = "_dqx_version_idx"
_NEXT_RUN_ID = "_dqx_next_run_id"
_PREVIOUS_INDEX = "_dqx_prev_idx"
_PREVIOUS_NEXT_RUN_ID = "_dqx_prev_next_run_id"
_NEW_EPISODE = "_dqx_new_episode"
_EPISODE_NO = "_dqx_episode_no"
_FINGERPRINT_IN_CLOSING_RUN = "_dqx_fp_in_closing_run"
_NAME_IN_CLOSING_RUN = "_dqx_name_in_closing_run"


def build_issue_episodes(history_df: DataFrame, metrics_df: DataFrame, config: IssueTrackingConfig) -> DataFrame:
    """
    Builds one row per (key, check) issue episode from the SCD Type 2 issue history.

    Args:
        history_df: The issue history table (key columns, *failed_fingerprints*, *run_id*, *run_time*,
            *__START_AT*, *__END_AT*).
        metrics_df: The summary metrics table, used for check names (*check_metrics*) and the closing run's
            rule set.
        config: Issue tracking configuration.

    Returns:
        Key columns, *rule_fingerprint*, *check_name*, *valid_from*, *valid_to*, *is_current*, *opened_run_id*,
        *resolved_run_id* and *resolution_reason* (PASSED, ROW_DELETED, RULE_CHANGED or RULE_REMOVED; null while
        open).
    """
    keys = list(config.keys)
    by_key = Window.partitionBy(*keys).orderBy(_VERSION_START_TIME)

    versions = (
        history_df.select(
            *keys,
            F.col(FAILED_FINGERPRINTS_COLUMN),
            F.col(RUN_ID_COLUMN),
            F.col(f"{HISTORY_START_AT_COLUMN}.run_time").alias(_VERSION_START_TIME),
            F.col(f"{HISTORY_END_AT_COLUMN}.run_time").alias(_VERSION_END_TIME),
        ).withColumn(_VERSION_INDEX, F.row_number().over(by_key))
        # A version has a successor only when it was closed by the successor's start. A delete closes a version
        # without a successor, so the gap that it leaves is not bridged.
        .withColumn(
            _NEXT_RUN_ID,
            F.when(
                F.col(_VERSION_END_TIME) == F.lead(_VERSION_START_TIME).over(by_key),
                F.lead(RUN_ID_COLUMN).over(by_key),
            ),
        )
    )

    # One row per version and failed fingerprint. A version without failed fingerprints contributes no rows.
    present = versions.select(
        *keys,
        _VERSION_INDEX,
        _VERSION_START_TIME,
        _VERSION_END_TIME,
        RUN_ID_COLUMN,
        _NEXT_RUN_ID,
        F.explode(FAILED_FINGERPRINTS_COLUMN).alias(EPISODE_RULE_FINGERPRINT_COLUMN),
    )

    # An episode is a maximal run of versions (per key) in which the fingerprint is present and each version
    # continues into the next one.
    by_fingerprint = Window.partitionBy(*keys, EPISODE_RULE_FINGERPRINT_COLUMN).orderBy(_VERSION_INDEX)
    islands = (
        present.withColumn(_PREVIOUS_INDEX, F.lag(_VERSION_INDEX).over(by_fingerprint))
        .withColumn(_PREVIOUS_NEXT_RUN_ID, F.lag(_NEXT_RUN_ID).over(by_fingerprint))
        .withColumn(
            _NEW_EPISODE,
            F.when(
                F.col(_PREVIOUS_INDEX).eqNullSafe(F.col(_VERSION_INDEX) - 1) & F.col(_PREVIOUS_NEXT_RUN_ID).isNotNull(),
                0,
            ).otherwise(1),
        )
        .withColumn(
            _EPISODE_NO,
            F.sum(_NEW_EPISODE).over(by_fingerprint.rowsBetween(Window.unboundedPreceding, Window.currentRow)),
        )
    )

    episodes = islands.groupBy(*keys, EPISODE_RULE_FINGERPRINT_COLUMN, _EPISODE_NO).agg(
        F.min_by(_VERSION_START_TIME, _VERSION_INDEX).alias(EPISODE_VALID_FROM_COLUMN),
        F.min_by(RUN_ID_COLUMN, _VERSION_INDEX).alias(EPISODE_OPENED_RUN_ID_COLUMN),
        F.max_by(_VERSION_END_TIME, _VERSION_INDEX).alias(EPISODE_VALID_TO_COLUMN),
        F.max_by(_NEXT_RUN_ID, _VERSION_INDEX).alias(EPISODE_RESOLVED_RUN_ID_COLUMN),
    )

    entries = _check_entries(metrics_df)
    opened_entries = entries.select(
        F.col(_METRICS_RUN_ID_COLUMN).alias(EPISODE_OPENED_RUN_ID_COLUMN),
        F.col(EPISODE_RULE_FINGERPRINT_COLUMN),
        F.col(EPISODE_CHECK_NAME_COLUMN),
    )
    closing_fingerprints = entries.select(
        F.col(_METRICS_RUN_ID_COLUMN).alias(EPISODE_RESOLVED_RUN_ID_COLUMN),
        F.col(EPISODE_RULE_FINGERPRINT_COLUMN),
    ).withColumn(_FINGERPRINT_IN_CLOSING_RUN, F.lit(True))
    closing_check_names = (
        entries.select(
            F.col(_METRICS_RUN_ID_COLUMN).alias(EPISODE_RESOLVED_RUN_ID_COLUMN),
            F.col(EPISODE_CHECK_NAME_COLUMN),
        )
        .distinct()
        .withColumn(_NAME_IN_CLOSING_RUN, F.lit(True))
    )

    # Every right-hand side is unique on its join keys, so these left joins do not multiply episodes.
    joined = (
        episodes.join(opened_entries, [EPISODE_OPENED_RUN_ID_COLUMN, EPISODE_RULE_FINGERPRINT_COLUMN], "left")
        .join(closing_fingerprints, [EPISODE_RESOLVED_RUN_ID_COLUMN, EPISODE_RULE_FINGERPRINT_COLUMN], "left")
        .join(closing_check_names, [EPISODE_RESOLVED_RUN_ID_COLUMN, EPISODE_CHECK_NAME_COLUMN], "left")
    )

    valid_to = F.col(EPISODE_VALID_TO_COLUMN)
    resolution_reason = (
        F.when(valid_to.isNull(), F.lit(None).cast("string"))
        .when(F.col(EPISODE_RESOLVED_RUN_ID_COLUMN).isNull(), F.lit(RESOLUTION_ROW_DELETED))
        .when(F.col(_FINGERPRINT_IN_CLOSING_RUN).isNotNull(), F.lit(RESOLUTION_PASSED))
        .when(F.col(_NAME_IN_CLOSING_RUN).isNotNull(), F.lit(RESOLUTION_RULE_CHANGED))
        .otherwise(F.lit(RESOLUTION_RULE_REMOVED))
    )

    return joined.select(
        *keys,
        EPISODE_RULE_FINGERPRINT_COLUMN,
        EPISODE_CHECK_NAME_COLUMN,
        EPISODE_VALID_FROM_COLUMN,
        EPISODE_VALID_TO_COLUMN,
        valid_to.isNull().alias(EPISODE_IS_CURRENT_COLUMN),
        EPISODE_OPENED_RUN_ID_COLUMN,
        EPISODE_RESOLVED_RUN_ID_COLUMN,
        resolution_reason.alias(EPISODE_RESOLUTION_REASON_COLUMN),
    )


def _check_entries(metrics_df: DataFrame) -> DataFrame:
    """
    Returns one row per (run, fingerprint) with the check name, from the *check_metrics* rows of the metrics table.

    Args:
        metrics_df: The summary metrics table in long format.

    Returns:
        Columns *run_id*, *rule_fingerprint* and *check_name*, unique per run and fingerprint.
    """
    entries = (
        metrics_df.filter(F.col(_METRICS_NAME_COLUMN) == _CHECK_METRICS_METRIC_NAME)
        .select(
            F.col(_METRICS_RUN_ID_COLUMN),
            F.explode(F.from_json(F.col(_METRICS_VALUE_COLUMN), _CHECK_METRICS_JSON_SCHEMA)).alias("entry"),
        )
        .select(
            F.col(_METRICS_RUN_ID_COLUMN),
            F.col("entry.check_name").alias(EPISODE_CHECK_NAME_COLUMN),
            F.col("entry.rule_fingerprint").alias(EPISODE_RULE_FINGERPRINT_COLUMN),
        )
    )
    return entries.groupBy(_METRICS_RUN_ID_COLUMN, EPISODE_RULE_FINGERPRINT_COLUMN).agg(
        F.min(EPISODE_CHECK_NAME_COLUMN).alias(EPISODE_CHECK_NAME_COLUMN)
    )


def build_episode_view_ddl(config: IssueTrackingConfig, metrics_location: str, view_location: str) -> str:
    """
    Builds a *CREATE OR REPLACE VIEW* statement equivalent to *build_issue_episodes*.

    Args:
        config: Issue tracking configuration.
        metrics_location: Summary metrics table.
        view_location: Name of the view to create.

    Returns:
        The statement, with every identifier validated and quoted.
    """
    return _EPISODE_VIEW_TEMPLATE.format_map(_episode_view_identifiers(config, metrics_location, view_location))


def _episode_view_identifiers(config: IssueTrackingConfig, metrics_location: str, view_location: str) -> dict[str, str]:
    """
    Returns the validated, quoted identifiers and SQL literals that fill *_EPISODE_VIEW_TEMPLATE*.

    Args:
        config: Issue tracking configuration.
        metrics_location: Summary metrics table.
        view_location: Name of the view to create.

    Returns:
        A mapping from template placeholder to its SQL text.
    """
    keys = [quote_column_name(key) for key in config.keys]
    key_list = ", ".join(keys)
    fingerprint = quote_column_name(EPISODE_RULE_FINGERPRINT_COLUMN)
    return {
        "view": quote_table_name(view_location),
        "history": quote_table_name(config.history_location),
        "metrics": quote_table_name(metrics_location),
        "key_list": key_list,
        "key_list_e": ", ".join(f"e.{key}" for key in keys),
        "partition_by_fingerprint": f"{key_list}, {fingerprint}",
        "start_at": f"{quote_column_name(HISTORY_START_AT_COLUMN)}.{quote_column_name('run_time')}",
        "end_at": f"{quote_column_name(HISTORY_END_AT_COLUMN)}.{quote_column_name('run_time')}",
        "check_metrics_literal": f"'{escape_sql_string_literal(_CHECK_METRICS_METRIC_NAME)}'",
        "json_schema_literal": f"'{escape_sql_string_literal(_CHECK_METRICS_JSON_SCHEMA)}'",
        "resolution_row_deleted": f"'{RESOLUTION_ROW_DELETED}'",
        "resolution_passed": f"'{RESOLUTION_PASSED}'",
        "resolution_rule_changed": f"'{RESOLUTION_RULE_CHANGED}'",
        "resolution_rule_removed": f"'{RESOLUTION_RULE_REMOVED}'",
        "run_id": quote_column_name(RUN_ID_COLUMN),
        "fingerprint": fingerprint,
        "check_name": quote_column_name(EPISODE_CHECK_NAME_COLUMN),
        "start_time": quote_column_name(_VERSION_START_TIME),
        "end_time": quote_column_name(_VERSION_END_TIME),
        "version_index": quote_column_name(_VERSION_INDEX),
        "next_run_id": quote_column_name(_NEXT_RUN_ID),
        "previous_index": quote_column_name(_PREVIOUS_INDEX),
        "previous_next_run_id": quote_column_name(_PREVIOUS_NEXT_RUN_ID),
        "new_episode": quote_column_name(_NEW_EPISODE),
        "episode_no": quote_column_name(_EPISODE_NO),
        "opened_run_id": quote_column_name(EPISODE_OPENED_RUN_ID_COLUMN),
        "resolved_run_id": quote_column_name(EPISODE_RESOLVED_RUN_ID_COLUMN),
        "valid_from": quote_column_name(EPISODE_VALID_FROM_COLUMN),
        "valid_to": quote_column_name(EPISODE_VALID_TO_COLUMN),
        "is_current": quote_column_name(EPISODE_IS_CURRENT_COLUMN),
        "resolution_reason": quote_column_name(EPISODE_RESOLUTION_REASON_COLUMN),
        "failed": quote_column_name(FAILED_FINGERPRINTS_COLUMN),
        "metric_name": quote_column_name(_METRICS_NAME_COLUMN),
        "metric_value": quote_column_name(_METRICS_VALUE_COLUMN),
        "entry": quote_column_name("entry"),
    }


# Episode view SQL, equivalent to build_issue_episodes. Placeholders are filled by _episode_view_identifiers.
_EPISODE_VIEW_TEMPLATE = """CREATE OR REPLACE VIEW {view} AS
WITH versions AS (
  SELECT {key_list}, {failed}, {run_id}, {start_at} AS {start_time}, {end_at} AS {end_time}
  FROM {history}
),
ordered AS (
  SELECT *,
    row_number() OVER (PARTITION BY {key_list} ORDER BY {start_time}) AS {version_index},
    CASE WHEN {end_time} = lead({start_time}) OVER (PARTITION BY {key_list} ORDER BY {start_time})
      THEN lead({run_id}) OVER (PARTITION BY {key_list} ORDER BY {start_time}) END AS {next_run_id}
  FROM versions
),
present AS (
  SELECT {key_list}, {version_index}, {start_time}, {end_time}, {run_id}, {next_run_id},
    explode({failed}) AS {fingerprint}
  FROM ordered
),
with_previous AS (
  SELECT *,
    lag({version_index}) OVER (PARTITION BY {partition_by_fingerprint} ORDER BY {version_index}) AS {previous_index},
    lag({next_run_id}) OVER (PARTITION BY {partition_by_fingerprint} ORDER BY {version_index}) AS {previous_next_run_id}
  FROM present
),
with_gaps AS (
  SELECT *,
    CASE WHEN {previous_index} <=> {version_index} - 1 AND {previous_next_run_id} IS NOT NULL THEN 0 ELSE 1 END
      AS {new_episode}
  FROM with_previous
),
islands AS (
  SELECT *,
    sum({new_episode}) OVER (PARTITION BY {partition_by_fingerprint} ORDER BY {version_index}
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS {episode_no}
  FROM with_gaps
),
episodes AS (
  SELECT {key_list}, {fingerprint},
    min_by({start_time}, {version_index}) AS {valid_from},
    min_by({run_id}, {version_index}) AS {opened_run_id},
    max_by({end_time}, {version_index}) AS {valid_to},
    max_by({next_run_id}, {version_index}) AS {resolved_run_id}
  FROM islands
  GROUP BY {key_list}, {fingerprint}, {episode_no}
),
entries AS (
  SELECT {run_id}, {entry}.{check_name} AS {check_name}, {entry}.{fingerprint} AS {fingerprint}
  FROM {metrics}
  LATERAL VIEW explode(from_json({metric_value}, {json_schema_literal})) AS {entry}
  WHERE {metric_name} = {check_metrics_literal}
),
check_entries AS (
  SELECT {run_id}, {fingerprint}, min({check_name}) AS {check_name}
  FROM entries
  GROUP BY {run_id}, {fingerprint}
)
SELECT {key_list_e}, e.{fingerprint}, o.{check_name} AS {check_name},
  e.{valid_from}, e.{valid_to}, e.{valid_to} IS NULL AS {is_current},
  e.{opened_run_id}, e.{resolved_run_id},
  CASE
    WHEN e.{valid_to} IS NULL THEN NULL
    WHEN e.{resolved_run_id} IS NULL THEN {resolution_row_deleted}
    WHEN EXISTS (SELECT 1 FROM check_entries c WHERE c.{run_id} = e.{resolved_run_id}
      AND c.{fingerprint} = e.{fingerprint}) THEN {resolution_passed}
    WHEN EXISTS (SELECT 1 FROM check_entries c WHERE c.{run_id} = e.{resolved_run_id}
      AND c.{check_name} = o.{check_name}) THEN {resolution_rule_changed}
    ELSE {resolution_rule_removed}
  END AS {resolution_reason}
FROM episodes e
LEFT JOIN check_entries o ON o.{run_id} = e.{opened_run_id} AND o.{fingerprint} = e.{fingerprint}"""
