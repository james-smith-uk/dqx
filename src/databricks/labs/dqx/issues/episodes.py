"""Per-check episode derivation over the issue history table (spec section 5.3)."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.issues.observations import internal_key_names, key_columns, original_key_columns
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
    RUN_TIME_COLUMN,
)
from databricks.labs.dqx.sql_utils import quote_column_name, quote_table_name
from databricks.labs.dqx.utils import escape_sql_string_literal

# Summary metrics table: the *check_metrics* row of a run carries a JSON array with one entry per check.
# metrics_observer.py does not define these names as constants, so they are declared here.
_METRICS_RUN_ID_COLUMN = "run_id"
_METRICS_RUN_TIME_COLUMN = "run_time"
_METRICS_NAME_COLUMN = "metric_name"
_METRICS_VALUE_COLUMN = "metric_value"
_CHECK_METRICS_METRIC_NAME = "check_metrics"
_CHECK_METRICS_JSON_SCHEMA = "ARRAY<STRUCT<check_name: STRING, rule_fingerprint: STRING>>"
_ENTRY_ALIAS = "entry"

# Working columns; declared keys are projected to separate internal names before these are added.
_VERSION_START_AT = "_dqx_start_at"
_VERSION_END_AT = "_dqx_end_at"
_VERSION_START_TIME = "_dqx_start_time"
_VERSION_END_TIME = "_dqx_end_time"
_VERSION_INDEX = "_dqx_version_idx"
_NEXT_RUN_ID = "_dqx_next_run_id"
_NEXT_RUN_TIME = "_dqx_next_run_time"
_OPENED_RUN_TIME = "_dqx_opened_run_time"
_RESOLVED_RUN_TIME = "_dqx_resolved_run_time"
_PREVIOUS_INDEX = "_dqx_prev_idx"
_PREVIOUS_NEXT_RUN_ID = "_dqx_prev_next_run_id"
_NEW_EPISODE = "_dqx_new_episode"
_EPISODE_NO = "_dqx_episode_no"
_LATEST_CHECK_NAME = "_dqx_latest_check_name"
_OPENED_CHECK_NAME = "_dqx_opened_check_name"
# A run reference is the version's last writer (run_id, run_time), independent of its validity boundaries.
_REF_RUN_ID = "_dqx_ref_run_id"
_REF_TIME = "_dqx_ref_time"
_METRICS_TIME = "_dqx_metrics_time"
_RESOLVED_TIME = "_dqx_resolved_time"
# Points of the as-of resolution: metrics times and references of one run_id, sorted by time.
_POINT_TIME = "_dqx_point_time"
_POINT_KIND = "_dqx_point_kind"
_AS_OF_TIME = "_dqx_as_of_time"
_EARLIEST_TIME = "_dqx_earliest_time"
_METRICS_POINT = 0
_REF_POINT = 1
_ENTRY_RUN_ID = "_dqx_entry_run_id"
_ENTRY_TIME = "_dqx_entry_time"
_CLOSING_RUN_ID = "_dqx_closing_run_id"
_CLOSING_TIME = "_dqx_closing_time"
_CLOSING_FINGERPRINT = "_dqx_closing_fingerprint"
_CLOSING_CHECK_NAME = "_dqx_closing_check_name"
_FINGERPRINT_IN_CLOSING_RUN = "_dqx_fp_in_closing_run"
_NAME_IN_CLOSING_RUN = "_dqx_name_in_closing_run"


def build_issue_episodes(history_df: DataFrame, metrics_df: DataFrame, config: IssueTrackingConfig) -> DataFrame:
    """
    Builds one row per (key, check) issue episode from the SCD Type 2 issue history.

    The rule set of a run is read from the summary metrics table. A version's run is joined on (*run_id*, *run_time*),
    using the version's own *run_time* column. The metrics row of that run is the one with
    exactly that *run_time*. Without one, the metrics row of the same *run_id* with the greatest *run_time* at or before
    the version's *run_time* is used, or the earliest one when there is none. That fallback covers streaming runs,
    which keep one *run_id* and one rule set for every micro-batch while their metrics rows carry their own run time,
    and metrics tables written before the run time was shared. The rule set of the opening run gives the check name,
    and the rule set of the closing run (the successor version's run) decides between PASSED, RULE_CHANGED and
    RULE_REMOVED. A missing metrics row for the closing run is reported as RULE_REMOVED.

    Same-state observations can update a version's *run_id* and *run_time* in place. *opened_run_id* identifies the
    last writer of the episode's first version; the closing run is the last writer of its successor version.
    These run references use the versions' own *run_time* columns, while *valid_from* and *valid_to* remain the
    *__START_AT* and *__END_AT* times. Versions with equal *__START_AT* sort by *__END_AT*, with nulls last.
    Declared keys are renamed internally so literal column names and names of working columns are safe.

    The identity of a metrics run is (*run_id*, *run_time*). Two saves made with the same engine and the same
    *run_time_overwrite* share both values and merge their rule sets, so they cannot be told apart here. Issue tracking
    avoids this because each dataset gets its own engine and *run_id*.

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

    Raises:
        InvalidConfigError: If *config* is no longer valid, e.g. its keys were emptied after construction.
        UnsafeSqlQueryError: If *apply_as_deletes* is unsafe.
    """
    config.validate()
    keys = internal_key_names(config.keys)
    by_key = Window.partitionBy(*keys).orderBy(F.col(_VERSION_START_AT), F.col(_VERSION_END_AT).asc_nulls_last())

    # Versions are ordered by the full __START_AT struct, so versions written in one run with the same run_time
    # (several sequence_by values) keep their order. A version has a successor only when its __END_AT struct equals
    # the successor's __START_AT struct. A delete closes a version without a successor, which leaves a gap.
    versions = (
        history_df.select(
            *key_columns(config.keys),
            F.col(FAILED_FINGERPRINTS_COLUMN),
            F.col(RUN_ID_COLUMN),
            F.col(RUN_TIME_COLUMN),
            F.col(HISTORY_START_AT_COLUMN).alias(_VERSION_START_AT),
            F.col(HISTORY_END_AT_COLUMN).alias(_VERSION_END_AT),
            F.col(f"{HISTORY_START_AT_COLUMN}.run_time").alias(_VERSION_START_TIME),
            F.col(f"{HISTORY_END_AT_COLUMN}.run_time").alias(_VERSION_END_TIME),
        )
        .withColumn(_VERSION_INDEX, F.row_number().over(by_key))
        .withColumn(
            _NEXT_RUN_ID,
            F.when(
                F.col(_VERSION_END_AT) == F.lead(_VERSION_START_AT).over(by_key),
                F.lead(RUN_ID_COLUMN).over(by_key),
            ),
        )
        .withColumn(
            _NEXT_RUN_TIME,
            F.when(
                F.col(_VERSION_END_AT) == F.lead(_VERSION_START_AT).over(by_key),
                F.lead(RUN_TIME_COLUMN).over(by_key),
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
        RUN_TIME_COLUMN,
        _NEXT_RUN_ID,
        _NEXT_RUN_TIME,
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
        F.min_by(RUN_TIME_COLUMN, _VERSION_INDEX).alias(_OPENED_RUN_TIME),
        F.max_by(_VERSION_END_TIME, _VERSION_INDEX).alias(EPISODE_VALID_TO_COLUMN),
        F.max_by(_NEXT_RUN_ID, _VERSION_INDEX).alias(EPISODE_RESOLVED_RUN_ID_COLUMN),
        F.max_by(_NEXT_RUN_TIME, _VERSION_INDEX).alias(_RESOLVED_RUN_TIME),
    )

    # Rule sets of the opening and closing runs of every version reference, each resolved by (run_id, run_time).
    entries = _check_entries(metrics_df)
    rule_sets = _rule_sets_for_refs(_episode_run_refs(episodes), entries)

    # Check name: the opening run's name for the fingerprint, else the name from the latest run that reports it.
    opened_names = rule_sets.select(
        F.col(_REF_RUN_ID).alias(EPISODE_OPENED_RUN_ID_COLUMN),
        F.col(_REF_TIME).alias(_OPENED_RUN_TIME),
        F.col(EPISODE_RULE_FINGERPRINT_COLUMN),
        F.col(EPISODE_CHECK_NAME_COLUMN).alias(_OPENED_CHECK_NAME),
    )
    latest_names = entries.groupBy(EPISODE_RULE_FINGERPRINT_COLUMN).agg(
        F.max_by(
            EPISODE_CHECK_NAME_COLUMN,
            F.struct(F.col(_METRICS_RUN_TIME_COLUMN), F.col(_METRICS_RUN_ID_COLUMN)),
        ).alias(_LATEST_CHECK_NAME)
    )
    named = (
        episodes.join(
            opened_names,
            [EPISODE_OPENED_RUN_ID_COLUMN, _OPENED_RUN_TIME, EPISODE_RULE_FINGERPRINT_COLUMN],
            "left",
        )
        .join(latest_names, [EPISODE_RULE_FINGERPRINT_COLUMN], "left")
        .withColumn(EPISODE_CHECK_NAME_COLUMN, F.coalesce(F.col(_OPENED_CHECK_NAME), F.col(_LATEST_CHECK_NAME)))
        .drop(_OPENED_CHECK_NAME, _LATEST_CHECK_NAME)
    )

    # The closing run's rule set, keyed by its last-writer run_id and run_time. A row matches when the closing
    # run has the fingerprint or the check name.
    closing = rule_sets.select(
        F.col(_REF_RUN_ID).alias(_CLOSING_RUN_ID),
        F.col(_REF_TIME).alias(_CLOSING_TIME),
        F.col(EPISODE_RULE_FINGERPRINT_COLUMN).alias(_CLOSING_FINGERPRINT),
        F.col(EPISODE_CHECK_NAME_COLUMN).alias(_CLOSING_CHECK_NAME),
    )
    match_condition = (
        (F.col(EPISODE_RESOLVED_RUN_ID_COLUMN) == F.col(_CLOSING_RUN_ID))
        & (F.col(_RESOLVED_RUN_TIME) == F.col(_CLOSING_TIME))
        & (
            (F.col(EPISODE_RULE_FINGERPRINT_COLUMN) == F.col(_CLOSING_FINGERPRINT))
            | (F.col(EPISODE_CHECK_NAME_COLUMN) == F.col(_CLOSING_CHECK_NAME))
        )
    )
    judged = (
        named.join(closing, match_condition, "left")
        .groupBy(
            *keys,
            EPISODE_RULE_FINGERPRINT_COLUMN,
            _EPISODE_NO,
            EPISODE_CHECK_NAME_COLUMN,
            EPISODE_VALID_FROM_COLUMN,
            EPISODE_VALID_TO_COLUMN,
            EPISODE_OPENED_RUN_ID_COLUMN,
            EPISODE_RESOLVED_RUN_ID_COLUMN,
        )
        .agg(
            F.max(F.when(F.col(_CLOSING_FINGERPRINT) == F.col(EPISODE_RULE_FINGERPRINT_COLUMN), 1).otherwise(0)).alias(
                _FINGERPRINT_IN_CLOSING_RUN
            ),
            F.max(F.when(F.col(_CLOSING_CHECK_NAME) == F.col(EPISODE_CHECK_NAME_COLUMN), 1).otherwise(0)).alias(
                _NAME_IN_CLOSING_RUN
            ),
        )
    )

    valid_to = F.col(EPISODE_VALID_TO_COLUMN)
    resolution_reason = (
        F.when(valid_to.isNull(), F.lit(None).cast("string"))
        .when(F.col(EPISODE_RESOLVED_RUN_ID_COLUMN).isNull(), F.lit(RESOLUTION_ROW_DELETED))
        .when(F.col(_FINGERPRINT_IN_CLOSING_RUN) == 1, F.lit(RESOLUTION_PASSED))
        .when(F.col(_NAME_IN_CLOSING_RUN) == 1, F.lit(RESOLUTION_RULE_CHANGED))
        .otherwise(F.lit(RESOLUTION_RULE_REMOVED))
    )

    return judged.select(
        *original_key_columns(config.keys),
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
    Returns one row per (run, metrics run time, fingerprint) with the check name, from the *check_metrics* rows.

    Args:
        metrics_df: The summary metrics table in long format.

    Returns:
        Columns *run_id*, *run_time* (the metrics run time), *rule_fingerprint* and *check_name*, unique per run time and
        fingerprint.
    """
    entries = (
        metrics_df.filter(F.col(_METRICS_NAME_COLUMN) == _CHECK_METRICS_METRIC_NAME)
        .select(
            F.col(_METRICS_RUN_ID_COLUMN),
            F.col(_METRICS_RUN_TIME_COLUMN),
            F.explode(F.from_json(F.col(_METRICS_VALUE_COLUMN), _CHECK_METRICS_JSON_SCHEMA)).alias(_ENTRY_ALIAS),
        )
        .select(
            F.col(_METRICS_RUN_ID_COLUMN),
            F.col(_METRICS_RUN_TIME_COLUMN),
            F.col(f"{_ENTRY_ALIAS}.check_name").alias(EPISODE_CHECK_NAME_COLUMN),
            F.col(f"{_ENTRY_ALIAS}.rule_fingerprint").alias(EPISODE_RULE_FINGERPRINT_COLUMN),
        )
    )
    return entries.groupBy(_METRICS_RUN_ID_COLUMN, _METRICS_RUN_TIME_COLUMN, EPISODE_RULE_FINGERPRINT_COLUMN).agg(
        F.min(EPISODE_CHECK_NAME_COLUMN).alias(EPISODE_CHECK_NAME_COLUMN)
    )


def _episode_run_refs(episodes: DataFrame) -> DataFrame:
    """
    Returns the distinct run references of the episodes: the opening run of each episode, and its closing run when
    the episode is resolved. Reference times come from the first version's and successor version's own *run_time*
    columns, which can be updated by same-state observations independently of the validity boundaries.

    Args:
        episodes: Episodes with opening and resolving run identifiers and their internal last-writer run times.

    Returns:
        Columns *_dqx_ref_run_id* and *_dqx_ref_time*, unique per reference.
    """
    opened = episodes.select(
        F.col(EPISODE_OPENED_RUN_ID_COLUMN).alias(_REF_RUN_ID),
        F.col(_OPENED_RUN_TIME).alias(_REF_TIME),
    )
    closed = episodes.filter(F.col(EPISODE_RESOLVED_RUN_ID_COLUMN).isNotNull()).select(
        F.col(EPISODE_RESOLVED_RUN_ID_COLUMN).alias(_REF_RUN_ID),
        F.col(_RESOLVED_RUN_TIME).alias(_REF_TIME),
    )
    return opened.union(closed).distinct()


def _rule_sets_for_refs(refs: DataFrame, entries: DataFrame) -> DataFrame:
    """
    Resolves the rule set of each run reference from the metrics entries, by (run_id, run_time).

    The metrics run time of a reference is the last metrics run time at or before the reference's run time, among the
    metrics rows of its run_id. Metrics rows sort before references at equal times, so an exact match is chosen.
    When there is none, it is the earliest metrics run time of that run_id, where a null run time sorts first. The
    metrics run times and the references of all run_ids are sorted once, in one window pass per run_id, so the cost is
    not quadratic in the number of metrics rows of a streaming run. The rule set is matched with null-safe equality, so
    metrics rows with a null run time resolve through the same rule. A reference whose run_id has no metrics row gets
    no rule set.

    Args:
        refs: Run references, see *_episode_run_refs*.
        entries: Check entries, see *_check_entries*.

    Returns:
        Columns *_dqx_ref_run_id*, *_dqx_ref_time*, *rule_fingerprint* and *check_name*: the rule set of each reference.
    """
    metrics_points = (
        entries.select(
            F.col(_METRICS_RUN_ID_COLUMN).alias(_REF_RUN_ID),
            F.col(_METRICS_RUN_TIME_COLUMN).alias(_POINT_TIME),
        )
        .distinct()
        .withColumn(_POINT_KIND, F.lit(_METRICS_POINT))
        .withColumn(_METRICS_TIME, F.col(_POINT_TIME))
    )
    reference_points = (
        refs.select(F.col(_REF_RUN_ID), F.col(_REF_TIME).alias(_POINT_TIME))
        .withColumn(_POINT_KIND, F.lit(_REF_POINT))
        .withColumn(_METRICS_TIME, F.lit(None).cast("timestamp"))
    )
    as_of_window = (
        Window.partitionBy(_REF_RUN_ID)
        .orderBy(_POINT_TIME, _POINT_KIND)
        .rowsBetween(Window.unboundedPreceding, Window.currentRow)
    )
    earliest_window = (
        Window.partitionBy(_REF_RUN_ID)
        .orderBy(_POINT_KIND, _METRICS_TIME)
        .rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)
    )
    resolved = (
        metrics_points.unionByName(reference_points)
        .withColumn(_AS_OF_TIME, F.last(_METRICS_TIME, ignorenulls=True).over(as_of_window))
        .withColumn(_EARLIEST_TIME, F.first(_METRICS_TIME).over(earliest_window))
        .filter(F.col(_POINT_KIND) == _REF_POINT)
        .select(
            F.col(_REF_RUN_ID),
            F.col(_POINT_TIME).alias(_REF_TIME),
            F.coalesce(F.col(_AS_OF_TIME), F.col(_EARLIEST_TIME)).alias(_RESOLVED_TIME),
        )
    )
    entries_by_time = entries.select(
        F.col(_METRICS_RUN_ID_COLUMN).alias(_ENTRY_RUN_ID),
        F.col(_METRICS_RUN_TIME_COLUMN).alias(_ENTRY_TIME),
        F.col(EPISODE_RULE_FINGERPRINT_COLUMN),
        F.col(EPISODE_CHECK_NAME_COLUMN),
    )
    same_metrics_row = (F.col(_REF_RUN_ID) == F.col(_ENTRY_RUN_ID)) & F.col(_RESOLVED_TIME).eqNullSafe(
        F.col(_ENTRY_TIME)
    )
    return resolved.join(entries_by_time, same_metrics_row).select(
        _REF_RUN_ID,
        _REF_TIME,
        EPISODE_RULE_FINGERPRINT_COLUMN,
        EPISODE_CHECK_NAME_COLUMN,
    )


def build_episode_view_ddl(config: IssueTrackingConfig, metrics_location: str, view_location: str) -> str:
    """
    Builds a *CREATE OR REPLACE VIEW* statement equivalent to *build_issue_episodes*.

    The view resolves the rule set of each run by (*run_id*, *run_time*) with the same rule as *build_issue_episodes*:
    the metrics row with exactly the version's *run_time*, else the greatest earlier *run_time* of that *run_id*, else
    the earliest one. Check names and the closing run's rule set are both resolved this way. A missing metrics row
    for the closing run is reported as RULE_REMOVED.

    Same-state observations can update *run_id* and *run_time* in place. *opened_run_id* is the last writer of the
    episode's first version, and its successor version supplies the closing run reference. Both references use the
    versions' own *run_time* columns; validity boundaries still use *__START_AT* and *__END_AT*. Equal *__START_AT*
    values are ordered by *__END_AT*, with nulls last.

    Args:
        config: Issue tracking configuration.
        metrics_location: Summary metrics table.
        view_location: Name of the view to create.

    Returns:
        The statement, with every identifier validated and quoted.

    Raises:
        InvalidConfigError: If *config* is no longer valid, e.g. after it was changed following construction.
        InvalidParameterError: If *metrics_location* or *view_location* is not a valid table or view name.
        UnsafeSqlQueryError: If *apply_as_deletes* is unsafe.
    """
    config.validate()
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
        "key_list_n": ", ".join(f"n.{key}" for key in keys),
        "partition_by_fingerprint": f"{key_list}, {fingerprint}",
        "raw_start_at": quote_column_name(HISTORY_START_AT_COLUMN),
        "raw_end_at": quote_column_name(HISTORY_END_AT_COLUMN),
        "raw_start_time": f"{quote_column_name(HISTORY_START_AT_COLUMN)}.{quote_column_name('run_time')}",
        "raw_end_time": f"{quote_column_name(HISTORY_END_AT_COLUMN)}.{quote_column_name('run_time')}",
        "check_metrics_literal": f"'{escape_sql_string_literal(_CHECK_METRICS_METRIC_NAME)}'",
        "json_schema_literal": f"'{escape_sql_string_literal(_CHECK_METRICS_JSON_SCHEMA)}'",
        "resolution_row_deleted": f"'{RESOLUTION_ROW_DELETED}'",
        "resolution_passed": f"'{RESOLUTION_PASSED}'",
        "resolution_rule_changed": f"'{RESOLUTION_RULE_CHANGED}'",
        "resolution_rule_removed": f"'{RESOLUTION_RULE_REMOVED}'",
        "run_id": quote_column_name(RUN_ID_COLUMN),
        "run_time": quote_column_name(_METRICS_RUN_TIME_COLUMN),
        "ref_run_id": quote_column_name(_REF_RUN_ID),
        "ref_time": quote_column_name(_REF_TIME),
        "metrics_time": quote_column_name(_METRICS_TIME),
        "resolved_time": quote_column_name(_RESOLVED_TIME),
        "point_time": quote_column_name(_POINT_TIME),
        "point_kind": quote_column_name(_POINT_KIND),
        "as_of_time": quote_column_name(_AS_OF_TIME),
        "earliest_time": quote_column_name(_EARLIEST_TIME),
        "fingerprint": fingerprint,
        "check_name": quote_column_name(EPISODE_CHECK_NAME_COLUMN),
        "latest_check_name": quote_column_name(_LATEST_CHECK_NAME),
        "start_at": quote_column_name(_VERSION_START_AT),
        "end_at": quote_column_name(_VERSION_END_AT),
        "start_time": quote_column_name(_VERSION_START_TIME),
        "end_time": quote_column_name(_VERSION_END_TIME),
        "version_index": quote_column_name(_VERSION_INDEX),
        "next_run_id": quote_column_name(_NEXT_RUN_ID),
        "next_run_time": quote_column_name(_NEXT_RUN_TIME),
        "opened_run_time": quote_column_name(_OPENED_RUN_TIME),
        "resolved_run_time": quote_column_name(_RESOLVED_RUN_TIME),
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
        "fp_in_closing": quote_column_name(_FINGERPRINT_IN_CLOSING_RUN),
        "name_in_closing": quote_column_name(_NAME_IN_CLOSING_RUN),
        "failed": quote_column_name(FAILED_FINGERPRINTS_COLUMN),
        "metric_name": quote_column_name(_METRICS_NAME_COLUMN),
        "metric_value": quote_column_name(_METRICS_VALUE_COLUMN),
        "entry": quote_column_name(_ENTRY_ALIAS),
    }


# Episode view SQL, equivalent to build_issue_episodes. Placeholders are filled by _episode_view_identifiers.
_EPISODE_VIEW_TEMPLATE = """CREATE OR REPLACE VIEW {view} AS
WITH versions AS (
  SELECT {key_list}, {failed}, {run_id}, {run_time}, {raw_start_at} AS {start_at}, {raw_end_at} AS {end_at},
    {raw_start_time} AS {start_time}, {raw_end_time} AS {end_time}
  FROM {history}
),
ordered AS (
  SELECT *,
    row_number() OVER (PARTITION BY {key_list} ORDER BY {start_at}, {end_at} NULLS LAST) AS {version_index},
    CASE WHEN {end_at} = lead({start_at}) OVER (PARTITION BY {key_list} ORDER BY {start_at}, {end_at} NULLS LAST)
      THEN lead({run_id}) OVER (PARTITION BY {key_list} ORDER BY {start_at}, {end_at} NULLS LAST) END AS {next_run_id},
    CASE WHEN {end_at} = lead({start_at}) OVER (PARTITION BY {key_list} ORDER BY {start_at}, {end_at} NULLS LAST)
      THEN lead({run_time}) OVER (PARTITION BY {key_list} ORDER BY {start_at}, {end_at} NULLS LAST) END AS {next_run_time}
  FROM versions
),
present AS (
  SELECT {key_list}, {version_index}, {start_time}, {end_time}, {run_id}, {run_time}, {next_run_id}, {next_run_time},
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
  SELECT {key_list}, {fingerprint}, {episode_no},
    min_by({start_time}, {version_index}) AS {valid_from},
    min_by({run_id}, {version_index}) AS {opened_run_id},
    min_by({run_time}, {version_index}) AS {opened_run_time},
    max_by({end_time}, {version_index}) AS {valid_to},
    max_by({next_run_id}, {version_index}) AS {resolved_run_id},
    max_by({next_run_time}, {version_index}) AS {resolved_run_time}
  FROM islands
  GROUP BY {key_list}, {fingerprint}, {episode_no}
),
entries AS (
  SELECT {run_id}, {run_time}, {entry}.{check_name} AS {check_name}, {entry}.{fingerprint} AS {fingerprint}
  FROM {metrics}
  LATERAL VIEW explode(from_json({metric_value}, {json_schema_literal})) AS {entry}
  WHERE {metric_name} = {check_metrics_literal}
),
check_entries AS (
  SELECT {run_id}, {run_time}, {fingerprint}, min({check_name}) AS {check_name}
  FROM entries
  GROUP BY {run_id}, {run_time}, {fingerprint}
),
latest_names AS (
  SELECT {fingerprint}, max_by({check_name}, struct({run_time}, {run_id})) AS {latest_check_name}
  FROM check_entries
  GROUP BY {fingerprint}
),
run_refs AS (
  SELECT {opened_run_id} AS {ref_run_id}, {opened_run_time} AS {ref_time} FROM episodes
  UNION
  SELECT {resolved_run_id} AS {ref_run_id}, {resolved_run_time} AS {ref_time} FROM episodes
  WHERE {resolved_run_id} IS NOT NULL
),
resolution_points AS (
  SELECT DISTINCT {run_id} AS {ref_run_id}, {run_time} AS {point_time}, 0 AS {point_kind},
    {run_time} AS {metrics_time}
  FROM check_entries
  UNION ALL
  SELECT {ref_run_id}, {ref_time} AS {point_time}, 1 AS {point_kind},
    CAST(NULL AS TIMESTAMP) AS {metrics_time}
  FROM run_refs
),
as_of AS (
  SELECT {ref_run_id}, {point_time}, {point_kind},
    last({metrics_time}, true) OVER (PARTITION BY {ref_run_id} ORDER BY {point_time}, {point_kind}
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS {as_of_time},
    first({metrics_time}) OVER (PARTITION BY {ref_run_id} ORDER BY {point_kind}, {metrics_time}
      ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS {earliest_time}
  FROM resolution_points
),
resolved_times AS (
  SELECT {ref_run_id}, {point_time} AS {ref_time},
    coalesce({as_of_time}, {earliest_time}) AS {resolved_time}
  FROM as_of
  WHERE {point_kind} = 1
),
rule_sets AS (
  SELECT t.{ref_run_id}, t.{ref_time}, c.{fingerprint}, c.{check_name}
  FROM resolved_times t
  JOIN check_entries c ON c.{run_id} = t.{ref_run_id} AND c.{run_time} <=> t.{resolved_time}
),
named AS (
  SELECT {key_list_e}, e.{fingerprint}, e.{episode_no}, e.{valid_from}, e.{valid_to},
    e.{opened_run_id}, e.{resolved_run_id}, e.{resolved_run_time},
    coalesce(o.{check_name}, l.{latest_check_name}) AS {check_name}
  FROM episodes e
  LEFT JOIN rule_sets o
    ON o.{ref_run_id} = e.{opened_run_id} AND o.{ref_time} = e.{opened_run_time} AND o.{fingerprint} = e.{fingerprint}
  LEFT JOIN latest_names l ON l.{fingerprint} = e.{fingerprint}
),
judged AS (
  SELECT {key_list_n}, n.{fingerprint}, n.{valid_from}, n.{valid_to}, n.{opened_run_id}, n.{resolved_run_id},
    n.{check_name},
    max(CASE WHEN c.{fingerprint} = n.{fingerprint} THEN 1 ELSE 0 END) AS {fp_in_closing},
    max(CASE WHEN c.{check_name} = n.{check_name} THEN 1 ELSE 0 END) AS {name_in_closing}
  FROM named n
  LEFT JOIN rule_sets c
    ON c.{ref_run_id} = n.{resolved_run_id} AND c.{ref_time} = n.{resolved_run_time}
    AND (c.{fingerprint} = n.{fingerprint} OR c.{check_name} = n.{check_name})
  GROUP BY {key_list_n}, n.{fingerprint}, n.{episode_no}, n.{valid_from}, n.{valid_to}, n.{opened_run_id},
    n.{resolved_run_id}, n.{check_name}
)
SELECT {key_list}, {fingerprint}, {check_name}, {valid_from}, {valid_to}, {valid_to} IS NULL AS {is_current},
  {opened_run_id}, {resolved_run_id},
  CASE
    WHEN {valid_to} IS NULL THEN NULL
    WHEN {resolved_run_id} IS NULL THEN {resolution_row_deleted}
    WHEN {fp_in_closing} = 1 THEN {resolution_passed}
    WHEN {name_in_closing} = 1 THEN {resolution_rule_changed}
    ELSE {resolution_rule_removed}
  END AS {resolution_reason}
FROM judged"""
