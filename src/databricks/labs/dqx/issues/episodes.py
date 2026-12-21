"""Per-check episode derivation over the issue history table (spec section 5.3)."""

from pyspark.sql import DataFrame

from databricks.labs.dqx.config import IssueTrackingConfig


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
    raise NotImplementedError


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
    raise NotImplementedError
