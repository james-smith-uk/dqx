"""Pure functions that build change-only issue observations from a checked DataFrame (spec section 5.1)."""

from datetime import datetime

from pyspark.sql import DataFrame

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.reporting_columns import DefaultColumnNames
from databricks.labs.dqx.rule import DQRule


def build_issue_observations(
    checked_df: DataFrame,
    config: IssueTrackingConfig,
    checks: list[DQRule],
    open_issues_df: DataFrame | None,
    run_id: str,
    run_time: datetime,
    skipped_fingerprints: frozenset[str] = frozenset(),
    errors_column: str = DefaultColumnNames.ERRORS.value,
    warnings_column: str = DefaultColumnNames.WARNINGS.value,
) -> DataFrame:
    """
    Builds the issue observations to append for one run (or one micro-batch).

    An observation is produced only for a key whose effective failed set differs from its last known failed set.
    The effective failed set is this run's failing row-level fingerprints, plus the last known fingerprints of
    checks that were skipped in this run or whose *filter* excludes the row (those carry their previous state
    forward). Deletes are produced only for keys with open issues.

    Args:
        checked_df: DataFrame returned by *apply_checks* (before any valid / quarantine split).
        config: Issue tracking configuration.
        checks: The checks applied to produce *checked_df*. Dataset-level checks are ignored.
        open_issues_df: Last known failed set per open key, as returned by *read_open_issues*: the key columns
            and *failed_fingerprints*. None when nothing is open yet.
        run_id: Run identifier, the same as in the summary metrics table.
        run_time: Run timestamp used for every observation of this run.
        skipped_fingerprints: Rule fingerprints of checks skipped in this run.
        errors_column: Name of the errors result column.
        warnings_column: Name of the warnings result column.

    Returns:
        The observations, with the columns of *build_observation_schema*.
    """
    raise NotImplementedError
