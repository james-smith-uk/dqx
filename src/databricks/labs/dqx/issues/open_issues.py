"""Open-key lookup: the last known failed set of every key with open issues (spec section 5.1)."""

from pyspark.sql import DataFrame, SparkSession

from databricks.labs.dqx.config import IssueTrackingConfig


def read_open_issues(spark: SparkSession, config: IssueTrackingConfig) -> DataFrame | None:
    """
    Reads the last known failed set of every key with open issues.

    Takes the current history versions with a non-empty *failed_fingerprints*, overlaid with the latest
    observation per key whose *run_time* is above the history's processing watermark (*max(run_time)*), so that
    observations not yet processed by the asynchronously refreshed history take precedence.

    Args:
        spark: Spark session.
        config: Issue tracking configuration.

    Returns:
        The key columns and *failed_fingerprints* of every open key, with a broadcast hint, or None when neither
        the history table nor the observations table exists yet.
    """
    raise NotImplementedError
