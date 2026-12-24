"""Pure builders for the SQL statements that create and refresh the issue history table (spec section 5.2)."""

from databricks.labs.dqx.config import IssueTrackingConfig
from databricks.labs.dqx.schema.issue_tracking_schema import (
    FAILED_FINGERPRINTS_COLUMN,
    IS_DELETE_COLUMN,
    RUN_TIME_COLUMN,
)
from databricks.labs.dqx.sql_utils import quote_column_name, quote_table_name


def build_history_ddl(config: IssueTrackingConfig) -> str:
    """
    Builds the *CREATE OR REFRESH STREAMING TABLE ... FLOW AUTO CDC* statement for the issue history table.

    Args:
        config: Issue tracking configuration.

    Returns:
        The statement, with every identifier validated and quoted.

    Raises:
        InvalidConfigError: If the current values of *config* are invalid, for example after a field was changed.
        UnsafeSqlQueryError: If *config.apply_as_deletes* is not a safe SQL predicate.
    """
    config.validate()
    keys = ", ".join(quote_column_name(key) for key in config.keys)
    # The interval was validated by IssueTrackingConfig, so it is re-emitted as a count and a unit only.
    amount, unit = config.refresh_interval.split(" ", 1)
    # SEQUENCE BY is always a struct, even without sequence_by, so that __START_AT and __END_AT are always
    # STRUCT<run_time, ...>. The open-issue lookup and the episode view rely on that shape.
    sequence_fields = [quote_column_name(RUN_TIME_COLUMN)]
    if config.sequence_by is not None:
        sequence_fields.append(quote_column_name(config.sequence_by))
    sequence = f"struct({', '.join(sequence_fields)})"
    has_deletes = config.apply_as_deletes is not None
    lines = [
        f"CREATE OR REFRESH STREAMING TABLE {quote_table_name(config.history_location)}",
        f"  TRIGGER ON UPDATE AT MOST EVERY INTERVAL {int(amount)} {unit}",
        "FLOW AUTO CDC",
        # skipChangeCommits: the retention DELETE on the source must not fail the flow (DELTA_SOURCE_IGNORE_DELETE).
        f"  FROM stream({quote_table_name(config.observations_config.location)}) WITH (skipChangeCommits = true)",
        f"  KEYS ({keys})",
    ]
    if has_deletes:
        lines.append(f"  APPLY AS DELETE WHEN {quote_column_name(IS_DELETE_COLUMN)}")
    lines.append(f"  SEQUENCE BY {sequence}")
    if has_deletes:
        lines.append(f"  COLUMNS * EXCEPT ({quote_column_name(IS_DELETE_COLUMN)})")
    lines.append("  STORED AS SCD TYPE 2")
    lines.append(f"  TRACK HISTORY ON ({quote_column_name(FAILED_FINGERPRINTS_COLUMN)})")
    return "\n".join(lines)


def build_refresh_sql(config: IssueTrackingConfig, run_async: bool = False) -> str:
    """
    Builds the *REFRESH STREAMING TABLE* statement for the issue history table.

    Args:
        config: Issue tracking configuration.
        run_async: Whether to add *ASYNC* (supported on SQL warehouses only).

    Returns:
        The statement.

    Raises:
        InvalidConfigError: If the current values of *config* are invalid, for example after a field was changed.
        UnsafeSqlQueryError: If *config.apply_as_deletes* is not a safe SQL predicate.
    """
    config.validate()
    statement = f"REFRESH STREAMING TABLE {quote_table_name(config.history_location)}"
    return f"{statement} ASYNC" if run_async else statement
