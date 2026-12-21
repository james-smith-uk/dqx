"""Pure builders for the SQL statements that create and refresh the issue history table (spec section 5.2)."""

from databricks.labs.dqx.config import IssueTrackingConfig


def build_history_ddl(config: IssueTrackingConfig) -> str:
    """
    Builds the *CREATE OR REFRESH STREAMING TABLE ... FLOW AUTO CDC* statement for the issue history table.

    Args:
        config: Issue tracking configuration.

    Returns:
        The statement, with every identifier validated and quoted.
    """
    raise NotImplementedError


def build_refresh_sql(config: IssueTrackingConfig, run_async: bool = False) -> str:
    """
    Builds the *REFRESH STREAMING TABLE* statement for the issue history table.

    Args:
        config: Issue tracking configuration.
        run_async: Whether to add *ASYNC* (supported on SQL warehouses only).

    Returns:
        The statement.
    """
    raise NotImplementedError
