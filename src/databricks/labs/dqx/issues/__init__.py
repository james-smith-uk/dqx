"""Row-level issue resolution tracking (beta).

DQX writes change-only issue observations at check time; an AUTO CDC streaming table turns them into an SCD Type 2
history per key, and a per-check episode view sits on top. See the issue tracking guide for usage.
"""

from databricks.labs.dqx.errors import IssueHistoryBusyError
from databricks.labs.dqx.issues.ddl import build_history_ddl, build_refresh_sql
from databricks.labs.dqx.issues.episodes import build_episode_view_ddl, build_issue_episodes
from databricks.labs.dqx.issues.history import DQIssueHistory
from databricks.labs.dqx.issues.observations import build_issue_observations
from databricks.labs.dqx.issues.open_issues import latest_observed_run_time, read_open_issues

__all__ = [
    "DQIssueHistory",
    "IssueHistoryBusyError",
    "build_episode_view_ddl",
    "build_history_ddl",
    "build_issue_episodes",
    "build_issue_observations",
    "build_refresh_sql",
    "latest_observed_run_time",
    "read_open_issues",
]
