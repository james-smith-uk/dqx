"""Row-level issue resolution tracking (beta).

DQX writes change-only issue observations at check time; an AUTO CDC streaming table turns them into an SCD Type 2
history per key, and a per-check episode view sits on top. See the issue tracking guide for usage.
"""

from databricks.labs.dqx.issues.observations import build_issue_observations
from databricks.labs.dqx.issues.open_issues import read_open_issues

__all__ = [
    "build_issue_observations",
    "read_open_issues",
]
