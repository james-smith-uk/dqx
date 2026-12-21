"""*DQIssueHistory*: creates and refreshes the issue history table and its observations table."""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructField

from databricks.sdk import WorkspaceClient

from databricks.labs.dqx.config import IssueTrackingConfig


class DQIssueHistory:
    """
    Owns the issue observations table and the AUTO CDC issue history table of one dataset (beta).

    Statements run through the SQL Statement Execution API when *config.warehouse_id* is set, and through
    *spark.sql* on serverless compute otherwise. Classic compute cannot create standalone streaming tables.

    Args:
        workspace_client: Workspace client, used for the Statement Execution API and telemetry.
        spark: Spark session.
        config: Issue tracking configuration.
    """

    def __init__(self, workspace_client: WorkspaceClient, spark: SparkSession, config: IssueTrackingConfig):
        self.ws = workspace_client
        self.spark = spark
        self.config = config

    def get_ddl(self) -> str:
        """Returns the generated, validated *CREATE OR REFRESH STREAMING TABLE* statement."""
        raise NotImplementedError

    def create(self) -> None:
        """Creates the history table, or updates its definition if it already exists."""
        raise NotImplementedError

    def refresh(self) -> None:
        """Refreshes the history table (*ASYNC* on a SQL warehouse, synchronous through *spark.sql*)."""
        raise NotImplementedError

    def history_exists(self) -> bool:
        """Returns whether the history table exists."""
        raise NotImplementedError

    def ensure_observations_table(self, key_fields: list[StructField], sequence_field: StructField | None) -> None:
        """
        Creates the empty observations table if it does not exist.

        Args:
            key_fields: Fields of the key columns, as in the checked data.
            sequence_field: Field of the *sequence_by* column, if configured.
        """
        raise NotImplementedError

    def read_open_issues(self) -> DataFrame | None:
        """Returns the open-key lookup; see *read_open_issues* in *databricks.labs.dqx.issues.open_issues*."""
        raise NotImplementedError
