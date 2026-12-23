# Databricks notebook source
# MAGIC %md
# MAGIC # Row-Level Issue Tracking with DQX (beta)
# MAGIC
# MAGIC In this demo we track what happens to each data quality issue over time. DQX appends change-only issue observations
# MAGIC when checks run, an AUTO CDC streaming table turns them into an SCD Type 2 history per key, and an episode view
# MAGIC shows one row per key and check. You will see:
# MAGIC
# MAGIC - an issue that opens in one run and is fixed in the next (`PASSED`)
# MAGIC - an issue that is fixed and then a different row starts failing
# MAGIC - an issue that is still open at the end
# MAGIC
# MAGIC See the [issue tracking guide](https://databrickslabs.github.io/dqx/docs/guide/issue_tracking/) for the details.
# MAGIC
# MAGIC The demo runs three batch runs over a small table. Each run uses a new engine, so each run has its own run id.
# MAGIC It creates the tables `dqx_issue_demo_*` in the catalog and schema you choose, and drops them first if they exist.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install DQX

# COMMAND ----------

dbutils.widgets.text("test_library_ref", "", "Test Library Ref")

if dbutils.widgets.get("test_library_ref") != "":
    %pip install '{dbutils.widgets.get("test_library_ref")}'
else:
    %pip install databricks-labs-dqx

%restart_python

# COMMAND ----------

default_catalog = "main"
default_schema = "default"

dbutils.widgets.text("demo_catalog", default_catalog, "Catalog Name")
dbutils.widgets.text("demo_schema", default_schema, "Schema Name")

demo_catalog_name = dbutils.widgets.get("demo_catalog")
demo_schema_name = dbutils.widgets.get("demo_schema")

input_table = f"{demo_catalog_name}.{demo_schema_name}.dqx_issue_demo_orders"
output_table = f"{demo_catalog_name}.{demo_schema_name}.dqx_issue_demo_orders_checked"
metrics_table = f"{demo_catalog_name}.{demo_schema_name}.dqx_issue_demo_metrics"
observations_table = f"{demo_catalog_name}.{demo_schema_name}.dqx_issue_demo_observations"
history_table = f"{demo_catalog_name}.{demo_schema_name}.dqx_issue_demo_history"
episodes_view = f"{demo_catalog_name}.{demo_schema_name}.dqx_issue_demo_episodes"

for table in [output_table, input_table, metrics_table, observations_table, history_table]:
    spark.sql(f"DROP TABLE IF EXISTS {table}")
spark.sql(f"DROP VIEW IF EXISTS {episodes_view}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define the checks
# MAGIC
# MAGIC Two checks: `customer_id` must not be null (error), and `amount` must not be negative (warning). Both are row-level checks.
# MAGIC Warnings are tracked by default, as well as errors.

# COMMAND ----------

from databricks.labs.dqx import check_funcs
from databricks.labs.dqx.rule import Criticality, DQRowRule

checks = [
    DQRowRule(
        check_func=check_funcs.is_not_null,
        column="customer_id",
        criticality=Criticality.ERROR,
        name="customer_id_is_not_null",
    ),
    DQRowRule(
        check_func=check_funcs.is_not_less_than,
        column="amount",
        check_func_kwargs={"limit": 0},
        criticality=Criticality.WARN,
        name="amount_not_negative",
    ),
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configure issue tracking
# MAGIC
# MAGIC `IssueTrackingConfig` names the key, the observations table and the history table. Issue tracking needs a
# MAGIC `DQMetricsObserver` and a `metrics_config` table, because the episodes read the check names from the summary metrics.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

from databricks.labs.dqx.config import InputConfig, IssueTrackingConfig, OutputConfig
from databricks.labs.dqx.engine import DQEngine
from databricks.labs.dqx.issues import DQIssueHistory
from databricks.labs.dqx.metrics_observer import DQMetricsObserver

ws = WorkspaceClient()

issue_config = IssueTrackingConfig(
    keys=["order_id"],
    observations_config=OutputConfig(location=observations_table),
    history_location=history_table,
)
issue_history = DQIssueHistory(ws, spark, issue_config)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run 1: a row fails
# MAGIC
# MAGIC Order 2 has no customer and order 3 has a negative amount. Both open an issue in this run.

# COMMAND ----------

def run_checks_on(rows: list[tuple]) -> None:
    """Writes the input table and runs the checks with issue tracking, under a new run id."""
    spark.createDataFrame(rows, "order_id int, customer_id string, amount double").write.mode("overwrite").saveAsTable(
        input_table
    )
    engine = DQEngine(
        ws,
        spark=spark,
        observer=DQMetricsObserver(name="orders_demo"),
        issue_history=issue_history,
    )
    engine.apply_checks_and_save_in_table(
        input_config=InputConfig(location=input_table),
        output_config=OutputConfig(location=output_table, mode="overwrite"),
        checks=checks,
        metrics_config=OutputConfig(location=metrics_table),
    )


run_checks_on(
    [
        (1, "C1", 10.0),
        (2, None, 20.0),  # customer_id missing: error
        (3, "C3", -5.0),  # negative amount: warning
    ]
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run 2: one issue is fixed, another row starts failing
# MAGIC
# MAGIC Order 2 gets a customer, so its issue is resolved. Order 3 is fixed as well. Order 1 loses its customer, which opens a new issue.

# COMMAND ----------

run_checks_on(
    [
        (1, None, 10.0),  # customer_id now missing: new issue
        (2, "C2", 20.0),  # fixed
        (3, "C3", 5.0),  # fixed
    ]
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run 3: a fix, a new issue and a row that stays open
# MAGIC
# MAGIC Order 1 gets its customer back, which resolves its issue. Order 3 loses its customer, and order 4 is new with a negative amount.
# MAGIC Order 2 is not in the input of this run. Its issues were already resolved, and a missing key keeps its state, so nothing is written for it.

# COMMAND ----------

run_checks_on(
    [
        (1, "C1", 10.0),  # fixed
        (3, None, 5.0),  # customer_id missing: new issue
        (4, "C4", -1.0),  # negative amount: new warning
    ]
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Observations
# MAGIC
# MAGIC The observations table holds only the changes: one row each time the failed set of a key changed.
# MAGIC Rows that were clean, or that kept failing the same checks, are not written.

# COMMAND ----------

spark.table(observations_table).orderBy("run_time", "order_id").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Refresh the history
# MAGIC
# MAGIC The history table refreshes itself a few minutes after the observations are appended. `refresh()` refreshes it now.
# MAGIC On serverless compute the refresh runs synchronously. If the table is already being refreshed, `refresh()` logs a
# MAGIC warning and returns, because the running refresh applies the new observations.

# COMMAND ----------

issue_history.refresh()

# COMMAND ----------

# MAGIC %md
# MAGIC ## History
# MAGIC
# MAGIC The history table is an SCD Type 2 table: one version per key for each change of its failed checks.
# MAGIC `__START_AT` and `__END_AT` hold the run time and the run id of each version. `__END_AT` is null for the current version.

# COMMAND ----------

spark.table(history_table).orderBy("order_id", "__START_AT").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Episodes
# MAGIC
# MAGIC `build_issue_episodes` gives one row per key and check. `resolution_reason` says why an issue closed:
# MAGIC `PASSED` when the row passed the check again. Open issues have no resolution reason.

# COMMAND ----------

from databricks.labs.dqx.issues import build_episode_view_ddl, build_issue_episodes

history_df = spark.table(history_table)
metrics_df = spark.table(metrics_table)

episodes_df = build_issue_episodes(history_df, metrics_df, issue_config)
episodes_df.orderBy("order_id", "valid_from").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Open issues
# MAGIC
# MAGIC Issues that are still open at the end of the last run. Order 3 `customer_id_is_not_null` and order 4 `amount_not_negative` are expected here.

# COMMAND ----------

episodes_df.where("is_current").orderBy("order_id").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Expose the episodes as a view
# MAGIC
# MAGIC The same episodes are available to SQL users as a view over the history and metrics tables.

# COMMAND ----------

spark.sql(
    build_episode_view_ddl(
        issue_config,
        metrics_location=metrics_table,
        view_location=episodes_view,
    )
)
spark.sql(f"SELECT * FROM {episodes_view} ORDER BY order_id, valid_from").show(truncate=False)
