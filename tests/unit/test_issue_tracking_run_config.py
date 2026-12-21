"""Unit tests for issue tracking on run configs: the config round trip, run config validation and pattern derivation."""

from collections.abc import Callable

import pytest
from databricks.labs.blueprint.installation import MockInstallation
from databricks.sdk import WorkspaceClient

from databricks.labs.dqx.config import (
    InputConfig,
    IssueTrackingConfig,
    OutputConfig,
    RunConfig,
    WorkspaceConfig,
)
from databricks.labs.dqx.engine import DQEngine, derive_issue_tracking_for_table
from databricks.labs.dqx.errors import InvalidConfigError, InvalidParameterError
from databricks.labs.dqx.issues import DQIssueHistory
from databricks.labs.dqx.metrics_observer import DQMetricsObserver


def _full_issue_tracking_config() -> IssueTrackingConfig:
    """An issue tracking config with every optional field set, including nested observation options and trigger."""
    return IssueTrackingConfig(
        keys=["order_id", "line_no"],
        observations_config=OutputConfig(
            location="main.dq.orders_observations",
            options={"checkpointLocation": "/Volumes/main/dq/checkpoints/orders"},
            trigger={"availableNow": True},
            partition_by=["order_date"],
        ),
        history_location="main.dq.orders_history",
        apply_as_deletes="op = 'D'",
        sequence_by="updated_at",
        trace_source_rows=False,
        track_warnings=False,
        observation_retention_days=30,
        refresh_interval="10 MINUTES",
        warehouse_id="a0df7d0fd7636568",
    )


def test_run_config_issue_tracking_is_disabled_by_default():
    assert RunConfig().issue_tracking is None


def test_workspace_config_round_trips_run_config_with_issue_tracking():
    run_config = RunConfig(
        name="orders",
        input_config=InputConfig(location="main.dq.orders_input"),
        output_config=OutputConfig(location="main.dq.orders_output"),
        metrics_config=OutputConfig(location="main.dq.orders_metrics"),
        issue_tracking=_full_issue_tracking_config(),
    )
    installation = MockInstallation()

    installation.save(WorkspaceConfig(run_configs=[run_config]))
    loaded = installation.load(WorkspaceConfig).get_run_config("orders")

    assert loaded.issue_tracking == _full_issue_tracking_config()
    assert loaded == run_config


def test_workspace_config_round_trips_minimal_issue_tracking():
    run_config = RunConfig(
        name="orders",
        metrics_config=OutputConfig(location="main.dq.orders_metrics"),
        issue_tracking=IssueTrackingConfig(
            keys=["order_id"],
            observations_config=OutputConfig(location="main.dq.orders_observations"),
            history_location="main.dq.orders_history",
        ),
    )
    installation = MockInstallation()

    installation.save(WorkspaceConfig(run_configs=[run_config]))
    loaded = installation.load(WorkspaceConfig).get_run_config("orders")

    assert loaded.issue_tracking == run_config.issue_tracking
    assert loaded.issue_tracking.apply_as_deletes is None
    assert loaded.issue_tracking.sequence_by is None
    assert loaded.issue_tracking.warehouse_id is None


def test_workspace_config_round_trip_keeps_run_config_without_issue_tracking_disabled():
    installation = MockInstallation()

    installation.save(WorkspaceConfig(run_configs=[RunConfig(name="orders")]))

    assert installation.load(WorkspaceConfig).get_run_config("orders").issue_tracking is None


def test_run_config_with_issue_tracking_requires_metrics_config_and_names_the_run_config(
    mock_workspace_client: WorkspaceClient, mock_spark
):
    engine = DQEngine(mock_workspace_client, mock_spark)
    run_config = RunConfig(
        name="orders_run",
        input_config=InputConfig(location="main.dq.orders_input"),
        output_config=OutputConfig(location="main.dq.orders_output"),
        issue_tracking=_full_issue_tracking_config(),
    )

    with pytest.raises(InvalidConfigError, match="Issue tracking requires 'metrics_config' in run configuration"):
        engine.apply_checks_and_save_in_tables(run_configs=[run_config], max_parallelism=1)


def test_run_config_issue_tracking_error_sanitizes_the_run_config_name(
    mock_workspace_client: WorkspaceClient, mock_spark
):
    engine = DQEngine(mock_workspace_client, mock_spark)
    run_config = RunConfig(
        name="orders\nforged log line",
        input_config=InputConfig(location="main.dq.orders_input"),
        output_config=OutputConfig(location="main.dq.orders_output"),
        issue_tracking=_full_issue_tracking_config(),
    )

    with pytest.raises(InvalidConfigError) as error:
        engine.apply_checks_and_save_in_tables(run_configs=[run_config], max_parallelism=1)

    assert "\n" not in str(error.value)


def test_engine_with_issue_history_still_rejects_multi_dataset_saves(
    mock_workspace_client: WorkspaceClient, mock_spark
):
    issue_history = DQIssueHistory(mock_workspace_client, mock_spark, _full_issue_tracking_config())
    engine = DQEngine(mock_workspace_client, mock_spark, observer=DQMetricsObserver(), issue_history=issue_history)

    with pytest.raises(InvalidParameterError, match="Issue tracking is configured per dataset"):
        engine.apply_checks_and_save_in_tables(run_configs=[])


def test_pattern_run_rejects_empty_issue_tracking_suffix(mock_workspace_client: WorkspaceClient, mock_spark):
    engine = DQEngine(mock_workspace_client, mock_spark)
    template = RunConfig(
        metrics_config=OutputConfig(location="main.dq.metrics"),
        issue_tracking=_full_issue_tracking_config(),
    )

    with pytest.raises(InvalidParameterError, match="suffixes cannot be empty"):
        engine.apply_checks_and_save_in_tables_for_patterns(
            patterns=["main.dq.*"],
            checks_location="/tmp/checks",
            run_config_template=template,
            issue_observations_table_suffix="",
        )


def test_derive_issue_tracking_for_table_appends_suffixes_to_the_table(
    make_issue_tracking_config: Callable[..., IssueTrackingConfig],
):
    template = make_issue_tracking_config(
        keys=["order_id"],
        apply_as_deletes="op = 'D'",
        sequence_by="updated_at",
        warehouse_id="wh-1",
    )

    derived = derive_issue_tracking_for_table(
        template,
        "main.sales.orders",
        observations_suffix="_dq_issue_observations",
        history_suffix="_dq_issue_history",
    )

    assert derived.observations_config.location == "main.sales.orders_dq_issue_observations"
    assert derived.history_location == "main.sales.orders_dq_issue_history"
    assert derived.keys == ["order_id"]
    assert derived.apply_as_deletes == "op = 'D'"
    assert derived.sequence_by == "updated_at"
    assert derived.warehouse_id == "wh-1"


def test_derive_issue_tracking_for_table_keeps_the_template_unchanged(
    make_issue_tracking_config: Callable[..., IssueTrackingConfig],
):
    template = make_issue_tracking_config(
        observations_config=OutputConfig(location="main.dq.placeholder_observations", options={"a": "1"}),
    )

    derived = derive_issue_tracking_for_table(
        template,
        "main.sales.orders",
        observations_suffix="_obs",
        history_suffix="_hist",
    )

    assert template.observations_config.location == "main.dq.placeholder_observations"
    assert template.history_location == "main.dq.orders_history"
    assert derived.observations_config.options == {"a": "1"}
    assert derived.observations_config is not template.observations_config


def test_derive_issue_tracking_for_table_rejects_equal_observations_and_history_tables(
    make_issue_tracking_config: Callable[..., IssueTrackingConfig],
):
    template = make_issue_tracking_config()

    with pytest.raises(InvalidConfigError, match="must be different tables"):
        derive_issue_tracking_for_table(
            template,
            "main.sales.orders",
            observations_suffix="_dq",
            history_suffix="_dq",
        )


def test_derive_issue_tracking_for_table_rejects_derived_names_that_are_not_three_part(
    make_issue_tracking_config: Callable[..., IssueTrackingConfig],
):
    template = make_issue_tracking_config()

    with pytest.raises(InvalidConfigError, match="three-part table name"):
        derive_issue_tracking_for_table(
            template,
            "orders",
            observations_suffix="_obs",
            history_suffix="_hist",
        )
