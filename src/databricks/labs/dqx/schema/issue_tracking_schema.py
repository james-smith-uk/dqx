"""Column names and schemas for row-level issue tracking.

Kept free of imports from *databricks.labs.dqx.config* and *databricks.labs.dqx.issues* so that both can use these
names without a circular import.
"""

from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# Issue observation columns (spec section 5.1).
FAILED_FINGERPRINTS_COLUMN = "failed_fingerprints"
RUN_ID_COLUMN = "run_id"
RUN_TIME_COLUMN = "run_time"
IS_DELETE_COLUMN = "is_delete"
SOURCE_ROW_ID_COLUMN = "source_row_id"
SOURCE_ROW_COMMIT_VERSION_COLUMN = "source_row_commit_version"
SOURCE_FILE_PATH_COLUMN = "source_file_path"
SOURCE_ROW_INDEX_COLUMN = "source_row_index"

SOURCE_TRACE_COLUMNS = (
    SOURCE_ROW_ID_COLUMN,
    SOURCE_ROW_COMMIT_VERSION_COLUMN,
    SOURCE_FILE_PATH_COLUMN,
    SOURCE_ROW_INDEX_COLUMN,
)

# SCD Type 2 bookkeeping columns written by AUTO CDC into the history table.
HISTORY_START_AT_COLUMN = "__START_AT"
HISTORY_END_AT_COLUMN = "__END_AT"

# Per-check episode columns (spec section 5.3), in addition to the key columns.
EPISODE_RULE_FINGERPRINT_COLUMN = "rule_fingerprint"
EPISODE_CHECK_NAME_COLUMN = "check_name"
EPISODE_VALID_FROM_COLUMN = "valid_from"
EPISODE_VALID_TO_COLUMN = "valid_to"
EPISODE_IS_CURRENT_COLUMN = "is_current"
EPISODE_OPENED_RUN_ID_COLUMN = "opened_run_id"
EPISODE_RESOLVED_RUN_ID_COLUMN = "resolved_run_id"
EPISODE_RESOLUTION_REASON_COLUMN = "resolution_reason"

# Names a declared key column (or the sequence_by column) must not use: they would collide with observation,
# history or episode columns.
OBSERVATION_RESERVED_COLUMNS = frozenset(
    {
        FAILED_FINGERPRINTS_COLUMN,
        RUN_ID_COLUMN,
        RUN_TIME_COLUMN,
        IS_DELETE_COLUMN,
        HISTORY_START_AT_COLUMN,
        HISTORY_END_AT_COLUMN,
        *SOURCE_TRACE_COLUMNS,
        EPISODE_RULE_FINGERPRINT_COLUMN,
        EPISODE_CHECK_NAME_COLUMN,
        EPISODE_VALID_FROM_COLUMN,
        EPISODE_VALID_TO_COLUMN,
        EPISODE_IS_CURRENT_COLUMN,
        EPISODE_OPENED_RUN_ID_COLUMN,
        EPISODE_RESOLVED_RUN_ID_COLUMN,
        EPISODE_RESOLUTION_REASON_COLUMN,
    }
)

RESOLUTION_PASSED = "PASSED"
RESOLUTION_ROW_DELETED = "ROW_DELETED"
RESOLUTION_RULE_CHANGED = "RULE_CHANGED"
RESOLUTION_RULE_REMOVED = "RULE_REMOVED"


def build_observation_schema(
    key_fields: list[StructField],
    sequence_field: StructField | None = None,
    include_delete: bool = False,
    trace_source_rows: bool = False,
) -> StructType:
    """
    Builds the schema of an issue observations table.

    Args:
        key_fields: Fields of the declared key columns, as in the source data, in declaration order.
        sequence_field: Field of the *sequence_by* column, if configured.
        include_delete: Whether to include the *is_delete* column (when *apply_as_deletes* is configured).
        trace_source_rows: Whether to include the source-row trace columns.

    Returns:
        The observations table schema: key columns, *failed_fingerprints*, *run_id*, *run_time*, then the
        optional columns.
    """
    fields = [
        *key_fields,
        StructField(FAILED_FINGERPRINTS_COLUMN, ArrayType(StringType(), containsNull=False), nullable=False),
        StructField(RUN_ID_COLUMN, StringType(), nullable=False),
        StructField(RUN_TIME_COLUMN, TimestampType(), nullable=False),
    ]
    if include_delete:
        fields.append(StructField(IS_DELETE_COLUMN, BooleanType(), nullable=False))
    if sequence_field is not None:
        fields.append(sequence_field)
    if trace_source_rows:
        fields.extend(
            [
                StructField(SOURCE_ROW_ID_COLUMN, LongType()),
                StructField(SOURCE_ROW_COMMIT_VERSION_COLUMN, LongType()),
                StructField(SOURCE_FILE_PATH_COLUMN, StringType()),
                StructField(SOURCE_ROW_INDEX_COLUMN, LongType()),
            ]
        )
    return StructType(fields)
