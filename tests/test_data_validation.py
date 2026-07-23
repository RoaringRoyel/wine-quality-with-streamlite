"""Tests for DataValidation: each check should catch its own kind of problem
independently, and all issues should be reported together rather than
stopping at the first failure.
"""

from __future__ import annotations

import pandas as pd
import pytest

from wine_quality.config.schema_models import ColumnSchema, DataSchema
from wine_quality.data.validation import DataValidation


@pytest.fixture
def tiny_schema() -> DataSchema:
    return DataSchema(
        target_column="quality",
        columns={
            "alcohol": ColumnSchema(dtype="float64", min=0, max=20),
            "pH": ColumnSchema(dtype="float64", min=0, max=14),
            "quality": ColumnSchema(dtype="int64", min=0, max=10),
        },
    )


@pytest.fixture
def valid_df() -> pd.DataFrame:
    return pd.DataFrame({
        "alcohol": [9.5, 10.1, 11.0],
        "pH": [3.2, 3.4, 3.1],
        "quality": [5, 6, 7],
    })


def _make_validator(tmp_path, tiny_schema, df: pd.DataFrame) -> DataValidation:
    data_path = tmp_path / "data.csv"
    df.to_csv(data_path, index=False)

    class _Config:
        pass

    config = _Config()
    config.data_path = data_path
    config.status_file = tmp_path / "status.txt"
    config.report_file = tmp_path / "report.json"
    config.schema = tiny_schema
    return DataValidation(config)


def test_valid_data_passes(tmp_path, tiny_schema, valid_df):
    validator = _make_validator(tmp_path, tiny_schema, valid_df)
    report = validator.validate()

    assert report.is_valid
    assert report.issues == []
    assert report.row_count == 3


def test_missing_column_fails(tmp_path, tiny_schema, valid_df):
    df = valid_df.drop(columns=["pH"])
    validator = _make_validator(tmp_path, tiny_schema, df)
    report = validator.validate()

    assert not report.is_valid
    assert any("Missing expected column" in issue for issue in report.issues)


def test_null_values_are_reported(tmp_path, tiny_schema, valid_df):
    df = valid_df.copy()
    df.loc[0, "alcohol"] = None
    validator = _make_validator(tmp_path, tiny_schema, df)
    report = validator.validate()

    assert not report.is_valid
    assert any("null value" in issue for issue in report.issues)


def test_duplicate_rows_are_a_warning_not_a_failure(tmp_path, tiny_schema, valid_df):
    """Duplicate rows are expected in this dataset, so they must not fail validation."""
    df = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    validator = _make_validator(tmp_path, tiny_schema, df)
    report = validator.validate()

    assert report.is_valid
    assert any("duplicated row" in warning for warning in report.warnings)


def test_out_of_range_values_are_reported(tmp_path, tiny_schema, valid_df):
    df = valid_df.copy()
    df.loc[0, "pH"] = 25.0  # way outside [0, 14]
    validator = _make_validator(tmp_path, tiny_schema, df)
    report = validator.validate()

    assert not report.is_valid
    assert any("outside expected range" in issue for issue in report.issues)


def test_multiple_problems_are_all_reported_together(tmp_path, tiny_schema, valid_df):
    df = valid_df.copy()
    df.loc[0, "alcohol"] = None
    df.loc[1, "pH"] = 99.0

    validator = _make_validator(tmp_path, tiny_schema, df)
    report = validator.validate()

    assert not report.is_valid
    assert len(report.issues) >= 2
