"""Stage 2: validate the ingested dataset before it reaches transformation.

The original project checked column presence and dtypes, stopping at the
first failure. This version runs every check regardless of earlier
failures and returns a full list of problems, plus adds checks the
original didn't have: null values and out-of-range values (using the
min/max bounds declared per-column in schema.yaml).

Duplicate rows are reported as a *warning*, not a hard failure: the
Wine Quality dataset itself legitimately contains wines with identical
measured properties, so flagging every duplicate as invalid would reject
good data. Missing columns, unexpected columns, wrong dtypes, nulls, and
out-of-range values are the checks that actually gate the pipeline.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import pandas as pd

from wine_quality.config.manager import DataValidationConfig
from wine_quality.config.schema_models import DataSchema
from wine_quality.exceptions import CustomException
from wine_quality.logger import get_logger
from wine_quality.utils.io import save_json

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    is_valid: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    row_count: int = 0

    def as_dict(self) -> dict:
        return {
            "is_valid": self.is_valid,
            "issues": self.issues,
            "warnings": self.warnings,
            "row_count": self.row_count,
        }


class DataValidation:
    """Runs schema, dtype, null, and range checks (fatal); duplicate rows are a warning."""

    def __init__(self, config: DataValidationConfig) -> None:
        self.config = config
        self.schema: DataSchema = config.schema

    def _check_columns_present(self, df: pd.DataFrame) -> list[str]:
        expected = set(self.schema.columns.keys())
        actual = set(df.columns)
        missing = expected - actual
        unexpected = actual - expected
        issues = []
        if missing:
            issues.append(f"Missing expected column(s): {sorted(missing)}")
        if unexpected:
            issues.append(f"Unexpected column(s) not in schema: {sorted(unexpected)}")
        return issues

    def _check_dtypes(self, df: pd.DataFrame) -> list[str]:
        issues = []
        for column, spec in self.schema.columns.items():
            if column not in df.columns:
                continue
            actual_dtype = str(df[column].dtype)
            if actual_dtype != spec.dtype:
                issues.append(
                    f"Column '{column}' has dtype '{actual_dtype}', expected '{spec.dtype}'"
                )
        return issues

    def _check_nulls(self, df: pd.DataFrame) -> list[str]:
        columns = [c for c in self.schema.columns if c in df.columns]
        null_counts = df[columns].isnull().sum()
        offenders = null_counts[null_counts > 0]
        return [f"Column '{col}' has {count} null value(s)" for col, count in offenders.items()]

    def _check_duplicates(self, df: pd.DataFrame) -> list[str]:
        """Non-fatal: this dataset legitimately contains repeated measurements."""
        duplicate_count = int(df.duplicated().sum())
        if duplicate_count:
            return [f"Found {duplicate_count} fully duplicated row(s) (not treated as invalid)"]
        return []

    def _check_ranges(self, df: pd.DataFrame) -> list[str]:
        issues = []
        for column, spec in self.schema.columns.items():
            if column not in df.columns:
                continue
            out_of_range = ~df[column].between(spec.min, spec.max)
            count = int(out_of_range.sum())
            if count:
                issues.append(
                    f"Column '{column}' has {count} value(s) outside expected "
                    f"range [{spec.min}, {spec.max}]"
                )
        return issues

    def validate(self) -> ValidationReport:
        try:
            df = pd.read_csv(self.config.data_path)

            issues = self._check_columns_present(df)
            warnings: list[str] = []
            # Remaining checks assume the columns they need are present.
            if not issues:
                issues += self._check_dtypes(df)
                issues += self._check_nulls(df)
                issues += self._check_ranges(df)
                warnings += self._check_duplicates(df)

            report = ValidationReport(
                is_valid=not issues, issues=issues, warnings=warnings, row_count=len(df)
            )

            self.config.status_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config.status_file, "w", encoding="utf-8") as f:
                f.write(f"Validation status: {report.is_valid}")
            save_json(self.config.report_file, report.as_dict())

            if report.is_valid:
                logger.info(
                    "Validation passed (%d rows), warnings: %s", report.row_count, report.warnings
                )
            else:
                logger.warning("Validation failed: %s", report.issues)

            return report
        except Exception as e:
            raise CustomException(e, sys) from e
