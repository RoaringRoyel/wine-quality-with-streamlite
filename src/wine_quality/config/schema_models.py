"""Typed, validated config models.

Where the original project read YAML into plain dicts and hoped the keys
were right, every section here is a pydantic model: a missing key, wrong
type, or typo in config.yaml / params.yaml / schema.yaml fails fast with a
precise error instead of surfacing as a confusing ``KeyError`` three
pipeline stages later.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class DataIngestionSettings(BaseModel):
    root_dir: str
    source_url: str
    local_data_file: str
    unzip_dir: str


class DataValidationSettings(BaseModel):
    root_dir: str
    data_path: str
    status_file: str
    report_file: str


class DataTransformationSettings(BaseModel):
    root_dir: str
    data_path: str


class ModelTrainerSettings(BaseModel):
    root_dir: str
    train_data_path: str
    test_data_path: str
    model_name: str


class ModelEvaluationSettings(BaseModel):
    root_dir: str
    test_data_path: str
    model_path: str
    metric_file_name: str


class PipelineConfig(BaseModel):
    """Validated contents of config.yaml."""

    artifacts_root: str
    data_ingestion: DataIngestionSettings
    data_validation: DataValidationSettings
    data_transformation: DataTransformationSettings
    model_trainer: ModelTrainerSettings
    model_evaluation: ModelEvaluationSettings


class ElasticNetParams(BaseModel):
    alpha: float = Field(gt=0)
    l1_ratio: float = Field(ge=0, le=1)


class ModelParams(BaseModel):
    """Validated contents of params.yaml."""

    elastic_net: ElasticNetParams


class ColumnSchema(BaseModel):
    dtype: str
    min: float
    max: float


class DataSchema(BaseModel):
    """Validated contents of schema.yaml."""

    target_column: str
    columns: dict[str, ColumnSchema]
