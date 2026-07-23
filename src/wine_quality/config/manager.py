"""Loads config.yaml / params.yaml / schema.yaml, validates them through the
pydantic models in ``schema_models``, and hands out one typed config object
per pipeline stage.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from wine_quality.config.schema_models import (
    DataSchema,
    ModelParams,
    PipelineConfig,
)
from wine_quality.exceptions import ConfigError
from wine_quality.logger import get_logger
from wine_quality.utils.io import create_directories, read_yaml

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_FILE_PATH = PROJECT_ROOT / "config" / "config.yaml"
PARAMS_FILE_PATH = PROJECT_ROOT / "config" / "params.yaml"
SCHEMA_FILE_PATH = PROJECT_ROOT / "config" / "schema.yaml"


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    source_url: str
    local_data_file: Path
    unzip_dir: Path


@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: Path
    data_path: Path
    status_file: Path
    report_file: Path
    schema: DataSchema


@dataclass(frozen=True)
class DataTransformationConfig:
    root_dir: Path
    data_path: Path


@dataclass(frozen=True)
class ModelTrainerConfig:
    root_dir: Path
    train_data_path: Path
    test_data_path: Path
    model_path: Path
    target_column: str
    alpha: float
    l1_ratio: float


@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: Path
    test_data_path: Path
    model_path: Path
    metric_file_name: Path
    target_column: str
    params: dict


class ConfigurationManager:
    """Single entry point for typed, validated pipeline configuration."""

    def __init__(
        self,
        config_path: Path = CONFIG_FILE_PATH,
        params_path: Path = PARAMS_FILE_PATH,
        schema_path: Path = SCHEMA_FILE_PATH,
    ) -> None:
        try:
            self.config = PipelineConfig(**read_yaml(config_path))
            self.params = ModelParams(**read_yaml(params_path))
            self.schema = DataSchema(**read_yaml(schema_path))
        except ValidationError as e:
            raise ConfigError(e, sys) from e

        create_directories([self.config.artifacts_root])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        cfg = self.config.data_ingestion
        create_directories([cfg.root_dir])
        return DataIngestionConfig(
            root_dir=Path(cfg.root_dir),
            source_url=cfg.source_url,
            local_data_file=Path(cfg.local_data_file),
            unzip_dir=Path(cfg.unzip_dir),
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        cfg = self.config.data_validation
        create_directories([cfg.root_dir])
        return DataValidationConfig(
            root_dir=Path(cfg.root_dir),
            data_path=Path(cfg.data_path),
            status_file=Path(cfg.status_file),
            report_file=Path(cfg.report_file),
            schema=self.schema,
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        cfg = self.config.data_transformation
        create_directories([cfg.root_dir])
        return DataTransformationConfig(
            root_dir=Path(cfg.root_dir),
            data_path=Path(cfg.data_path),
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        cfg = self.config.model_trainer
        create_directories([cfg.root_dir])
        return ModelTrainerConfig(
            root_dir=Path(cfg.root_dir),
            train_data_path=Path(cfg.train_data_path),
            test_data_path=Path(cfg.test_data_path),
            model_path=Path(cfg.root_dir) / cfg.model_name,
            target_column=self.schema.target_column,
            alpha=self.params.elastic_net.alpha,
            l1_ratio=self.params.elastic_net.l1_ratio,
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        cfg = self.config.model_evaluation
        create_directories([cfg.root_dir])
        return ModelEvaluationConfig(
            root_dir=Path(cfg.root_dir),
            test_data_path=Path(cfg.test_data_path),
            model_path=Path(cfg.model_path),
            metric_file_name=Path(cfg.metric_file_name),
            target_column=self.schema.target_column,
            params=self.params.elastic_net.model_dump(),
        )
