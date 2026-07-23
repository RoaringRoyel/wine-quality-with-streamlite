"""Tests for ConfigurationManager and the pydantic config models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from wine_quality.config.manager import ConfigurationManager
from wine_quality.config.schema_models import ElasticNetParams, PipelineConfig


def test_configuration_manager_loads_real_config():
    """The shipped config.yaml / params.yaml / schema.yaml should load and validate cleanly."""
    manager = ConfigurationManager()

    assert manager.config.artifacts_root == "artifacts"
    assert manager.schema.target_column == "quality"
    assert "alcohol" in manager.schema.columns


def test_data_ingestion_config_paths():
    manager = ConfigurationManager()
    config = manager.get_data_ingestion_config()

    assert str(config.root_dir).endswith("data_ingestion")
    assert config.source_url.startswith("https://")


def test_model_trainer_config_pulls_params_and_schema():
    manager = ConfigurationManager()
    config = manager.get_model_trainer_config()

    assert config.target_column == "quality"
    assert config.alpha == pytest.approx(0.01)
    assert 0 <= config.l1_ratio <= 1


def test_elastic_net_params_rejects_invalid_l1_ratio():
    with pytest.raises(ValidationError):
        ElasticNetParams(alpha=0.01, l1_ratio=1.5)


def test_elastic_net_params_rejects_non_positive_alpha():
    with pytest.raises(ValidationError):
        ElasticNetParams(alpha=0.0, l1_ratio=0.1)


def test_pipeline_config_requires_all_sections():
    with pytest.raises(ValidationError):
        PipelineConfig(artifacts_root="artifacts")
