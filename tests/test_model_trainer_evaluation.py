"""Tests for ModelTrainer and the metrics computed by ModelEvaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wine_quality.model.evaluation import compute_metrics
from wine_quality.model.trainer import ModelTrainer


class _TrainerConfig:
    def __init__(self, train_path, model_path):
        self.train_data_path = train_path
        self.test_data_path = None  # unused by ModelTrainer.run
        self.model_path = model_path
        self.target_column = "quality"
        self.alpha = 0.01
        self.l1_ratio = 0.1


@pytest.fixture
def synthetic_wine_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 100
    alcohol = rng.uniform(8, 14, n)
    volatile_acidity = rng.uniform(0.2, 1.2, n)
    # Quality correlates with alcohol, inversely with volatile acidity.
    quality = 3 + 0.4 * alcohol - 1.5 * volatile_acidity + rng.normal(0, 0.2, n)
    return pd.DataFrame({
        "alcohol": alcohol,
        "volatile acidity": volatile_acidity,
        "quality": quality,
    })


def test_model_trainer_fits_and_saves_model(tmp_path, synthetic_wine_df):
    train_path = tmp_path / "train.csv"
    synthetic_wine_df.to_csv(train_path, index=False)
    model_path = tmp_path / "model.joblib"

    config = _TrainerConfig(train_path, model_path)
    result = ModelTrainer(config).run()

    assert model_path.exists()
    assert result.feature_names == ["alcohol", "volatile acidity"]
    assert hasattr(result.model, "coef_")


def test_compute_metrics_perfect_prediction_gives_zero_error():
    actual = pd.Series([5.0, 6.0, 7.0])
    predicted = np.array([5.0, 6.0, 7.0])

    metrics = compute_metrics(actual, predicted)

    assert metrics.rmse == pytest.approx(0.0)
    assert metrics.mae == pytest.approx(0.0)
    assert metrics.r2 == pytest.approx(1.0)


def test_compute_metrics_detects_prediction_error():
    actual = pd.Series([5.0, 6.0, 7.0, 8.0])
    predicted = np.array([6.0, 6.0, 6.0, 8.0])

    metrics = compute_metrics(actual, predicted)

    assert metrics.rmse > 0
    assert metrics.mae > 0
    assert metrics.r2 < 1
