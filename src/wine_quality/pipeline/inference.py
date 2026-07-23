"""Inference pipeline used by the Streamlit app to serve predictions."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from wine_quality.config.manager import ConfigurationManager, ModelEvaluationConfig
from wine_quality.exceptions import CustomException
from wine_quality.logger import get_logger
from wine_quality.utils.io import load_object

logger = get_logger(__name__)


@dataclass(frozen=True)
class WineFeatures:
    """A single wine sample's physicochemical properties, as entered in the UI."""

    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

    def to_dataframe(self, feature_order: list[str]) -> pd.DataFrame:
        values = {
            "fixed acidity": self.fixed_acidity,
            "volatile acidity": self.volatile_acidity,
            "citric acid": self.citric_acid,
            "residual sugar": self.residual_sugar,
            "chlorides": self.chlorides,
            "free sulfur dioxide": self.free_sulfur_dioxide,
            "total sulfur dioxide": self.total_sulfur_dioxide,
            "density": self.density,
            "pH": self.pH,
            "sulphates": self.sulphates,
            "alcohol": self.alcohol,
        }
        return pd.DataFrame([[values[col] for col in feature_order]], columns=feature_order)


@lru_cache(maxsize=1)
def _load_artifacts():
    """Load the model and derive feature order once per process, then cache them."""
    config_manager = ConfigurationManager()
    eval_config: ModelEvaluationConfig = config_manager.get_model_evaluation_config()
    schema = config_manager.schema

    feature_order = [col for col in schema.columns if col != schema.target_column]
    model = load_object(eval_config.model_path)
    return model, feature_order


def artifacts_available() -> bool:
    try:
        config_manager = ConfigurationManager()
        return config_manager.get_model_evaluation_config().model_path.exists()
    except Exception:
        return False


def predict(features: WineFeatures) -> float:
    try:
        model, feature_order = _load_artifacts()
        df = features.to_dataframe(feature_order)
        prediction = float(model.predict(df)[0])
        logger.info("Predicted quality=%.2f for input=%s", prediction, features)
        return prediction
    except Exception as e:
        raise CustomException(e, sys) from e
