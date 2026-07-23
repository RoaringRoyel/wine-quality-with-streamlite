"""Stage 5: evaluate the trained model and (optionally) log to MLflow.

The original project made MLflow environment variables mandatory even for
a local run — evaluation would hard-fail without them. Here MLflow logging
is best-effort: if ``MLFLOW_TRACKING_URI`` isn't set, metrics are still
computed and saved locally, and a clear log message explains that
experiment tracking was skipped rather than raising.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from wine_quality.config.manager import ModelEvaluationConfig
from wine_quality.exceptions import CustomException
from wine_quality.logger import get_logger
from wine_quality.utils.io import load_object, save_json

logger = get_logger(__name__)


@dataclass(frozen=True)
class EvaluationMetrics:
    rmse: float
    mae: float
    r2: float

    def as_dict(self) -> dict:
        return {"rmse": self.rmse, "mae": self.mae, "r2": self.r2}


def compute_metrics(actual: pd.Series, predicted: np.ndarray) -> EvaluationMetrics:
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))
    r2 = float(r2_score(actual, predicted))
    return EvaluationMetrics(rmse=rmse, mae=mae, r2=r2)


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig) -> None:
        self.config = config

    def _log_to_mlflow(self, metrics: EvaluationMetrics, model) -> bool:
        """Best-effort MLflow logging. Returns True if it actually logged."""
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            logger.info("MLFLOW_TRACKING_URI not set; skipping experiment tracking")
            return False

        try:
            import mlflow
            import mlflow.sklearn

            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_registry_uri(tracking_uri)
            tracking_scheme = urlparse(mlflow.get_tracking_uri()).scheme

            with mlflow.start_run():
                mlflow.log_params(self.config.params)
                mlflow.log_metrics(metrics.as_dict())

                if tracking_scheme != "file":
                    mlflow.sklearn.log_model(
                        sk_model=model, name="model", registered_model_name="ElasticnetWineModel"
                    )
                else:
                    mlflow.sklearn.log_model(sk_model=model, name="model")

            logger.info("Logged run to MLflow at %s", tracking_uri)
            return True
        except Exception as e:
            logger.warning("MLflow logging failed, continuing without it: %s", e)
            return False

    def run(self) -> EvaluationMetrics:
        try:
            test_df = pd.read_csv(self.config.test_data_path)
            model = load_object(self.config.model_path)

            X_test = test_df.drop(columns=[self.config.target_column])
            y_test = test_df[self.config.target_column]

            predictions = model.predict(X_test)
            metrics = compute_metrics(y_test, predictions)

            save_json(self.config.metric_file_name, metrics.as_dict())
            logger.info("Evaluation metrics: %s", metrics.as_dict())

            self._log_to_mlflow(metrics, model)
            return metrics
        except Exception as e:
            raise CustomException(e, sys) from e
