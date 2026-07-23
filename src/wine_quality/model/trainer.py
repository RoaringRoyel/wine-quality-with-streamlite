"""Stage 4: fit an ElasticNet regressor on the training split."""

from __future__ import annotations

import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import ElasticNet

from wine_quality.config.manager import ModelTrainerConfig
from wine_quality.exceptions import CustomException
from wine_quality.logger import get_logger
from wine_quality.utils.io import save_object

logger = get_logger(__name__)

RANDOM_STATE = 42


@dataclass(frozen=True)
class TrainerResult:
    model: ElasticNet
    model_path: str
    feature_names: list[str]


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig) -> None:
        self.config = config

    def run(self) -> TrainerResult:
        try:
            train_df = pd.read_csv(self.config.train_data_path)

            X_train = train_df.drop(columns=[self.config.target_column])
            y_train = train_df[self.config.target_column]

            model = ElasticNet(
                alpha=self.config.alpha,
                l1_ratio=self.config.l1_ratio,
                random_state=RANDOM_STATE,
            )
            model.fit(X_train, y_train)

            save_object(model, self.config.model_path)
            logger.info("Model trained and saved to %s", self.config.model_path)

            return TrainerResult(
                model=model,
                model_path=str(self.config.model_path),
                feature_names=list(X_train.columns),
            )
        except Exception as e:
            raise CustomException(e, sys) from e
