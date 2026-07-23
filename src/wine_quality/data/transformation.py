"""Stage 3: split the validated dataset into train/test sets.

The data is already clean (this is the same note the original project
made), so the only transformation needed is the split. A scaler or
feature engineering step would slot in here if the dataset required it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from wine_quality.config.manager import DataTransformationConfig
from wine_quality.exceptions import CustomException
from wine_quality.logger import get_logger

logger = get_logger(__name__)

TEST_SIZE = 0.2
RANDOM_STATE = 42


@dataclass(frozen=True)
class TransformationResult:
    train_path: Path
    test_path: Path
    train_shape: tuple[int, int]
    test_shape: tuple[int, int]


class DataTransformation:
    def __init__(self, config: DataTransformationConfig) -> None:
        self.config = config

    def run(self) -> TransformationResult:
        try:
            df = pd.read_csv(self.config.data_path)
            train_df, test_df = train_test_split(
                df, test_size=TEST_SIZE, random_state=RANDOM_STATE
            )

            train_path = self.config.root_dir / "train.csv"
            test_path = self.config.root_dir / "test.csv"
            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)

            logger.info("Split data: train=%s test=%s", train_df.shape, test_df.shape)
            return TransformationResult(
                train_path=train_path,
                test_path=test_path,
                train_shape=train_df.shape,
                test_shape=test_df.shape,
            )
        except Exception as e:
            raise CustomException(e, sys) from e
