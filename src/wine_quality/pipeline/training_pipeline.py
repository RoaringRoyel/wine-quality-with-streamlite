"""End-to-end training pipeline: ingest -> validate -> transform -> train -> evaluate.

Run directly with:
    python -m wine_quality.pipeline.training_pipeline
"""

from __future__ import annotations

import sys

from wine_quality.config.manager import ConfigurationManager
from wine_quality.data.ingestion import DataIngestion
from wine_quality.data.transformation import DataTransformation
from wine_quality.data.validation import DataValidation
from wine_quality.exceptions import CustomException, DataValidationError
from wine_quality.logger import get_logger
from wine_quality.model.evaluation import ModelEvaluation
from wine_quality.model.trainer import ModelTrainer

logger = get_logger(__name__)


def run_training_pipeline() -> dict:
    try:
        logger.info("=== Training pipeline started ===")
        config_manager = ConfigurationManager()

        logger.info("--- Stage 1: Data ingestion ---")
        DataIngestion(config_manager.get_data_ingestion_config()).run()

        logger.info("--- Stage 2: Data validation ---")
        validation_report = DataValidation(config_manager.get_data_validation_config()).validate()
        if not validation_report.is_valid:
            raise DataValidationError(
                ValueError("Dataset failed validation:\n- " + "\n- ".join(validation_report.issues)),
                sys,
            )

        logger.info("--- Stage 3: Data transformation ---")
        transformation_result = DataTransformation(
            config_manager.get_data_transformation_config()
        ).run()

        logger.info("--- Stage 4: Model training ---")
        trainer_result = ModelTrainer(config_manager.get_model_trainer_config()).run()

        logger.info("--- Stage 5: Model evaluation ---")
        metrics = ModelEvaluation(config_manager.get_model_evaluation_config()).run()

        summary = {
            "validation": validation_report.as_dict(),
            "train_shape": transformation_result.train_shape,
            "test_shape": transformation_result.test_shape,
            "model_path": trainer_result.model_path,
            "feature_names": trainer_result.feature_names,
            "metrics": metrics.as_dict(),
        }
        logger.info("=== Training pipeline completed: %s ===", summary)
        return summary
    except Exception as e:
        raise CustomException(e, sys) from e


if __name__ == "__main__":
    import json

    result = run_training_pipeline()
    print(json.dumps(result, indent=2))
