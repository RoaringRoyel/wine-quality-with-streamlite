"""Stage 1: download the zipped dataset and extract it into artifacts/."""

from __future__ import annotations

import sys
import urllib.request
from zipfile import ZipFile

from wine_quality.config.manager import DataIngestionConfig
from wine_quality.exceptions import CustomException
from wine_quality.logger import get_logger
from wine_quality.utils.io import get_size_kb

logger = get_logger(__name__)


class DataIngestion:
    """Downloads the source zip (if not already present) and extracts it."""

    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    def download_file(self) -> None:
        try:
            if self.config.local_data_file.exists():
                logger.info(
                    "File already present (%s), skipping download",
                    get_size_kb(self.config.local_data_file),
                )
                return

            filename, headers = urllib.request.urlretrieve(
                self.config.source_url, self.config.local_data_file
            )
            logger.info("Downloaded %s\n%s", filename, headers)
        except Exception as e:
            raise CustomException(e, sys) from e

    def extract_zip_file(self) -> None:
        try:
            with ZipFile(self.config.local_data_file, "r") as zip_ref:
                zip_ref.extractall(self.config.unzip_dir)
            self.config.local_data_file.unlink(missing_ok=True)
            logger.info("Extracted dataset to %s", self.config.unzip_dir)
        except Exception as e:
            raise CustomException(e, sys) from e

    def run(self) -> None:
        self.download_file()
        self.extract_zip_file()
