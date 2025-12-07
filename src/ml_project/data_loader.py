import pandas as pd
import os
from typing import Optional

from .logger import get_logger
from .exceptions import DataNotFoundError, InvalidDataError

logger = get_logger(__name__)


class DataLoader:
    def __init__(self, data_path: str):
        self.data_path: str = data_path

    def load_data(self) -> pd.DataFrame:
        logger.info(f"Loading data from: {self.data_path}")

        if not os.path.exists(self.data_path):
            logger.error(f"File not found: {self.data_path}")
            raise DataNotFoundError(f"File not found: {self.data_path}")

        try:
            df: pd.DataFrame = pd.read_csv(self.data_path)
        except Exception as e:
            logger.exception(f"Failed to read CSV: {e}")
            raise InvalidDataError(f"Failed to read data from: {self.data_path}") from e

        if df.empty:
            logger.error("Loaded dataframe is empty")
            raise InvalidDataError("Loaded dataframe is empty")

        logger.info(f"Data loaded successfully with shape: {df.shape}")
        return df
