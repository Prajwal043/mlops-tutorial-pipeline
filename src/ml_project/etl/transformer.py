import pandas as pd
from typing import Tuple

from ..logger import get_logger
from ..exceptions import InvalidDataError

logger = get_logger(__name__)


class DataTransformer:
    def __init__(self):
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting data transformation")

        if df.empty:
            logger.error("Input dataframe is empty")
            raise InvalidDataError("Input dataframe is empty")

        # Standardize column names
        df.columns = [col.strip().lower() for col in df.columns]

        # Basic cleaning: fill Age missing values with median age
        df["age"] = df["age"].fillna(df["age"].median())

        # Ensure numeric types
        df["fare"] = pd.to_numeric(df["fare"], errors="coerce")
        df["pclass"] = pd.to_numeric(df["pclass"], errors="coerce")

        # Encode categorical variables (simple for now)
        df["sex"] = df["sex"].map({"male": 0, "female": 1})
        df["embarked"] = df["embarked"].map({"S": 0, "C": 1, "Q": 2})

        # Check if Survived still exists
        if "survived" not in df.columns:
            logger.error("Column 'survived' missing after transformation")
            raise InvalidDataError("Column 'survived' missing")

        logger.info(
            f"Transformation complete. Data shape: {df.shape} | Columns: {df.columns.tolist()}"
        )

        return df