from typing import List, Dict, Any

import pandas as pd

from ..logger import get_logger
from ..exceptions import InvalidDataError

logger = get_logger(__name__)


class DataValidator:
    """
    Simple rule-based data validator for processed Titanic dataset.
    """

    def __init__(self):
        # You can later parameterize these via config if needed
        self.required_columns = [
            "passengerid",
            "name",
            "sex",
            "age",
            "pclass",
            "fare",
            "embarked",
            "survived",
        ]

    def _check_required_columns(self, df: pd.DataFrame):
        missing = [col for col in self.required_columns if col not in df.columns]
        if missing:
            logger.error(f"Missing required columns: {missing}")
            raise InvalidDataError(f"Missing required columns: {missing}")
        logger.info("All required columns present")

    def _check_no_missing_in_critical_fields(self, df: pd.DataFrame):
        critical_cols = ["age", "pclass", "fare", "sex", "embarked", "survived"]
        missing_counts = df[critical_cols].isna().sum()
        missing_with_values = missing_counts[missing_counts > 0]

        if not missing_with_values.empty:
            logger.error(f"Missing values in critical columns: {missing_with_values.to_dict()}")
            raise InvalidDataError(
                f"Missing values in critical columns: {missing_with_values.to_dict()}"
            )

        logger.info("No missing values in critical columns")

    def _check_value_ranges(self, df: pd.DataFrame):
        errors = []

        if (df["age"] < 0).any() or (df["age"] > 120).any():
            errors.append("Age contains values outside [0, 120]")

        if not df["pclass"].isin([1, 2, 3]).all():
            errors.append("Pclass contains values outside {1, 2, 3}")

        if (df["fare"] <= 0).any():
            errors.append("Fare contains non-positive values")

        if not df["sex"].isin([0, 1]).all():
            errors.append("Sex contains values outside {0, 1}")

        if not df["embarked"].isin([0, 1, 2]).all():
            errors.append("Embarked contains values outside {0, 1, 2}")

        if not df["survived"].isin([0, 1]).all():
            errors.append("Survived contains values outside {0, 1}")

        if errors:
            for err in errors:
                logger.error(err)
            raise InvalidDataError(" | ".join(errors))

        logger.info("All numeric value ranges look valid")

    def validate_processed(self, df: pd.DataFrame):
        """
        Validate the processed Titanic feature table.
        Raises InvalidDataError if checks fail.
        """
        logger.info("=== [VALIDATION] Starting validation on processed dataframe ===")

        if df.empty:
            logger.error("Processed dataframe is empty")
            raise InvalidDataError("Processed dataframe is empty")

        self._check_required_columns(df)
        self._check_no_missing_in_critical_fields(df)
        self._check_value_ranges(df)

        logger.info(
            f"=== [VALIDATION] Validation passed. Rows: {len(df)}, Columns: {len(df.columns)} ==="
        )
