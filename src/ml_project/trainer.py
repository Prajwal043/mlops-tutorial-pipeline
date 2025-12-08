import os
import joblib
import pandas as pd

from typing import Dict, Any, List, Optional, Tuple

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from .logger import get_logger
from .exceptions import InvalidDataError, ModelNotTrainedError

logger = get_logger(__name__)


class ModelTrainer:
    def __init__(self, model_dir: str, model_config: Dict[str, Any], train_config: Dict[str, Any]):
        self.model_dir: str = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

        self.model_config: Dict[str, Any] = model_config
        self.train_config: Dict[str, Any] = train_config

        self.model: Optional[RandomForestClassifier] = None
        self.feature_names: Optional[List[str]] = None

    def preprocess(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        logger.info("Starting preprocessing")

        # ✅ Normalize column names to lowercase (works with both raw & processed data)
        df = df.copy()
        df.columns = [col.strip().lower() for col in df.columns]

        if "survived" not in df.columns:
            logger.error("Target column 'survived' not found in dataframe")
            raise InvalidDataError("Target column 'survived' not found")

        # Drop rows with missing target
        df = df.dropna(subset=["survived"])

        y = df["survived"]
        X = df.drop(columns=["survived"])

        # Basic validation
        if X.shape[0] == 0:
            logger.error("No rows left after dropping missing target values")
            raise InvalidDataError("No usable rows in dataframe after preprocessing")

        X = pd.get_dummies(X, drop_first=True)
        self.feature_names = X.columns.tolist()

        logger.info(f"Preprocessing complete. Feature shape: {X.shape}")
        return X, y


    def train(self, df: pd.DataFrame) -> float:
        logger.info("Starting model training")

        X, y = self.preprocess(df)

        test_size: float = float(self.train_config.get("test_size", 0.2))
        random_state: int = int(self.train_config.get("random_state", 42))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        logger.info(f"Initializing model with config: {self.model_config}")

        self.model = RandomForestClassifier(
            n_estimators=int(self.model_config.get("n_estimators", 200)),
            max_depth=self.model_config.get("max_depth", None),
            n_jobs=int(self.model_config.get("n_jobs", -1)),
            random_state=random_state,
        )

        self.model.fit(X_train, y_train)
        logger.info("Model training finished")

        preds = self.model.predict(X_test)
        accuracy: float = accuracy_score(y_test, preds)

        logger.info(f"Model evaluation complete. Accuracy: {accuracy:.4f}")

        return accuracy

    def save_model(self) -> str:
        if self.model is None:
            logger.error("Tried to save model before training")
            raise ModelNotTrainedError("Model has not been trained yet.")

        save_path: str = os.path.join(self.model_dir, "model.pkl")
        joblib.dump(
            {
                "model": self.model,
                "features": self.feature_names,
                "model_config": self.model_config,
                "train_config": self.train_config,
            },
            save_path,
        )
        logger.info(f"Model saved to: {save_path}")
        return save_path
