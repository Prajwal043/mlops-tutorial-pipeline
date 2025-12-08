import os
import textwrap
from typing import Dict, Any


from .validator import DataValidator
from .sqlite_loader import SQLiteLoader
from .transformer import DataTransformer
from ..logger import get_logger

logger = get_logger(__name__)


class ETLPipeline:
    def __init__(self, etl_config: Dict[str, Any]):

        self.validator = DataValidator()

        self.etl_config = etl_config

        self.db_path = etl_config["db_path"]

        self.passengers_csv = etl_config["raw"]["passengers_csv"]
        self.tickets_csv = etl_config["raw"]["tickets_csv"]

        self.passengers_table = etl_config["tables"]["passengers_table"]
        self.tickets_table = etl_config["tables"]["tickets_table"]

        self.csv_output = etl_config["processed"]["csv_output"]
        self.parquet_output = etl_config["processed"]["parquet_output"]

        self.loader = SQLiteLoader(db_path=self.db_path)
        self.transformer = DataTransformer()

    def load_raw_to_db(self):
        logger.info("=== [ETL] Step 1: Loading raw CSVs into SQLite ===")

        self.loader.load_csv(self.passengers_csv, table_name=self.passengers_table)
        self.loader.load_csv(self.tickets_csv, table_name=self.tickets_table)

        logger.info("=== [ETL] Raw CSVs loaded into database ===")

    def build_feature_table(self):
        logger.info("=== [ETL] Step 2: Joining tables and transforming data ===")

        join_query = textwrap.dedent(
            f"""
            SELECT p.PassengerId, p.Name, p.Sex, p.Age,
                   t.Pclass, t.Fare, t.Embarked, t.Survived
            FROM {self.passengers_table} p
            JOIN {self.tickets_table} t
            ON p.PassengerId = t.PassengerId
            """
        )

        df = self.loader.run_query(join_query)
        df_transformed = self.transformer.transform(df)

        # ✅ NEW: validation step
        self.validator.validate_processed(df_transformed)

        os.makedirs(os.path.dirname(self.csv_output), exist_ok=True)

        df_transformed.to_csv(self.csv_output, index=False)
        logger.info(f"Processed CSV saved to: {self.csv_output}")

        try:
            df_transformed.to_parquet(self.parquet_output, index=False)
            logger.info(f"Processed Parquet saved to: {self.parquet_output}")
        except Exception as e:
            logger.exception(f"Failed to save Parquet file: {e}")

        logger.info("=== [ETL] Feature table build complete ===")


    def run(self):
        logger.info("===== ETL Pipeline started =====")
        self.load_raw_to_db()
        self.build_feature_table()
        logger.info("===== ETL Pipeline finished =====")
