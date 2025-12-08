import sqlite3
import pandas as pd
import os

from ..logger import get_logger

logger = get_logger(__name__)


class SQLiteLoader:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

    def load_csv(self, csv_path: str, table_name: str):
        logger.info(f"Loading {csv_path} into table '{table_name}'")
        df = pd.read_csv(csv_path)

        conn = sqlite3.connect(self.db_path)
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        conn.close()

        logger.info(f"Table '{table_name}' loaded with shape {df.shape}")

    def run_query(self, query: str) -> pd.DataFrame:
        logger.info(f"Running SQL query")
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query(query, conn)
        conn.close()
        logger.info(f"Query returned shape: {df.shape}")
        return df
